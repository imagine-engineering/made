use anyhow::{Context as _, Result, ensure};
use futures::{FutureExt as _, channel::oneshot};
use gpui::{App, AsyncApp, Entity};
use sha2::{Digest as _, Sha256};
use std::{collections::HashSet, path::PathBuf, time::SystemTime};

use crate::{Project, ProjectPath};
use settings::WorktreeId;

const SCANNER_EXECUTABLE: &str = "made-project-diagnostics-scanner";
pub const MAX_SOURCE_FILES: usize = 16;
const MAX_SOURCE_BYTES: usize = 256 * 1024;
const SCANNER_HANDSHAKE: &[u8] = b"MADE-DIAGNOSTICS 2\n";
const MAX_FINDINGS: usize = 256;

#[derive(Clone, Copy, serde::Serialize)]
#[serde(rename_all = "lowercase")]
enum Language {
    Rust,
    Java,
}

impl Language {
    fn rule(self) -> &'static str {
        match self {
            Self::Rust => "rs/tls-verify-disabled",
            Self::Java => "java/no-weak-crypto",
        }
    }
}

#[derive(serde::Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SourceFinding {
    pub rule: String,
    pub start: usize,
    pub end: usize,
    pub line: usize,
    pub message: String,
}

#[derive(serde::Deserialize)]
#[serde(deny_unknown_fields)]
struct ScannerFileReport {
    index: usize,
    complete: bool,
    findings: Vec<SourceFinding>,
}

pub struct SourceCheck {
    pub path: ProjectPath,
    pub observed_at: SystemTime,
    pub complete: bool,
    pub findings: Vec<SourceFinding>,
    digest: [u8; 32],
    admitted_root: fs::ConfinedRoot,
}

struct SourceCheckInput {
    path: ProjectPath,
    root: PathBuf,
    language: Language,
    filesystem: std::sync::Arc<dyn fs::Fs>,
}

pub fn source_check_available() -> bool {
    scanner().is_ok()
}

fn scanner() -> Result<PathBuf> {
    ensure!(
        cfg!(all(target_os = "macos", target_arch = "aarch64")),
        "No scanner is qualified on this host"
    );
    let path = std::env::current_exe()?.with_file_name(SCANNER_EXECUTABLE);
    let metadata =
        std::fs::symlink_metadata(&path).context("The bundled scanner is unavailable")?;
    ensure!(
        metadata.is_file() && !metadata.file_type().is_symlink(),
        "The bundled scanner is not a regular file"
    );
    Ok(path)
}

impl SourceCheckInput {
    fn admit(project: &Project, path: ProjectPath, cx: &App) -> Result<Self> {
        ensure!(project.is_local(), "Source checks require a local project");
        let observation = project.doctor_observation(path.worktree_id, cx);
        ensure!(
            observation.supports_reviewed_probe(),
            "The selected worktree is unavailable or not trusted"
        );
        ensure!(
            !project.dirty_buffers(cx).any(|dirty| dirty == path),
            "Save the selected source file before checking it"
        );
        let language = match path
            .path
            .as_std_path()
            .extension()
            .and_then(|extension| extension.to_str())
        {
            Some("rs") => Language::Rust,
            Some("java") => Language::Java,
            _ => anyhow::bail!("Select a Rust or Java source file"),
        };
        let worktree = project
            .worktree_for_id(path.worktree_id, cx)
            .context("The selected worktree is no longer open")?;
        let worktree = worktree.read(cx);
        let entry = worktree
            .entry_for_path(&path.path)
            .context("The selected file is outside the indexed worktree")?;
        ensure!(
            entry.is_file()
                && !entry.is_fifo
                && !entry.is_ignored
                && !entry.is_private
                && !entry.is_external
                && !path.path.as_std_path().components().any(|component| {
                    component.as_os_str() == ".git"
                        || component.as_os_str() == "target"
                        || component.as_os_str() == "build"
                }),
            "Hidden, generated or private source is outside the supported check scope"
        );
        let root = worktree.abs_path().to_path_buf();
        Ok(Self {
            path,
            root,
            language,
            filesystem: project.fs().clone(),
        })
    }

    async fn confirm_saved_bytes(
        &self,
        retained_root: &fs::ConfinedRoot,
        expected: &[u8],
    ) -> Result<()> {
        ensure!(
            self.read(retained_root).await? == expected,
            "A selected source file changed during admission"
        );
        Ok(())
    }

    async fn read(&self, retained_root: &fs::ConfinedRoot) -> Result<Vec<u8>> {
        Ok(self
            .filesystem
            .read_confined_file(
                retained_root,
                &self.root,
                self.path.path.as_std_path(),
                MAX_SOURCE_BYTES,
            )
            .await?
            .bytes)
    }
}

pub struct SourceCheckManifest {
    inputs: Vec<SourceCheckInput>,
}

#[derive(serde::Serialize)]
struct ScannerFile<'a> {
    language: Language,
    source: &'a str,
}

impl SourceCheckManifest {
    pub fn admit(
        project: &Project,
        scope: WorktreeId,
        paths: Vec<ProjectPath>,
        cx: &App,
    ) -> Result<Self> {
        validate_manifest_paths(scope, &paths)?;
        let inputs = paths
            .into_iter()
            .map(|path| SourceCheckInput::admit(project, path, cx))
            .collect::<Result<Vec<_>>>()?;
        Ok(Self { inputs })
    }

    pub async fn run(
        self,
        project: &Entity<Project>,
        mut cancellation: oneshot::Receiver<()>,
        cx: &AsyncApp,
    ) -> Result<Option<Vec<SourceCheck>>> {
        let helper = scanner()?;
        let first = self
            .inputs
            .first()
            .context("No source files were selected")?;
        let admitted_root = first.filesystem.capture_confined_root(&first.root).await?;
        let mut saved_sources = Vec::with_capacity(self.inputs.len());
        for input in &self.inputs {
            if !matches!(cancellation.try_recv(), Ok(None)) {
                return Ok(None);
            }
            saved_sources.push(input.read(&admitted_root).await?);
        }
        let files = self
            .inputs
            .iter()
            .zip(&saved_sources)
            .map(|(input, bytes)| {
                let source =
                    std::str::from_utf8(bytes).context("The selected source must be UTF-8")?;
                Ok(ScannerFile {
                    language: input.language,
                    source,
                })
            })
            .collect::<Result<Vec<_>>>()?;
        let payload = serde_json::to_vec(&files)?;
        for (input, bytes) in self.inputs.iter().zip(&saved_sources) {
            if !matches!(cancellation.try_recv(), Ok(None)) {
                return Ok(None);
            }
            input.confirm_saved_bytes(&admitted_root, bytes).await?;
        }
        project.read_with(cx, |project, cx| {
            for input in &self.inputs {
                SourceCheckInput::admit(project, input.path.clone(), cx)?;
            }
            Ok::<_, anyhow::Error>(())
        })?;
        if !matches!(cancellation.try_recv(), Ok(None)) {
            return Ok(None);
        }
        let Some(reports) =
            run_scanner(helper, payload, &mut cancellation, cx.background_executor()).await?
        else {
            return Ok(None);
        };
        validate_scanner_reports(&files, &reports)?;
        self.admit_reports(
            project,
            admitted_root,
            reports,
            saved_sources,
            &mut cancellation,
            cx,
        )
        .await
    }

    async fn admit_reports(
        self,
        project: &Entity<Project>,
        admitted_root: fs::ConfinedRoot,
        reports: Vec<ScannerFileReport>,
        saved_sources: Vec<Vec<u8>>,
        cancellation: &mut oneshot::Receiver<()>,
        cx: &impl gpui::AppContext,
    ) -> Result<Option<Vec<SourceCheck>>> {
        if !matches!(cancellation.try_recv(), Ok(None)) {
            return Ok(None);
        }
        let observed_at = SystemTime::now();
        let mut results = Vec::with_capacity(self.inputs.len());
        for ((input, report), bytes) in self.inputs.into_iter().zip(reports).zip(saved_sources) {
            let result = SourceCheck {
                path: input.path,
                observed_at,
                complete: report.complete,
                findings: report.findings,
                digest: Sha256::digest(bytes).into(),
                admitted_root: admitted_root.clone(),
            };
            let validation = result.validate_current(project, cx).await;
            if !matches!(cancellation.try_recv(), Ok(None)) {
                return Ok(None);
            }
            validation?;
            results.push(result);
        }
        // A later file can yield to a foreground edit while its disk evidence is checked.
        project.read_with(cx, |project, cx| {
            for result in &results {
                SourceCheckInput::admit(project, result.path.clone(), cx)?;
            }
            Ok::<_, anyhow::Error>(())
        })?;
        Ok(Some(results))
    }
}

fn validate_manifest_paths(scope: WorktreeId, paths: &[ProjectPath]) -> Result<()> {
    ensure!(!paths.is_empty(), "No source files were selected");
    ensure!(
        paths.len() <= MAX_SOURCE_FILES,
        "Select at most {MAX_SOURCE_FILES} source files"
    );
    let mut unique = HashSet::with_capacity(paths.len());
    for path in paths {
        ensure!(
            path.worktree_id == scope,
            "A selected file belongs to another worktree"
        );
        ensure!(
            unique.insert(path),
            "A source file was selected more than once"
        );
    }
    Ok(())
}

fn validate_scanner_reports(
    files: &[ScannerFile<'_>],
    reports: &[ScannerFileReport],
) -> Result<()> {
    ensure!(
        reports.len() == files.len(),
        "The helper did not report the entire source manifest"
    );
    let mut remaining = MAX_FINDINGS;
    for (index, (file, report)) in files.iter().zip(reports).enumerate() {
        ensure!(
            report.index == index,
            "The helper returned a mismatched source manifest"
        );
        remaining = remaining
            .checked_sub(report.findings.len())
            .context("The helper exceeded its finding limit")?;
        let mut line_starts = vec![0];
        line_starts.extend(
            file.source
                .bytes()
                .enumerate()
                .filter_map(|(offset, byte)| (byte == b'\n').then_some(offset + 1)),
        );
        for finding in &report.findings {
            ensure!(
                finding.rule == file.language.rule()
                    && finding.start < finding.end
                    && file.source.get(finding.start..finding.end).is_some()
                    && line_starts.partition_point(|start| *start <= finding.start) == finding.line
                    && finding.message.len() <= 512,
                "The helper returned an invalid source range or rule"
            );
        }
    }
    Ok(())
}

impl SourceCheck {
    pub async fn validate_current(
        &self,
        project: &Entity<Project>,
        cx: &impl gpui::AppContext,
    ) -> Result<()> {
        let input = project.read_with(cx, |project, cx| {
            SourceCheckInput::admit(project, self.path.clone(), cx)
        })?;
        let digest: [u8; 32] = Sha256::digest(input.read(&self.admitted_root).await?).into();
        ensure!(
            digest == self.digest,
            "The file changed. Check the current saved revision first"
        );
        project.read_with(cx, |project, cx| {
            SourceCheckInput::admit(project, self.path.clone(), cx)
        })?;
        Ok(())
    }

    pub fn matches_text(&self, text: &str) -> bool {
        let digest: [u8; 32] = Sha256::digest(text.as_bytes()).into();
        digest == self.digest
    }

    pub fn clears(&self, previous: &SourceCheck, finding: &SourceFinding) -> bool {
        self.complete
            && self.path == previous.path
            && self.observed_at > previous.observed_at
            && !self
                .findings
                .iter()
                .any(|current| current.rule == finding.rule)
    }
}

async fn run_scanner(
    path: PathBuf,
    payload: Vec<u8>,
    cancellation: &mut oneshot::Receiver<()>,
    executor: &gpui::BackgroundExecutor,
) -> Result<Option<Vec<ScannerFileReport>>> {
    use smol::process::{Command, Stdio};

    let mut child = Command::new(path)
        .env_clear()
        .current_dir("/")
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::null())
        .kill_on_drop(true)
        .spawn()?;
    receive_scanner_report(
        &mut child,
        payload,
        cancellation,
        executor.timer(std::time::Duration::from_secs(60)),
        executor,
    )
    .await
}

async fn receive_scanner_report(
    child: &mut smol::process::Child,
    payload: Vec<u8>,
    mut cancellation: &mut oneshot::Receiver<()>,
    deadline: impl Future<Output = ()>,
    executor: &gpui::BackgroundExecutor,
) -> Result<Option<Vec<ScannerFileReport>>> {
    let (report, timed_out) = {
        let exchange = read_scanner(child, payload).fuse();
        let deadline = deadline.fuse();
        futures::pin_mut!(exchange, deadline);
        futures::select_biased! {
            _ = cancellation => (None, false),
            _ = deadline => (None, true),
            report = exchange => (Some(report), false),
        }
    };
    if let Some(Ok(report)) = report {
        return Ok(Some(report));
    }
    stop_scanner(child, executor).await?;
    match report {
        Some(Err(error)) => Err(error),
        _ if timed_out => anyhow::bail!("The source check exceeded its deadline"),
        _ => Ok(None),
    }
}

async fn stop_scanner(
    child: &mut smol::process::Child,
    executor: &gpui::BackgroundExecutor,
) -> Result<()> {
    if child.try_status()?.is_none() {
        if let Err(error) = child.kill()
            && child.try_status()?.is_none()
        {
            return Err(error).context("Scanner termination could not be confirmed");
        }
        let exit = child.status().fuse();
        let deadline = executor.timer(std::time::Duration::from_secs(2)).fuse();
        futures::pin_mut!(exit, deadline);
        futures::select! {
            exit = exit => {
                exit.context("Scanner termination could not be confirmed")?;
            }
            _ = deadline => anyhow::bail!("Scanner termination could not be confirmed"),
        }
    }
    Ok(())
}

async fn read_scanner(
    child: &mut smol::process::Child,
    payload: Vec<u8>,
) -> Result<Vec<ScannerFileReport>> {
    use futures::io::{AsyncReadExt as _, AsyncWriteExt as _};
    const MAX_OUTPUT: u64 = 512 * 1024;

    let mut stdout = child
        .stdout
        .take()
        .context("Scanner output is unavailable")?;
    let mut ready = [0u8; SCANNER_HANDSHAKE.len()];
    stdout
        .read_exact(&mut ready)
        .await
        .context("Scanner containment could not be initialized")?;
    ensure!(
        &ready == SCANNER_HANDSHAKE,
        "Invalid contained scanner handshake"
    );
    let mut stdin = child.stdin.take().context("Scanner input is unavailable")?;
    stdin.write_all(&payload).await?;
    stdin.close().await?;
    drop(stdin);
    let mut output = Vec::new();
    stdout.take(MAX_OUTPUT + 1).read_to_end(&mut output).await?;
    ensure!(
        output.len() as u64 <= MAX_OUTPUT,
        "The helper exceeded its output limit"
    );
    ensure!(
        child.status().await?.success(),
        "The source check did not finish successfully"
    );
    Ok(serde_json::from_slice(&output)?)
}

#[cfg(all(test, target_os = "macos"))]
mod tests {
    use super::*;
    use fs::Fs as _;
    use gpui::BorrowAppContext as _;
    use std::path::Path;

    async fn source_fixture(
        cx: &mut gpui::TestAppContext,
    ) -> (std::sync::Arc<fs::FakeFs>, Entity<Project>) {
        cx.update(|cx| {
            let settings = settings::SettingsStore::test(cx);
            cx.set_global(settings);
            crate::trusted_worktrees::init(Default::default(), cx);
            cx.update_global::<settings::SettingsStore, _>(|store, cx| {
                store
                    .set_user_settings(r#"{"session":{"trust_all_worktrees":true}}"#, cx)
                    .expect("trust disposable fixture");
            });
        });
        let filesystem = fs::FakeFs::new(cx.executor());
        filesystem
            .insert_tree(
                "/manifest",
                serde_json::json!({
                    "app.rs": "fn main() {}",
                    "Support.java": "class Support {}",
                    "target": {"output.rs": "fn generated() {}"},
                }),
            )
            .await;
        filesystem
            .insert_tree("/other", serde_json::json!({"extra.rs": ""}))
            .await;
        filesystem
            .insert_symlink("/manifest/alias.rs", "/manifest/app.rs".into())
            .await;
        let project = Project::test_with_worktree_trust(
            filesystem.clone(),
            [Path::new("/manifest"), Path::new("/other")],
            cx,
        )
        .await;
        (filesystem, project)
    }

    #[gpui::test]
    async fn project_diagnostics_manifest_rejects_unadmitted_paths(cx: &mut gpui::TestAppContext) {
        let (filesystem, project) = source_fixture(cx).await;
        let path = |absolute: &str| {
            project.read_with(cx, |project, cx| {
                project
                    .project_path_for_absolute_path(Path::new(absolute), cx)
                    .expect("fixture path")
            })
        };
        let rust = path("/manifest/app.rs");
        let java = path("/manifest/Support.java");
        let other = path("/other/extra.rs");
        let generated = path("/manifest/target/output.rs");
        let alias = path("/manifest/alias.rs");
        let scope = rust.worktree_id;
        let admit = |paths| {
            project.read_with(cx, |project, cx| {
                SourceCheckManifest::admit(project, scope, paths, cx)
            })
        };
        let manifest = admit(vec![rust.clone(), java.clone()]).expect("mixed manifest");
        let [rust_input, java_input] = manifest.inputs.as_slice() else {
            panic!("Expected a Rust and a Java source input");
        };
        let root = filesystem
            .capture_confined_root(Path::new("/manifest"))
            .await
            .expect("contained project root");
        let rust_bytes = rust_input.read(&root).await.expect("saved Rust bytes");
        let java_bytes = java_input.read(&root).await.expect("saved Java bytes");
        filesystem
            .write(Path::new("/manifest/app.rs"), b"fn changed() {}")
            .await
            .expect("change saved Rust after the first read");
        java_input
            .confirm_saved_bytes(&root, &java_bytes)
            .await
            .expect("Java still matches the admitted bytes");
        assert_eq!(
            rust_input
                .confirm_saved_bytes(&root, &rust_bytes)
                .await
                .expect_err("The stale manifest must be refused")
                .to_string(),
            "A selected source file changed during admission"
        );
        assert!(admit(vec![rust.clone(), other]).is_err());
        assert!(admit(vec![rust.clone(), rust.clone()]).is_err());
        assert!(admit(vec![rust.clone(); MAX_SOURCE_FILES + 1]).is_err());
        assert!(admit(vec![rust.clone(), generated]).is_err());

        if let Ok(manifest) = admit(vec![rust.clone(), alias]) {
            let alias = manifest.inputs.last().expect("selected alias");
            let root = alias
                .filesystem
                .capture_confined_root(&alias.root)
                .await
                .expect("contained project root");
            assert!(alias.read(&root).await.is_err());
        }
        let buffer = project
            .update(cx, |project, cx| project.open_buffer(rust.clone(), cx))
            .await
            .expect("open selected source");
        buffer.update(cx, |buffer, cx| {
            buffer.edit([(0..0, "// unsaved change\n")], None, cx);
        });
        assert!(project.read_with(cx, |project, cx| {
            SourceCheckManifest::admit(project, scope, vec![rust, java], cx).is_err()
        }));
    }

    #[test]
    fn project_diagnostics_rejects_misaligned_helper_reports() {
        let files = [
            ScannerFile {
                language: Language::Rust,
                source: "abc\nxyz",
            },
            ScannerFile {
                language: Language::Java,
                source: "class A {}",
            },
        ];
        let mut reports = [
            ScannerFileReport {
                index: 0,
                complete: true,
                findings: vec![SourceFinding {
                    rule: Language::Rust.rule().to_owned(),
                    start: 4,
                    end: 7,
                    line: 2,
                    message: "Fixture".into(),
                }],
            },
            ScannerFileReport {
                index: 1,
                complete: true,
                findings: vec![],
            },
        ];
        assert!(validate_scanner_reports(&files, &reports).is_ok());
        assert!(validate_scanner_reports(&files, &reports[..1]).is_err());
        reports.swap(0, 1);
        assert!(validate_scanner_reports(&files, &reports).is_err());
        reports.swap(0, 1);
        reports[0].findings[0].line = 1;
        assert!(validate_scanner_reports(&files, &reports).is_err());
    }

    #[gpui::test]
    async fn project_diagnostics_admits_only_current_uncancelled_reports(
        cx: &mut gpui::TestAppContext,
    ) {
        let (filesystem, project) = source_fixture(cx).await;
        let path = project.read_with(cx, |project, cx| {
            project
                .project_path_for_absolute_path(Path::new("/manifest/app.rs"), cx)
                .expect("Fixture source path")
        });
        let admit = |cx: &gpui::TestAppContext| {
            project.read_with(cx, |project, cx| {
                SourceCheckManifest::admit(project, path.worktree_id, vec![path.clone()], cx)
                    .expect("Admitted source")
            })
        };
        let root = filesystem
            .capture_confined_root(Path::new("/manifest"))
            .await
            .expect("Retained worktree root");
        let run_input = admit(cx);
        let saved = run_input
            .inputs
            .first()
            .expect("Source input")
            .read(&root)
            .await
            .expect("Saved source bytes");
        let reports = || {
            vec![ScannerFileReport {
                index: 0,
                complete: true,
                findings: vec![],
            }]
        };

        let (_cancel, mut cancellation) = oneshot::channel();
        let results = run_input
            .admit_reports(
                &project,
                root.clone(),
                reports(),
                vec![saved.clone()],
                &mut cancellation,
                cx,
            )
            .await
            .expect("Current report")
            .expect("No cancellation");
        assert!(
            results
                .first()
                .is_some_and(|result| result.complete && result.findings.is_empty())
        );

        let cancelled_input = admit(cx);
        let (cancel, mut cancellation) = oneshot::channel();
        let late_report = reports();
        cancel.send(()).expect("Cancel after helper reply");
        let cancelled = cancelled_input
            .admit_reports(
                &project,
                root.clone(),
                late_report,
                vec![saved.clone()],
                &mut cancellation,
                cx,
            )
            .await
            .expect("Observe cancellation");
        assert!(cancelled.is_none());

        let removed_input = admit(cx);
        let report = reports();
        project.update(cx, |project, cx| {
            project.remove_worktree(path.worktree_id, cx)
        });
        let (_cancel, mut cancellation) = oneshot::channel();
        let result = removed_input
            .admit_reports(&project, root, report, vec![saved], &mut cancellation, cx)
            .await;
        assert!(
            matches!(result, Err(error) if error.to_string().contains("worktree is unavailable"))
        );
    }

    #[gpui::test]
    async fn diagnostics_source_deadline_reaps_the_waiting_child(cx: &mut gpui::TestAppContext) {
        let mut child = waiting_child();
        let (_cancel, mut cancellation) = oneshot::channel();
        // The child exit wakes from the OS process reaper.
        smol::block_on(async {
            let report = receive_scanner_report(
                &mut child,
                Vec::new(),
                &mut cancellation,
                futures::future::ready(()),
                &cx.background_executor,
            )
            .fuse();
            let deadline = smol::Timer::after(std::time::Duration::from_secs(5)).fuse();
            futures::pin_mut!(report, deadline);
            futures::select_biased! {
                result = report => assert!(matches!(
                    result,
                    Err(error) if error.to_string() == "The source check exceeded its deadline"
                )),
                _ = deadline => panic!("The test child did not exit"),
            }
        });
        assert_child_reaped(&mut child);
    }

    fn waiting_child() -> smol::process::Child {
        smol::process::Command::new("/bin/sleep")
            .arg("60")
            .stdin(smol::process::Stdio::piped())
            .stdout(smol::process::Stdio::piped())
            .kill_on_drop(true)
            .spawn()
            .expect("start a disposable waiting child")
    }

    fn assert_child_reaped(child: &mut smol::process::Child) {
        assert!(
            !child
                .try_status()
                .expect("read child status")
                .expect("the child has exited")
                .success()
        );
    }

    #[gpui::test]
    async fn diagnostics_source_cancellation_waits_for_the_child_exit(
        cx: &mut gpui::TestAppContext,
    ) {
        let mut child = waiting_child();
        let (cancel, mut cancellation) = oneshot::channel();
        // The child exit wakes from the OS process reaper.
        smol::block_on(async {
            let report = receive_scanner_report(
                &mut child,
                Vec::new(),
                &mut cancellation,
                futures::future::pending(),
                &cx.background_executor,
            );
            futures::pin_mut!(report);
            assert!(futures::poll!(&mut report).is_pending());
            cancel.send(()).expect("cancel the in-flight exchange");
            let deadline = smol::Timer::after(std::time::Duration::from_secs(5)).fuse();
            futures::pin_mut!(deadline);
            futures::select_biased! {
                result = report.fuse() => {
                    assert!(result.expect("stop and observe termination").is_none());
                }
                _ = deadline => panic!("The test child did not exit"),
            }
        });
        assert_child_reaped(&mut child);
    }
}
