use anyhow::{Context as _, Result, ensure};
use futures::{FutureExt as _, channel::oneshot};
use gpui::{App, AsyncApp, Entity};
use sha2::{Digest as _, Sha256};
use std::{path::PathBuf, time::SystemTime};

use crate::{Project, ProjectPath};

const SCANNER_EXECUTABLE: &str = "made-project-diagnostics-scanner";
const MAX_SOURCE_BYTES: usize = 256 * 1024;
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
struct ScannerReport {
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

pub struct SourceCheckInput {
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
    pub fn admit(project: &Project, path: ProjectPath, cx: &App) -> Result<Self> {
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
            !entry.is_ignored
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

    pub async fn run(
        self,
        project: &Entity<Project>,
        mut cancellation: oneshot::Receiver<()>,
        cx: &AsyncApp,
    ) -> Result<Option<SourceCheck>> {
        let helper = scanner()?;
        let admitted_root = self.filesystem.capture_confined_root(&self.root).await?;
        let bytes = self.read(&admitted_root).await?;
        if !matches!(cancellation.try_recv(), Ok(None)) {
            return Ok(None);
        }
        let source = std::str::from_utf8(&bytes).context("The selected source must be UTF-8")?;
        let language = self.language;
        let payload =
            serde_json::to_vec(&serde_json::json!({ "language": language, "source": source }))?;
        let Some(report) =
            run_scanner(helper, payload, cancellation, cx.background_executor()).await?
        else {
            return Ok(None);
        };
        ensure!(
            report.findings.len() <= MAX_FINDINGS,
            "The helper exceeded its finding limit"
        );
        for finding in &report.findings {
            ensure!(
                finding.rule == language.rule()
                    && finding.start < finding.end
                    && source.get(finding.start..finding.end).is_some()
                    && source.get(..finding.start).is_some_and(|prefix| {
                        prefix.bytes().filter(|&byte| byte == b'\n').count() + 1 == finding.line
                    })
                    && finding.message.len() <= 512,
                "The helper returned an invalid source range or rule"
            );
        }
        let result = SourceCheck {
            path: self.path,
            observed_at: SystemTime::now(),
            complete: report.complete,
            findings: report.findings,
            digest: Sha256::digest(bytes).into(),
            admitted_root,
        };
        result.validate_current(project, cx).await?;
        Ok(Some(result))
    }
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
    mut cancellation: oneshot::Receiver<()>,
    executor: &gpui::BackgroundExecutor,
) -> Result<Option<ScannerReport>> {
    use smol::process::{Command, Stdio};
    use std::time::Duration;

    let mut child = Command::new(path)
        .env_clear()
        .current_dir("/")
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::null())
        .kill_on_drop(true)
        .spawn()?;
    let (report, timed_out) = {
        let exchange = read_scanner(&mut child, payload).fuse();
        let deadline = executor.timer(Duration::from_secs(10)).fuse();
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
    stop_scanner(&mut child, executor).await?;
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

async fn read_scanner(child: &mut smol::process::Child, payload: Vec<u8>) -> Result<ScannerReport> {
    use futures::io::{AsyncReadExt as _, AsyncWriteExt as _};
    const MAX_OUTPUT: u64 = 512 * 1024;

    let mut stdout = child
        .stdout
        .take()
        .context("Scanner output is unavailable")?;
    let mut ready = [0u8; b"MADE-DIAGNOSTICS 1\n".len()];
    stdout
        .read_exact(&mut ready)
        .await
        .context("Scanner containment could not be initialized")?;
    ensure!(
        &ready == b"MADE-DIAGNOSTICS 1\n",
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
    #[gpui::test]
    async fn diagnostics_source_stop_observes_the_child_exit(cx: &mut gpui::TestAppContext) {
        let mut child = smol::process::Command::new("/bin/sleep")
            .arg("60")
            .kill_on_drop(true)
            .spawn()
            .expect("start a disposable waiting child");
        super::stop_scanner(&mut child, &cx.background_executor)
            .await
            .expect("stop and observe termination");
        assert!(
            !child
                .try_status()
                .expect("read child status")
                .expect("the child has exited")
                .success()
        );
    }
}
