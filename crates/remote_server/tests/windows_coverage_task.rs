// Terminal authenticates a new instance of the current executable. A libtest
// harness would consume the server's observe-coverage-task arguments first.
#[cfg(not(windows))]
fn main() {}

#[cfg(windows)]
fn main() -> anyhow::Result<()> {
    windows::run()
}

#[cfg(windows)]
mod windows {
    use anyhow::{Context as _, Result, ensure};
    use clap::Parser;
    use gpui::{AppContext as _, TestAppContext, UpdateGlobal as _};
    use project::source_coverage::{SourceCoverageSourceChanged, SourceCoverageStatus};
    use project::worktree_store::{WorktreeIdCounter, WorktreeStore};
    use remote::RemoteClient;
    use remote_server::{HeadlessAppState, HeadlessProject, WindowsCoverageTestConnection};
    use std::{env, fs, os::windows::process::ExitStatusExt as _, path::Path, sync::Arc};

    const SOURCE: &str = "src/bin/fixture.rs";

    #[derive(Parser)]
    struct Server {
        #[command(subcommand)]
        command: remote_server::Commands,
    }

    fn collect() -> Result<()> {
        let mut arguments = env::args_os().skip(2);
        ensure!(arguments.next().as_deref() == Some(std::ffi::OsStr::new("--output-path")));
        let output = arguments.next().context("Missing reserved report")?;
        ensure!(arguments.next().is_none());
        let mut export: serde_json::Value = serde_json::from_str(include_str!(
            "../../project/test_data/source_coverage/llvm3-run.json"
        ))?;
        export["data"][0]["files"][0]["filename"] =
            serde_json::to_value(env::current_dir()?.join(SOURCE))?;
        fs::write(output, serde_json::to_vec(&export)?)?;
        match env::var("COPPER_COVERAGE_TEST_SCENARIO")?.as_str() {
            "failed" => std::process::exit(7),
            "stale" => fs::write(SOURCE, "fn main() {\n    println!(\"changed\");\n}\n")?,
            "fresh" => {}
            _ => anyhow::bail!("Unexpected collector scenario"),
        }
        Ok(())
    }

    pub fn run() -> Result<()> {
        let (selected, registered) = match env::args_os()
            .nth(1)
            .as_deref()
            .and_then(std::ffi::OsStr::to_str)
        {
            Some("observe-coverage-task") => {
                return remote_server::run(Server::try_parse()?.command);
            }
            Some("fixture") => return collect(),
            Some("--coverage-client") => return smol::block_on(coverage_client()),
            Some("--registered-cargo") => (true, true),
            Some("--selected-cargo") => (true, false),
            _ => (false, false),
        };
        let directory = tempfile::tempdir()?;
        fs::create_dir_all(directory.path().join("src/bin"))?;
        fs::create_dir(directory.path().join("target"))?;
        // Only the explicit toolchain modes need real Cargo and cargo-llvm-cov.
        if selected {
            fs::write(
                directory.path().join("Cargo.toml"),
                include_bytes!(
                    "../../project/test_data/rust_test_provider/physical-workspace/Cargo.toml"
                ),
            )?;
            fs::write(
                directory.path().join("Cargo.lock"),
                include_bytes!(
                    "../../project/test_data/rust_test_provider/physical-workspace/Cargo.lock"
                ),
            )?;
            fs::write(directory.path().join(".gitignore"), "/target/\n")?;
            fs::write(
                directory.path().join("src/bin/second.rs"),
                "compile_error!(\"Unselected binary\");\n",
            )?;
        }
        fs::write(
            directory.path().join(SOURCE),
            include_bytes!(
                "../../project/test_data/rust_test_provider/physical-workspace/src/bin/fixture.rs"
            ),
        )?;
        let cx = TestAppContext::single();
        cx.executor().allow_parking();
        cx.update(|cx| {
            release_channel::init(semver::Version::new(0, 0, 0), cx);
            gpui_tokio::init(cx);
            HeadlessProject::init(cx);
            project::trusted_worktrees::init(
                [(None, [directory.path().to_path_buf()].into_iter().collect())].into_iter().collect(),
                cx,
            );
            settings::SettingsStore::update_global(cx, |store, cx| {
                store.register_setting::<feature_flags::FeatureFlagsSettings>();
                store.set_user_settings(
                    r#"{"load_direnv":"disabled","feature_flags":{"rust-coverage-experimental":"on"}}"#,
                    cx,
                ).result().map(|_| ())
            })
        })?;
        // The producing host asks the client to allocate each visible worktree ID.
        let (session, _client_worktrees, connection) = cx.update(|cx| {
            if registered {
                let (connection, session) = WindowsCoverageTestConnection::new(cx);
                return (session, None, Some(connection));
            }
            let (requests, incoming) = futures::channel::mpsc::unbounded();
            let (responses, outgoing) = futures::channel::mpsc::unbounded();
            let session =
                RemoteClient::proto_client_from_channels(incoming, responses, cx, "host", false);
            let client =
                RemoteClient::proto_client_from_channels(outgoing, requests, cx, "client", false);
            WorktreeStore::init_remote(&client);
            let worktrees = cx.new(|cx| {
                WorktreeStore::remote(
                    true,
                    client.clone(),
                    proto::REMOTE_SERVER_PROJECT_ID,
                    util::paths::PathStyle::local(),
                    WorktreeIdCounter::get(cx),
                )
            });
            client.subscribe_to_entity(proto::REMOTE_SERVER_PROJECT_ID, &worktrees);
            (session, Some(worktrees), None)
        });
        let state = HeadlessAppState {
            session: session.clone(),
            fs: Arc::new(::fs::RealFs::new(None, cx.executor())),
            languages: Arc::new(language::LanguageRegistry::new(cx.executor())),
            http_client: Arc::new(http_client::BlockedHttpClient),
            node_runtime: node_runtime::NodeRuntime::unavailable(),
            extension_host_proxy: Arc::new(extension::ExtensionHostProxy::new()),
            startup_time: std::time::Instant::now(),
        };
        let host = cx.update(|cx| cx.new(|cx| HeadlessProject::new(state, true, cx)));
        let result = cx.foreground_executor().block_test(async {
            let mut cx = cx.to_async();
            if let Some(connection) = connection {
                let mut client = util::command::new_command(env::current_exe()?)
                    .arg("--coverage-client")
                    .stdin(std::process::Stdio::piped())
                    .stdout(std::process::Stdio::piped())
                    .kill_on_drop(true)
                    .spawn()?;
                let input = client.stdout.take().context("Missing client requests")?;
                let output = client.stdin.take().context("Missing client replies")?;
                let deadline = cx
                    .background_executor()
                    .timer(std::time::Duration::from_secs(120));
                let mut transport_context = cx.clone();
                let serve = connection.serve(&host, input, output, &mut transport_context);
                let ready = async {
                    open_worktree(&host, directory.path(), &mut cx).await?;
                    session.send(proto::Ping {})
                };
                let connected = futures::future::try_join(serve, ready);
                match futures::future::select(Box::pin(connected), deadline).await {
                    futures::future::Either::Left((outcome, _)) => {
                        outcome?;
                    }
                    futures::future::Either::Right(_) => {
                        anyhow::bail!("Timed out waiting for the coverage client")
                    }
                }
                ensure!(client.status().await?.success(), "Coverage client failed");
                ensure!(
                    host.read_with(&cx, |host, cx| {
                        host.source_coverage_store
                            .read(cx)
                            .cached_snapshots()
                            .any(|snapshot| {
                                snapshot.status == SourceCoverageStatus::Disconnected
                                    && snapshot.files.is_empty()
                            })
                    }),
                    "Disconnected host retained source coverage"
                );
                return Ok(());
            }
            check_host(&host, directory.path(), selected, &mut cx).await
        });
        cx.quit();
        result
    }

    async fn open_worktree(
        host: &gpui::Entity<HeadlessProject>,
        root: &Path,
        cx: &mut gpui::AsyncApp,
    ) -> Result<gpui::Entity<project::Worktree>> {
        let worktrees = host.read_with(cx, |host, _| host.worktree_store.clone());
        let (worktree, _) = worktrees
            .update(cx, |store, cx| {
                store.find_or_create_worktree(root, true, cx)
            })
            .await?;
        worktree
            .read_with(cx, |tree, _| {
                tree.as_local()
                    .context("Expected local worktree")
                    .map(|tree| tree.scan_complete())
            })?
            .await;
        Ok(worktree)
    }

    async fn check_host(
        host: &gpui::Entity<HeadlessProject>,
        root: &Path,
        selected: bool,
        cx: &mut gpui::AsyncApp,
    ) -> Result<()> {
        let worktree = open_worktree(host, root, cx).await?;
        if selected {
            let worktree_id = worktree.read_with(cx, |tree, _| tree.id());
            return check_selected_cargo(host, worktree_id, cx).await;
        }
        let mut generation = None;
        for (scenario, expected) in [
            ("failed", SourceCoverageStatus::Error),
            ("stale", SourceCoverageStatus::Stale),
            ("fresh", SourceCoverageStatus::Current),
        ] {
            let run_id = uuid::Uuid::new_v4();
            let path = format!("target/zed-coverage-{}.json", run_id.simple());
            let group = task::TaskArtifactGroup {
                format: "llvm-cov-json-v1".into(),
                files: [(
                    "report".into(),
                    task::TaskArtifact {
                        kind: task::TaskArtifactKind::Data,
                        path: path.clone(),
                        max_bytes: task::MAX_TASK_ARTIFACT_BYTES,
                    },
                )]
                .into_iter()
                .collect(),
            };
            let launch = task::SpawnInTerminal {
                command: Some(
                    env::current_exe()?
                        .to_str()
                        .context("Non-Unicode test path")?
                        .into(),
                ),
                args: vec!["fixture".into(), "--output-path".into(), path.clone()],
                cwd: Some(root.to_path_buf()),
                env: [
                    ("SystemRoot".into(), env::var("SystemRoot")?),
                    ("COPPER_COVERAGE_TEST_SCENARIO".into(), scenario.into()),
                ]
                .into_iter()
                .collect(),
                label: "Coverage collector".into(),
                required_experimental_features: vec!["rust-coverage-experimental".into()],
                ..Default::default()
            };
            let result = host
                .update(cx, |host, cx| {
                    host.run_host_coverage_task(run_id.to_string(), launch, &group, cx)
                })?
                .await;
            let cached = host
                .read_with(cx, |host, cx| {
                    host.source_coverage_store
                        .read(cx)
                        .cached_snapshots()
                        .next()
                        .cloned()
                })
                .context("Missing published coverage status")?;
            ensure!(
                cached.status == expected,
                "Unexpected {scenario} result: {result:?}, status {:?}",
                cached.status
            );
            ensure!(!root.join(path).try_exists()?);
            ensure!(generation.is_none_or(|previous| cached.generation > previous));
            generation = Some(cached.generation);
            match expected {
                SourceCoverageStatus::Error => {
                    let status = std::process::ExitStatus::from_raw(7);
                    let error = result.err().context("Published failed coverage")?;
                    ensure!(
                        error.to_string().contains(&status.to_string()),
                        "Unexpected Task failure: {error:#}"
                    );
                }
                SourceCoverageStatus::Stale => {
                    let error = result.err().context("Published stale coverage")?;
                    ensure!(
                        error.is::<SourceCoverageSourceChanged>(),
                        "Unexpected rejection: {error:#}"
                    );
                    let source = util::rel_path::RelPath::from_unix_str(SOURCE)?.into_arc();
                    worktree
                        .update(cx, |tree, cx| {
                            tree.as_local()
                                .context("Expected local worktree")
                                .map(|tree| tree.refresh_entry(source, None, cx))
                        })?
                        .await?
                        .context("Missing changed source")?;
                }
                _ => {
                    ensure!(result? == cached);
                    let file = cached.files.first().context("Missing Rust source")?;
                    ensure!(file.path.path.as_std_path() == Path::new(SOURCE));
                    ensure!(file.covered_lines == 3 && file.uncovered_lines == 0);
                }
            }
        }
        Ok(())
    }

    async fn check_selected_cargo(
        host: &gpui::Entity<HeadlessProject>,
        worktree_id: project::WorktreeId,
        cx: &mut gpui::AsyncApp,
    ) -> Result<()> {
        use project::ProjectPath;
        use project::cargo_workspace::{CargoTargetKind, CargoWorkspaceKey};
        use project::cargo_workspace_store::{
            CargoCoverageSelection, HostCoveragePresetUnavailable,
        };
        use util::rel_path::RelPath;

        let mut selection = CargoCoverageSelection {
            workspace: CargoWorkspaceKey {
                root: ProjectPath {
                    worktree_id,
                    path: RelPath::empty_arc(),
                },
            },
            package_manifest: ProjectPath {
                worktree_id,
                path: RelPath::from_unix_str("Cargo.toml")?.into_arc(),
            },
            target_kind: CargoTargetKind::Binary,
            target_name: "--output-path".into(),
            preset_id: None,
        };
        let rejected = host
            .update(cx, |host, cx| {
                host.run_selected_host_coverage_task(selection.clone(), cx)
            })?
            .await
            .err()
            .context("Accepted an absent target")?;
        ensure!(
            rejected
                .to_string()
                .contains("Coverage target is no longer available"),
            "Unexpected selector error: {rejected:#}. Cargo diagnostics: {:?}",
            host.read_with(cx, |host, cx| {
                host.cargo_workspace_store
                    .read(cx)
                    .cached_snapshot(cx)
                    .map(|(snapshot, _)| snapshot.failures.clone())
            })
        );
        selection.target_name = "fixture-bin".into();
        selection.preset_id = Some("named".into());
        let rejected = host
            .update(cx, |host, cx| {
                host.run_selected_host_coverage_task(selection.clone(), cx)
            })
            .err()
            .context("Accepted a preset without confined settings reads")?;
        ensure!(
            rejected.is::<HostCoveragePresetUnavailable>(),
            "Unexpected preset error: {rejected:#}"
        );
        ensure!(host.read_with(cx, |host, cx| {
            host.source_coverage_store
                .read(cx)
                .cached_snapshots()
                .next()
                .is_none()
        }));
        selection.preset_id = None;
        let snapshot = host
            .update(cx, |host, cx| {
                host.run_selected_host_coverage_task(selection, cx)
            })?
            .await?;
        ensure!(
            snapshot.status == SourceCoverageStatus::Current,
            "Unexpected coverage: {snapshot:?}"
        );
        let [file] = snapshot.files.as_slice() else {
            anyhow::bail!("Expected only the selected binary")
        };
        ensure!(
            file.path.worktree_id == worktree_id
                && file.path.path.as_std_path() == Path::new(SOURCE)
        );
        ensure!(file.covered_lines == 3 && file.uncovered_lines == 0);
        ensure!(host.read_with(cx, |host, cx| {
            host.source_coverage_store
                .read(cx)
                .cached_snapshots()
                .any(|cached| cached == &snapshot)
        }));
        Ok(())
    }

    async fn coverage_client() -> Result<()> {
        use futures::AsyncWriteExt as _;
        use proto::{
            EnvelopedMessage as _, RustCoverageTaskFailure as Failure,
            rust_coverage_task_response::Outcome,
        };
        use remote::protocol::{read_message, write_message};

        let mut input = smol::Unblock::new(std::io::stdin());
        let mut output = smol::Unblock::new(std::io::stdout());
        let mut buffer = Vec::new();
        let project_id = proto::REMOTE_SERVER_PROJECT_ID;
        let worktree_id = 1;
        loop {
            let message = read_message(&mut input, &mut buffer).await?;
            match message.payload {
                Some(proto::envelope::Payload::AllocateWorktreeId(_)) => {
                    let allocation = proto::AllocateWorktreeIdResponse { worktree_id };
                    write_message(
                        &mut output,
                        &mut buffer,
                        allocation.into_envelope(1, Some(message.id), None),
                    )
                    .await?;
                    output.flush().await?;
                }
                Some(proto::envelope::Payload::Ping(_)) => break,
                _ => {}
            }
        }
        let session = proto::GetRustCoverageTaskSession {
            project_id,
            authorization: None,
        };
        let mut client = CoverageClient {
            input,
            output,
            next_id: 2,
        };
        let response = client.request(session).await?;
        ensure!(
            !response.supports_named_presets
                && response.operation_id == 0
                && response.authorization.is_none()
        );
        let Some(Outcome::SessionToken(token)) = response.outcome else {
            anyhow::bail!("Expected a coverage session")
        };
        ensure!(token.len() == 16);
        let mut run = proto::RunRustCoverageTask {
            project_id,
            operation_id: 1,
            authorization: None,
            session_token: vec![0; 16],
            workspace_root: Some(proto::ProjectPath {
                worktree_id,
                path: String::new(),
            }),
            package_manifest: Some(proto::ProjectPath {
                worktree_id,
                path: "Cargo.toml".into(),
            }),
            target_name: "fixture-bin".into(),
            target_kind: proto::RustCoverageTargetKind::Binary as i32,
            preset_id: None,
        };
        let invalid = client.request(run.clone()).await?;
        ensure!(invalid.outcome == Some(Outcome::Failure(Failure::Stale as i32)));
        run.session_token = token.clone();
        // A native peer cannot supply the relay's authorization on its own.
        let unverified = proto::RunRustCoverageTask {
            authorization: Some(proto::RustCoverageTaskAuthorization {
                project_id: 7,
                participant_id: 1,
                generation: 1,
            }),
            ..run.clone()
        };
        let denied = client.request(unverified).await?;
        ensure!(denied.outcome == Some(Outcome::Failure(Failure::Restricted as i32)));
        let cancel = proto::CancelRustCoverageTask {
            project_id,
            operation_id: 1,
            authorization: None,
            session_token: token,
        };
        let cancelled = client.request(cancel).await?;
        ensure!(cancelled.outcome == Some(Outcome::Cancelled(true)));
        let queued = client.request(run.clone()).await?;
        ensure!(queued.outcome == Some(Outcome::Failure(Failure::Stale as i32)));
        run.operation_id = 2;
        run.preset_id = Some("unavailable".into());
        let preset = client.request(run.clone()).await?;
        ensure!(preset.outcome == Some(Outcome::Failure(Failure::PresetUnavailable as i32)));
        run.preset_id = None;
        run.operation_id = 3;
        let result = client.request(run.clone()).await?;
        ensure!(result.operation_id == 3 && result.authorization.is_none());
        let Some(Outcome::Coverage(coverage)) = result.outcome else {
            anyhow::bail!("Expected selected coverage, got {:?}", result.outcome)
        };
        ensure!(coverage.status() == proto::SourceCoverageStatus::Current);
        let [file] = coverage.files.as_slice() else {
            anyhow::bail!("Expected only the selected binary")
        };
        let source = file.path.as_ref().context("Missing host-relative path")?;
        ensure!(source.worktree_id == worktree_id && source.path == SOURCE);
        ensure!(file.covered_lines == 3 && file.uncovered_lines == 0);
        let replay = client.request(run).await?;
        ensure!(replay.outcome == Some(Outcome::Failure(Failure::Stale as i32)));
        Ok(())
    }

    struct CoverageClient {
        input: smol::Unblock<std::io::Stdin>,
        output: smol::Unblock<std::io::Stdout>,
        next_id: u32,
    }

    impl CoverageClient {
        async fn request(
            &mut self,
            request: impl proto::RequestMessage<Response = proto::RustCoverageTaskResponse>,
        ) -> Result<proto::RustCoverageTaskResponse> {
            use futures::AsyncWriteExt as _;
            use proto::EnvelopedMessage as _;
            use remote::protocol::{read_message, write_message};
            let id = self.next_id;
            self.next_id += 1;
            let request = request.into_envelope(id, None, None);
            let mut buffer = Vec::new();
            write_message(&mut self.output, &mut buffer, request).await?;
            self.output.flush().await?;
            loop {
                let envelope = read_message(&mut self.input, &mut buffer).await?;
                if envelope.responding_to == Some(id) {
                    let result = proto::RustCoverageTaskResponse::from_envelope(envelope)
                        .context("Expected a typed coverage reply")?;
                    ensure!(result.native_receiver == 0);
                    return Ok(result);
                }
            }
        }
    }
}
