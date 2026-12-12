use anyhow::{Context as _, Result, anyhow};
use client::ProjectId;
use collections::HashMap;
use collections::HashSet;
use gpui::TasksIncluded;
use language::File;
use lsp::LanguageServerId;

use extension::ExtensionHostProxy;
use extension_host::headless_host::HeadlessExtensionStore;
use fs::Fs;
use gpui::{App, AppContext as _, AsyncApp, Context, Entity, PromptLevel, TaskExt};
use http_client::HttpClient;
use language::{Buffer, BufferEvent, LanguageRegistry, proto::serialize_operation};
use node_runtime::NodeRuntime;
use project::{
    AgentRegistryStore, LspStore, LspStoreEvent, ManifestTree, PrettierStore, ProjectEnvironment,
    ProjectPath, ToolchainStore, WorktreeId,
    agent_server_store::AgentServerStore,
    buffer_store::{BufferStore, BufferStoreEvent},
    context_server_store::ContextServerStore,
    debugger::{breakpoint_store::BreakpointStore, dap_store::DapStore},
    git_store::GitStore,
    image_store::ImageId,
    lsp_store::log_store::{self, GlobalLogStore, LanguageServerKind, LogKind},
    project_settings::SettingsObserver,
    search::SearchQuery,
    task_store::TaskStore,
    trusted_worktrees::{PathTrust, RemoteHostLocation, TrustedWorktrees},
    worktree_store::{WorktreeIdCounter, WorktreeStore},
};
use rpc::{
    AnyProtoClient, TypedEnvelope,
    proto::{
        self, REMOTE_SERVER_PEER_ID, REMOTE_SERVER_PROJECT_ID,
        RustCoverageTaskFailure as CoverageFailure,
        rust_coverage_task_response::Outcome as CoverageOutcome,
    },
};
use smol::process::Child;

use settings::initial_server_settings_content;
use std::{
    num::NonZeroU64,
    path::{Path, PathBuf},
    sync::{
        Arc,
        atomic::{AtomicU64, AtomicUsize, Ordering},
    },
    time::Instant,
};
use sysinfo::{ProcessRefreshKind, RefreshKind, System, UpdateKind};
use util::{ResultExt, paths::PathStyle, rel_path::RelPath};
use worktree::Worktree;

pub struct HeadlessProject {
    pub fs: Arc<dyn Fs>,
    pub session: AnyProtoClient,
    pub worktree_store: Entity<WorktreeStore>,
    pub buffer_store: Entity<BufferStore>,
    pub lsp_store: Entity<LspStore>,
    pub task_store: Entity<TaskStore>,
    #[cfg(feature = "rust-tools")]
    pub cargo_workspace_store: Entity<project::cargo_workspace_store::CargoWorkspaceStore>,
    #[cfg(any(feature = "rust-tools", feature = "jvm-tools"))]
    pub structured_execution_store: Entity<project::structured_execution::StructuredExecutionStore>,
    #[cfg(feature = "rust-tools")]
    pub profile_results_store: Entity<project::profile_results_store::ProfileResultsStore>,
    pub source_coverage_store: Entity<project::source_coverage::SourceCoverageStore>,
    #[cfg(feature = "rust-tools")]
    pub rust_coverage_provider_store:
        Entity<project::rust_coverage_provider::RustCoverageProviderStore>,
    #[cfg(feature = "rust-tools")]
    pub rust_test_provider_store: Entity<project::rust_test_provider::RustTestProviderStore>,
    #[cfg(feature = "jvm-tools")]
    pub jvm_test_provider_store: Entity<project::jvm_test_provider::JvmTestProviderStore>,
    pub dap_store: Entity<DapStore>,
    pub breakpoint_store: Entity<BreakpointStore>,
    pub agent_server_store: Entity<AgentServerStore>,
    pub context_server_store: Entity<ContextServerStore>,
    pub settings_observer: Entity<SettingsObserver>,
    pub next_entry_id: Arc<AtomicUsize>,
    pub languages: Arc<LanguageRegistry>,
    pub extensions: Entity<HeadlessExtensionStore>,
    pub git_store: Entity<GitStore>,
    pub environment: Entity<ProjectEnvironment>,
    pub profiling_collector: gpui::ProfilingCollector,
    // Used mostly to keep alive the toolchain store for RPC handlers.
    // Local variant is used within LSP store, but that's a separate entity.
    pub _toolchain_store: Entity<ToolchainStore>,
    pub kernels: HashMap<String, Child>,
    doctor_restart: Option<(String, bool, remote::RemoteRequestActivity)>,
    #[cfg(rust_coverage_transport)]
    coverage_transport: Option<CoverageTaskTransport>,
    #[cfg(all(target_os = "linux", feature = "rust-tools"))]
    pub(crate) linux_cargo_profile_transport: Option<crate::linux_cargo_profile::ProfileTransport>,
    #[cfg(feature = "jvm-tools")]
    jvm_transport_subscription: Option<gpui::Subscription>,
}

#[cfg(rust_coverage_transport)]
struct CoverageTaskTransport {
    connection: Entity<crate::NativeProjectTransport>,
    _subscription: gpui::Subscription,
    native: Option<CoverageTaskSession>,
    forwarded: HashMap<proto::PeerId, (proto::RustCoverageTaskAuthorization, CoverageTaskSession)>,
    active: Option<ActiveCoverageTask>,
}

#[cfg(all(target_os = "linux", feature = "rust-tools"))]
pub struct HostCargoProfileRuntime {
    runtime: project::cargo_workspace_store::LinuxNativeCargoRuntime,
    runner: native_task_helper::linux_cargo_runtime::PackagedLinuxCargoRuntime,
}

#[cfg(all(target_os = "linux", feature = "rust-tools"))]
pub struct HostCargoProfileCapture {
    prepared: project::cargo_workspace_store::PreparedHostCargoProfileCapture,
    runner: native_task_helper::linux_cargo_runtime::PackagedLinuxCargoRuntime,
}

#[cfg(all(target_os = "linux", feature = "rust-tools"))]
impl HostCargoProfileCapture {
    pub fn paths(&self) -> &[ProjectPath; 2] {
        self.prepared.paths()
    }
}

#[cfg(rust_coverage_transport)]
struct CoverageTaskSession {
    token: uuid::Uuid,
    last_operation: u64,
}

#[cfg(rust_coverage_transport)]
impl CoverageTaskSession {
    fn new() -> Self {
        Self {
            token: uuid::Uuid::new_v4(),
            last_operation: 0,
        }
    }
}

#[cfg(rust_coverage_transport)]
impl CoverageTaskTransport {
    fn session(
        &mut self,
        forwarded_peer: Option<proto::PeerId>,
        authorization: Option<proto::RustCoverageTaskAuthorization>,
        issue: bool,
    ) -> Result<&mut CoverageTaskSession, CoverageFailure> {
        let (peer, authorization) = match (forwarded_peer, authorization) {
            (None, None) => return self.native.as_mut().ok_or(CoverageFailure::Stale),
            (Some(peer), Some(authorization))
                if authorization.project_id != 0
                    && authorization.participant_id != 0
                    && authorization.generation != 0 =>
            {
                (peer, authorization)
            }
            _ => return Err(CoverageFailure::Restricted),
        };
        if issue {
            let previous = self.forwarded.get(&peer);
            if previous.is_some_and(|(previous, _)| {
                (authorization.participant_id, authorization.generation)
                    < (previous.participant_id, previous.generation)
            }) {
                return Err(CoverageFailure::Stale);
            }
            if previous.is_none_or(|(previous, _)| *previous != authorization) {
                if let Some((_, previous)) = previous
                    && self
                        .active
                        .as_ref()
                        .is_some_and(|active| active.session == previous.token)
                {
                    drop(self.active.take());
                }
                if self.forwarded.len() >= 256
                    && !self.forwarded.contains_key(&peer)
                    && let Some(expired) = self.forwarded.iter().find_map(|(peer, (_, session))| {
                        self.active
                            .as_ref()
                            .is_none_or(|active| active.session != session.token)
                            .then_some(*peer)
                    })
                {
                    self.forwarded.remove(&expired);
                }
                self.forwarded
                    .insert(peer, (authorization.clone(), CoverageTaskSession::new()));
            }
        }
        self.forwarded
            .get_mut(&peer)
            .filter(|(current, _)| *current == authorization)
            .map(|(_, session)| session)
            .ok_or(CoverageFailure::Stale)
    }

    fn validate_session(
        &mut self,
        forwarded_peer: Option<proto::PeerId>,
        authorization: Option<proto::RustCoverageTaskAuthorization>,
        token: &[u8],
    ) -> Result<&mut CoverageTaskSession, CoverageFailure> {
        let session = self.session(forwarded_peer, authorization, false)?;
        if session.token.as_bytes() != token {
            return Err(CoverageFailure::Stale);
        }
        Ok(session)
    }
}

#[cfg(rust_coverage_transport)]
struct ActiveCoverageTask {
    session: uuid::Uuid,
    operation_id: u64,
    cancellation: Option<futures::channel::oneshot::Sender<()>>,
}

#[cfg(all(
    any(target_os = "linux", target_os = "macos", windows),
    feature = "rust-tools"
))]
#[derive(Debug, thiserror::Error)]
enum CoveragePreparationError {
    #[error("Starting the coverage pre-launch task")]
    Unavailable,
    #[error("Running the coverage pre-launch task")]
    Failed,
}

#[cfg(rust_coverage_transport)]
fn coverage_task_failure(error: anyhow::Error) -> CoverageFailure {
    if error.is::<project::source_coverage::SourceCoverageSourceChanged>() {
        return CoverageFailure::Stale;
    }
    if error.is::<project::cargo_workspace_store::HostCoveragePresetUnavailable>() {
        log::debug!("Could not resolve the selected Coverage preset: {error:#}");
        return CoverageFailure::PresetUnavailable;
    }
    log::warn!("Selected Coverage Task failed on its producing host: {error:#}");
    // Only the failure category may cross the connection. The error chain can
    // contain private task labels, arguments and absolute paths.
    if error.downcast_ref::<std::io::Error>().is_some_and(|cause| {
        cause.kind() == std::io::ErrorKind::Interrupted && cause.raw_os_error().is_some()
    }) {
        return CoverageFailure::Interrupted;
    }
    match error.downcast_ref::<CoveragePreparationError>() {
        Some(CoveragePreparationError::Unavailable) => CoverageFailure::PreLaunchUnavailable,
        Some(CoveragePreparationError::Failed) => CoverageFailure::PreLaunchFailed,
        None => CoverageFailure::HostFailed,
    }
}

#[cfg(all(test, rust_coverage_transport, unix))]
#[test]
fn coverage_task_failure_distinguishes_host_interruption_from_observer_shutdown() {
    let interrupted = anyhow::Error::new(std::io::Error::from_raw_os_error(libc::EINTR))
        .context("Reading the report");
    assert_eq!(
        coverage_task_failure(interrupted),
        CoverageFailure::Interrupted
    );
    let shutdown = std::io::Error::new(
        std::io::ErrorKind::Interrupted,
        "Task observer disconnected",
    );
    assert_eq!(
        coverage_task_failure(shutdown.into()),
        CoverageFailure::HostFailed
    );
}

pub struct HeadlessAppState {
    pub session: AnyProtoClient,
    pub fs: Arc<dyn Fs>,
    pub http_client: Arc<dyn HttpClient>,
    pub node_runtime: NodeRuntime,
    pub languages: Arc<LanguageRegistry>,
    pub extension_host_proxy: Arc<ExtensionHostProxy>,
    pub startup_time: Instant,
}

impl HeadlessProject {
    #[cfg(rust_coverage_transport)]
    pub(crate) fn observe_coverage_transport(
        &mut self,
        connection: &Entity<crate::NativeProjectTransport>,
        cx: &mut Context<Self>,
    ) {
        let subscription = cx.subscribe(connection, |host, _, connected, cx| {
            if let Some(transport) = host.coverage_transport.as_mut() {
                transport.native = connected.then(CoverageTaskSession::new);
                transport.forwarded.clear();
                drop(transport.active.take());
            }
            if !connected {
                host.source_coverage_store
                    .update(cx, |store, cx| store.disconnect_host_rust_coverage(cx))
                    .log_err();
            }
        });
        self.coverage_transport = Some(CoverageTaskTransport {
            connection: connection.clone(),
            _subscription: subscription,
            native: connection
                .read(cx)
                .connection_id
                .map(|_| CoverageTaskSession::new()),
            forwarded: HashMap::default(),
            active: None,
        });
    }

    #[cfg(rust_coverage_transport)]
    fn coverage_transport_for(
        &mut self,
        peer: proto::PeerId,
        cx: &App,
    ) -> Result<&mut CoverageTaskTransport, CoverageFailure> {
        let transport = self
            .coverage_transport
            .as_mut()
            .ok_or(CoverageFailure::Unsupported)?;
        if transport.connection.read(cx).connection_id != Some(peer) {
            return Err(CoverageFailure::Restricted);
        }
        Ok(transport)
    }

    async fn handle_get_rust_coverage_task_session(
        this: Entity<Self>,
        message: TypedEnvelope<proto::GetRustCoverageTaskSession>,
        cx: AsyncApp,
    ) -> Result<proto::RustCoverageTaskResponse> {
        let peer = message.sender_id;
        let authorization = message.payload.authorization;
        #[cfg(rust_coverage_transport)]
        let outcome = {
            use feature_flags::{FeatureFlagAppExt as _, RustCoverageExperimentalFeatureFlag};
            let mut cx = cx;
            this.update(&mut cx, |host, cx| {
                if !cx.has_flag::<RustCoverageExperimentalFeatureFlag>() {
                    return Err(CoverageFailure::Unsupported);
                }
                let transport = host.coverage_transport_for(peer, cx)?;
                let session =
                    transport.session(message.original_sender_id, authorization.clone(), true)?;
                Ok(CoverageOutcome::SessionToken(
                    session.token.as_bytes().to_vec(),
                ))
            })
        };
        #[cfg(not(rust_coverage_transport))]
        let outcome = {
            drop((this, cx));
            Err(CoverageFailure::Unsupported)
        };
        Ok(Self::coverage_task_response(
            peer,
            0,
            authorization,
            outcome,
        ))
    }

    async fn handle_run_rust_coverage_task(
        this: Entity<Self>,
        message: TypedEnvelope<proto::RunRustCoverageTask>,
        cx: AsyncApp,
    ) -> Result<proto::RustCoverageTaskResponse> {
        let peer = message.sender_id;
        let operation_id = message.payload.operation_id;
        #[cfg(rust_coverage_transport)]
        let authorization = message.payload.authorization.clone();
        #[cfg(not(rust_coverage_transport))]
        let authorization = message.payload.authorization;
        #[cfg(rust_coverage_transport)]
        let outcome = Self::run_rust_coverage_request(this, message, cx).await;
        #[cfg(not(rust_coverage_transport))]
        let outcome = {
            drop((this, cx));
            Err(CoverageFailure::Unsupported)
        };
        Ok(Self::coverage_task_response(
            peer,
            operation_id,
            authorization,
            outcome,
        ))
    }

    #[cfg(rust_coverage_transport)]
    async fn run_rust_coverage_request(
        this: Entity<Self>,
        message: TypedEnvelope<proto::RunRustCoverageTask>,
        mut cx: AsyncApp,
    ) -> Result<CoverageOutcome, CoverageFailure> {
        use feature_flags::{FeatureFlagAppExt as _, RustCoverageExperimentalFeatureFlag};
        use project::cargo_workspace::{CargoTargetKind, CargoWorkspaceKey};
        use project::cargo_workspace_store::{
            CargoCoverageSelection, HostCoveragePresetUnavailable,
        };

        let peer = message.sender_id;
        let mut request = message.payload;
        let operation_id = request.operation_id;
        let authorization = request.authorization.take();
        let session_token = std::mem::take(&mut request.session_token);
        let (task, cancellation) = this.update(&mut cx, |host, cx| {
            if !cx.has_flag::<RustCoverageExperimentalFeatureFlag>() {
                return Err(CoverageFailure::Unsupported);
            }
            if TrustedWorktrees::has_restricted_worktrees(&host.worktree_store, cx) {
                return Err(CoverageFailure::Restricted);
            }
            let transport = host.coverage_transport_for(peer, cx)?;
            let active = transport.active.is_some();
            let session = transport.validate_session(
                message.original_sender_id,
                authorization.clone(),
                &session_token,
            )?;
            if operation_id <= session.last_operation {
                return Err(CoverageFailure::Stale);
            }
            if active {
                return Err(CoverageFailure::Busy);
            }
            let path = |path: Option<proto::ProjectPath>| {
                path.filter(|path| path.worktree_id != 0 && path.path.len() <= 4096)
                    .and_then(ProjectPath::from_proto)
                    .ok_or(CoverageFailure::InvalidSelection)
            };
            let target_kind = match request.target_kind() {
                proto::RustCoverageTargetKind::Binary => CargoTargetKind::Binary,
                proto::RustCoverageTargetKind::Example => CargoTargetKind::Example,
                _ => return Err(CoverageFailure::InvalidSelection),
            };
            let selection = CargoCoverageSelection {
                workspace: CargoWorkspaceKey {
                    root: path(request.workspace_root)?,
                },
                package_manifest: path(request.package_manifest)?,
                target_kind,
                target_name: request.target_name,
                preset_id: request.preset_id,
            };
            session.last_operation = operation_id;
            let session = session.token;
            let task = host
                .run_selected_host_coverage_task(selection, cx)
                .map_err(|error| {
                    log::debug!("Could not admit the selected Coverage Task: {error:#}");
                    if error.is::<HostCoveragePresetUnavailable>() {
                        CoverageFailure::PresetUnavailable
                    } else {
                        CoverageFailure::InvalidSelection
                    }
                })?;
            let (cancel, cancellation) = futures::channel::oneshot::channel();
            host.coverage_transport_for(peer, cx)?.active = Some(ActiveCoverageTask {
                session,
                operation_id,
                cancellation: Some(cancel),
            });
            Ok((task, cancellation))
        })?;
        let completed = match futures::future::select(task, cancellation).await {
            futures::future::Either::Left((result, _)) => Some(result),
            futures::future::Either::Right((_, task)) => {
                drop(task);
                None
            }
        };
        this.update(&mut cx, |host, cx| {
            let transport = host.coverage_transport_for(peer, cx)?;
            let session = transport
                .validate_session(message.original_sender_id, authorization, &session_token)?
                .token;
            if transport.active.as_ref().is_none_or(|active| {
                active.operation_id != operation_id || active.session != session
            }) {
                return Err(CoverageFailure::Stale);
            }
            let active = transport.active.take().ok_or(CoverageFailure::Stale)?;
            let Some(completed) = completed.filter(|_| active.cancellation.is_some()) else {
                return Ok(CoverageOutcome::Cancelled(true));
            };
            let completed = completed.map_err(coverage_task_failure)?;
            let response = host
                .source_coverage_store
                .read(cx)
                .export_host_rust_coverage(&completed, cx)
                .map_err(|_| CoverageFailure::Stale)?;
            Ok(CoverageOutcome::Coverage(response))
        })
    }

    async fn handle_cancel_rust_coverage_task(
        this: Entity<Self>,
        message: TypedEnvelope<proto::CancelRustCoverageTask>,
        cx: AsyncApp,
    ) -> Result<proto::RustCoverageTaskResponse> {
        let peer = message.sender_id;
        let operation_id = message.payload.operation_id;
        let authorization = message.payload.authorization;
        #[cfg(rust_coverage_transport)]
        let outcome = {
            let mut cx = cx;
            this.update(&mut cx, |host, cx| {
                let transport = host.coverage_transport_for(peer, cx)?;
                let session = transport
                    .validate_session(
                        message.original_sender_id,
                        authorization.clone(),
                        &message.payload.session_token,
                    )?
                    .token;
                match transport.active.as_mut() {
                    Some(active)
                        if active.session == session && active.operation_id == operation_id =>
                    {
                        drop(active.cancellation.take());
                    }
                    _ => {
                        // A cancelled run may still be queued for dispatch.
                        let session = transport.session(
                            message.original_sender_id,
                            authorization.clone(),
                            false,
                        )?;
                        if operation_id <= session.last_operation {
                            return Err(CoverageFailure::Stale);
                        }
                        session.last_operation = operation_id;
                    }
                }
                Ok(CoverageOutcome::Cancelled(true))
            })
        };
        #[cfg(not(rust_coverage_transport))]
        let outcome = {
            drop((this, cx));
            Err(CoverageFailure::Unsupported)
        };
        Ok(Self::coverage_task_response(
            peer,
            operation_id,
            authorization,
            outcome,
        ))
    }

    fn coverage_task_response(
        peer: proto::PeerId,
        operation_id: u64,
        authorization: Option<proto::RustCoverageTaskAuthorization>,
        outcome: Result<CoverageOutcome, CoverageFailure>,
    ) -> proto::RustCoverageTaskResponse {
        let supports_named_presets =
            cfg!(unix) && matches!(&outcome, Ok(CoverageOutcome::SessionToken(_)));
        proto::RustCoverageTaskResponse {
            operation_id,
            outcome: Some(
                outcome.unwrap_or_else(|failure| CoverageOutcome::Failure(failure as i32)),
            ),
            native_receiver: peer.id,
            authorization,
            supports_named_presets,
        }
    }

    #[cfg(all(
        any(target_os = "linux", target_os = "macos", windows),
        feature = "rust-tools"
    ))]
    pub fn run_selected_host_coverage_task(
        &self,
        selection: project::cargo_workspace_store::CargoCoverageSelection,
        cx: &mut Context<Self>,
    ) -> Result<gpui::Task<Result<project::source_coverage::SourceCoverageSnapshot>>> {
        let planned = self.cargo_workspace_store.update(cx, |store, cx| {
            store.prepare_host_coverage_task(selection, cx)
        })?;
        Ok(cx.spawn(async move |this, cx| {
            let mut prepared = planned.await?;
            let prerequisite = this.read_with(cx, |host, cx| {
                host.cargo_workspace_store
                    .read(cx)
                    .take_host_coverage_prerequisite(&mut prepared, cx)
            })??;
            if let Some(prerequisite) = prerequisite {
                this.update(cx, |host, cx| {
                    host.task_store.update(cx, |store, cx| {
                        store.run_host_coverage_prerequisite(&prerequisite, cx)
                    })
                })?
                .context(CoveragePreparationError::Unavailable)?
                .await
                .context(CoveragePreparationError::Failed)?;
                prerequisite.revalidate().await?;
            }
            this.update(cx, |host, cx| {
                let (run_id, launch, group) = host
                    .cargo_workspace_store
                    .read(cx)
                    .take_host_coverage_launch(prepared, cx)?;
                host.run_host_coverage_task(run_id, launch, &group, cx)
            })??
            .await
        }))
    }

    #[cfg(all(target_os = "linux", feature = "rust-tools"))]
    pub fn build_selected_host_cargo_profile(
        &self,
        selection: project::cargo_workspace_store::HostCargoProfileSelection,
        cx: &mut Context<Self>,
    ) -> Result<gpui::Task<Result<project::cargo_workspace_store::LinuxNativeCargoWorkload>>> {
        self.cargo_workspace_store.update(cx, |store, cx| {
            store.build_selected_headless_cargo_profile(selection, cx)
        })
    }

    #[cfg(all(target_os = "linux", feature = "rust-tools"))]
    pub fn prepare_selected_host_cargo_profile_runtime(
        &self,
        workload: project::cargo_workspace_store::LinuxNativeCargoWorkload,
        cx: &mut Context<Self>,
    ) -> Result<gpui::Task<Result<HostCargoProfileRuntime>>> {
        let bytes = crate::linux_cargo_runtime_observer_bytes()?;
        let store = self.cargo_workspace_store.clone();
        Ok(cx.spawn(async move |_, cx| {
            let runner = cx
                .background_spawn(async move {
                    native_task_helper::linux_cargo_runtime::PackagedLinuxCargoRuntime::unpack(
                        bytes,
                    )
                })
                .await
                .context("Opening the Linux host's packaged Cargo runtime observer")?;
            let runtime = store
                .update(cx, |store, cx| {
                    store.prepare_selected_headless_cargo_profile_runtime(
                        workload,
                        runner.path().to_path_buf(),
                        cx,
                    )
                })?
                .await?;
            Ok(HostCargoProfileRuntime { runtime, runner })
        }))
    }

    #[cfg(all(target_os = "linux", feature = "rust-tools"))]
    pub fn prepare_selected_host_cargo_profile_capture(
        &self,
        runtime: HostCargoProfileRuntime,
        cx: &mut Context<Self>,
    ) -> Result<gpui::Task<Result<HostCargoProfileCapture>>> {
        let HostCargoProfileRuntime { runtime, runner } = runtime;
        let prepared = self.cargo_workspace_store.update(cx, |store, cx| {
            store.prepare_selected_headless_cargo_profile_capture(runtime, cx)
        })?;
        Ok(cx.spawn(async move |_, _| {
            Ok(HostCargoProfileCapture {
                prepared: prepared.await?,
                runner,
            })
        }))
    }

    #[cfg(all(target_os = "linux", feature = "rust-tools"))]
    pub fn capture_selected_host_cargo_profile(
        &self,
        capture: HostCargoProfileCapture,
        cx: &mut Context<Self>,
    ) -> Result<gpui::Task<Result<project::cargo_workspace_store::CapturedHostCargoProfile>>> {
        let HostCargoProfileCapture { prepared, runner } = capture;
        let capture = self.cargo_workspace_store.update(cx, |store, cx| {
            store.capture_selected_headless_cargo_profile(prepared, cx)
        })?;
        Ok(cx.spawn(async move |_, _| {
            let _runner = runner;
            capture.await
        }))
    }

    #[cfg(all(
        any(target_os = "linux", target_os = "macos", windows),
        feature = "rust-tools"
    ))]
    pub fn run_host_coverage_task(
        &self,
        run_id: String,
        launch: task::SpawnInTerminal,
        group: &task::TaskArtifactGroup,
        cx: &mut Context<Self>,
    ) -> Result<gpui::Task<Result<project::source_coverage::SourceCoverageSnapshot>>> {
        self.task_store.update(cx, |store, cx| {
            store.run_host_coverage_task(
                self.rust_coverage_provider_store.clone(),
                #[cfg(target_os = "macos")]
                self.profile_results_store.clone(),
                run_id,
                launch,
                group,
                cx,
            )
        })
    }

    #[cfg(feature = "jvm-tools")]
    pub(crate) fn observe_jvm_transport(
        &mut self,
        transport: &Entity<crate::NativeProjectTransport>,
        cx: &mut Context<Self>,
    ) {
        let peer = transport.read(cx).connection_id;
        self.lsp_store
            .update(cx, |store, cx| store.set_host_jvm_session(peer, cx))
            .log_err();
        self.jvm_transport_subscription =
            Some(cx.subscribe(transport, |this, transport, connected, cx| {
                let peer = transport.read(cx).connection_id;
                this.lsp_store
                    .update(cx, |store, cx| store.set_host_jvm_session(peer, cx))
                    .log_err();
                if !connected {
                    this.jvm_test_provider_store
                        .update(cx, |store, cx| store.native_transport_disconnected(cx));
                }
            }));
    }

    pub fn init(cx: &mut App) {
        settings::init(cx);
        feature_flags::FeatureFlagStore::init(cx);
        log_store::init(true, cx);
    }

    pub fn new(state: HeadlessAppState, init_worktree_trust: bool, cx: &mut Context<Self>) -> Self {
        Self::new_internal(state, init_worktree_trust, false, cx)
    }

    pub fn isolated_recipe_test(state: HeadlessAppState, cx: &mut Context<Self>) -> Self {
        Self::new_internal(state, false, true, cx)
    }

    fn new_internal(
        HeadlessAppState {
            session,
            fs,
            http_client,
            node_runtime,
            languages,
            extension_host_proxy: proxy,
            startup_time,
        }: HeadlessAppState,
        init_worktree_trust: bool,
        isolated_recipe_test: bool,
        cx: &mut Context<Self>,
    ) -> Self {
        let http_client: Arc<dyn HttpClient> = if isolated_recipe_test {
            Arc::new(http_client::BlockedHttpClient)
        } else {
            http_client
        };
        let node_runtime = if isolated_recipe_test {
            NodeRuntime::unavailable()
        } else {
            node_runtime
        };
        debug_adapter_extension::init(proxy.clone(), cx);
        languages::init(languages.clone(), fs.clone(), node_runtime.clone(), cx);

        let worktree_store = cx.new(|cx| {
            let mut store = WorktreeStore::local(true, fs.clone(), WorktreeIdCounter::get(cx));
            store.shared(REMOTE_SERVER_PROJECT_ID, session.clone(), cx);
            store
        });

        if init_worktree_trust {
            project::trusted_worktrees::track_worktree_trust(
                worktree_store.clone(),
                None::<RemoteHostLocation>,
                Some((session.clone(), ProjectId(REMOTE_SERVER_PROJECT_ID))),
                None,
                cx,
            );
        }

        let environment = cx.new(|cx| {
            if isolated_recipe_test {
                ProjectEnvironment::isolated_recipe_test(worktree_store.downgrade(), None, cx)
            } else {
                ProjectEnvironment::new(None, worktree_store.downgrade(), None, true, cx)
            }
        });
        #[cfg(feature = "rust-tools")]
        let cargo_workspace_store = cx.new(|cx| {
            let mut store = project::cargo_workspace_store::CargoWorkspaceStore::local(
                worktree_store.clone(),
                environment.clone(),
                cx,
            );
            store.shared(REMOTE_SERVER_PROJECT_ID, session.clone(), cx);
            store
        });
        #[cfg(any(feature = "rust-tools", feature = "jvm-tools"))]
        let structured_execution_store = cx.new(|_| {
            let mut store = project::structured_execution::StructuredExecutionStore::local(
                worktree_store.clone(),
                1,
            );
            store.shared(REMOTE_SERVER_PROJECT_ID, session.clone());
            store
        });
        #[cfg(feature = "rust-tools")]
        let profile_results_store = cx.new(|cx| {
            let mut store = project::profile_results_store::ProfileResultsStore::local(
                worktree_store.clone(),
                cx,
            );
            if let Some(helper) = std::env::current_exe().log_err() {
                store.set_task_helper(helper);
            }
            store
        });
        let source_coverage_store = cx.new(|cx| {
            project::source_coverage::SourceCoverageStore::local(worktree_store.clone(), 1, cx)
        });
        #[cfg(feature = "rust-tools")]
        let rust_coverage_provider_store = cx.new(|_| {
            project::rust_coverage_provider::RustCoverageProviderStore::local(
                worktree_store.clone(),
                source_coverage_store.clone(),
                1,
            )
        });
        #[cfg(feature = "rust-tools")]
        let rust_test_provider_store = cx.new(|cx| {
            project::rust_test_provider::RustTestProviderStore::local(
                worktree_store.clone(),
                environment.clone(),
                cargo_workspace_store.clone(),
                structured_execution_store.clone(),
                cx,
            )
        });
        let manifest_tree = ManifestTree::new(worktree_store.clone(), cx);
        let toolchain_store = cx.new(|cx| {
            ToolchainStore::local(
                languages.clone(),
                worktree_store.clone(),
                environment.clone(),
                manifest_tree.clone(),
                cx,
            )
        });

        let buffer_store = cx.new(|cx| {
            let mut buffer_store = BufferStore::local(worktree_store.clone(), cx);
            buffer_store.shared(REMOTE_SERVER_PROJECT_ID, session.clone(), cx);
            buffer_store
        });
        #[cfg(all(target_os = "linux", feature = "rust-tools"))]
        if !isolated_recipe_test {
            cargo_workspace_store
                .update(cx, |store, cx| {
                    store.register_headless_profile_host(&buffer_store, cx)
                })
                .log_err();
        }
        #[cfg(feature = "jvm-tools")]
        let jvm_test_provider_store = cx.new(|cx| {
            project::jvm_test_provider::JvmTestProviderStore::local(
                worktree_store.clone(),
                buffer_store.clone(),
                structured_execution_store.clone(),
                cx,
            )
        });

        let breakpoint_store = cx.new(|_| {
            let mut breakpoint_store =
                BreakpointStore::local(worktree_store.clone(), buffer_store.clone());
            breakpoint_store.shared(REMOTE_SERVER_PROJECT_ID, session.clone());

            breakpoint_store
        });

        let dap_store = cx.new(|cx| {
            let mut dap_store = DapStore::new_local(
                http_client.clone(),
                node_runtime.clone(),
                fs.clone(),
                environment.clone(),
                toolchain_store.read(cx).as_language_toolchain_store(),
                worktree_store.clone(),
                breakpoint_store.clone(),
                true,
                cx,
            );
            dap_store.shared(REMOTE_SERVER_PROJECT_ID, session.clone(), cx);
            dap_store
        });

        let git_store = cx.new(|cx| {
            let mut store = GitStore::local(
                &worktree_store,
                buffer_store.clone(),
                environment.clone(),
                fs.clone(),
                cx,
            );
            store.shared(REMOTE_SERVER_PROJECT_ID, session.clone(), cx);
            store
        });

        let prettier_store = cx.new(|cx| {
            PrettierStore::new(
                node_runtime.clone(),
                fs.clone(),
                languages.clone(),
                worktree_store.clone(),
                cx,
            )
        });

        let task_store = cx.new(|cx| {
            if isolated_recipe_test {
                return TaskStore::Noop;
            }
            let mut task_store = TaskStore::local(
                buffer_store.downgrade(),
                worktree_store.clone(),
                toolchain_store.read(cx).as_language_toolchain_store(),
                environment.clone(),
                git_store.clone(),
                cx,
            );
            task_store.shared(REMOTE_SERVER_PROJECT_ID, session.clone(), cx);
            task_store
        });
        let settings_observer = cx.new(|cx| {
            let mut observer = SettingsObserver::new_local(
                fs.clone(),
                worktree_store.clone(),
                task_store.clone(),
                true,
                isolated_recipe_test,
                cx,
            );
            observer.shared(REMOTE_SERVER_PROJECT_ID, session.clone(), cx);
            observer
        });

        let lsp_store = cx.new(|cx| {
            let mut lsp_store = LspStore::new_local(
                buffer_store.clone(),
                worktree_store.clone(),
                prettier_store.clone(),
                toolchain_store
                    .read(cx)
                    .as_local_store()
                    .expect("Toolchain store to be local")
                    .clone(),
                environment.clone(),
                manifest_tree,
                languages.clone(),
                http_client.clone(),
                fs.clone(),
                isolated_recipe_test,
                cx,
            );
            #[cfg(feature = "jvm-tools")]
            lsp_store.set_project_settings_observer(&settings_observer);
            #[cfg(feature = "jvm-tools")]
            if let Some(inventory) = task_store.read(cx).task_inventory() {
                lsp_store.set_host_jvm_task_inventory(inventory);
            }
            lsp_store.shared(REMOTE_SERVER_PROJECT_ID, session.clone(), cx);
            lsp_store
        });
        #[cfg(feature = "rust-tools")]
        rust_test_provider_store.update(cx, |store, cx| {
            store.observe_lsp_store(&lsp_store, cx);
        });

        if !isolated_recipe_test {
            AgentRegistryStore::init_global(cx, fs.clone(), http_client.clone());
        }

        let agent_server_store = cx.new(|cx| {
            if isolated_recipe_test {
                return AgentServerStore::isolated_recipe_test();
            }
            let mut agent_server_store = AgentServerStore::local(
                node_runtime.clone(),
                fs.clone(),
                environment.clone(),
                http_client.clone(),
                cx,
            );
            agent_server_store.shared(REMOTE_SERVER_PROJECT_ID, session.clone(), cx);
            agent_server_store
        });

        let context_server_store = cx.new(|cx| {
            let mut context_server_store = ContextServerStore::local(
                worktree_store.clone(),
                None,
                true,
                isolated_recipe_test,
                cx,
            );
            context_server_store.shared(REMOTE_SERVER_PROJECT_ID, session.clone());
            context_server_store
        });

        cx.subscribe(&lsp_store, Self::on_lsp_store_event).detach();
        language_extension::init(
            language_extension::LspAccess::ViaLspStore(lsp_store.downgrade()),
            proxy.clone(),
            languages.clone(),
        );

        cx.subscribe(&buffer_store, |_this, _buffer_store, event, cx| {
            if let BufferStoreEvent::BufferAdded(buffer) = event {
                cx.subscribe(buffer, Self::on_buffer_event).detach();
            }
        })
        .detach();

        let extensions = HeadlessExtensionStore::new(
            fs.clone(),
            http_client.clone(),
            paths::remote_extensions_dir().to_path_buf(),
            proxy,
            node_runtime,
            cfg!(feature = "jvm-tools"),
            cx,
        );

        // local_machine -> ssh handlers
        session.subscribe_to_entity(REMOTE_SERVER_PROJECT_ID, &worktree_store);
        session.subscribe_to_entity(REMOTE_SERVER_PROJECT_ID, &buffer_store);
        session.subscribe_to_entity(REMOTE_SERVER_PROJECT_ID, &cx.entity());
        session.subscribe_to_entity(REMOTE_SERVER_PROJECT_ID, &lsp_store);
        session.subscribe_to_entity(REMOTE_SERVER_PROJECT_ID, &task_store);
        #[cfg(feature = "rust-tools")]
        session.subscribe_to_entity(REMOTE_SERVER_PROJECT_ID, &cargo_workspace_store);
        #[cfg(any(feature = "rust-tools", feature = "jvm-tools"))]
        session.subscribe_to_entity(REMOTE_SERVER_PROJECT_ID, &structured_execution_store);
        #[cfg(feature = "rust-tools")]
        session.subscribe_to_entity(REMOTE_SERVER_PROJECT_ID, &profile_results_store);
        session.subscribe_to_entity(REMOTE_SERVER_PROJECT_ID, &source_coverage_store);
        #[cfg(feature = "rust-tools")]
        session.subscribe_to_entity(REMOTE_SERVER_PROJECT_ID, &rust_coverage_provider_store);
        #[cfg(feature = "rust-tools")]
        session.subscribe_to_entity(REMOTE_SERVER_PROJECT_ID, &rust_test_provider_store);
        #[cfg(feature = "jvm-tools")]
        session.subscribe_to_entity(REMOTE_SERVER_PROJECT_ID, &jvm_test_provider_store);
        session.subscribe_to_entity(REMOTE_SERVER_PROJECT_ID, &toolchain_store);
        session.subscribe_to_entity(REMOTE_SERVER_PROJECT_ID, &dap_store);
        session.subscribe_to_entity(REMOTE_SERVER_PROJECT_ID, &breakpoint_store);
        session.subscribe_to_entity(REMOTE_SERVER_PROJECT_ID, &settings_observer);
        session.subscribe_to_entity(REMOTE_SERVER_PROJECT_ID, &git_store);
        session.subscribe_to_entity(REMOTE_SERVER_PROJECT_ID, &agent_server_store);
        session.subscribe_to_entity(REMOTE_SERVER_PROJECT_ID, &context_server_store);

        session.add_request_handler(cx.weak_entity(), Self::handle_list_remote_directory);
        session.add_request_handler(cx.weak_entity(), Self::handle_get_path_metadata);
        session.add_request_handler(cx.weak_entity(), Self::handle_shutdown_remote_server);
        session.add_request_handler(cx.weak_entity(), Self::handle_doctor_remote_server);
        session.add_request_handler(cx.weak_entity(), Self::handle_ping);
        session.add_request_handler(cx.weak_entity(), Self::handle_get_processes);
        session.add_request_handler(cx.weak_entity(), Self::handle_get_remote_profiling_data);

        session.add_entity_request_handler(Self::handle_add_worktree);
        session.add_request_handler(cx.weak_entity(), Self::handle_remove_worktree);

        session.add_entity_request_handler(Self::handle_open_buffer_by_path);
        session.add_entity_request_handler(Self::handle_open_bounded_buffer_by_path);
        session.add_entity_request_handler(Self::handle_open_new_buffer);
        session.add_entity_request_handler(Self::handle_find_search_candidates);
        session.add_entity_request_handler(Self::handle_open_server_settings);
        session.add_entity_request_handler(Self::handle_get_directory_environment);
        session.add_entity_message_handler(Self::handle_toggle_lsp_logs);
        session.add_entity_request_handler(Self::handle_open_image_by_path);
        session.add_entity_request_handler(Self::handle_trust_worktrees);
        session.add_entity_request_handler(Self::handle_restrict_worktrees);
        session.add_entity_request_handler(Self::handle_download_file_by_path);
        session.add_entity_request_handler(Self::handle_run_rust_coverage_task);
        session.add_entity_request_handler(Self::handle_cancel_rust_coverage_task);
        session.add_entity_request_handler(Self::handle_get_rust_coverage_task_session);
        #[cfg(all(target_os = "linux", feature = "rust-tools"))]
        crate::linux_cargo_profile::register_handlers(&session);

        session.add_entity_message_handler(Self::handle_find_search_candidates_cancel);
        session.add_entity_request_handler(BufferStore::handle_update_buffer_from_owner);
        session.add_entity_message_handler(BufferStore::handle_close_buffer);

        session.add_request_handler(
            extensions.downgrade(),
            HeadlessExtensionStore::handle_sync_extensions,
        );
        session.add_request_handler(
            extensions.downgrade(),
            HeadlessExtensionStore::handle_install_extension,
        );

        session.add_request_handler(cx.weak_entity(), Self::handle_spawn_kernel);
        session.add_request_handler(cx.weak_entity(), Self::handle_kill_kernel);

        BufferStore::init(&session);
        WorktreeStore::init(&session);
        SettingsObserver::init(&session);
        LspStore::init(&session);
        TaskStore::init(Some(&session));
        #[cfg(feature = "rust-tools")]
        project::cargo_workspace_store::CargoWorkspaceStore::init(&session);
        #[cfg(any(feature = "rust-tools", feature = "jvm-tools"))]
        project::structured_execution::StructuredExecutionStore::init(&session);
        #[cfg(feature = "rust-tools")]
        project::profile_results_store::ProfileResultsStore::init(&session);
        project::source_coverage::SourceCoverageStore::init(&session);
        #[cfg(feature = "rust-tools")]
        project::rust_coverage_provider::RustCoverageProviderStore::init(&session);
        #[cfg(feature = "rust-tools")]
        project::rust_test_provider::RustTestProviderStore::init(&session);
        #[cfg(feature = "jvm-tools")]
        project::jvm_test_provider::JvmTestProviderStore::init(&session);
        ToolchainStore::init(&session);
        DapStore::init(&session, cx);
        // todo(debugger): Re init breakpoint store when we set it up for collab
        BreakpointStore::init(&session);
        GitStore::init(&session);
        AgentServerStore::init_headless(&session);
        ContextServerStore::init_headless(&session);

        HeadlessProject {
            next_entry_id: Default::default(),
            session,
            settings_observer,
            fs,
            worktree_store,
            buffer_store,
            lsp_store,
            task_store,
            #[cfg(feature = "rust-tools")]
            cargo_workspace_store,
            #[cfg(any(feature = "rust-tools", feature = "jvm-tools"))]
            structured_execution_store,
            #[cfg(feature = "rust-tools")]
            profile_results_store,
            source_coverage_store,
            #[cfg(feature = "rust-tools")]
            rust_coverage_provider_store,
            #[cfg(feature = "rust-tools")]
            rust_test_provider_store,
            #[cfg(feature = "jvm-tools")]
            jvm_test_provider_store,
            dap_store,
            breakpoint_store,
            agent_server_store,
            context_server_store,
            languages,
            extensions,
            git_store,
            environment,
            profiling_collector: gpui::ProfilingCollector::new(startup_time),
            _toolchain_store: toolchain_store,
            kernels: Default::default(),
            doctor_restart: None,
            #[cfg(rust_coverage_transport)]
            coverage_transport: None,
            #[cfg(all(target_os = "linux", feature = "rust-tools"))]
            linux_cargo_profile_transport: None,
            #[cfg(feature = "jvm-tools")]
            jvm_transport_subscription: None,
        }
    }

    fn on_buffer_event(
        &mut self,
        buffer: Entity<Buffer>,
        event: &BufferEvent,
        cx: &mut Context<Self>,
    ) {
        if let BufferEvent::Operation {
            operation,
            is_local: true,
        } = event
        {
            cx.background_spawn(self.session.request(proto::UpdateBuffer {
                project_id: REMOTE_SERVER_PROJECT_ID,
                buffer_id: buffer.read(cx).remote_id().to_proto(),
                operations: vec![serialize_operation(operation)],
            }))
            .detach()
        }
    }

    fn on_lsp_store_event(
        &mut self,
        lsp_store: Entity<LspStore>,
        event: &LspStoreEvent,
        cx: &mut Context<Self>,
    ) {
        match event {
            LspStoreEvent::LanguageServerAdded(id, name, worktree_id) => {
                let log_store = cx
                    .try_global::<GlobalLogStore>()
                    .map(|lsp_logs| lsp_logs.0.clone());
                if let Some(log_store) = log_store {
                    log_store.update(cx, |log_store, cx| {
                        log_store.add_language_server(
                            LanguageServerKind::LocalSsh {
                                lsp_store: self.lsp_store.downgrade(),
                            },
                            *id,
                            Some(name.clone()),
                            *worktree_id,
                            lsp_store.read(cx).language_server_for_id(*id),
                            cx,
                        );
                    });
                }
            }
            LspStoreEvent::LanguageServerRemoved(id) => {
                let log_store = cx
                    .try_global::<GlobalLogStore>()
                    .map(|lsp_logs| lsp_logs.0.clone());
                if let Some(log_store) = log_store {
                    log_store.update(cx, |log_store, cx| {
                        log_store.remove_language_server(*id, cx);
                    });
                }
                self.session
                    .send(proto::UpdateLanguageServer {
                        project_id: REMOTE_SERVER_PROJECT_ID,
                        server_name: None,
                        language_server_id: id.to_proto(),
                        variant: Some(proto::update_language_server::Variant::Removed(
                            proto::ServerRemoved {},
                        )),
                    })
                    .log_err();
            }
            LspStoreEvent::LanguageServerUpdate {
                language_server_id,
                name,
                message,
            } => {
                self.session
                    .send(proto::UpdateLanguageServer {
                        project_id: REMOTE_SERVER_PROJECT_ID,
                        server_name: name.as_ref().map(|name| name.to_string()),
                        language_server_id: language_server_id.to_proto(),
                        variant: Some(message.clone()),
                    })
                    .log_err();
            }
            LspStoreEvent::Notification(message) => {
                self.session
                    .send(proto::Toast {
                        project_id: REMOTE_SERVER_PROJECT_ID,
                        notification_id: "lsp".to_string(),
                        message: message.clone(),
                    })
                    .log_err();
            }
            LspStoreEvent::LanguageServerPrompt(prompt) => {
                let request = self.session.request(proto::LanguageServerPromptRequest {
                    project_id: REMOTE_SERVER_PROJECT_ID,
                    actions: prompt
                        .actions
                        .iter()
                        .map(|action| action.title.to_string())
                        .collect(),
                    level: Some(prompt_to_proto(prompt)),
                    lsp_name: prompt.lsp_name.clone(),
                    message: prompt.message.clone(),
                });
                let prompt = prompt.clone();
                cx.background_spawn(async move {
                    let response = request.await?;
                    if let Some(action_response) = response.action_response {
                        prompt.respond(action_response as usize).await;
                    }
                    anyhow::Ok(())
                })
                .detach();
            }
            _ => {}
        }
    }

    pub async fn handle_add_worktree(
        this: Entity<Self>,
        message: TypedEnvelope<proto::AddWorktree>,
        mut cx: AsyncApp,
    ) -> Result<proto::AddWorktreeResponse> {
        use client::ErrorCodeExt;
        let fs = this.read_with(&cx, |this, _| this.fs.clone());
        let path = PathBuf::from(shellexpand::tilde(&message.payload.path).to_string());

        let canonicalized = match fs.canonicalize(&path).await {
            Ok(path) => path,
            Err(e) => {
                let mut parent = path
                    .parent()
                    .ok_or(e)
                    .with_context(|| format!("{path:?} does not exist"))?;
                if parent == Path::new("") {
                    parent = util::paths::home_dir();
                }
                let parent = fs.canonicalize(parent).await.map_err(|_| {
                    anyhow!(
                        proto::ErrorCode::DevServerProjectPathDoesNotExist
                            .with_tag("path", path.to_string_lossy().as_ref())
                    )
                })?;
                if let Some(file_name) = path.file_name() {
                    parent.join(file_name)
                } else {
                    parent
                }
            }
        };
        let next_worktree_id = this
            .update(&mut cx, |this, cx| {
                this.worktree_store
                    .update(cx, |worktree_store, _| worktree_store.next_worktree_id())
            })
            .await?;
        let worktree = this
            .read_with(&cx.clone(), |this, _| {
                Worktree::local(
                    Arc::from(canonicalized.as_path()),
                    message.payload.visible,
                    this.fs.clone(),
                    this.next_entry_id.clone(),
                    true,
                    next_worktree_id,
                    &mut cx,
                )
            })
            .await?;

        let response = this.read_with(&cx, |_, cx| {
            let worktree = worktree.read(cx);
            proto::AddWorktreeResponse {
                worktree_id: worktree.id().to_proto(),
                canonicalized_path: canonicalized.to_string_lossy().into_owned(),
                root_repo_common_dir: worktree
                    .root_repo_common_dir()
                    .map(|p| p.to_string_lossy().into_owned()),
                root_repo_is_linked_worktree: worktree.root_repo_is_linked_worktree(),
            }
        });

        // We spawn this asynchronously, so that we can send the response back
        // *before* `worktree_store.add()` can send out UpdateProject requests
        // to the client about the new worktree.
        //
        // That lets the client manage the reference/handles of the newly-added
        // worktree, before getting interrupted by an UpdateProject request.
        //
        // This fixes the problem of the client sending the AddWorktree request,
        // headless project sending out a project update, client receiving it
        // and immediately dropping the reference of the new client, causing it
        // to be dropped on the headless project, and the client only then
        // receiving a response to AddWorktree.
        cx.spawn(async move |cx| {
            this.update(cx, |this, cx| {
                this.worktree_store.update(cx, |worktree_store, cx| {
                    worktree_store.add(&worktree, cx);
                });
            });
        })
        .detach();

        Ok(response)
    }

    pub async fn handle_remove_worktree(
        this: Entity<Self>,
        envelope: TypedEnvelope<proto::RemoveWorktree>,
        mut cx: AsyncApp,
    ) -> Result<proto::Ack> {
        let worktree_id = WorktreeId::from_proto(envelope.payload.worktree_id);
        this.update(&mut cx, |this, cx| {
            this.worktree_store.update(cx, |worktree_store, cx| {
                worktree_store.remove_worktree(worktree_id, cx);
            });
        });
        Ok(proto::Ack {})
    }

    pub async fn handle_open_buffer_by_path(
        this: Entity<Self>,
        message: TypedEnvelope<proto::OpenBufferByPath>,
        mut cx: AsyncApp,
    ) -> Result<proto::OpenBufferResponse> {
        let peer_id = message.original_sender_id.unwrap_or(message.sender_id);
        let worktree_id = WorktreeId::from_proto(message.payload.worktree_id);
        let path = RelPath::from_unix_str(&message.payload.path)?.into();
        let (buffer_store, buffer) = this.update(&mut cx, |this, cx| {
            let buffer_store = this.buffer_store.clone();
            let buffer = this.buffer_store.update(cx, |buffer_store, cx| {
                buffer_store.open_buffer(ProjectPath { worktree_id, path }, cx)
            });
            (buffer_store, buffer)
        });

        let buffer = buffer.await?;
        let buffer_id = buffer.read_with(&cx, |b, _| b.remote_id());
        buffer_store.update(&mut cx, |buffer_store, cx| {
            buffer_store
                .create_buffer_for_peer(&buffer, peer_id, cx)
                .detach_and_log_err(cx);
        });

        Ok(proto::OpenBufferResponse {
            buffer_id: buffer_id.to_proto(),
        })
    }

    pub async fn handle_open_bounded_buffer_by_path(
        this: Entity<Self>,
        message: TypedEnvelope<proto::OpenBoundedBufferByPath>,
        mut cx: AsyncApp,
    ) -> Result<proto::OpenBoundedBufferResponse> {
        let peer_id = message.original_sender_id.unwrap_or(message.sender_id);
        let path = ProjectPath {
            worktree_id: WorktreeId::from_proto(message.payload.worktree_id),
            path: RelPath::from_unix_str(&message.payload.path)?.into(),
        };
        let max_bytes = usize::try_from(message.payload.max_bytes)?;
        this.update(&mut cx, |this, cx| {
            this.buffer_store.update(cx, |store, cx| {
                store.open_bounded_buffer_for_peer(path, max_bytes, peer_id, cx)
            })
        })
        .await
    }

    pub async fn handle_open_image_by_path(
        this: Entity<Self>,
        message: TypedEnvelope<proto::OpenImageByPath>,
        mut cx: AsyncApp,
    ) -> Result<proto::OpenImageResponse> {
        static NEXT_ID: AtomicU64 = AtomicU64::new(1);
        let worktree_id = WorktreeId::from_proto(message.payload.worktree_id);
        let path = RelPath::from_unix_str(&message.payload.path)?;
        let project_id = message.payload.project_id;
        use proto::create_image_for_peer::Variant;

        let (worktree_store, session) = this.read_with(&cx, |this, _| {
            (this.worktree_store.clone(), this.session.clone())
        });

        let worktree = worktree_store
            .read_with(&cx, |store, cx| store.worktree_for_id(worktree_id, cx))
            .context("worktree not found")?;

        let load_task = worktree.update(&mut cx, |worktree, cx| {
            worktree.load_binary_file(path.as_ref(), cx)
        });

        let loaded_file = load_task.await?;
        let content = loaded_file.content;
        let file = loaded_file.file;

        let proto_file = worktree.read_with(&cx, |_worktree, cx| file.to_proto(cx));
        let image_id =
            ImageId::from(NonZeroU64::new(NEXT_ID.fetch_add(1, Ordering::Relaxed)).unwrap());

        let format = image::guess_format(&content)
            .map(|f| format!("{:?}", f).to_lowercase())
            .unwrap_or_else(|_| "unknown".to_string());

        let state = proto::ImageState {
            id: image_id.to_proto(),
            file: Some(proto_file),
            content_size: content.len() as u64,
            format,
        };

        session.send(proto::CreateImageForPeer {
            project_id,
            peer_id: Some(REMOTE_SERVER_PEER_ID),
            variant: Some(Variant::State(state)),
        })?;

        const CHUNK_SIZE: usize = 1024 * 1024; // 1MB chunks
        for chunk in content.chunks(CHUNK_SIZE) {
            session.send(proto::CreateImageForPeer {
                project_id,
                peer_id: Some(REMOTE_SERVER_PEER_ID),
                variant: Some(Variant::Chunk(proto::ImageChunk {
                    image_id: image_id.to_proto(),
                    data: chunk.to_vec(),
                })),
            })?;
        }

        Ok(proto::OpenImageResponse {
            image_id: image_id.to_proto(),
        })
    }

    pub async fn handle_trust_worktrees(
        this: Entity<Self>,
        envelope: TypedEnvelope<proto::TrustWorktrees>,
        mut cx: AsyncApp,
    ) -> Result<proto::Ack> {
        let trusted_worktrees = cx
            .update(|cx| TrustedWorktrees::try_get_global(cx))
            .context("missing trusted worktrees")?;
        let worktree_store = this.read_with(&cx, |project, _| project.worktree_store.clone());
        trusted_worktrees.update(&mut cx, |trusted_worktrees, cx| {
            trusted_worktrees.trust(
                &worktree_store,
                envelope
                    .payload
                    .trusted_paths
                    .into_iter()
                    .filter_map(PathTrust::from_proto)
                    .collect(),
                cx,
            );
        });
        Ok(proto::Ack {})
    }

    pub async fn handle_restrict_worktrees(
        this: Entity<Self>,
        envelope: TypedEnvelope<proto::RestrictWorktrees>,
        mut cx: AsyncApp,
    ) -> Result<proto::Ack> {
        let trusted_worktrees = cx
            .update(|cx| TrustedWorktrees::try_get_global(cx))
            .context("missing trusted worktrees")?;
        let worktree_store = this.read_with(&cx, |project, _| project.worktree_store.downgrade());
        trusted_worktrees.update(&mut cx, |trusted_worktrees, cx| {
            let restricted_paths = envelope
                .payload
                .worktree_ids
                .into_iter()
                .map(WorktreeId::from_proto)
                .map(PathTrust::Worktree)
                .collect::<HashSet<_>>();
            trusted_worktrees.restrict(worktree_store, restricted_paths, cx);
        });
        Ok(proto::Ack {})
    }

    pub async fn handle_download_file_by_path(
        this: Entity<Self>,
        message: TypedEnvelope<proto::DownloadFileByPath>,
        mut cx: AsyncApp,
    ) -> Result<proto::DownloadFileResponse> {
        log::debug!(
            "handle_download_file_by_path: received request: {:?}",
            message.payload
        );

        let worktree_id = WorktreeId::from_proto(message.payload.worktree_id);
        let path = RelPath::from_unix_str(&message.payload.path)?;
        let project_id = message.payload.project_id;
        let file_id = message.payload.file_id;
        log::debug!(
            "handle_download_file_by_path: worktree_id={:?}, path={:?}, file_id={}",
            worktree_id,
            path,
            file_id
        );
        use proto::create_file_for_peer::Variant;

        let (worktree_store, session): (Entity<WorktreeStore>, AnyProtoClient) = this
            .read_with(&cx, |this, _| {
                (this.worktree_store.clone(), this.session.clone())
            });

        let worktree = worktree_store
            .read_with(&cx, |store, cx| store.worktree_for_id(worktree_id, cx))
            .context("worktree not found")?;

        let download_task = worktree.update(&mut cx, |worktree: &mut Worktree, cx| {
            worktree.load_binary_file(path.as_ref(), cx)
        });

        let downloaded_file = download_task.await?;
        let content = downloaded_file.content;
        let file = downloaded_file.file;
        log::debug!(
            "handle_download_file_by_path: file loaded, content_size={}",
            content.len()
        );

        let proto_file = worktree.read_with(&cx, |_worktree: &Worktree, cx| file.to_proto(cx));
        log::debug!(
            "handle_download_file_by_path: using client-provided file_id={}",
            file_id
        );

        let state = proto::FileState {
            id: file_id,
            file: Some(proto_file),
            content_size: content.len() as u64,
        };

        log::debug!("handle_download_file_by_path: sending State message");
        session.send(proto::CreateFileForPeer {
            project_id,
            peer_id: Some(REMOTE_SERVER_PEER_ID),
            variant: Some(Variant::State(state)),
        })?;

        const CHUNK_SIZE: usize = 1024 * 1024; // 1MB chunks
        let num_chunks = content.len().div_ceil(CHUNK_SIZE);
        log::debug!(
            "handle_download_file_by_path: sending {} chunks",
            num_chunks
        );
        for (i, chunk) in content.chunks(CHUNK_SIZE).enumerate() {
            log::trace!(
                "handle_download_file_by_path: sending chunk {}/{}, size={}",
                i + 1,
                num_chunks,
                chunk.len()
            );
            session.send(proto::CreateFileForPeer {
                project_id,
                peer_id: Some(REMOTE_SERVER_PEER_ID),
                variant: Some(Variant::Chunk(proto::FileChunk {
                    file_id,
                    data: chunk.to_vec(),
                })),
            })?;
        }

        log::debug!(
            "handle_download_file_by_path: returning file_id={}",
            file_id
        );
        Ok(proto::DownloadFileResponse { file_id })
    }

    pub async fn handle_open_new_buffer(
        this: Entity<Self>,
        message: TypedEnvelope<proto::OpenNewBuffer>,
        mut cx: AsyncApp,
    ) -> Result<proto::OpenBufferResponse> {
        let peer_id = message.original_sender_id.unwrap_or(message.sender_id);
        let (buffer_store, buffer) = this.update(&mut cx, |this, cx| {
            let buffer_store = this.buffer_store.clone();
            let buffer = this.buffer_store.update(cx, |buffer_store, cx| {
                buffer_store.create_buffer(None, true, cx)
            });
            (buffer_store, buffer)
        });

        let buffer = buffer.await?;
        let buffer_id = buffer.read_with(&cx, |b, _| b.remote_id());
        buffer_store.update(&mut cx, |buffer_store, cx| {
            buffer_store
                .create_buffer_for_peer(&buffer, peer_id, cx)
                .detach_and_log_err(cx);
        });

        Ok(proto::OpenBufferResponse {
            buffer_id: buffer_id.to_proto(),
        })
    }

    async fn handle_toggle_lsp_logs(
        _: Entity<Self>,
        envelope: TypedEnvelope<proto::ToggleLspLogs>,
        cx: AsyncApp,
    ) -> Result<()> {
        let server_id = LanguageServerId::from_proto(envelope.payload.server_id);
        cx.update(|cx| {
            let log_store = cx
                .try_global::<GlobalLogStore>()
                .map(|global_log_store| global_log_store.0.clone())
                .context("lsp logs store is missing")?;
            let toggled_log_kind =
                match proto::toggle_lsp_logs::LogType::from_i32(envelope.payload.log_type)
                    .context("invalid log type")?
                {
                    proto::toggle_lsp_logs::LogType::Log => LogKind::Logs,
                    proto::toggle_lsp_logs::LogType::Trace => LogKind::Trace,
                    proto::toggle_lsp_logs::LogType::Rpc => LogKind::Rpc,
                };
            log_store.update(cx, |log_store, _| {
                log_store.toggle_lsp_logs(server_id, envelope.payload.enabled, toggled_log_kind);
            });
            anyhow::Ok(())
        })?;

        Ok(())
    }

    async fn handle_open_server_settings(
        this: Entity<Self>,
        message: TypedEnvelope<proto::OpenServerSettings>,
        mut cx: AsyncApp,
    ) -> Result<proto::OpenBufferResponse> {
        let peer_id = message.original_sender_id.unwrap_or(message.sender_id);
        let settings_path = paths::settings_file();
        let (worktree, path) = this
            .update(&mut cx, |this, cx| {
                this.worktree_store.update(cx, |worktree_store, cx| {
                    worktree_store.find_or_create_worktree(settings_path, false, cx)
                })
            })
            .await?;

        let (buffer, buffer_store) = this.update(&mut cx, |this, cx| {
            let buffer = this.buffer_store.update(cx, |buffer_store, cx| {
                buffer_store.open_buffer(
                    ProjectPath {
                        worktree_id: worktree.read(cx).id(),
                        path,
                    },
                    cx,
                )
            });

            (buffer, this.buffer_store.clone())
        });

        let buffer = buffer.await?;

        let buffer_id = cx.update(|cx| {
            if buffer.read(cx).is_empty() {
                buffer.update(cx, |buffer, cx| {
                    buffer.edit([(0..0, initial_server_settings_content())], None, cx)
                });
            }

            let buffer_id = buffer.read(cx).remote_id();

            buffer_store.update(cx, |buffer_store, cx| {
                buffer_store
                    .create_buffer_for_peer(&buffer, peer_id, cx)
                    .detach_and_log_err(cx);
            });

            buffer_id
        });

        Ok(proto::OpenBufferResponse {
            buffer_id: buffer_id.to_proto(),
        })
    }

    async fn handle_spawn_kernel(
        this: Entity<Self>,
        envelope: TypedEnvelope<proto::SpawnKernel>,
        cx: AsyncApp,
    ) -> Result<proto::SpawnKernelResponse> {
        let fs = this.update(&mut cx.clone(), |this, _| this.fs.clone());

        let mut ports = Vec::new();
        for _ in 0..5 {
            let listener = std::net::TcpListener::bind("127.0.0.1:0")?;
            let port = listener.local_addr()?.port();
            ports.push(port);
        }

        let connection_info = serde_json::json!({
            "shell_port": ports[0],
            "iopub_port": ports[1],
            "stdin_port": ports[2],
            "control_port": ports[3],
            "hb_port": ports[4],
            "ip": "127.0.0.1",
            "key": uuid::Uuid::new_v4().to_string(),
            "transport": "tcp",
            "signature_scheme": "hmac-sha256",
            "kernel_name": envelope.payload.kernel_name,
        });

        let connection_file_content = serde_json::to_string_pretty(&connection_info)?;
        let kernel_id = uuid::Uuid::new_v4().to_string();

        let connection_file_path = std::env::temp_dir().join(format!("kernel-{}.json", kernel_id));
        fs.save(
            &connection_file_path,
            &connection_file_content.as_str().into(),
            language::LineEnding::Unix,
        )
        .await?;

        let working_directory = if envelope.payload.working_directory.is_empty() {
            std::env::current_dir()
                .ok()
                .map(|p| p.to_string_lossy().into_owned())
        } else {
            Some(envelope.payload.working_directory)
        };

        // Spawn kernel (Assuming python for now, or we'd need to parse kernelspec logic here or pass the command)

        // Spawn kernel
        let spawn_kernel = |binary: &str, args: &[String]| {
            let mut command = smol::process::Command::new(binary);

            if !args.is_empty() {
                for arg in args {
                    if arg == "{connection_file}" {
                        command.arg(&connection_file_path);
                    } else {
                        command.arg(arg);
                    }
                }
            } else {
                command
                    .arg("-m")
                    .arg("ipykernel_launcher")
                    .arg("-f")
                    .arg(&connection_file_path);
            }

            // This ensures subprocesses spawned from the kernel use the correct Python environment
            let python_bin_dir = std::path::Path::new(binary).parent();
            if let Some(bin_dir) = python_bin_dir {
                if let Some(path_var) = std::env::var_os("PATH") {
                    let mut paths = std::env::split_paths(&path_var).collect::<Vec<_>>();
                    paths.insert(0, bin_dir.to_path_buf());
                    if let Ok(new_path) = std::env::join_paths(paths) {
                        command.env("PATH", new_path);
                    }
                }

                if let Some(venv_root) = bin_dir.parent() {
                    command.env("VIRTUAL_ENV", venv_root.to_string_lossy().to_string());
                }
            }

            if let Some(wd) = &working_directory {
                command.current_dir(wd);
            }
            command.spawn()
        };

        // We need to manage the child process lifecycle
        let child = if !envelope.payload.command.is_empty() {
            spawn_kernel(&envelope.payload.command, &envelope.payload.args).context(format!(
                "failed to spawn kernel process (command: {})",
                envelope.payload.command
            ))?
        } else if let Some(venv_python) = working_directory
            .as_ref()
            .and_then(|wd| find_venv_python(wd))
        {
            let path_str = venv_python.to_string_lossy().to_string();
            spawn_kernel(&path_str, &[]).context(format!(
                "failed to spawn kernel process (venv: {})",
                path_str
            ))?
        } else {
            spawn_kernel("python3", &[])
                .or_else(|_| spawn_kernel("python", &[]))
                .context("failed to spawn kernel process (tried python3 and python)")?
        };

        this.update(&mut cx.clone(), |this, _cx| {
            this.kernels.insert(kernel_id.clone(), child);
        });

        Ok(proto::SpawnKernelResponse {
            kernel_id,
            connection_file: connection_file_content,
        })
    }

    async fn handle_kill_kernel(
        this: Entity<Self>,
        envelope: TypedEnvelope<proto::KillKernel>,
        mut cx: AsyncApp,
    ) -> Result<proto::Ack> {
        let kernel_id = envelope.payload.kernel_id;
        let child = this.update(&mut cx, |this, _| this.kernels.remove(&kernel_id));
        if let Some(mut child) = child {
            child.kill().log_err();
        }
        Ok(proto::Ack {})
    }

    async fn handle_find_search_candidates(
        this: Entity<Self>,
        envelope: TypedEnvelope<proto::FindSearchCandidates>,
        mut cx: AsyncApp,
    ) -> Result<proto::Ack> {
        use futures::stream::StreamExt as _;

        let peer_id = envelope.original_sender_id.unwrap_or(envelope.sender_id);
        let message = envelope.payload;
        let query = SearchQuery::from_proto(
            message.query.context("missing query field")?,
            PathStyle::local(),
        )?;

        let project_id = message.project_id;
        let buffer_store = this.read_with(&cx, |this, _| this.buffer_store.clone());
        let handle = message.handle;
        let _buffer_store = buffer_store.clone();
        let client = this.read_with(&cx, |this, _| this.session.clone());
        let task = cx.spawn(async move |cx| {
            let results = this.update(cx, |this, cx| {
                project::Search::local(
                    this.fs.clone(),
                    this.buffer_store.clone(),
                    this.worktree_store.clone(),
                    message.limit as _,
                    cx,
                )
                .into_handle(query, cx)
                .matching_buffers(cx)
            });
            let (batcher, batches) =
                project::project_search::AdaptiveBatcher::new(cx.background_executor());
            let mut new_matches = Box::pin(results.rx);

            let sender_task = cx.background_executor().spawn({
                let client = client.clone();
                async move {
                    let mut batches = std::pin::pin!(batches);
                    while let Some(buffer_ids) = batches.next().await {
                        client
                            .request(proto::FindSearchCandidatesChunk {
                                handle,
                                peer_id: Some(peer_id),
                                project_id,
                                variant: Some(
                                    proto::find_search_candidates_chunk::Variant::Matches(
                                        proto::FindSearchCandidatesMatches { buffer_ids },
                                    ),
                                ),
                            })
                            .await?;
                    }
                    anyhow::Ok(())
                }
            });

            while let Some((buffer, _)) = new_matches.next().await {
                buffer_store
                    .update(cx, |this, cx| {
                        this.create_buffer_for_peer(&buffer, peer_id, cx)
                    })
                    .await?;
                let buffer_id = buffer.read_with(cx, |this, _| this.remote_id().to_proto());
                batcher.push(buffer_id).await;
            }
            batcher.flush().await;

            sender_task.await?;

            client
                .request(proto::FindSearchCandidatesChunk {
                    handle,
                    peer_id: Some(peer_id),
                    project_id,
                    variant: Some(proto::find_search_candidates_chunk::Variant::Done(
                        proto::FindSearchCandidatesDone {},
                    )),
                })
                .await?;
            anyhow::Ok(())
        });
        _buffer_store.update(&mut cx, |this, _| {
            this.register_ongoing_project_search((peer_id, handle), task);
        });

        Ok(proto::Ack {})
    }

    // Goes from client to host.
    async fn handle_find_search_candidates_cancel(
        this: Entity<Self>,
        envelope: TypedEnvelope<proto::FindSearchCandidatesCancelled>,
        mut cx: AsyncApp,
    ) -> Result<()> {
        let buffer_store = this.read_with(&mut cx, |this, _| this.buffer_store.clone());
        BufferStore::handle_find_search_candidates_cancel(buffer_store, envelope, cx).await
    }

    async fn handle_list_remote_directory(
        this: Entity<Self>,
        envelope: TypedEnvelope<proto::ListRemoteDirectory>,
        cx: AsyncApp,
    ) -> Result<proto::ListRemoteDirectoryResponse> {
        use smol::stream::StreamExt;
        let fs = cx.read_entity(&this, |this, _| this.fs.clone());
        let expanded = PathBuf::from(shellexpand::tilde(&envelope.payload.path).to_string());
        let check_info = envelope
            .payload
            .config
            .as_ref()
            .is_some_and(|config| config.is_dir);

        let mut entries = Vec::new();
        let mut entry_info = Vec::new();
        let mut response = fs.read_dir(&expanded).await?;
        while let Some(path) = response.next().await {
            let path = path?;
            if let Some(file_name) = path.file_name() {
                entries.push(file_name.to_string_lossy().into_owned());
                if check_info {
                    let is_dir = fs.is_dir(&path).await;
                    entry_info.push(proto::EntryInfo { is_dir });
                }
            }
        }
        Ok(proto::ListRemoteDirectoryResponse {
            entries,
            entry_info,
        })
    }

    async fn handle_get_path_metadata(
        this: Entity<Self>,
        envelope: TypedEnvelope<proto::GetPathMetadata>,
        cx: AsyncApp,
    ) -> Result<proto::GetPathMetadataResponse> {
        let fs = cx.read_entity(&this, |this, _| this.fs.clone());
        let expanded = PathBuf::from(shellexpand::tilde(&envelope.payload.path).to_string());

        let metadata = fs.metadata(&expanded).await?;
        let is_dir = metadata.map(|metadata| metadata.is_dir).unwrap_or(false);

        Ok(proto::GetPathMetadataResponse {
            exists: metadata.is_some(),
            is_dir,
            path: expanded.to_string_lossy().into_owned(),
        })
    }

    pub(crate) fn configure_doctor_restart(
        &mut self,
        instance: String,
        exclusive: bool,
        activity: remote::RemoteRequestActivity,
    ) {
        self.doctor_restart = Some((instance, exclusive, activity));
    }

    fn doctor_restart_blocker(&self, cx: &App) -> Option<&'static str> {
        if self
            .buffer_store
            .read(cx)
            .buffers()
            .any(|buffer| buffer.read(cx).is_dirty())
        {
            return Some("Save host buffers first");
        }
        if self
            .buffer_store
            .read(cx)
            .loading_buffers()
            .next()
            .is_some()
        {
            return Some("Finish buffer loading first");
        }
        if self
            .dap_store
            .read(cx)
            .sessions()
            .any(|session| !session.read(cx).is_terminated())
        {
            return Some("Stop host debugger sessions first");
        }
        if !self.kernels.is_empty() {
            return Some("Stop host kernels first");
        }
        #[cfg(any(feature = "rust-tools", feature = "jvm-tools"))]
        if self.structured_execution_store.read(cx).has_active_work() {
            return Some("Finish host test/discovery work first");
        }
        #[cfg(feature = "rust-tools")]
        if self.profile_results_store.read(cx).has_active_work() {
            return Some("Finish host profiling/collection first");
        }
        None
    }

    async fn handle_doctor_remote_server(
        this: Entity<Self>,
        envelope: TypedEnvelope<proto::DoctorRemoteServer>,
        mut cx: AsyncApp,
    ) -> Result<proto::DoctorRemoteServerResponse> {
        this.update(&mut cx, |this, cx| {
            let (instance, exclusive, activity) = this
                .doctor_restart
                .as_ref()
                .context("This server cannot establish Doctor restart ownership")?;
            anyhow::ensure!(
                envelope.payload.expected_instance.is_empty()
                    || envelope.payload.expected_instance == *instance,
                "Reviewed server instance changed"
            );
            let blocker = this.doctor_restart_blocker(cx);
            let idle = blocker.is_none() && activity.is_idle_for_control();
            let mut response = proto::DoctorRemoteServerResponse {
                protocol_version: 1,
                instance: instance.clone(),
                process_id: std::process::id(),
                exclusive: *exclusive,
                idle,
                shutdown_accepted: false,
                reason: blocker
                    .unwrap_or(if idle {
                        ""
                    } else {
                        "Other host requests are active"
                    })
                    .into(),
            };
            if envelope.payload.shutdown {
                anyhow::ensure!(
                    !envelope.payload.expected_instance.is_empty()
                        && *exclusive
                        && idle
                        && activity.seal_idle_control(),
                    "Server shutdown blocked by changed ownership or activity"
                );
                response.shutdown_accepted = true;
                cx.spawn(async move |_, cx| {
                    cx.background_executor()
                        .timer(std::time::Duration::from_millis(50))
                        .await;
                    cx.update(|cx| {
                        cx.shutdown();
                        cx.quit();
                    });
                })
                .detach();
            }
            Ok(response)
        })
    }

    async fn handle_shutdown_remote_server(
        _this: Entity<Self>,
        _envelope: TypedEnvelope<proto::ShutdownRemoteServer>,
        cx: AsyncApp,
    ) -> Result<proto::Ack> {
        cx.spawn(async move |cx| {
            cx.update(|cx| {
                // TODO: This is a hack, because in a headless project, shutdown isn't executed
                // when calling quit, but it should be.
                cx.shutdown();
                cx.quit();
            })
        })
        .detach();

        Ok(proto::Ack {})
    }

    pub async fn handle_ping(
        _this: Entity<Self>,
        _envelope: TypedEnvelope<proto::Ping>,
        _cx: AsyncApp,
    ) -> Result<proto::Ack> {
        log::debug!("Received ping from client");
        Ok(proto::Ack {})
    }

    async fn handle_get_processes(
        _this: Entity<Self>,
        _envelope: TypedEnvelope<proto::GetProcesses>,
        _cx: AsyncApp,
    ) -> Result<proto::GetProcessesResponse> {
        let mut processes = Vec::new();
        let refresh_kind = RefreshKind::nothing().with_processes(
            ProcessRefreshKind::nothing()
                .without_tasks()
                .with_cmd(UpdateKind::Always),
        );

        for process in System::new_with_specifics(refresh_kind)
            .processes()
            .values()
        {
            let name = process.name().to_string_lossy().into_owned();
            let command = process
                .cmd()
                .iter()
                .map(|s| s.to_string_lossy().into_owned())
                .collect::<Vec<_>>();

            processes.push(proto::ProcessInfo {
                pid: process.pid().as_u32(),
                name,
                command,
            });
        }

        processes.sort_by_key(|p| p.name.clone());

        Ok(proto::GetProcessesResponse { processes })
    }

    async fn handle_get_remote_profiling_data(
        this: Entity<Self>,
        envelope: TypedEnvelope<proto::GetRemoteProfilingData>,
        cx: AsyncApp,
    ) -> Result<proto::GetRemoteProfilingDataResponse> {
        let foreground_only = envelope.payload.foreground_only;

        let (deltas, now_nanos) = cx.update(|cx| {
            let timings = if foreground_only {
                vec![gpui::profiler::get_current_thread_timings(
                    TasksIncluded::OnlyCompleted,
                )]
            } else {
                gpui::profiler::get_all_timings(TasksIncluded::OnlyCompleted)
            };
            this.update(cx, |this, _cx| {
                let deltas = this.profiling_collector.collect_unseen(timings);
                let now_nanos = Instant::now()
                    .duration_since(this.profiling_collector.startup_time())
                    .as_nanos() as u64;
                (deltas, now_nanos)
            })
        });

        let threads = deltas
            .into_iter()
            .map(|delta| proto::RemoteProfilingThread {
                thread_name: delta.thread_name,
                thread_id: delta.thread_id,
                timings: delta
                    .new_timings
                    .into_iter()
                    .map(|t| proto::RemoteProfilingTiming {
                        location: Some(proto::RemoteProfilingLocation {
                            file: t.location.file.to_string(),
                            line: t.location.line,
                            column: t.location.column,
                        }),
                        start_nanos: t.start as u64,
                        duration_nanos: t.duration as u64,
                    })
                    .collect(),
            })
            .collect();

        Ok(proto::GetRemoteProfilingDataResponse { threads, now_nanos })
    }

    async fn handle_get_directory_environment(
        this: Entity<Self>,
        envelope: TypedEnvelope<proto::GetDirectoryEnvironment>,
        mut cx: AsyncApp,
    ) -> Result<proto::DirectoryEnvironment> {
        let shell = task::shell_from_proto(envelope.payload.shell.context("missing shell")?)?;
        let directory = PathBuf::from(envelope.payload.directory);
        let environment = this
            .update(&mut cx, |this, cx| {
                this.environment.update(cx, |environment, cx| {
                    environment.local_directory_environment(&shell, directory.into(), cx)
                })
            })
            .await
            .context("failed to get directory environment")?
            .into_iter()
            .collect();
        Ok(proto::DirectoryEnvironment { environment })
    }
}

fn prompt_to_proto(
    prompt: &project::LanguageServerPromptRequest,
) -> proto::language_server_prompt_request::Level {
    match prompt.level {
        PromptLevel::Info => proto::language_server_prompt_request::Level::Info(
            proto::language_server_prompt_request::Info {},
        ),
        PromptLevel::Warning => proto::language_server_prompt_request::Level::Warning(
            proto::language_server_prompt_request::Warning {},
        ),
        PromptLevel::Critical => proto::language_server_prompt_request::Level::Critical(
            proto::language_server_prompt_request::Critical {},
        ),
    }
}

fn find_venv_python(working_directory: &str) -> Option<std::path::PathBuf> {
    let wd = std::path::Path::new(working_directory);
    for dir_name in &[".venv", "venv", ".env", "env"] {
        let venv_dir = wd.join(dir_name);
        let has_pyvenv_cfg = venv_dir.join("pyvenv.cfg").is_file();
        let has_activate = venv_dir.join("bin").join("activate").is_file();
        if has_pyvenv_cfg || has_activate {
            let python = venv_dir.join("bin").join("python");
            if python.is_file() {
                return Some(python);
            }
            let python3 = venv_dir.join("bin").join("python3");
            if python3.is_file() {
                return Some(python3);
            }
        }
    }
    None
}

#[cfg(all(test, feature = "rust-tools"))]
mod cargo_workspace_feature_tests {
    #[test]
    fn cargo_workspace_enabled_build_has_rust_tools_capability() {
        assert!(cfg!(feature = "rust-tools"));
    }
}

#[cfg(all(test, feature = "rust-tools"))]
mod rust_test_provider_feature_tests {
    #[test]
    fn rust_test_provider_enabled_build_has_typed_host_capability() {
        assert!(cfg!(feature = "rust-tools"));
        assert_eq!(
            project::rust_test_provider::RUST_TEST_DISCOVERY_PROTOCOL_VERSION,
            2
        );
        assert_eq!(
            project::structured_execution::STRUCTURED_EXECUTION_PROTOCOL_VERSION,
            1
        );
        let source = include_str!("headless_project.rs")
            .split_once("#[cfg(all(test, feature = \"rust-tools\"))]")
            .map(|(production_source, _)| production_source)
            .expect("feature tests should follow headless initialization");
        for required in [
            "CargoWorkspaceStore::init(&session)",
            "StructuredExecutionStore::init(&session)",
            "RustTestProviderStore::init(&session)",
        ] {
            assert!(
                source.contains(required),
                "missing host capability {required}"
            );
        }
    }

    #[test]
    fn rust_workspace_headless_routes_discovery_actions_and_results_on_the_host() {
        let source = include_str!("headless_project.rs")
            .split_once("#[cfg(all(test, feature = \"rust-tools\"))]")
            .map(|(production_source, _)| production_source)
            .expect("feature tests should follow headless initialization");
        for required in [
            "CargoWorkspaceStore::local",
            "StructuredExecutionStore::local",
            "RustTestProviderStore::local",
            "CargoWorkspaceStore::init(&session)",
            "StructuredExecutionStore::init(&session)",
            "RustTestProviderStore::init(&session)",
        ] {
            assert!(
                source.contains(required),
                "missing authoritative host path {required}"
            );
        }
        assert!(!source.contains("cargo_ui::"));
    }
}

#[cfg(all(test, not(feature = "rust-tools")))]
mod cargo_workspace_disabled_feature_tests {
    #[test]
    fn cargo_workspace_disabled_build_has_no_rust_tools_capability() {
        assert!(!cfg!(feature = "rust-tools"));
    }

    #[test]
    fn rust_workspace_disabled_headless_has_no_rust_tools_capability() {
        assert!(!cfg!(feature = "rust-tools"));
    }
}
