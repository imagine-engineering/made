use anyhow::{Context as _, Result, ensure};
use gpui::{AppContext as _, MouseButton, TestAppContext, WeakEntity, px};
use serde::Deserialize;
use serde_json::json;
use sha2::{Digest, Sha256};
use sim_runtime::{
    AssetNamespace, AssetRoots, AssetService, AttemptEvent, AttemptEventKind, AttemptState,
    CanonicalClipCacheIdentities, CanonicalConditioningCacheIdentities,
    CanonicalNativeDiffusionCacheIdentities, CanonicalVaeCacheIdentities, CompiledPlan,
    ExecutionCommandOutcome, ExecutionControlCommand, ExecutionControlCommandKind,
    ExecutionController, ExecutionDataSource, ExecutionEventBus, ExecutionFailure,
    ExecutionOutputAvailability, ExecutionPresentationOwner, ExecutionPresentationService,
    ExecutionSnapshotStatus, NATIVE_IMAGE_REGISTRY_VERSION, NativeDiffusionBundle,
    NativeDiffusionProvider, NativeExecutionController, NativeExecutionControllerConfig,
    NativeImageRuntimeError, ProfileId, SelectionMode, WorkerLaunchConfig, WorkflowStorageProvider,
    compile_native_diffusion_workflow,
};
use sim_tensor::{CancellationToken, CpuBackend, ExecutionContext};
use sim_types::{AttemptId, WorkerId};
use sim_ui::{
    ExecutionPlanProvider, ExecutionPlanRequest, ExecutionUiModel, GlobalExecutionUiModel,
    GraphWorkspaceItem, GraphWorkspaceModel, WorkflowOpenState,
};
use std::{
    fs,
    path::{Path, PathBuf},
    sync::{
        Arc, Mutex,
        atomic::{AtomicU64, Ordering},
    },
    time::Duration,
};
use uuid::Uuid;

const WORKFLOW: &[u8] =
    include_bytes!("../../sim_test_support/fixtures/native_diffusion/workflow.json");
const PROFILE: ProfileId = ProfileId(Uuid::from_u128(0x5349_4d00_0000_0000_0000_0000_0000_3737));

struct CompileOnlyProvider;

impl NativeDiffusionProvider for CompileOnlyProvider {
    fn cache_identities(
        &self,
        cancellation: &CancellationToken,
    ) -> Result<CanonicalNativeDiffusionCacheIdentities, NativeImageRuntimeError> {
        if cancellation.is_cancelled() {
            return Err(NativeImageRuntimeError::Cancelled);
        }
        let clip = CanonicalClipCacheIdentities::checked(
            "1".repeat(64),
            "2".repeat(64),
            "0".repeat(64),
            "3".repeat(64),
            "4".repeat(64),
            "5".repeat(64),
        )
        .map_err(|error| NativeImageRuntimeError::Registry(error.to_string()))?;
        let vae = CanonicalVaeCacheIdentities::checked(
            "6".repeat(64),
            "0".repeat(64),
            "7".repeat(64),
            "8".repeat(64),
        )
        .map_err(|error| NativeImageRuntimeError::Registry(error.to_string()))?;
        let conditioning = CanonicalConditioningCacheIdentities::checked(
            "9".repeat(64),
            "a".repeat(64),
            "b".repeat(64),
            "c".repeat(64),
            "d".repeat(64),
        )
        .map_err(|error| NativeImageRuntimeError::Registry(error.to_string()))?;
        CanonicalNativeDiffusionCacheIdentities::checked(
            "0".repeat(64),
            "1".repeat(64),
            clip,
            vae,
            conditioning,
        )
        .map_err(|error| NativeImageRuntimeError::Registry(error.to_string()))
    }

    fn load(
        &self,
        _backend: Arc<CpuBackend>,
        _context: &ExecutionContext<'_>,
    ) -> Result<NativeDiffusionBundle, NativeImageRuntimeError> {
        Err(NativeImageRuntimeError::Execution(
            "the GPUI compile probe does not execute model kernels".to_owned(),
        ))
    }
}

struct PinnedPlanProvider {
    plan: CompiledPlan,
    compile_count: AtomicU64,
}

impl ExecutionPlanProvider for PinnedPlanProvider {
    fn compile(&self, request: &ExecutionPlanRequest) -> Result<CompiledPlan, ExecutionFailure> {
        if request.profile_id != PROFILE
            || request.workflow_bytes.is_empty()
            || !request
                .selected_output_nodes
                .iter()
                .eq(&self.plan.output_nodes)
        {
            return Err(ExecutionFailure::new(
                "invalid_diffusion_interaction_request",
                "the pinned diffusion interaction request is incomplete",
            ));
        }
        let mut plan = self.plan.clone();
        let compile_index = self.compile_count.fetch_add(1, Ordering::SeqCst);
        if compile_index > 0 {
            plan.prompt_id = sim_types::PromptId(Uuid::from_u128(
                0x5349_4d00_0000_0000_0000_0000_3737_0000 + u128::from(compile_index),
            ));
        }
        Ok(plan)
    }
}

#[derive(Default)]
struct RecordingController {
    commands: Mutex<Vec<ExecutionControlCommand>>,
}

impl ExecutionController for RecordingController {
    fn accept(
        &self,
        command: &ExecutionControlCommand,
        _assigned_attempt_id: Option<AttemptId>,
    ) -> Result<(), ExecutionFailure> {
        match self.commands.lock() {
            Ok(mut commands) => commands.push(command.clone()),
            Err(error) => error.into_inner().push(command.clone()),
        }
        Ok(())
    }
}

#[gpui::test(seed = 37037)]
async fn native_diffusion_keyboard_and_pointer_queue_exact_plan(cx: &mut TestAppContext) {
    let provider: Arc<dyn NativeDiffusionProvider> = Arc::new(CompileOnlyProvider);
    let plan = compile_native_diffusion_workflow(WORKFLOW, &Default::default(), provider)
        .expect("compile pinned native diffusion workflow");
    let controller = Arc::new(RecordingController::default());
    let model = cx.update(|cx| {
        cx.set_global(db::AppDatabase::test_new());
        workspace::AppState::test(cx);
        sim_ui::init(cx);
        let mut service = ExecutionPresentationService::new(16).expect("presentation service");
        service
            .initialize_profile(
                PROFILE,
                ExecutionDataSource::Live,
                ExecutionSnapshotStatus::Ready,
            )
            .expect("initialize profile");
        let model = cx.new(|_| ExecutionUiModel::new(service, controller.clone()));
        model.update(cx, |model, cx| {
            model
                .set_active_profile(PROFILE, cx)
                .expect("activate profile");
            model.register_plan_provider(
                Arc::new(PinnedPlanProvider {
                    plan,
                    compile_count: AtomicU64::new(0),
                }),
                cx,
            );
        });
        cx.set_global(GlobalExecutionUiModel(model.clone()));
        model
    });
    let prompt = serde_json::to_vec(&json!({
        "1":{"class_type":"CheckpointLoaderSimple","inputs":{"ckpt_name":"model.safetensors"}},
        "2":{"class_type":"CLIPTextEncode","inputs":{"text":"a test","clip":["1",1]}},
        "3":{"class_type":"CLIPTextEncode","inputs":{"text":"","clip":["1",1]}},
        "4":{"class_type":"EmptyLatentImage","inputs":{"width":32,"height":32,"batch_size":1}},
        "5":{"class_type":"KSampler","inputs":{"model":["1",0],"seed":81985529216486895_u64,"steps":4,"cfg":7.0,"sampler_name":"euler","scheduler":"normal","positive":["2",0],"negative":["3",0],"latent_image":["4",0],"denoise":1.0}},
        "6":{"class_type":"VAEDecode","inputs":{"samples":["5",0],"vae":["1",2]}},
        "7":{"class_type":"SaveImage","inputs":{"images":["6",0],"filename_prefix":"native-diffusion"}}
    }))
    .expect("serialize interaction graph");
    let mut graph = GraphWorkspaceModel::open(
        "Native diffusion interaction",
        "native-diffusion-interaction",
        WorkflowStorageProvider::Draft,
        prompt,
    )
    .expect("open graph");
    graph.bind_profile_identity(PROFILE);
    let WorkflowOpenState::Editable(_) = &mut graph.open_state else {
        panic!("native diffusion graph opened read-only");
    };
    let (item, window) =
        cx.add_window_view(|_, cx| GraphWorkspaceItem::new(graph, WeakEntity::new_invalid(), cx));
    let selected_output = "7".into();
    item.update(window, |item, cx| {
        assert!(item.select_node(selected_output, SelectionMode::Replace, cx));
    });
    window.run_until_parked();
    let execute_bounds = window
        .debug_bounds("SIM-EXECUTE-BUTTON")
        .expect("accessible Execute button");
    assert!(execute_bounds.size.width > px(0.0));
    window.simulate_mouse_move(
        execute_bounds.center(),
        None::<gpui::MouseButton>,
        Default::default(),
    );
    window.run_until_parked();
    let execute_bounds = window
        .debug_bounds("SIM-EXECUTE-BUTTON")
        .expect("hovered Execute button");
    window.simulate_mouse_down(
        execute_bounds.center(),
        MouseButton::Left,
        Default::default(),
    );
    window.run_until_parked();
    window.simulate_mouse_up(
        execute_bounds.center(),
        MouseButton::Left,
        Default::default(),
    );
    window.run_until_parked();
    assert_eq!(
        item.read_with(window, |item, _| item.model().selected_node_identifiers()),
        ["7".into()],
        "Execute must preserve the selected output after releasing the pointer"
    );
    let first_attempt = item
        .read_with(window, |item, cx| {
            item.active_execution_presentation_for_test(cx)
                .ok_or_else(|| {
                    format!(
                        "pointer queue failed: error={:?} announcement={:?} trace={:?}",
                        item.model().last_error,
                        item.model().announcement,
                        item.shell_dispatch_trace_for_test()
                    )
                })
        })
        .expect("pointer queue associated an attempt");
    assert_eq!(first_attempt.profile_id, PROFILE);
    let commands = match controller.commands.lock() {
        Ok(commands) => commands.clone(),
        Err(error) => error.into_inner().clone(),
    };
    let first_command = commands.first().expect("pointer command recorded");
    let queued = match &first_command.kind {
        ExecutionControlCommandKind::Queue { plan, .. } => plan,
        other => panic!("expected pointer Queue command, got {other:?}"),
    };
    assert_eq!(queued.nodes.len(), 7);
    assert_eq!(
        queued
            .nodes
            .get(&sim_types::NodeId("5".to_owned()))
            .expect("compiled KSampler node")
            .class_type,
        "KSampler"
    );

    item.update_in(window, |item, window, cx| {
        item.focus_graph(window, cx);
        let execute = item.control_focus_handle_for_test("execution:execute-button", cx);
        window.focus(&execute, cx);
        assert!(execute.is_focused(window));
    });
    window.simulate_keystrokes("enter");
    window.run_until_parked();
    let command_count = match controller.commands.lock() {
        Ok(commands) => commands.len(),
        Err(error) => error.into_inner().len(),
    };
    assert_eq!(
        command_count,
        2,
        "keyboard activation did not queue after pointer activation: error={:?} announcement={:?} trace={:?}",
        item.read_with(window, |item, _| item.model().last_error.clone()),
        item.read_with(window, |item, _| item.model().announcement.clone()),
        item.read_with(window, |item, _| item
            .shell_dispatch_trace_for_test()
            .to_vec())
    );
    assert_eq!(
        model.read_with(window, |model, _| model.active_profile_id()),
        Some(PROFILE)
    );
}

#[derive(Deserialize)]
struct Sd15WorkerHandoff {
    plan: CompiledPlan,
    worker: PathBuf,
    fixture_directory: PathBuf,
    workflow_sha256: String,
    output_sha256: String,
}

#[gpui::test(seed = 37038)]
#[ignore = "requires the fresh VAL-NATIVE-E2E-002 worker handoff"]
fn val_native_e2e_002_gpui(cx: &mut TestAppContext) {
    execute_sd15_in_gpui(cx, None)
        .expect("execute the pinned SD15 workflow through the GPUI graph");
}

#[gpui::test(seed = 37039)]
#[ignore = "requires the fresh VAL-NATIVE-E2E-002 worker handoff"]
fn val_recovery_003_gpui_model(cx: &mut TestAppContext) {
    execute_sd15_in_gpui(cx, Some(Sd15RecoveryPhase::Model))
        .expect("recover the pinned SD15 model attempt in GPUI");
}

#[gpui::test(seed = 37040)]
#[ignore = "requires the fresh VAL-NATIVE-E2E-002 worker handoff"]
fn val_recovery_003_gpui_sampler(cx: &mut TestAppContext) {
    execute_sd15_in_gpui(cx, Some(Sd15RecoveryPhase::Sampler))
        .expect("recover the pinned SD15 sampler attempt in GPUI");
}

#[derive(Clone, Copy)]
enum Sd15RecoveryPhase {
    Model,
    Sampler,
}

impl Sd15RecoveryPhase {
    fn node_id(self) -> &'static str {
        match self {
            Self::Model => "1",
            Self::Sampler => "5",
        }
    }

    fn name(self) -> &'static str {
        match self {
            Self::Model => "model",
            Self::Sampler => "sampler",
        }
    }
}

fn execute_sd15_in_gpui(
    cx: &mut TestAppContext,
    recovery: Option<Sd15RecoveryPhase>,
) -> Result<()> {
    let evidence_directory = std::env::var_os("SIM_SD15_GPUI_EVIDENCE_DIR")
        .map(PathBuf::from)
        .context("SIM_SD15_GPUI_EVIDENCE_DIR must identify the fresh worker handoff")?;
    let handoff: Sd15WorkerHandoff = serde_json::from_slice(&fs::read(
        evidence_directory.join("sd15-worker-handoff.json"),
    )?)?;
    handoff.plan.validate_integrity()?;
    ensure!(handoff.workflow_sha256 == format!("{:x}", Sha256::digest(WORKFLOW)));
    ensure!(handoff.plan.output_nodes == [sim_types::NodeId::from("7")]);

    let directory = tempfile::tempdir()?;
    let mut root_paths = Vec::new();
    for (namespace, name) in [
        (AssetNamespace::Input, "input"),
        (AssetNamespace::Output, "output"),
        (AssetNamespace::Temporary, "temporary"),
        (AssetNamespace::Model, "model"),
        (AssetNamespace::Plugin, "plugin"),
    ] {
        let root = directory.path().join(name);
        fs::create_dir(&root)?;
        root_paths.push((namespace, root));
    }
    let model_directory = directory.path().join("model");
    for entry in fs::read_dir(handoff.fixture_directory)? {
        let entry = entry?;
        if entry.file_type()?.is_file() {
            fs::copy(entry.path(), model_directory.join(entry.file_name()))?;
        }
    }
    let roots = AssetRoots::new(PROFILE.0.to_string(), root_paths)?;
    let assets = Arc::new(Mutex::new(AssetService::open(roots.clone())?));
    let mut service = ExecutionPresentationService::new(16)?;
    service.initialize_profile(
        PROFILE,
        ExecutionDataSource::Live,
        ExecutionSnapshotStatus::Ready,
    )?;
    let presentation = ExecutionPresentationOwner::ephemeral(service);

    let mut worker = WorkerLaunchConfig::new(
        handoff.worker,
        PROFILE,
        WorkerId(Uuid::from_u128(0x5349_4d00_0000_0000_0000_0000_3738)),
        NATIVE_IMAGE_REGISTRY_VERSION,
        2 * 1024 * 1024 * 1024,
    );
    worker.arguments = vec![
        "--fixture-model-root".to_owned(),
        model_directory.to_string_lossy().into_owned(),
    ];
    worker.working_directory = Some(directory.path().to_path_buf());
    worker.environment = vec![("PATH".to_owned(), String::new())];
    if let Some(phase) = recovery {
        worker.environment.extend([
            (
                "SIM_TEST_RECOVERY_PAUSE_NODE".to_owned(),
                phase.node_id().to_owned(),
            ),
            ("SIM_TEST_RECOVERY_AWAIT_EXIT".to_owned(), "1".to_owned()),
        ]);
    }
    worker.policy.ready_timeout = Duration::from_secs(30);
    let config = NativeExecutionControllerConfig::new(assets, presentation.clone(), worker, true)?
        .with_reduced_fixture_model_resources_for_test();
    let worker_bus = ExecutionEventBus::new(128)?;
    let events = worker_bus.subscribe();
    let projection_bus = ExecutionEventBus::new(128)?;
    let controller = NativeExecutionController::start(config, worker_bus.clone())
        .context("start the private SD15 fixture worker")?;

    let model = cx.update(|cx| -> Result<_> {
        cx.set_global(db::AppDatabase::test_new());
        workspace::AppState::test(cx);
        sim_ui::init_for_profile(PROFILE, cx);
        let model = cx.new(|_| ExecutionUiModel::new_shared(presentation, controller));
        model.update(cx, |model, cx| -> Result<()> {
            model.set_active_profile(PROFILE, cx)?;
            model.register_plan_provider(
                Arc::new(PinnedPlanProvider {
                    plan: handoff.plan,
                    compile_count: AtomicU64::new(0),
                }),
                cx,
            );
            model.attach_profile_event_bus(PROFILE, projection_bus.clone(), cx);
            Ok(())
        })?;
        cx.set_global(GlobalExecutionUiModel(model.clone()));
        Ok(model)
    })?;

    let graph = GraphWorkspaceModel::open(
        "Pinned SD15 workflow",
        "sd15-tiny-v1",
        WorkflowStorageProvider::Draft,
        WORKFLOW.to_vec(),
    )?;
    ensure!(
        !graph.is_read_only(),
        "pinned SD15 workflow opened read-only: {:?}",
        graph.read_only_diagnostic()
    );
    let (item, window) =
        cx.add_window_view(|_, cx| GraphWorkspaceItem::new(graph, WeakEntity::new_invalid(), cx));
    item.update(window, |item, cx| -> Result<()> {
        ensure!(
            item.select_node("7".into(), SelectionMode::Replace, cx),
            "select pinned SD15 output: {:?}",
            item.model().last_error
        );
        Ok(())
    })?;
    window.run_until_parked();
    let execute = window
        .debug_bounds("SIM-EXECUTE-BUTTON")
        .context("SD15 graph should expose its Execute control")?;
    window.simulate_mouse_move(execute.center(), None::<MouseButton>, Default::default());
    window.run_until_parked();
    let execute = window
        .debug_bounds("SIM-EXECUTE-BUTTON")
        .context("SD15 graph should keep Execute visible on hover")?;
    window.simulate_mouse_down(execute.center(), MouseButton::Left, Default::default());
    window.run_until_parked();
    window.simulate_mouse_up(execute.center(), MouseButton::Left, Default::default());
    window.run_until_parked();

    let attempt = item.read_with(window, |item, cx| {
        ensure!(item.model().selected_node_identifiers() == ["7".into()]);
        item.active_execution_presentation_for_test(cx)
            .with_context(|| {
                format!(
                    "GPUI Execute did not queue SD15: {:?}",
                    item.model().last_error
                )
            })
    })?;
    let initial_attempt = attempt.attempt_id;
    let initial_events = await_sd15_terminal(
        &events,
        initial_attempt,
        recovery.map(|phase| (phase, directory.path())),
    )?;
    let terminal_kind = initial_events
        .last()
        .context("no SD15 worker events")?
        .kind
        .clone();
    for event in initial_events {
        projection_bus.publish(event)?;
    }
    window.run_until_parked();
    let initial_state = item
        .read_with(window, |item, cx| {
            item.active_execution_presentation_for_test(cx)
        })
        .context("the graph omitted the terminal SD15 attempt")?;
    ensure!(initial_state.attempt_id == initial_attempt);

    let state = if let Some(phase) = recovery {
        ensure!(
            matches!(
                terminal_kind,
                AttemptEventKind::Interrupted { .. } | AttemptEventKind::RecoveryInterrupted { .. }
            ),
            "SD15 {} fault ended with {:?}",
            phase.name(),
            terminal_kind
        );
        ensure!(
            initial_state.state == AttemptState::Interrupted && initial_state.outputs.is_empty()
        );
        ensure!(
            fs::read_dir(directory.path().join("output"))?
                .next()
                .is_none()
        );
        let retry_events = worker_bus.subscribe();
        let ack = model.update(window, |model, cx| {
            let snapshot = model.shared_service().snapshot(PROFILE)?;
            ensure!(
                snapshot.attempts.len() == 1,
                "SD15 fault started an implicit retry"
            );
            Ok::<_, anyhow::Error>(model.retry(PROFILE, initial_attempt, cx)?)
        })?;
        let ExecutionCommandOutcome::Accepted {
            assigned_attempt_id: Some(retry_id),
        } = ack.outcome
        else {
            anyhow::bail!(
                "SD15 {} retry was rejected: {:?}",
                phase.name(),
                ack.outcome
            );
        };
        ensure!(retry_id != initial_attempt);
        let retry_events = await_sd15_terminal(&retry_events, retry_id, None)?;
        let terminal = retry_events.last().context("no SD15 retry events")?;
        ensure!(
            terminal.kind == AttemptEventKind::Succeeded,
            "SD15 retry ended with {:?}",
            terminal.kind
        );
        for event in retry_events {
            projection_bus.publish(event)?;
        }
        window.run_until_parked();
        let retried = model
            .read_with(window, |model, _| model.attempt(PROFILE, retry_id))?
            .context("GPUI omitted the retried SD15 attempt")?;
        ensure!(retried.attempt_id == retry_id && retried.retry_of == Some(initial_attempt));
        retried
    } else {
        ensure!(
            terminal_kind == AttemptEventKind::Succeeded,
            "SD15 worker ended with {terminal_kind:?}"
        );
        initial_state
    };
    ensure!(state.state == AttemptState::Succeeded);
    let [output] = state.outputs.as_slice() else {
        anyhow::bail!(
            "expected exactly one committed SD15 output, got {:?}",
            state.outputs
        );
    };
    ensure!(output.node_id == sim_types::NodeId::from("7") && output.media_type == "image/png");
    let ExecutionOutputAvailability::Ready {
        reference,
        byte_length,
    } = &output.availability
    else {
        anyhow::bail!(
            "committed SD15 output was not available: {:?}",
            output.availability
        );
    };
    let identity = roots.identity_from_reference(reference)?;
    let output_bytes = fs::read(roots.test_resolve_existing(&identity)?)?;
    let output_sha256 = format!("{:x}", Sha256::digest(&output_bytes));
    ensure!(output_bytes.len() as u64 == *byte_length);
    ensure!(
        output_sha256 == handoff.output_sha256,
        "SD15 output bytes differed from the worker E2E"
    );
    if let Some(phase) = recovery {
        fs::write(
            evidence_directory.join(format!("sd15-{}-retry.png", phase.name())),
            &output_bytes,
        )?;
        let receipt = json!({
            "validation_id": "VAL-RECOVERY-003",
            "scope": "cpu-sd15-gpui-controlled-worker-exit",
            "phase": phase.name(),
            "node_id": phase.node_id(),
            "workflow_sha256": handoff.workflow_sha256,
            "output_sha256": output_sha256,
            "interrupted_attempt_id": initial_attempt,
            "retry_attempt_id": state.attempt_id,
            "cases": {
                "worker_phase_confirmed_over_ipc": true,
                "graph_projects_interruption_without_output": true,
                "explicit_retry_commits_exact_png": true,
            },
        });
        fs::write(
            evidence_directory.join(format!("val-recovery-003-gpui-{}.json", phase.name())),
            serde_json::to_vec_pretty(&receipt)?,
        )?;
        return Ok(());
    }
    fs::write(
        evidence_directory.join("sd15-gpui-output.png"),
        &output_bytes,
    )?;
    let receipt = json!({
        "validation_id": "VAL-NATIVE-E2E-002",
        "scope": "native-sd15-tiny-gpui-and-private-worker",
        "workflow_sha256": handoff.workflow_sha256,
        "output_sha256": output_sha256,
        "cases": {
            "execute_pointer_queues_pinned_plan": true,
            "graph_projects_real_worker_success": true,
            "committed_png_matches_exact_worker_output": true,
        },
    });
    fs::write(
        evidence_directory.join("val-native-e2e-002-gpui.json"),
        serde_json::to_vec_pretty(&receipt)?,
    )?;
    Ok(())
}

fn await_sd15_terminal(
    events: &smol::channel::Receiver<AttemptEvent>,
    attempt_id: AttemptId,
    recovery: Option<(Sd15RecoveryPhase, &Path)>,
) -> Result<Vec<AttemptEvent>> {
    // The private worker runs outside GPUI's simulated clock.
    std::thread::scope(|scope| -> Result<_> {
        let (sender, receiver) = std::sync::mpsc::channel();
        let reader = scope.spawn(move || {
            let collect_events = || -> Result<Vec<_>> {
                let mut collected = Vec::new();
                let mut exit_requested = false;
                loop {
                    let event = events.recv_blocking()?;
                    if event.attempt_id != attempt_id {
                        continue;
                    }
                    if let Some((phase, directory)) = recovery
                        && !exit_requested
                        && matches!(event.kind, AttemptEventKind::Progress { .. })
                        && event
                            .node_id
                            .as_ref()
                            .is_some_and(|node| node.0 == phase.node_id())
                    {
                        fs::File::create_new(directory.join("recovery-exit"))?;
                        exit_requested = true;
                    }
                    let terminal = matches!(
                        event.kind,
                        AttemptEventKind::Succeeded
                            | AttemptEventKind::Failed { .. }
                            | AttemptEventKind::Cancelled
                            | AttemptEventKind::Interrupted { .. }
                            | AttemptEventKind::RecoveryInterrupted { .. }
                    );
                    collected.push(event);
                    if terminal {
                        ensure!(
                            recovery.is_none() || exit_requested,
                            "SD15 recovery boundary was not reached"
                        );
                        return Ok(collected);
                    }
                }
            };
            sender.send(collect_events())
        });
        let result = receiver.recv_timeout(Duration::from_secs(600));
        events.close();
        reader
            .join()
            .map_err(|_| anyhow::anyhow!("SD15 worker event reader panicked"))??;
        result.with_context(|| format!("waiting for terminal SD15 attempt {attempt_id:?}"))?
    })
}
