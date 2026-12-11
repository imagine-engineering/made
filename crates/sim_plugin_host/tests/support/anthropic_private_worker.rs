use super::*;
use clock::{RealSystemClock, SystemClock};
use extension_host::{ComponentLifecycleAdapter, ComponentRuntime, InstalledComponent};
use serde_json::{Value, json};
use sim_nodes::{
    NativeNodeComputeSession, NativeNodeServiceIdentity, NativeNodeServices, NativeStoredPayload,
};
use sim_plugin_host::{
    ComponentExecutionBoundary, ComponentHost, ComponentHostError,
    ComponentHostProviderInvocationAuthority, ComponentHostRouter, PrivateWorkerPluginExecutor,
    prepare_native_provider_invocation, private_worker_provider_v2_actuator_route,
};
use sim_runtime::{
    AttemptEventKind, CredentialPresenceActuator, CredentialScope, ExecutionCommandOutcome,
    ExecutionControlCommand, ExecutionControlCommandKind, ExecutionController, ExecutionDataSource,
    ExecutionEventBus, ExecutionPresentationOwner, ExecutionPresentationService,
    ExecutionSnapshotStatus, NativeExecutionController, NativeExecutionControllerConfig,
    NativeExecutionRegistryBundle, NativeHandleStoreGeneration, NativeProviderExecutionIdentity,
    NativeProviderWorkerV2ActuatorRoute, NodeContext, PluginCapabilityBroker, PluginRngPolicy,
    PluginServiceActuatorError, PluginServiceOperationContext, ProfileId,
    ProviderCostAcceptanceIssuer, ProviderCostApprovalAuthority, ProviderCostNonce,
    ProviderEndpoint, ProviderMode, ProviderPolicy, ProviderRequestActuator,
    ProviderResultReceiptIssuer, ProviderRuntimeReceiptIssuerV2, RuntimeSupervisorError,
    SecretValue, WorkerLaunchConfig, open_native_profile_asset_service, supervisor_test_delay,
};
use sim_tensor::{
    CpuWorkspaceAuthority, ImageTensor, NativeTensorPayload, NativeTensorRole, RngAlgorithm,
    RngProfileVersion,
};
use sim_types::{
    ApiPrompt, AttemptId, NodeId, PromptId, PromptNode, PromptSubmission, RequestId, WorkerId,
};
use std::time::{Duration, Instant};

const CALL_TIMEOUT: Duration = Duration::from_secs(30);
const EXIT_DELAY: Duration = Duration::from_secs(5);

struct ScriptedProvider;

impl ProviderRequestActuator for ScriptedProvider {
    fn execute(
        &self,
        _request: &sim_runtime::AuthorizedProviderRequest,
        _secret: Option<&SecretValue>,
        _body: &[u8],
        _context: &PluginServiceOperationContext<'_>,
    ) -> Result<Vec<u8>, PluginServiceActuatorError> {
        Err(PluginServiceActuatorError::new(
            "provider requests must use the scripted private-worker actuator",
        ))
    }
}

impl CredentialPresenceActuator for ScriptedProvider {
    fn is_present(
        &self,
        _request: &sim_runtime::AuthorizedCredentialPresenceRequest,
        _context: &PluginServiceOperationContext<'_>,
    ) -> Result<bool, PluginServiceActuatorError> {
        Ok(true)
    }

    fn read_for_provider(
        &self,
        _request: &sim_runtime::AuthorizedCredentialPresenceRequest,
        _context: &PluginServiceOperationContext<'_>,
    ) -> Result<Option<SecretValue>, PluginServiceActuatorError> {
        Ok(Some(SecretValue::new(b"host-fixture-auth-token".to_vec())))
    }
}

#[test]
#[ignore = "requires the built private worker fixture and isolated scratch directory"]
fn compiled_anthropic_guest_recovers_after_private_worker_exit() -> Result<(), Box<dyn Error>> {
    run_anthropic_private_worker(AnthropicScenario::TextRecovery)
}

#[test]
#[ignore = "requires the built private worker fixture and isolated scratch directory"]
fn native_claude_image_crosses_the_private_worker_as_typed_input() -> Result<(), Box<dyn Error>> {
    run_anthropic_private_worker(AnthropicScenario::NativeImage)
}

#[test]
#[ignore = "requires the built private worker fixture and isolated scratch directory"]
fn native_provider_graph_reports_canonical_authority_denial() -> Result<(), Box<dyn Error>> {
    run_anthropic_private_worker(AnthropicScenario::GraphDenial)
}

#[test]
#[ignore = "requires the built private worker fixture and isolated scratch directory"]
fn native_provider_graph_keeps_v2_unavailable_without_a_graph_actuator()
-> Result<(), Box<dyn Error>> {
    run_anthropic_private_worker(AnthropicScenario::GraphUnavailable)
}

#[derive(Default)]
struct DenyProviderInvocation {
    observed: std::sync::Mutex<Vec<(NodeId, String)>>,
}

impl sim_runtime::NativeProviderInvocationAuthority for DenyProviderInvocation {
    fn begin(
        &self,
        scope: sim_runtime::NativeProviderInvocationScope,
    ) -> Result<sim_runtime::PluginCapabilityInvocation, sim_runtime::PluginServiceError> {
        let mut observed = self
            .observed
            .lock()
            .map_err(|_| sim_runtime::PluginServiceError::ProviderPolicyDenied)?;
        let provider_class_type = scope.provider_class_type().to_owned();
        observed.push((scope.node_id, provider_class_type));
        Err(sim_runtime::PluginServiceError::ProviderPolicyDenied)
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum AnthropicScenario {
    TextRecovery,
    NativeImage,
    GraphDenial,
    GraphUnavailable,
}

fn run_anthropic_private_worker(scenario: AnthropicScenario) -> Result<(), Box<dyn Error>> {
    let native_image = scenario == AnthropicScenario::NativeImage;
    let graph_denial = scenario == AnthropicScenario::GraphDenial;
    let graph = graph_denial || scenario == AnthropicScenario::GraphUnavailable;
    smol::block_on(async {
        let (descriptor, fixture) = discover_fixtures()?
            .into_iter()
            .find(|(_, fixture)| fixture.namespace == "zed.sim.provider.anthropic")
            .ok_or("compiled Anthropic fixture is missing")?;
        let invocation = fixture
            .invocations
            .iter()
            .find(|invocation| {
                invocation
                    .inputs
                    .iter()
                    .any(|input| !input.media.is_empty())
                    == native_image
            })
            .ok_or("the requested Anthropic scenario is missing")?;
        let component = fs::read(resolve_fixture_path(&descriptor, &fixture.component)?)?;
        let manifest = signed_manifest(encode_hex(&Sha256::digest(&component)), &fixture)?;
        let endpoint = invocation
            .script
            .iter()
            .find_map(|step| match step {
                ScriptFixture::Start { endpoint, .. } => Some(endpoint.clone()),
                _ => None,
            })
            .ok_or("the Anthropic scenario has no start request")?;
        let worker = PathBuf::from(
            env::var_os("SIM_PROVIDER_PROCESS_WORKER")
                .ok_or("SIM_PROVIDER_PROCESS_WORKER must point to sim_plugin_worker_fixture")?,
        );
        let controller_worker =
            PathBuf::from(env::var_os("SIM_PROVIDER_CONTROLLER_WORKER").ok_or(
                "SIM_PROVIDER_CONTROLLER_WORKER must point to sim_native_image_worker_fixture",
            )?);
        let scratch_dir = PathBuf::from(
            env::var_os("SIM_PROVIDER_PROCESS_SCRATCH")
                .ok_or("SIM_PROVIDER_PROCESS_SCRATCH must point to an isolated test directory")?,
        );
        fs::create_dir(&scratch_dir)?;
        let marker = scratch_dir.join("worker-exit-once");
        let profile_id = ProfileId(Uuid::from_u128(0x4350_0001));
        let profile = profile_id.0.to_string();
        let provider_policy = ProviderPolicy::new(
            &profile,
            ProviderMode::Enabled,
            [ProviderEndpoint::new(&fixture.namespace, &endpoint)?],
            fixture
                .present_secrets
                .iter()
                .flatten()
                .map(|identifier| {
                    Ok(CredentialScope::new(
                        &profile,
                        &fixture.namespace,
                        &fixture.namespace,
                        SecretId::new(identifier)?,
                    )?)
                })
                .collect::<Result<Vec<_>, Box<dyn Error>>>()?,
        )?;
        let clock = Arc::new(RealSystemClock);
        let started = clock.utc_now();
        let cost_issuer = Arc::new(ProviderCostAcceptanceIssuer::generate(started)?);
        let cost_authority = Arc::new(ProviderCostApprovalAuthority::new(
            cost_issuer.clone(),
            clock.clone(),
        ));
        let provider = Arc::new(ScriptedProvider);
        let assets = open_native_profile_asset_service(&profile, &scratch_dir, &[])?;
        fs::write(
            scratch_dir.join("input/fixture.png"),
            sim_media::encode_png_frame(
                &[0.25, 0.5, 0.75],
                1,
                1,
                1,
                3,
                0,
                &BTreeMap::new(),
                sim_media::PngLimits::default(),
            )?,
        )?;
        let broker = PluginCapabilityBroker::new(
            assets.clone(),
            sim_model::ModelStore::new(sim_model::ParserLimits::default())?,
            provider_policy.clone(),
            provider.clone(),
            provider,
            clock,
            PluginRngPolicy::new(RngProfileVersion::V2, RngAlgorithm::Philox4x32_10, 435),
        );
        let mut launch = WorkerLaunchConfig::new(
            worker,
            profile_id,
            WorkerId(Uuid::from_u128(0x4350_0002)),
            "anthropic-private-worker-fixture",
            2 * 1024 * 1024 * 1024,
        );
        if scenario == AnthropicScenario::TextRecovery {
            launch.arguments = vec![
                "--exit-after-ms-once".to_owned(),
                EXIT_DELAY.as_millis().to_string(),
                "--exit-marker".to_owned(),
                marker
                    .to_str()
                    .ok_or("worker exit marker path is not UTF-8")?
                    .to_owned(),
            ];
        }
        let receipt_issuer = Arc::new(ProviderResultReceiptIssuer::generate(started)?);
        let executor = PrivateWorkerPluginExecutor::new_with_provider_authorities(
            launch,
            broker.clone(),
            profile.as_str(),
            receipt_issuer.clone(),
            CALL_TIMEOUT,
            cost_authority.clone(),
        )?;
        let (actuator, route_receiver) = private_worker_provider_v2_actuator_route();
        executor.attach_provider_v2_actuator(actuator)?;
        let host = ComponentHost::new(
            ComponentRuntime::no_wasi()?,
            trust_policy()?,
            permission_policy_for_profile(&manifest.manifest, &profile)?,
            ComponentExecutionBoundary::private_worker(executor.clone()),
            ComponentLimits {
                epoch_deadline_ticks: 50,
                ..ComponentLimits::default()
            },
            sim_runtime::generated_native_node_registry_projection(None)?,
        )?;
        let extension = "anthropic-process-fixture";
        let router = ComponentHostRouter::new(host.clone());
        router
            .synchronize(vec![InstalledComponent::checked(
                Arc::from(extension),
                Arc::from("1.0.0"),
                serde_json::to_vec(&manifest)?.into(),
                component.into(),
            )?])
            .await
            .map_err(|error| format!("Anthropic component synchronization failed: {error}"))?;
        let plugin = host.installed_plugin(extension)?;
        let bundle = router.active_execution_registry_bundle()?;
        let denial_authority = Arc::new(DenyProviderInvocation::default());
        let provider_authority: Arc<dyn sim_runtime::NativeProviderInvocationAuthority> =
            if graph_denial {
                denial_authority.clone()
            } else {
                Arc::new(
                    ComponentHostProviderInvocationAuthority::new(
                        host.clone(),
                        broker,
                        &profile,
                        receipt_issuer,
                        CALL_TIMEOUT,
                    )?
                    .with_cost_authority(cost_authority.clone()),
                )
            };
        let mut contexts = Vec::new();
        let crash_cases: &[bool] = if native_image || graph {
            &[false]
        } else {
            &[true, false]
        };
        for &crash_worker in crash_cases {
            let mut presentation = ExecutionPresentationService::new(64)?;
            presentation.initialize_profile(
                profile_id,
                ExecutionDataSource::Live,
                ExecutionSnapshotStatus::Ready,
            )?;
            let presentation = ExecutionPresentationOwner::ephemeral(presentation);
            let event_bus = ExecutionEventBus::new(64)?;
            let events = event_bus.subscribe();
            let worker = WorkerLaunchConfig::new(
                controller_worker.clone(),
                profile_id,
                WorkerId(Uuid::new_v4()),
                sim_runtime::NATIVE_IMAGE_REGISTRY_VERSION,
                2 * 1024 * 1024 * 1024,
            )
            .with_registry_deployment(bundle.worker_deployment().clone());
            let config = NativeExecutionControllerConfig::new(
                assets.clone(),
                presentation.clone(),
                worker,
                false,
            )?
            .with_provider_registry(
                bundle
                    .provider_registry()
                    .cloned()
                    .ok_or("provider registry pin is absent")?,
            )?
            .with_provider_invocation_authority(provider_authority.clone());
            let (controller, bridge) =
                NativeExecutionController::start_with_provider_worker_bridge(config, event_bus)?
                    .into_parts();
            executor.attach_provider_worker_bridge(bridge)?;
            let prompt_id = PromptId(Uuid::new_v4());
            let plan = provider_plan(&bundle, invocation, prompt_id, !graph)?;
            let plan_digest = plan
                .provider_execution
                .as_ref()
                .ok_or("compiled provider identity is absent")?
                .compiled_plan_sha256()
                .to_owned();
            let acknowledgment = presentation
                .dispatch_durable(
                    ExecutionControlCommand {
                        request_id: RequestId(Uuid::new_v4()),
                        profile_id,
                        expected_revision: None,
                        kind: ExecutionControlCommandKind::Queue {
                            plan,
                            priority: 0,
                            front: false,
                        },
                    },
                    controller.as_ref(),
                )
                .await?;
            let ExecutionCommandOutcome::Accepted {
                assigned_attempt_id: Some(attempt_id),
            } = acknowledgment.outcome
            else {
                return Err(format!(
                    "Anthropic attempt was not assigned: {:?}",
                    acknowledgment.outcome
                )
                .into());
            };
            smol::future::race(
                async {
                    loop {
                        let event = events.recv().await?;
                        if event.attempt_id == attempt_id
                            && matches!(event.kind, AttemptEventKind::Started)
                        {
                            return Ok::<(), Box<dyn Error>>(());
                        }
                    }
                },
                async {
                    supervisor_test_delay(CALL_TIMEOUT).await;
                    Err("timed out waiting for the Anthropic attempt".into())
                },
            )
            .await?;
            if graph {
                let failure = smol::future::race(
                    async {
                        loop {
                            let event = events.recv().await?;
                            if event.attempt_id != attempt_id {
                                continue;
                            }
                            match event.kind {
                                AttemptEventKind::Failed { failure } => {
                                    return Ok::<_, Box<dyn Error>>(failure);
                                }
                                AttemptEventKind::Succeeded => {
                                    return Err("unavailable provider graph succeeded".into());
                                }
                                _ => {}
                            }
                        }
                    },
                    async {
                        supervisor_test_delay(CALL_TIMEOUT).await;
                        Err("timed out waiting for the unavailable provider graph".into())
                    },
                )
                .await?;
                controller
                    .shutdown()
                    .map_err(|error| format!("Anthropic controller shutdown failed: {error:?}"))?;
                let expected = if graph_denial {
                    assert_eq!(
                        denial_authority
                            .observed
                            .lock()
                            .map_err(|_| "provider identity observation was poisoned")?
                            .as_slice(),
                        &[(NodeId::from("provider"), invocation.node_id.clone())]
                    );
                    "NetworkProvider capability denied for `native provider session`"
                } else {
                    "provider invocation is unavailable for this component"
                };
                assert!(failure.message.contains(expected), "{failure:?}");
                assert!(route_receiver.try_recv().is_err());
                assert_eq!(fs::read_dir(scratch_dir.join("output"))?.count(), 0);
                return Ok(());
            }
            let (context, handles) = node_context(prompt_id, attempt_id, &plan_digest)?;
            let node = manifest
                .manifest
                .nodes
                .iter()
                .find(|node| node.id == invocation.node_id)
                .ok_or("the signed Claude node is missing")?;
            let (inputs, input_abi, scripted) = if native_image {
                let registry = sim_runtime::generated_native_node_registry_projection(None)?;
                let descriptor = registry
                    .descriptor(&node.id)
                    .ok_or("the native Claude descriptor is missing")?;
                let compute = context.compute_session()?;
                let execution = compute.execution_context(&context)?;
                let image = ImageTensor::from_f32(
                    compute.backend(),
                    &execution,
                    1,
                    1,
                    1,
                    4,
                    &CLAUDE_NATIVE_IMAGE_PIXELS,
                )?;
                let expected_png = context
                    .prepare_provider_image_png(&image, 0, Some(1_568 * 1_568))
                    .map_err(|failure| format!("Claude fixture PNG preparation: {failure:?}"))?;
                let handle = context.handle_store().publish(
                    NativeStoredPayload::Tensor(Arc::new(NativeTensorPayload::from_image(
                        NativeTensorRole::Image,
                        image,
                    )?)),
                    &context.cancellation,
                )?;
                let prepared = prepare_native_provider_invocation(
                    node,
                    descriptor,
                    native_claude_inputs(&invocation.inputs, descriptor, &handle)?,
                    &profile,
                    &context,
                )
                .await
                .map_err(|failure| format!("typed Claude image input preparation: {failure:?}"))?;
                let input_abi = encoded_provider_inputs(&prepared.request);
                (
                    prepared.inputs,
                    input_abi,
                    script_with_native_png(invocation.script.clone(), &expected_png),
                )
            } else {
                let (inputs, input_abi) = invocation_inputs(&fixture, invocation, None)?;
                (inputs, input_abi, invocation.script.clone())
            };
            let route = route_receiver.clone();
            let policy = provider_policy.clone();
            let issuer = cost_issuer.clone();
            let actuator = smol::spawn(async move {
                let route = smol::future::race(
                    async { route.recv().await.map_err(|error| error.into()) },
                    async {
                        supervisor_test_delay(CALL_TIMEOUT).await;
                        Err::<_, Box<dyn Error + Send + Sync>>(
                            "private worker did not open the Anthropic actuator route".into(),
                        )
                    },
                )
                .await?;
                drive_anthropic(route, &policy, &issuer, &scripted, &input_abi, crash_worker).await
            });
            assert_eq!(handles.len(), usize::from(native_image));
            let response = host
                .execute_provider_v2_worker(&plugin, &invocation.node_id, inputs, context)
                .await;
            let actuator_result = actuator.await;
            controller
                .accept(
                    &ExecutionControlCommand {
                        request_id: RequestId(Uuid::new_v4()),
                        profile_id,
                        expected_revision: None,
                        kind: ExecutionControlCommandKind::Cancel {
                            attempt_id,
                            reason: "Anthropic private worker fixture finished".to_owned(),
                        },
                    },
                    None,
                )
                .map_err(|error| format!("Anthropic attempt cancellation failed: {error:?}"))?;
            controller
                .shutdown()
                .map_err(|error| format!("Anthropic controller shutdown failed: {error:?}"))?;
            contexts.push(actuator_result.map_err(|error| {
                format!("Anthropic actuator failed with crash_worker={crash_worker}: {error}; worker execution: {response:?}")
            })?);
            assert_eq!(
                handles.len(),
                0,
                "provider invocation retained a native handle after the attempt"
            );
            if crash_worker {
                let failure = response.expect_err("worker loss published a response");
                assert!(matches!(failure, ComponentHostError::ExecutionBoundary(_)));
                assert!(
                    marker.try_exists()?,
                    "worker never armed the one-time fault"
                );
            } else {
                let response = response?;
                assert_eq!(
                    response.class_type(),
                    "zed:sim-provider-invocation-result@2"
                );
                let [output] = response.ports() else {
                    return Err("expected exactly one Anthropic output port".into());
                };
                let [expected] = invocation.outputs.as_slice() else {
                    return Err("expected exactly one Anthropic fixture output".into());
                };
                let [value] = output.values() else {
                    return Err("expected exactly one Anthropic output value".into());
                };
                let registry = TypeRegistry::built_in()?;
                let expected_value =
                    fixture_value(&registry, &expected.source_type, &expected.value)?;
                assert!(output.present());
                assert_eq!(output.port_id(), expected.port_id);
                assert_eq!(value.type_id(), "sim:string@1");
                assert_eq!(value.family(), ValueFamily::Scalar);
                assert_eq!(
                    PluginValue::from_abi_bytes(value.abi_bytes(), &registry)?,
                    expected_value,
                );
            }
        }
        if native_image {
            assert_eq!(contexts.len(), 1);
            return Ok(());
        }
        let [crashed, restarted] = contexts.as_slice() else {
            return Err("expected both worker invocations".into());
        };
        assert_ne!(crashed.session_id, restarted.session_id);
        Ok(())
    })
}

fn provider_plan(
    bundle: &NativeExecutionRegistryBundle,
    invocation: &InvocationFixture,
    prompt_id: PromptId,
    delay_worker: bool,
) -> Result<sim_runtime::CompiledPlan, Box<dyn Error>> {
    let inputs = invocation
        .inputs
        .iter()
        .filter(|input| input.media.is_empty())
        .map(|input| {
            let value = match input.values.as_slice() {
                [ValueFixture::String { value }] => json!(value),
                [ValueFixture::Integer { value }] => json!(value),
                [ValueFixture::Float { value }] => json!(value),
                _ => return Err(format!("unsupported text scenario input {}", input.port_id)),
            };
            let port = match input.port_id.as_str() {
                "temperature" | "max_tokens" | "reasoning_effort" => {
                    format!("model.{}", input.port_id)
                }
                port => port.to_owned(),
            };
            Ok::<_, String>((port, value))
        })
        .collect::<Result<BTreeMap<String, Value>, _>>()?;
    Ok(bundle.compile(PromptSubmission {
        prompt: ApiPrompt(BTreeMap::from([
            (
                NodeId::from("provider"),
                PromptNode {
                    class_type: invocation.node_id.clone(),
                    inputs,
                    unknown: BTreeMap::new(),
                },
            ),
            (
                NodeId::from("load"),
                PromptNode {
                    class_type: "LoadImage".to_owned(),
                    inputs: BTreeMap::from([("image".to_owned(), json!("fixture.png"))]),
                    unknown: BTreeMap::new(),
                },
            ),
            (
                NodeId::from("save"),
                PromptNode {
                    class_type: "SaveImage".to_owned(),
                    inputs: BTreeMap::from([
                        ("images".to_owned(), json!(["load", 0])),
                        ("filename_prefix".to_owned(), json!(["provider", 0])),
                    ]),
                    unknown: BTreeMap::new(),
                },
            ),
        ])),
        prompt_id: Some(prompt_id),
        client_id: None,
        number: None,
        extra_data: if delay_worker {
            BTreeMap::from([("zed_native_delay_millis".to_owned(), json!(25_000))])
        } else {
            BTreeMap::new()
        },
        unknown: BTreeMap::new(),
    })?)
}

fn node_context(
    prompt_id: PromptId,
    attempt_id: AttemptId,
    plan_digest: &str,
) -> Result<(NodeContext, NativeHandleStoreGeneration), Box<dyn Error>> {
    let execution_node_id = NodeId::from("provider");
    let handles = NativeHandleStoreGeneration::new()?;
    let memory_limit = 64 * 1024 * 1024;
    let (backend, authority) = CpuWorkspaceAuthority::create_backend(memory_limit)?;
    let scratch = authority.authorize_workspace(memory_limit)?;
    let compute = NativeNodeComputeSession::checked(
        NativeNodeServiceIdentity::checked(Uuid::new_v4(), attempt_id, execution_node_id.clone())?,
        Arc::new(backend),
        StreamId::DEFAULT,
        &scratch,
    )?;
    let services = NativeNodeServices::checked(None, None, Some(compute))?
        .with_provider_execution(NativeProviderExecutionIdentity::checked(plan_digest)?);
    let context = NodeContext::new_with_services(
        prompt_id,
        attempt_id,
        execution_node_id,
        CancellationToken::default(),
        scratch,
        handles.handle_store_for_attempt(attempt_id),
        services,
    )?;
    Ok((context, handles))
}

async fn drive_anthropic(
    mut route: NativeProviderWorkerV2ActuatorRoute,
    policy: &ProviderPolicy,
    cost_issuer: &ProviderCostAcceptanceIssuer,
    script: &[ScriptFixture],
    input_abi: &[(String, usize, Vec<u8>)],
    crash_worker: bool,
) -> Result<WorkerProviderInvocationContext, Box<dyn Error + Send + Sync>> {
    let start = route.receive_call(CALL_TIMEOUT).await?;
    let WorkerProviderStreamRequest::StartRequest { context, .. } = start.request() else {
        return Err("Anthropic guest did not start the request".into());
    };
    let context = context.clone();
    let (start_step, remainder) = script.split_first().ok_or("empty Anthropic script")?;
    let (expected, _) =
        scripted_exchange(start_step, &context, input_abi).map_err(|error| error.to_string())?;
    assert_eq!(start.request(), &expected);
    route.respond_start(start, policy)?;

    if crash_worker {
        let call = route.receive_call(CALL_TIMEOUT).await?;
        let body_step = remainder.first().ok_or("missing Anthropic request body")?;
        let (expected, _) =
            scripted_exchange(body_step, &context, input_abi).map_err(|error| error.to_string())?;
        assert!(matches!(
            expected,
            WorkerProviderStreamRequest::WriteRequestChunk(_)
        ));
        assert_eq!(call.request(), &expected);
        supervisor_test_delay(EXIT_DELAY + Duration::from_millis(500)).await;
        if route.respond_call(call, None).is_ok() {
            let result = route.receive_call(CALL_TIMEOUT).await.map(drop);
            assert!(
                matches!(&result, Err(RuntimeSupervisorError::Protocol(message))
                    if message == "provider-v2 actuator call route closed"),
                "Anthropic call route survived the worker fault: {result:?}",
            );
        }
        let result = route.receive_proposal(CALL_TIMEOUT).await.map(drop);
        assert!(
            matches!(&result, Err(RuntimeSupervisorError::Protocol(message))
                if message == "provider-v2 actuator proposal route closed"),
            "Anthropic proposal route survived the worker fault: {result:?}",
        );
        return Ok(context);
    }

    let receipt_origin = Instant::now();
    let receipt_issuer = ProviderRuntimeReceiptIssuerV2::from_seed(*KEY, receipt_origin)?;
    let receipt_verifier = receipt_issuer.verifier()?;
    let mut prepared = false;
    for step in remainder {
        let call = route.receive_call(CALL_TIMEOUT).await?;
        let (expected, response) =
            scripted_exchange(step, &context, input_abi).map_err(|error| error.to_string())?;
        assert_eq!(call.request(), &expected);
        match response {
            WorkerProviderStreamResponse::Cost(Ok(_)) => {
                let issued_at = Instant::now();
                route.respond_cost(
                    call,
                    cost_issuer,
                    issued_at,
                    issued_at + CALL_TIMEOUT,
                    ProviderCostNonce::new([0x66; 32])?,
                )?;
            }
            WorkerProviderStreamResponse::UploadCompletion(Ok(completion)) => {
                route.respond_upload_completion(call, completion.download_url)?;
            }
            WorkerProviderStreamResponse::Stream(Ok(_))
                if matches!(expected, WorkerProviderStreamRequest::RetryRequest(_)) =>
            {
                route.respond_call(call, None)?;
                prepared = false;
            }
            WorkerProviderStreamResponse::Wait(Ok(frame)) => {
                if !prepared {
                    route.prepare_actuation()?;
                    prepared = true;
                }
                route.respond_call(call, Some(frame))?;
            }
            _ => route.respond_call(call, None)?,
        }
    }
    let issued_at = Instant::now();
    route.finish(
        &receipt_issuer,
        &receipt_verifier,
        issued_at,
        issued_at + CALL_TIMEOUT,
        [0x67; 32],
        issued_at,
    )?;
    let proposal = route.receive_proposal(CALL_TIMEOUT).await?;
    route.finalize_proposal(proposal, TypeRegistry::built_in()?)?;
    Ok(context)
}
