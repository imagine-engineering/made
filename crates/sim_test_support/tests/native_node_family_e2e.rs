use serde::Deserialize;
use serde_json::{Value, json};
use sha2::{Digest, Sha256};
use sim_media::{
    NativeAudioPayload, NativeMediaTextRenderer, PILLOW_DEFAULT_FONT_SHA256, PngLimits, TextRun,
    encode_png_frame, zero_padded_numeric_tag,
};
use sim_model::model_family::{NativeModelRecipeSourceForm, auraflow_recipe_fixture_state_schema};
use sim_model::{
    BackgroundRemovalFixtureMutation, DepthAnything3FixtureMutation, DepthAnything3FixtureProfile,
    MogeFixtureMutation, MogeFixtureProfile, NATIVE_UPSCALE_ADMITTED_ARCHITECTURE_COUNT,
    NATIVE_UPSCALE_ARCHITECTURE_COUNT, NATIVE_UPSCALE_CONTRACT_SHA256,
    NativeBackgroundRemovalError, NativeBackgroundRemovalResource, NativeDepthAnything3Invocation,
    NativeDepthAnything3ReferenceStrategy, NativeDepthAnything3ResizeMethod,
    NativeDepthAnything3Resource, NativeFrameInterpolationModel, NativeLatentUpscaleCheckpoint,
    NativeLatentUpscaleModelResource, NativeModelPayload, NativeModelPayloadError,
    NativeModelResourceIdentity, NativeModelResourceRole, NativeMogeInvocation, NativeMogeResource,
    NativeSdPoseHeatmapHead, NativeSdPoseModel, NativeSdPoseSd2Denoiser,
    NativeUpscaleContractError, NativeUpscaleModelError, NativeUpscaleModelResource,
    NativeUpscaleStateDictionaryLayout, NativeUpscaleUnavailableReason,
    SdPoseHeatmapHeadConfiguration, SdPoseSd2Configuration, VaeBoundaryKind, VaeKernelProfile,
    VaeLoaderConfiguration, compiled_native_upscale_contract,
    conditioning::{
        ConditioningControlBinding, ConditioningEntry, ConditioningEntryOptions,
        ConditioningIdentity, ConditioningMetadataKey, ConditioningMetadataMap,
        ConditioningMetadataValue, ConditioningSet, ConditioningValue,
    },
    deterministic_reduced_depth_anything_3_checkpoint, deterministic_reduced_moge_checkpoint,
    deterministic_reduced_test_checkpoint,
    generated_native_diffusion::{sd15_latent_format_identity, sd15_model_family_identity},
    mutate_reduced_depth_anything_3_checkpoint, mutate_reduced_moge_checkpoint,
    raft_large_exact_native, reduced_depth_anything_3_checkpoint_parity_for_fixture,
    sdpose_heatmap_head_weight_manifest, sdpose_sd2_weight_manifest,
    select_reduced_depth_anything_3_reference_for_fixture,
};
use sim_nodes::{
    NativeModelResourceRequest, NativePreparedEffectKind, NativeStoredModelPayload,
    NativeStructuredValue, built_in_source_schema,
};
use sim_runtime::{
    AttemptState, CompiledNode, CompiledPlan, InputBinding, NATIVE_IMAGE_REGISTRY_VERSION,
    NativeDiffusionProvider, NativeHandleKind, NativeHandleStoreError, NativeHandleStoreGeneration,
    NativeHandleType, NativeImageExecutor, NativeImageWorkerEvent, NativeImageWorkerPlan,
    NativeInputDescriptor, NativeModelSourceWorkerBinding, NativeNodeDescriptor, NativeNodeFailure,
    NativeNodeFailureKind, NativeNodeOutcome, NativeOpaqueHandle, NativePortCardinality,
    NativePreparedEffectRequest, NativePrimitive, NativePrimitiveType, NativeStoredPayload,
    NativeTypeUnion, NativeValue, NativeValueType, PersistedNativeAudioEvidence,
    PersistedNativeModelResourceEvidence, ProviderTransportResponse, RuntimeSupervisor,
    SupervisorPolicy, WorkerHealth, WorkerLaunchConfig, compile_generated_native_prompt,
    compile_native_diffusion_workflow, execute_reduced_fixture_native_model_resource_for_test,
    generated_native_frontend_descriptors, generated_native_node_registry_projection,
    graph_to_prompt, load_reduced_fixture_native_model_resource_for_test,
    native_image_registry_projection, task407_custom_sampler_inputs_fixture_descriptor_for_test,
    task410_audio_fixture_descriptor_for_test,
};
use sim_tensor::{
    CancellationToken, CpuBackend, CpuWorkspaceAuthority, DType, DeviceId, ExecutionContext,
    ImageTensor, NativeTensorPayload, NativeTensorRole, RetryRngPolicy, RngStreamAddress, StreamId,
    Tensor, TensorBackend,
    generated_elementwise_or_runtime_operation_21::exp_with_context_exact_native,
    generated_neural_network_functional_01::pixel_shuffle_tensor_with_context_exact_native,
    generated_sim_operator_indirection_01::{
        tensor_from_f32_with_context_exact_native, tensor_to_f32_with_context_exact_native,
    },
    generated_spatial_functional_kernel_01::{
        InterpolateConfiguration, InterpolateMode, bislerp_tensor_with_context_exact_native,
        interpolate_tensor_with_context_exact_native,
        pixel_shuffle_nd_tensor_with_context_exact_native,
    },
};
use sim_test_support::NativeDiffusionFixture;
use sim_types::{
    AttemptId, NodeId, ProfileId, PromptId, WorkerId, WorkerMessage, WorkerModelSourceArtifact,
    WorkerModelSourceArtifactChunk, WorkerModelSourceChunk, WorkerModelSourceClosed,
    WorkerModelSourceError, WorkerModelSourceFormat, WorkerModelSourceManifest,
    WorkerModelSourceNestedStateDisposition, WorkerModelSourceOpened, WorkerModelSourceOperation,
    WorkerModelSourceParserLimits, WorkerModelSourceResponse, WorkerModelSourceTensor,
    WorkerSha256Digest,
};
use std::{
    collections::{BTreeMap, BTreeSet},
    error::Error,
    fs,
    sync::Arc,
    time::{Duration, Instant},
};
use uuid::Uuid;

const PROFILE_ID: ProfileId = ProfileId(Uuid::from_u128(0x3670));
const WORKFLOW_FIXTURE: &[u8] = include_bytes!("../fixtures/native_image/workflow.json");
const SDPOSE_FIXTURE_ARTIFACT: &str =
    "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa";
const UPSCALE_MODEL_RESOURCE_FIXTURE: &str =
    include_str!("../fixtures/models/upscale-model-resource-foundation/contract.json");
const BACKGROUND_REMOVAL_RESOURCE_FIXTURE: &str =
    include_str!("../fixtures/models/background-removal-resource-foundation/manifest.json");
const BACKGROUND_REMOVAL_RESOURCE_ORACLE: &str =
    include_str!("../fixtures/models/background-removal-resource-foundation/oracle.json");
const BACKGROUND_REMOVAL_RESOURCE_PROVENANCE: &str =
    include_str!("../fixtures/models/background-removal-resource-foundation/provenance.json");
const BACKGROUND_REMOVAL_RESOURCE_GENERATOR: &str =
    include_str!("../fixtures/models/background-removal-resource-foundation/generate_oracle.py");
const DEPTH_ANYTHING_3_RESOURCE_FIXTURE: &str =
    include_str!("../fixtures/models/depth-anything-3-resource-foundation/manifest.json");
const DEPTH_ANYTHING_3_RESOURCE_ORACLE: &str = if cfg!(all(
    target_os = "linux",
    target_arch = "x86_64",
    target_env = "gnu"
)) {
    include_str!(
        "../fixtures/models/depth-anything-3-resource-foundation/oracle-linux-gnu-x86_64.json"
    )
} else {
    include_str!("../fixtures/models/depth-anything-3-resource-foundation/oracle.json")
};
const DEPTH_ANYTHING_3_RESOURCE_PROVENANCE: &str =
    include_str!("../fixtures/models/depth-anything-3-resource-foundation/provenance.json");
const DEPTH_ANYTHING_3_RESOURCE_GENERATOR: &str =
    include_str!("../fixtures/models/depth-anything-3-resource-foundation/generate_oracle.py");
const DEPTH_ANYTHING_3_RESOURCE_SOURCE_GRAPH: &str =
    include_str!("../fixtures/models/depth-anything-3-resource-foundation/source_graph.py");
const MOGE_RESOURCE_FIXTURE: &str =
    include_str!("../fixtures/models/moge-resource-foundation/manifest.json");
const MOGE_RESOURCE_ORACLE: &str =
    include_str!("../fixtures/models/moge-resource-foundation/oracle.json");
const MOGE_RESOURCE_PROVENANCE: &str =
    include_str!("../fixtures/models/moge-resource-foundation/provenance.json");
const MOGE_RESOURCE_GENERATOR: &str =
    include_str!("../fixtures/models/moge-resource-foundation/generate_oracle.py");
const MOGE_RESOURCE_SOURCE_GRAPH: &str =
    include_str!("../fixtures/models/moge-resource-foundation/source_graph.py");

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct UpscaleModelResourceFixture {
    schema_version: u32,
    contract_sha256: String,
    architecture_count: usize,
    admitted_architecture_count: usize,
    cases: Vec<UpscaleModelResourceCase>,
    forbidden_substitutes: Vec<String>,
}

#[test]
fn task415_native_media_text_rendering_survives_owner_reconstruction() -> Result<(), Box<dyn Error>>
{
    let fixture = serde_json::from_str::<Value>(include_str!(
        "../fixtures/media/text-rendering/pillow-12.3.0-oracle.json"
    ))?;
    assert_eq!(
        fixture["font_sha256"],
        Value::String(PILLOW_DEFAULT_FONT_SHA256.to_owned())
    );
    assert_eq!(zero_padded_numeric_tag(1), "01");

    let (backend, authority) = CpuWorkspaceAuthority::create_backend(4 * 1024 * 1024)?;
    let cancellation = CancellationToken::default();
    let context = backend.execution_context(
        StreamId::DEFAULT,
        authority.authorize_workspace(2 * 1024 * 1024)?,
        &cancellation,
    );
    let background = [32_u8, 32, 32, 255].repeat(64 * 24);
    let runs = [TextRun {
        text: "01 café".to_owned(),
        x: 3,
        y: 2,
        font_size: 12,
        color: [240, 80, 40, 255],
    }];
    let render = |renderer: &NativeMediaTextRenderer| -> Result<Vec<u8>, Box<dyn Error>> {
        let image = renderer.render_over_rgba8(64, 24, &background, &runs, &backend, &context)?;
        Ok(image
            .as_f32_slice()?
            .iter()
            .map(|value| (value * 255.0).round() as u8)
            .collect())
    };
    let first = render(&NativeMediaTextRenderer::new()?)?;
    let replacement_worker_owner = NativeMediaTextRenderer::new()?;
    let recovered = render(&replacement_worker_owner)?;
    let expected = include_bytes!("../fixtures/media/text-rendering/pillow-12.3.0-64x24.rgb");
    assert_eq!(first, expected);
    assert_eq!(recovered, expected);
    assert_eq!(context.scratch.in_use_bytes(), 0);
    Ok(())
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct UpscaleModelResourceCase {
    layout: String,
    state_keys: Vec<String>,
    architecture_id: String,
    diagnostic: String,
}

fn fixture_raw_bits(value: &serde_json::Value) -> Result<Vec<u32>, Box<dyn Error>> {
    fn collect(value: &serde_json::Value, output: &mut Vec<u32>) -> Result<(), Box<dyn Error>> {
        if let Some(array) = value.as_array() {
            for value in array {
                collect(value, output)?;
            }
            return Ok(());
        }
        output.push(u32::try_from(
            value.as_u64().ok_or("fixture bit is not an integer")?,
        )?);
        Ok(())
    }
    let mut output = Vec::new();
    collect(value, &mut output)?;
    Ok(output)
}

fn require_exact_fixture_bits(
    phase: &str,
    actual: &[u32],
    expected: &[u32],
) -> Result<(), Box<dyn Error>> {
    if actual.len() != expected.len() {
        return Err(format!(
            "{phase}: actual length {}, expected {}",
            actual.len(),
            expected.len()
        )
        .into());
    }
    if let Some((index, (actual, expected))) = actual
        .iter()
        .zip(expected)
        .enumerate()
        .find(|(_, (actual, expected))| actual != expected)
    {
        return Err(
            format!("{phase}[{index}]: actual {actual:#010x}, expected {expected:#010x}").into(),
        );
    }
    Ok(())
}

fn require_fixture_ulp_bound(
    phase: &str,
    actual: &[u32],
    expected: &[u32],
    maximum_ulp: u32,
) -> Result<u32, Box<dyn Error>> {
    if actual.len() != expected.len() {
        return Err(format!(
            "{phase}: actual length {}, expected {}",
            actual.len(),
            expected.len()
        )
        .into());
    }
    let ordered = |bits: u32| {
        if bits & 0x8000_0000 == 0 {
            bits | 0x8000_0000
        } else {
            !bits
        }
    };
    let mut observed = 0_u32;
    for (index, (&actual, &expected)) in actual.iter().zip(expected).enumerate() {
        if !f32::from_bits(actual).is_finite() || !f32::from_bits(expected).is_finite() {
            return Err(format!("{phase}[{index}]: non-finite ULP comparison").into());
        }
        let distance = ordered(actual).abs_diff(ordered(expected));
        observed = observed.max(distance);
        if distance > maximum_ulp {
            return Err(format!(
                "{phase}[{index}]: {distance} ULP exceeds {maximum_ulp}; actual {actual:#010x}, expected {expected:#010x}"
            )
            .into());
        }
    }
    Ok(observed)
}

fn sdpose_tensor(
    backend: &CpuBackend,
    shape: &[u64],
    context: &ExecutionContext<'_>,
) -> Result<Tensor, Box<dyn Error>> {
    let elements = shape.iter().try_fold(1usize, |count, dimension| {
        count.checked_mul(usize::try_from(*dimension).ok()?)
    });
    let elements = elements.ok_or("SDPose fixture tensor shape overflowed")?;
    let mut values = Vec::new();
    values.try_reserve_exact(elements)?;
    values.resize(elements, 0.0);
    Ok(tensor_from_f32_with_context_exact_native(
        backend,
        shape,
        &values,
        DType::F32,
        backend.device(),
        context,
    )?)
}

fn reduced_sdpose_stored_payload() -> Result<NativeStoredPayload, Box<dyn Error>> {
    sdpose_stored_payload_fixture(
        SdPoseSd2Configuration::reduced_fixture(4, 3, 1, 1, 8, 8)?,
        SdPoseHeatmapHeadConfiguration::reduced_fixture(8, 8, 3)?,
    )
}

fn sdpose_stored_payload_fixture(
    denoiser_configuration: SdPoseSd2Configuration,
    head_configuration: SdPoseHeatmapHeadConfiguration,
) -> Result<NativeStoredPayload, Box<dyn Error>> {
    let workspace_bytes = 64 * 1024 * 1024;
    let (backend, authority) = CpuWorkspaceAuthority::create_backend(workspace_bytes)?;
    let cancellation = CancellationToken::default();
    let context = backend.execution_context(
        StreamId::DEFAULT,
        authority.authorize_workspace(workspace_bytes)?,
        &cancellation,
    );
    let mut denoiser_weights = BTreeMap::new();
    for specification in sdpose_sd2_weight_manifest(&denoiser_configuration)? {
        denoiser_weights.insert(
            specification.key().to_owned(),
            sdpose_tensor(&backend, specification.shape(), &context)?,
        );
    }
    let denoiser = NativeSdPoseSd2Denoiser::from_reduced_fixture(
        denoiser_configuration,
        denoiser_weights,
        &cancellation,
    )?;
    let mut head_weights = BTreeMap::new();
    for specification in sdpose_heatmap_head_weight_manifest(&head_configuration)? {
        head_weights.insert(
            specification.key().to_owned(),
            sdpose_tensor(&backend, specification.shape(), &context)?,
        );
    }
    let head = NativeSdPoseHeatmapHead::from_reduced_fixture(
        head_configuration,
        head_weights,
        &cancellation,
    )?;
    let resource = Arc::new(NativeSdPoseModel::from_reduced_fixture(
        SDPOSE_FIXTURE_ARTIFACT.to_owned(),
        denoiser,
        head,
        &cancellation,
    )?);
    let model = Arc::new(NativeModelPayload::sdpose_model_test_fixture(resource)?);
    Ok(NativeStoredPayload::Model(Arc::new(
        NativeStoredModelPayload::model_resource(model)?,
    )))
}

fn reduced_frame_interpolation_stored_payload() -> Result<NativeStoredPayload, Box<dyn Error>> {
    let workspace_bytes = 16 * 1024 * 1024;
    let (backend, authority) = CpuWorkspaceAuthority::create_backend(workspace_bytes)?;
    let cancellation = CancellationToken::default();
    let context = backend.execution_context(
        StreamId::DEFAULT,
        authority.authorize_workspace(workspace_bytes)?,
        &cancellation,
    );
    let resource = Arc::new(NativeFrameInterpolationModel::reduced_rife_test_fixture(
        &backend, &context,
    )?);
    let model = Arc::new(NativeModelPayload::frame_interpolation(resource)?);
    Ok(NativeStoredPayload::Model(Arc::new(
        NativeStoredModelPayload::model_resource(model)?,
    )))
}

#[test]
fn native_upscale_model_resource_is_closed_and_source_specific() -> Result<(), Box<dyn Error>> {
    let fixture: UpscaleModelResourceFixture =
        serde_json::from_str(UPSCALE_MODEL_RESOURCE_FIXTURE)?;
    assert_eq!(fixture.schema_version, 1);
    assert_eq!(fixture.contract_sha256, NATIVE_UPSCALE_CONTRACT_SHA256);
    assert_eq!(
        fixture.architecture_count,
        NATIVE_UPSCALE_ARCHITECTURE_COUNT
    );
    assert_eq!(
        fixture.admitted_architecture_count,
        NATIVE_UPSCALE_ADMITTED_ARCHITECTURE_COUNT
    );
    assert_eq!(fixture.forbidden_substitutes.len(), 5);

    let cancellation = CancellationToken::default();
    let contract = compiled_native_upscale_contract()?;
    assert_eq!(contract.architectures().len(), fixture.architecture_count);
    assert_eq!(contract.admitted_architecture_count(), 0);
    for architecture in contract.architectures() {
        let error = match NativeUpscaleModelResource::checked(
            NativeUpscaleStateDictionaryLayout::Flat,
            architecture.detection_state_keys.iter(),
            &cancellation,
        ) {
            Err(error) => error,
            Ok(resource) => match resource {},
        };
        let unavailable = error
            .unavailable()
            .ok_or("architecture rejection lost its typed diagnostic")?;
        assert_eq!(unavailable.ordinal(), architecture.ordinal);
        assert_eq!(unavailable.architecture_id(), architecture.architecture_id);
        let expected_reason = if architecture.origin == "main" {
            NativeUpscaleUnavailableReason::MissingIndividualLicense
        } else {
            NativeUpscaleUnavailableReason::ReferenceOnlyExtraArchitecture
        };
        assert_eq!(unavailable.reason(), expected_reason);
        assert_eq!(unavailable.diagnostic(), architecture.license_disposition);
    }

    for fixture_case in fixture.cases {
        let layout = match fixture_case.layout.as_str() {
            "flat" => NativeUpscaleStateDictionaryLayout::Flat,
            "state_dict" => NativeUpscaleStateDictionaryLayout::StateDict,
            _ => return Err("unknown upscale fixture layout".into()),
        };
        let error = match NativeUpscaleModelResource::checked(
            layout,
            fixture_case.state_keys.iter(),
            &cancellation,
        ) {
            Err(error) => error,
            Ok(resource) => match resource {},
        };
        let NativeUpscaleModelError::Unavailable {
            architecture_id,
            reason,
            ..
        } = error
        else {
            return Err("upscale rejection lost its source-specific error".into());
        };
        assert_eq!(architecture_id, fixture_case.architecture_id);
        assert_eq!(reason.diagnostic(), fixture_case.diagnostic);
    }

    assert!(matches!(
        NativeUpscaleModelResource::checked(
            NativeUpscaleStateDictionaryLayout::Flat,
            ["not.an.upscale.architecture"],
            &cancellation,
        ),
        Err(NativeUpscaleModelError::Contract(
            NativeUpscaleContractError::NoArchitectureMatch
        ))
    ));
    let cancelled = CancellationToken::default();
    cancelled.cancel();
    assert!(matches!(
        NativeUpscaleModelResource::checked(
            NativeUpscaleStateDictionaryLayout::Flat,
            ["body.0.weight", "body.1.weight"],
            &cancelled,
        ),
        Err(NativeUpscaleModelError::Contract(
            NativeUpscaleContractError::Cancelled
        ))
    ));

    let resource_source = include_str!("../../sim_model/src/upscale_model.rs");
    let payload_source = include_str!("../../sim_model/src/native_node_payload.rs");
    for forbidden in [
        "std::fs",
        "pyo3",
        "Python::",
        "image_resize",
        "generic_fallback",
        "model.safetensors",
    ] {
        assert!(!resource_source.contains(forbidden));
    }
    assert!(!payload_source.contains("NativeModelResource::UpscaleModel"));
    Ok(())
}

#[test]
fn native_latent_upscale_model_fixture_oracles_are_complete_and_consumed()
-> Result<(), Box<dyn Error>> {
    let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .and_then(std::path::Path::parent)
        .ok_or("sim_test_support has no repository root")?;
    let fixture_path = root.join(
        "crates/sim_test_support/fixtures/models/latent-upscale-model-resource-foundation/manifest.json",
    );
    let fixture: serde_json::Value = serde_json::from_str(&fs::read_to_string(&fixture_path)?)?;
    assert_eq!(
        fixture
            .get("oracle_domain")
            .and_then(serde_json::Value::as_str),
        Some("zed.sim.latent-upscale-independent-source-equations.v1")
    );
    let generator_sha = fixture
        .get("oracle_generator_sha256")
        .and_then(serde_json::Value::as_str)
        .ok_or("latent-upscale generator SHA is missing")?;
    let actual_generator_sha = format!(
        "{:x}",
        Sha256::digest(fs::read(root.join(
            "crates/sim_test_support/src/bin/generate_latent_upscale_model_fixture.rs"
        ),)?)
    );
    assert_eq!(generator_sha, actual_generator_sha);

    let cases = fixture
        .get("cases")
        .and_then(serde_json::Value::as_array)
        .ok_or("latent-upscale fixture cases are missing")?;
    let identifiers = cases
        .iter()
        .filter_map(|case| case.get("id").and_then(serde_json::Value::as_str))
        .collect::<BTreeSet<_>>();
    assert_eq!(
        identifiers,
        BTreeSet::from([
            "720-integrated-residual-order",
            "1080-repeat-rms-shortcut-order",
            "pixel-shuffle-dimension-one",
            "pixel-shuffle-dimension-two",
            "pixel-shuffle-dimension-three",
            "rational-blur-center-delta",
            "nearest-exact-half-coordinate",
            "bislerp-edge-cases",
            "ltx-vae-statistics-order",
        ])
    );
    for case in cases {
        let identifier = case
            .get("id")
            .and_then(serde_json::Value::as_str)
            .ok_or("latent-upscale fixture case lacks an id")?;
        if identifier != "rational-blur-center-delta" {
            assert!(
                case.as_object()
                    .is_some_and(|object| { object.keys().any(|key| key.ends_with("_bits")) }),
                "latent-upscale case {identifier} lacks a raw-bit oracle"
            );
        }
    }
    let expected_720_bits = cases
        .iter()
        .find(|case| {
            case.get("id").and_then(serde_json::Value::as_str)
                == Some("720-integrated-residual-order")
        })
        .and_then(|case| case.get("expected_bits"))
        .and_then(serde_json::Value::as_array)
        .ok_or("720 raw oracle bits are missing")?
        .iter()
        .map(|value| value.as_u64().ok_or("720 raw oracle bit is invalid"))
        .collect::<Result<Vec<_>, _>>()?;
    let workspace_bytes = 1024 * 1024 * 1024;
    let (backend, authority) = CpuWorkspaceAuthority::create_backend(workspace_bytes)?;
    let cancellation = CancellationToken::default();
    let context = backend.execution_context(
        StreamId::DEFAULT,
        authority.authorize_workspace(workspace_bytes)?,
        &cancellation,
    );
    let tensor = |shape: &[u64], values: &[f32]| {
        tensor_from_f32_with_context_exact_native(
            &backend,
            shape,
            values,
            DType::F32,
            backend.device(),
            &context,
        )
    };
    let case = |identifier: &str| -> Result<&serde_json::Value, Box<dyn Error>> {
        cases
            .iter()
            .find(|case| case.get("id").and_then(serde_json::Value::as_str) == Some(identifier))
            .ok_or_else(|| format!("missing latent-upscale case {identifier}").into())
    };
    let tensor_bits = |tensor: &Tensor| -> Result<Vec<u32>, Box<dyn Error>> {
        Ok(sim_tensor::generated_sim_operator_indirection_01::tensor_to_f32_with_context_exact_native(
            &backend,
            tensor,
            &context,
        )?
        .iter()
        .map(|value| value.to_bits())
        .collect())
    };
    let mut identity = vec![0.0_f32; 27];
    identity[22] = 1.0;
    let mut ordered_state = Vec::new();
    for prefix in [
        "in_conv.conv",
        "blocks.0.block.0.conv",
        "blocks.0.block.2.conv",
        "blocks.0.block.4.conv",
        "out_conv.conv",
    ] {
        ordered_state.push((
            format!("{prefix}.weight"),
            tensor(&[1, 1, 3, 3, 3], &identity)?,
        ));
        ordered_state.push((format!("{prefix}.bias"), tensor(&[1], &[0.0])?));
    }
    let ordered_state_720 = ordered_state.clone();
    let resource = NativeLatentUpscaleModelResource::from_checkpoint(
        NativeLatentUpscaleCheckpoint {
            artifact_sha256: "1".repeat(64),
            metadata: BTreeMap::new(),
            ordered_state,
            memory_budget_bytes: workspace_bytes,
        },
        &context,
    )?;
    let input = tensor(&[1, 1, 3, 1, 1], &[-1.0, 0.0, 1.0])?;
    let output = resource.invoke_hunyuan_720p(&backend, &input, &context)?;
    let actual =
        sim_tensor::generated_sim_operator_indirection_01::tensor_to_f32_with_context_exact_native(
            &backend, &output, &context,
        )?;
    assert_eq!(
        actual
            .iter()
            .map(|value| u64::from(value.to_bits()))
            .collect::<Vec<_>>(),
        expected_720_bits
    );
    let mutated_720_input = resource.invoke_hunyuan_720p(
        &backend,
        &tensor(&[1, 1, 3, 1, 1], &[-1.0, 0.0, 2.0])?,
        &context,
    )?;
    assert_ne!(
        actual
            .iter()
            .map(|value| value.to_bits())
            .collect::<Vec<_>>(),
        tensor_bits(&mutated_720_input)?
    );

    let mut early_branch_state = ordered_state_720.clone();
    let mut late_branch_state = ordered_state_720;
    let mut half_identity = identity.clone();
    half_identity[22] = 0.5;
    for (state, key) in [
        (&mut early_branch_state, "blocks.0.block.0.conv.weight"),
        (&mut late_branch_state, "blocks.0.block.2.conv.weight"),
    ] {
        let (_, weight) = state
            .iter_mut()
            .find(|(candidate, _)| candidate == key)
            .ok_or("720 branch weight is missing")?;
        *weight = tensor(&[1, 1, 3, 3, 3], &half_identity)?;
    }
    let build_720 = |artifact: char, ordered_state| {
        NativeLatentUpscaleModelResource::from_checkpoint(
            NativeLatentUpscaleCheckpoint {
                artifact_sha256: artifact.to_string().repeat(64),
                metadata: BTreeMap::new(),
                ordered_state,
                memory_budget_bytes: workspace_bytes,
            },
            &context,
        )
    };
    let early_branch = build_720('4', early_branch_state)?;
    let late_branch = build_720('5', late_branch_state)?;
    assert_ne!(
        tensor_bits(&early_branch.invoke_hunyuan_720p(&backend, &input, &context)?)?,
        tensor_bits(&late_branch.invoke_hunyuan_720p(&backend, &input, &context)?)?
    );

    let mut state_1080 = Vec::new();
    let conv = |output_channels: usize, input_channels: usize, centers: &[(usize, f32)]| {
        let mut values = vec![0.0_f32; output_channels * input_channels * 27];
        for (index, value) in centers {
            values[*index] = *value;
        }
        values
    };
    state_1080.push((
        "conv_in.conv.weight".to_owned(),
        tensor(&[2, 1, 3, 3, 3], &conv(2, 1, &[(22, 1.0), (49, 2.0)]))?,
    ));
    state_1080.push(("conv_in.conv.bias".to_owned(), tensor(&[2], &[0.0; 2])?));
    let residual_branch_weights = [[0.5_f32, -0.25], [-0.75, 0.5], [0.25, 1.0]];
    for (block, branch) in residual_branch_weights.iter().enumerate() {
        for norm in ["norm1", "norm2"] {
            state_1080.push((
                format!("up.0.block.{block}.{norm}.gamma"),
                tensor(&[2, 1, 1, 1], &[1.0, 1.0])?,
            ));
        }
        state_1080.push((
            format!("up.0.block.{block}.conv1.conv.weight"),
            tensor(&[2, 2, 3, 3, 3], &conv(2, 2, &[(22, 1.0), (103, 1.0)]))?,
        ));
        state_1080.push((
            format!("up.0.block.{block}.conv1.conv.bias"),
            tensor(&[2], &[0.0; 2])?,
        ));
        state_1080.push((
            format!("up.0.block.{block}.conv2.conv.weight"),
            tensor(
                &[2, 2, 3, 3, 3],
                &conv(2, 2, &[(22, branch[0]), (103, branch[1])]),
            )?,
        ));
        state_1080.push((
            format!("up.0.block.{block}.conv2.conv.bias"),
            tensor(&[2], &[0.0; 2])?,
        ));
    }
    state_1080.push((
        "norm_out.gamma".to_owned(),
        tensor(&[2, 1, 1, 1], &[1.0, 1.0])?,
    ));
    state_1080.push((
        "conv_out.conv.weight".to_owned(),
        tensor(&[1, 2, 3, 3, 3], &conv(1, 2, &[(22, 1.0), (49, -1.0)]))?,
    ));
    state_1080.push(("conv_out.conv.bias".to_owned(), tensor(&[1], &[0.0])?));
    let mut mutated_state_1080 = state_1080.clone();
    let resource_1080 = NativeLatentUpscaleModelResource::from_checkpoint(
        NativeLatentUpscaleCheckpoint {
            artifact_sha256: "2".repeat(64),
            metadata: BTreeMap::new(),
            ordered_state: state_1080,
            memory_budget_bytes: workspace_bytes,
        },
        &context,
    )?;
    let output_1080 = resource_1080.invoke_hunyuan_1080p(
        &backend,
        &tensor(&[1, 1, 1, 1, 1], &[1.0])?,
        &context,
    )?;
    assert_eq!(
        tensor_bits(&output_1080)?,
        fixture_raw_bits(
            case("1080-repeat-rms-shortcut-order")?
                .get("expected_bits")
                .ok_or("1080 bits")?
        )?
    );
    let (_, branch_weight) = mutated_state_1080
        .iter_mut()
        .find(|(key, _)| key == "up.0.block.1.conv2.conv.weight")
        .ok_or("ordered 1080 branch weight is missing")?;
    *branch_weight = tensor(&[2, 2, 3, 3, 3], &conv(2, 2, &[(22, -0.5), (103, 0.75)]))?;
    let mutated_resource_1080 = NativeLatentUpscaleModelResource::from_checkpoint(
        NativeLatentUpscaleCheckpoint {
            artifact_sha256: "6".repeat(64),
            metadata: BTreeMap::new(),
            ordered_state: mutated_state_1080,
            memory_budget_bytes: workspace_bytes,
        },
        &context,
    )?;
    assert_ne!(
        tensor_bits(&output_1080)?,
        tensor_bits(&mutated_resource_1080.invoke_hunyuan_1080p(
            &backend,
            &tensor(&[1, 1, 1, 1, 1], &[1.0])?,
            &context,
        )?)?
    );

    let shuffle_one = pixel_shuffle_nd_tensor_with_context_exact_native(
        &backend,
        &tensor(&[1, 2, 2, 1, 1], &[10.0, 20.0, 11.0, 21.0])?,
        1,
        2,
        &context,
    )?;
    assert_eq!(
        tensor_bits(&shuffle_one)?,
        fixture_raw_bits(
            case("pixel-shuffle-dimension-one")?
                .get("expected_frames_bits")
                .ok_or("shuffle-one bits")?
        )?
    );
    let mutated_shuffle_one = pixel_shuffle_nd_tensor_with_context_exact_native(
        &backend,
        &tensor(&[1, 2, 2, 1, 1], &[10.0, 20.0, 12.0, 21.0])?,
        1,
        2,
        &context,
    )?;
    assert_ne!(
        tensor_bits(&mutated_shuffle_one)?,
        tensor_bits(&shuffle_one)?
    );
    let shuffle_two = pixel_shuffle_tensor_with_context_exact_native(
        &backend,
        &tensor(&[1, 4, 1, 1], &[1.0, 2.0, 3.0, 4.0])?,
        2,
        &context,
    )?;
    assert_eq!(
        tensor_bits(&shuffle_two)?,
        fixture_raw_bits(
            case("pixel-shuffle-dimension-two")?
                .get("expected_bits")
                .ok_or("shuffle-two bits")?
        )?
    );
    let mutated_shuffle_two = pixel_shuffle_tensor_with_context_exact_native(
        &backend,
        &tensor(&[1, 4, 1, 1], &[1.0, 2.0, 3.0, 5.0])?,
        2,
        &context,
    )?;
    assert_ne!(
        tensor_bits(&mutated_shuffle_two)?,
        tensor_bits(&shuffle_two)?
    );
    let shuffle_three = pixel_shuffle_nd_tensor_with_context_exact_native(
        &backend,
        &tensor(&[1, 8, 1, 1, 1], &[0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0])?,
        3,
        2,
        &context,
    )?;
    assert_eq!(
        tensor_bits(&shuffle_three)?,
        fixture_raw_bits(
            case("pixel-shuffle-dimension-three")?
                .get("expected_bits")
                .ok_or("shuffle-three bits")?
        )?
    );
    let mutated_shuffle = pixel_shuffle_nd_tensor_with_context_exact_native(
        &backend,
        &tensor(&[1, 8, 1, 1, 1], &[0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 8.0])?,
        3,
        2,
        &context,
    )?;
    assert_ne!(tensor_bits(&mutated_shuffle)?, tensor_bits(&shuffle_three)?);

    let nearest = interpolate_tensor_with_context_exact_native(
        &backend,
        &tensor(&[1, 1, 1, 2], &[0.0, 10.0])?,
        &InterpolateConfiguration {
            output_size: Some(vec![1, 3]),
            scale_factor: None,
            mode: InterpolateMode::NearestExact,
            align_corners: None,
            recompute_scale_factor: None,
            antialias: false,
        },
        &context,
    )?;
    assert_eq!(
        tensor_bits(&nearest)?,
        fixture_raw_bits(
            case("nearest-exact-half-coordinate")?
                .get("expected_bits")
                .ok_or("nearest bits")?
        )?
    );
    let floor_nearest = interpolate_tensor_with_context_exact_native(
        &backend,
        &tensor(&[1, 1, 1, 2], &[0.0, 10.0])?,
        &InterpolateConfiguration {
            output_size: Some(vec![1, 3]),
            scale_factor: None,
            mode: InterpolateMode::Nearest,
            align_corners: None,
            recompute_scale_factor: None,
            antialias: false,
        },
        &context,
    )?;
    assert_ne!(tensor_bits(&floor_nearest)?, tensor_bits(&nearest)?);
    let mutated_nearest = interpolate_tensor_with_context_exact_native(
        &backend,
        &tensor(&[1, 1, 1, 2], &[0.0, 11.0])?,
        &InterpolateConfiguration {
            output_size: Some(vec![1, 3]),
            scale_factor: None,
            mode: InterpolateMode::NearestExact,
            align_corners: None,
            recompute_scale_factor: None,
            antialias: false,
        },
        &context,
    )?;
    assert_ne!(tensor_bits(&mutated_nearest)?, tensor_bits(&nearest)?);

    let bislerp_case = case("bislerp-edge-cases")?;
    let pairs = bislerp_case
        .get("pairs")
        .and_then(serde_json::Value::as_array)
        .ok_or("bislerp pairs")?;
    let expected = fixture_raw_bits(bislerp_case.get("expected_bits").ok_or("bislerp bits")?)?;
    let targets = [(4_u64, 1_usize), (3, 1), (3, 1), (8, 3)];
    let changed_ratio_targets = [(3_u64, 1_usize), (4, 1), (4, 1), (4, 1)];
    let mut actual_bislerp = Vec::new();
    for (pair_index, (pair, (target_width, sample))) in pairs.iter().zip(targets).enumerate() {
        let left = pair
            .get("left")
            .and_then(serde_json::Value::as_array)
            .ok_or("bislerp left")?;
        let right = pair
            .get("right")
            .and_then(serde_json::Value::as_array)
            .ok_or("bislerp right")?;
        let values = [
            left[0].as_f64().ok_or("left 0")? as f32,
            right[0].as_f64().ok_or("right 0")? as f32,
            left[1].as_f64().ok_or("left 1")? as f32,
            right[1].as_f64().ok_or("right 1")? as f32,
        ];
        let output = bislerp_tensor_with_context_exact_native(
            &backend,
            &tensor(&[1, 2, 1, 2], &values)?,
            target_width,
            1,
            &context,
        )?;
        let bits = tensor_bits(&output)?;
        actual_bislerp.extend([bits[sample], bits[target_width as usize + sample]]);

        let mut mutated_values = values;
        mutated_values[3] += 0.125;
        let mutated = bislerp_tensor_with_context_exact_native(
            &backend,
            &tensor(&[1, 2, 1, 2], &mutated_values)?,
            target_width,
            1,
            &context,
        )?;
        let mutated_bits = tensor_bits(&mutated)?;
        assert_ne!(
            [bits[sample], bits[target_width as usize + sample]],
            [
                mutated_bits[sample],
                mutated_bits[target_width as usize + sample]
            ],
            "bislerp pair {pair_index} did not discriminate a vector mutation"
        );

        let (changed_width, changed_sample) = changed_ratio_targets[pair_index];
        let changed_ratio = bislerp_tensor_with_context_exact_native(
            &backend,
            &tensor(&[1, 2, 1, 2], &values)?,
            changed_width,
            1,
            &context,
        )?;
        let changed_ratio_bits = tensor_bits(&changed_ratio)?;
        let baseline_sample = [bits[sample], bits[target_width as usize + sample]];
        let changed_sample = [
            changed_ratio_bits[changed_sample],
            changed_ratio_bits[changed_width as usize + changed_sample],
        ];
        if pair_index == 1 {
            assert_eq!(baseline_sample, changed_sample);
        } else {
            assert_ne!(
                baseline_sample, changed_sample,
                "bislerp pair {pair_index} did not discriminate a ratio mutation"
            );
        }
    }
    assert_eq!(actual_bislerp, expected);

    let blur_case = case("rational-blur-center-delta")?;
    let blur_numerator = blur_case
        .get("expected_numerator")
        .and_then(serde_json::Value::as_array)
        .ok_or("blur numerator")?;
    let blur_denominator = blur_case
        .get("normalization_denominator")
        .and_then(serde_json::Value::as_u64)
        .ok_or("blur denominator")? as f32;
    let mut blur_kernel = Vec::new();
    for row in blur_numerator {
        for value in row.as_array().ok_or("blur numerator row")? {
            blur_kernel
                .push(value.as_u64().ok_or("blur numerator value")? as f32 / blur_denominator);
        }
    }
    let blur_axis = [1.0_f32, 4.0, 6.0, 4.0, 1.0];
    let source_kernel = blur_axis
        .iter()
        .flat_map(|vertical| {
            blur_axis
                .iter()
                .map(move |horizontal| vertical * horizontal / 256.0)
        })
        .collect::<Vec<_>>();
    let config = serde_json::json!({
        "_class_name": "LatentUpsampler",
        "in_channels": 1,
        "mid_channels": 32,
        "num_blocks_per_stage": 1,
        "dims": 3,
        "spatial_upsample": true,
        "temporal_upsample": false,
        "spatial_scale": 1.5,
        "rational_resampler": true,
    });
    let zeros = |length: usize| vec![0.0_f32; length];
    let mut rational_state = vec![
        (
            "initial_conv.weight".to_owned(),
            tensor(&[32, 1, 3, 3, 3], &zeros(32 * 27))?,
        ),
        ("initial_conv.bias".to_owned(), tensor(&[32], &zeros(32))?),
        ("initial_norm.weight".to_owned(), tensor(&[32], &[1.0; 32])?),
        ("initial_norm.bias".to_owned(), tensor(&[32], &zeros(32))?),
        (
            "upsampler.conv.weight".to_owned(),
            tensor(&[288, 32, 3, 3], &zeros(288 * 32 * 9))?,
        ),
        (
            "upsampler.conv.bias".to_owned(),
            tensor(&[288], &zeros(288))?,
        ),
        (
            "upsampler.blur_down.kernel".to_owned(),
            tensor(&[1, 1, 5, 5], &source_kernel)?,
        ),
        (
            "final_conv.weight".to_owned(),
            tensor(&[1, 32, 3, 3, 3], &zeros(32 * 27))?,
        ),
        ("final_conv.bias".to_owned(), tensor(&[1], &[0.0])?),
    ];
    for family in ["res_blocks", "post_upsample_res_blocks"] {
        for convolution in ["conv1", "conv2"] {
            rational_state.push((
                format!("{family}.0.{convolution}.weight"),
                tensor(&[32, 32, 3, 3, 3], &zeros(32 * 32 * 27))?,
            ));
            rational_state.push((
                format!("{family}.0.{convolution}.bias"),
                tensor(&[32], &zeros(32))?,
            ));
        }
        for normalization in ["norm1", "norm2"] {
            rational_state.push((
                format!("{family}.0.{normalization}.weight"),
                tensor(&[32], &[1.0; 32])?,
            ));
            rational_state.push((
                format!("{family}.0.{normalization}.bias"),
                tensor(&[32], &zeros(32))?,
            ));
        }
    }
    let mut mutated_rational_state = rational_state.clone();
    let rational_resource = NativeLatentUpscaleModelResource::from_checkpoint(
        NativeLatentUpscaleCheckpoint {
            artifact_sha256: "3".repeat(64),
            metadata: BTreeMap::from([("config".to_owned(), serde_json::to_string(&config)?)]),
            ordered_state: rational_state,
            memory_budget_bytes: workspace_bytes,
        },
        &context,
    )?;
    let mut center_delta = vec![0.0_f32; 25];
    center_delta[12] = 1.0;
    let blurred = rational_resource.rational_blur_test_support(
        &backend,
        &tensor(&[1, 1, 5, 5], &center_delta)?,
        2,
        &context,
    )?;
    let blurred_values =
        sim_tensor::generated_sim_operator_indirection_01::tensor_to_f32_with_context_exact_native(
            &backend, &blurred, &context,
        )?;
    assert_eq!(blurred_values, blur_kernel);
    let mut mutated_kernel = source_kernel;
    mutated_kernel[12] += 1.0 / 256.0;
    let (_, kernel) = mutated_rational_state
        .iter_mut()
        .find(|(key, _)| key == "upsampler.blur_down.kernel")
        .ok_or("rational blur kernel is missing")?;
    *kernel = tensor(&[1, 1, 5, 5], &mutated_kernel)?;
    let mutated_rational_resource = NativeLatentUpscaleModelResource::from_checkpoint(
        NativeLatentUpscaleCheckpoint {
            artifact_sha256: "7".repeat(64),
            metadata: BTreeMap::from([("config".to_owned(), serde_json::to_string(&config)?)]),
            ordered_state: mutated_rational_state,
            memory_budget_bytes: workspace_bytes,
        },
        &context,
    )?;
    let mutated_blur = mutated_rational_resource.rational_blur_test_support(
        &backend,
        &tensor(&[1, 1, 5, 5], &center_delta)?,
        2,
        &context,
    )?;
    assert_ne!(tensor_bits(&mutated_blur)?, tensor_bits(&blurred)?);

    let ltx_case = case("ltx-vae-statistics-order")?;
    let fixture_floats = |field: &str| -> Result<[f32; 4], Box<dyn Error>> {
        let values = ltx_case
            .get(field)
            .and_then(serde_json::Value::as_array)
            .ok_or_else(|| format!("missing {field}"))?;
        Ok([
            values[0].as_f64().ok_or("fixture float 0")? as f32,
            values[1].as_f64().ok_or("fixture float 1")? as f32,
            values[2].as_f64().ok_or("fixture float 2")? as f32,
            values[3].as_f64().ok_or("fixture float 3")? as f32,
        ])
    };
    let mut means = [0.0_f32; 128];
    means[..4].copy_from_slice(&fixture_floats("mean")?);
    let mut standard_deviations = [1.0_f32; 128];
    standard_deviations[..4].copy_from_slice(&fixture_floats("standard_deviation")?);
    let mut ltx_input = [0.0_f32; 128];
    ltx_input[..4].copy_from_slice(&fixture_floats("input")?);
    let unnormalized = sim_model::vae_video::ltx_latent_statistics_test_support(
        &backend,
        &tensor(&[1, 128, 1, 1, 1], &ltx_input)?,
        &means,
        &standard_deviations,
        false,
        &context,
    )?;
    assert_eq!(
        &tensor_bits(&unnormalized)?[..4],
        fixture_raw_bits(
            ltx_case
                .get("expected_unnormalized_bits")
                .ok_or("unnormalized bits")?
        )?
        .as_slice()
    );
    let mut model_raw = [0.0_f32; 128];
    model_raw[..4].copy_from_slice(&fixture_floats("model_raw")?);
    let normalized = sim_model::vae_video::ltx_latent_statistics_test_support(
        &backend,
        &tensor(&[1, 128, 1, 1, 1], &model_raw)?,
        &means,
        &standard_deviations,
        true,
        &context,
    )?;
    assert_eq!(
        &tensor_bits(&normalized)?[..4],
        fixture_raw_bits(
            ltx_case
                .get("expected_normalized_bits")
                .ok_or("normalized bits")?
        )?
        .as_slice()
    );
    let mut mutated_means = means;
    mutated_means[0] += 1.0;
    let mean_mutation = sim_model::vae_video::ltx_latent_statistics_test_support(
        &backend,
        &tensor(&[1, 128, 1, 1, 1], &ltx_input)?,
        &mutated_means,
        &standard_deviations,
        false,
        &context,
    )?;
    assert_ne!(
        &tensor_bits(&mean_mutation)?[..4],
        &tensor_bits(&unnormalized)?[..4]
    );

    let mut mutated_standard_deviations = standard_deviations;
    mutated_standard_deviations[0] += 1.0;
    let standard_deviation_mutation = sim_model::vae_video::ltx_latent_statistics_test_support(
        &backend,
        &tensor(&[1, 128, 1, 1, 1], &model_raw)?,
        &means,
        &mutated_standard_deviations,
        true,
        &context,
    )?;
    assert_ne!(
        &tensor_bits(&standard_deviation_mutation)?[..4],
        &tensor_bits(&normalized)?[..4]
    );

    let reversed_order = sim_model::vae_video::ltx_latent_statistics_test_support(
        &backend,
        &tensor(&[1, 128, 1, 1, 1], &ltx_input)?,
        &means,
        &standard_deviations,
        true,
        &context,
    )?;
    assert_ne!(
        &tensor_bits(&reversed_order)?[..4],
        &tensor_bits(&unnormalized)?[..4]
    );
    Ok(())
}

#[test]
fn native_background_removal_fixture_executes_and_discriminates_source_phases()
-> Result<(), Box<dyn Error>> {
    let fixture: serde_json::Value = serde_json::from_str(BACKGROUND_REMOVAL_RESOURCE_FIXTURE)?;
    let oracle: serde_json::Value = serde_json::from_str(BACKGROUND_REMOVAL_RESOURCE_ORACLE)?;
    let provenance: serde_json::Value =
        serde_json::from_str(BACKGROUND_REMOVAL_RESOURCE_PROVENANCE)?;
    assert_eq!(
        fixture
            .get("oracle_domain")
            .and_then(serde_json::Value::as_str),
        Some("zed.sim.background-removal-source-profile.v1")
    );
    assert_eq!(
        fixture
            .get("source_sha256")
            .and_then(serde_json::Value::as_str),
        Some(sim_model::BIREFNET_SOURCE_SHA256)
    );
    assert_eq!(
        oracle.get("format").and_then(serde_json::Value::as_str),
        Some("zed.sim.background-removal-reduced-oracle.v1")
    );
    let generator_sha256 = format!(
        "{:x}",
        Sha256::digest(BACKGROUND_REMOVAL_RESOURCE_GENERATOR.as_bytes())
    );
    let oracle_sha256 = format!(
        "{:x}",
        Sha256::digest(BACKGROUND_REMOVAL_RESOURCE_ORACLE.as_bytes())
    );
    for document in [&fixture, &oracle, &provenance] {
        assert_eq!(
            document
                .get("generator_sha256")
                .and_then(serde_json::Value::as_str),
            Some(generator_sha256.as_str())
        );
    }
    for document in [&fixture, &provenance] {
        assert_eq!(
            document
                .get("oracle_sha256")
                .and_then(serde_json::Value::as_str),
            Some(oracle_sha256.as_str())
        );
    }
    for field in ["generator_command", "platform", "python"] {
        let oracle_value = oracle
            .get(field)
            .and_then(serde_json::Value::as_str)
            .filter(|value| !value.is_empty())
            .ok_or("background-removal oracle provenance field is missing")?;
        assert_eq!(
            provenance.get(field).and_then(serde_json::Value::as_str),
            Some(oracle_value)
        );
    }
    assert!(
        oracle
            .get("f32_rule")
            .and_then(serde_json::Value::as_str)
            .is_some_and(|value| !value.is_empty())
    );
    let expected_sources = BTreeMap::from([
        (
            "projects/comfy/ComfyUI/comfy_extras/nodes_bg_removal.py",
            sim_model::NODES_BACKGROUND_REMOVAL_SOURCE_SHA256,
        ),
        (
            "projects/comfy/ComfyUI/comfy/bg_removal_model.py",
            sim_model::BACKGROUND_REMOVAL_MODEL_SOURCE_SHA256,
        ),
        (
            "projects/comfy/ComfyUI/comfy/background_removal/birefnet.py",
            sim_model::BIREFNET_SOURCE_SHA256,
        ),
        (
            "projects/comfy/ComfyUI/comfy/background_removal/birefnet.json",
            sim_model::BIREFNET_CONFIG_SOURCE_SHA256,
        ),
        (
            "projects/comfy/ComfyUI/comfy/clip_model.py",
            sim_model::CLIP_MODEL_SOURCE_SHA256,
        ),
        (
            "projects/comfy/ComfyUI/comfy/ops.py",
            sim_model::SIM_OPS_SOURCE_SHA256,
        ),
        (
            "projects/comfy/ComfyUI/comfy/model_management.py",
            sim_model::MODEL_MANAGEMENT_SOURCE_SHA256,
        ),
    ]);
    for document in [&oracle, &provenance] {
        let pinned_sources = document
            .get("pinned_sources")
            .and_then(serde_json::Value::as_object)
            .ok_or("background-removal pinned sources are missing")?;
        assert_eq!(pinned_sources.len(), expected_sources.len());
        for (path, expected_sha256) in &expected_sources {
            assert_eq!(
                pinned_sources
                    .get(*path)
                    .and_then(serde_json::Value::as_str),
                Some(*expected_sha256)
            );
        }
    }
    let input_shape = fixture
        .get("input_shape")
        .and_then(serde_json::Value::as_array)
        .ok_or("background-removal input shape is missing")?
        .iter()
        .map(|value| value.as_u64().ok_or("invalid input-shape dimension"))
        .collect::<Result<Vec<_>, _>>()?;
    let output_shape = fixture
        .get("output_shape")
        .and_then(serde_json::Value::as_array)
        .ok_or("background-removal output shape is missing")?
        .iter()
        .map(|value| value.as_u64().ok_or("invalid output-shape dimension"))
        .collect::<Result<Vec<_>, _>>()?;
    assert_eq!(input_shape, vec![1, 3, 5, 4]);
    assert_eq!(output_shape, vec![1, 3, 5]);
    assert_eq!(oracle.get("input_shape"), fixture.get("input_shape"));
    assert_eq!(oracle.get("output_shape"), fixture.get("output_shape"));
    let input = fixture
        .get("input_rgba")
        .and_then(serde_json::Value::as_array)
        .ok_or("background-removal input fixture is missing")?
        .iter()
        .map(|value| {
            value
                .as_f64()
                .map(|value| value as f32)
                .ok_or("background-removal input value is invalid")
        })
        .collect::<Result<Vec<_>, _>>()?;
    let expected_bits = fixture_raw_bits(
        oracle
            .get("output_bits")
            .ok_or("background-removal oracle output is missing")?,
    )?;
    assert_eq!(
        fixture_raw_bits(
            fixture
                .get("baseline_output_bits")
                .ok_or("background-removal output fixture is missing")?,
        )?,
        expected_bits
    );
    let expected_raw_f32_sha256 = oracle
        .get("raw_f32_sha256")
        .and_then(serde_json::Value::as_str)
        .ok_or("background-removal raw-output hash is missing")?;
    for document in [&fixture, &provenance] {
        assert_eq!(
            document
                .get("raw_f32_sha256")
                .and_then(serde_json::Value::as_str),
            Some(expected_raw_f32_sha256)
        );
    }
    let required_mutations = fixture
        .get("required_mutations")
        .and_then(serde_json::Value::as_array)
        .ok_or("background-removal mutation fixture is missing")?
        .iter()
        .map(|value| {
            value
                .as_str()
                .ok_or("background-removal mutation is invalid")
        })
        .collect::<Result<BTreeSet<_>, _>>()?;
    assert_eq!(
        required_mutations,
        BTreeSet::from([
            "aspp-dilated-branch",
            "aspp-global-pool",
            "deform-mask",
            "deform-offset",
            "relative-position-index",
            "shifted-window-block",
            "unused-decoder-head",
        ])
    );
    let mutation_oracles = oracle
        .get("mutations")
        .and_then(serde_json::Value::as_object)
        .ok_or("background-removal mutation oracles are missing")?;
    assert_eq!(
        mutation_oracles
            .keys()
            .map(String::as_str)
            .collect::<BTreeSet<_>>(),
        required_mutations
    );
    for (name, mutation_oracle) in mutation_oracles {
        let mutation_bits = fixture_raw_bits(
            mutation_oracle
                .get("output_bits")
                .ok_or("background-removal mutation output is missing")?,
        )?;
        assert_eq!(
            mutation_bits != expected_bits,
            name != "unused-decoder-head",
            "{name} is not a discriminating source-equation oracle"
        );
        let mut mutation_hasher = Sha256::new();
        for bits in &mutation_bits {
            mutation_hasher.update(f32::from_bits(*bits).to_le_bytes());
        }
        assert_eq!(
            format!("{:x}", mutation_hasher.finalize()),
            mutation_oracle
                .get("raw_f32_sha256")
                .and_then(serde_json::Value::as_str)
                .ok_or("background-removal mutation hash is missing")?
        );
    }

    let workspace_bytes = 512 * 1024 * 1024;
    let (backend, authority) = CpuWorkspaceAuthority::create_backend(workspace_bytes)?;
    let cancellation = CancellationToken::default();
    let context = backend.execution_context(
        StreamId::DEFAULT,
        authority.authorize_workspace(workspace_bytes)?,
        &cancellation,
    );
    let image = ImageTensor::from_f32(&backend, &context, 1, 3, 5, 4, &input)?;
    let resource = Arc::new(
        NativeBackgroundRemovalResource::deterministic_reduced_test_fixture(
            &backend,
            &context,
            BackgroundRemovalFixtureMutation::None,
        )?,
    );
    let output = resource.encode_image(&backend, &image, &context)?;
    let output_values =
        sim_tensor::generated_sim_operator_indirection_01::tensor_to_f32_with_context_exact_native(
            &backend, &output, &context,
        )?;
    let output_bits = output_values
        .iter()
        .map(|value| value.to_bits())
        .collect::<Vec<_>>();
    let mut raw_output_hasher = Sha256::new();
    for value in &output_values {
        raw_output_hasher.update(value.to_le_bytes());
    }
    let actual_raw_f32_sha256 = format!("{:x}", raw_output_hasher.finalize());
    assert_eq!(actual_raw_f32_sha256, expected_raw_f32_sha256);
    assert_eq!(output.descriptor().shape(), output_shape.as_slice());
    assert!(
        output_values
            .iter()
            .all(|value| (0.0..=1.0).contains(value))
    );
    assert_eq!(
        output_bits, expected_bits,
        "background-removal baseline bits were {output_bits:?}"
    );

    let mut alpha_mutation = input.clone();
    for alpha in alpha_mutation.iter_mut().skip(3).step_by(4) {
        *alpha = 1.0 - *alpha;
    }
    let alpha_output = resource.encode_image(
        &backend,
        &ImageTensor::from_f32(&backend, &context, 1, 3, 5, 4, &alpha_mutation)?,
        &context,
    )?;
    assert_eq!(
        sim_tensor::generated_sim_operator_indirection_01::tensor_to_f32_with_context_exact_native(
            &backend,
            &alpha_output,
            &context,
        )?
        .iter()
        .map(|value| value.to_bits())
        .collect::<Vec<_>>(),
        output_bits
    );

    let mut rgb_mutation = input.clone();
    rgb_mutation[0] = 0.75;
    let rgb_output = resource.encode_image(
        &backend,
        &ImageTensor::from_f32(&backend, &context, 1, 3, 5, 4, &rgb_mutation)?,
        &context,
    )?;
    let rgb_bits =
        sim_tensor::generated_sim_operator_indirection_01::tensor_to_f32_with_context_exact_native(
            &backend,
            &rgb_output,
            &context,
        )?
        .iter()
        .map(|value| value.to_bits())
        .collect::<Vec<_>>();
    assert_ne!(rgb_bits, output_bits);

    let mut ordered_batch = input.clone();
    ordered_batch.extend_from_slice(&rgb_mutation);
    let mut reversed_batch = rgb_mutation.clone();
    reversed_batch.extend_from_slice(&input);
    let ordered = resource.encode_image(
        &backend,
        &ImageTensor::from_f32(&backend, &context, 2, 3, 5, 4, &ordered_batch)?,
        &context,
    )?;
    let reversed = resource.encode_image(
        &backend,
        &ImageTensor::from_f32(&backend, &context, 2, 3, 5, 4, &reversed_batch)?,
        &context,
    )?;
    let ordered_bits =
        sim_tensor::generated_sim_operator_indirection_01::tensor_to_f32_with_context_exact_native(
            &backend, &ordered, &context,
        )?
        .iter()
        .map(|value| value.to_bits())
        .collect::<Vec<_>>();
    let reversed_bits =
        sim_tensor::generated_sim_operator_indirection_01::tensor_to_f32_with_context_exact_native(
            &backend, &reversed, &context,
        )?
        .iter()
        .map(|value| value.to_bits())
        .collect::<Vec<_>>();
    assert_eq!(&ordered_bits[..15], output_bits.as_slice());
    assert_eq!(&ordered_bits[15..], rgb_bits.as_slice());
    assert_eq!(&reversed_bits[..15], rgb_bits.as_slice());
    assert_eq!(&reversed_bits[15..], output_bits.as_slice());

    for (mutation, mutation_name, changes_output) in [
        (
            BackgroundRemovalFixtureMutation::ShiftedWindowBlock,
            "shifted-window-block",
            true,
        ),
        (
            BackgroundRemovalFixtureMutation::RelativePositionIndex,
            "relative-position-index",
            true,
        ),
        (
            BackgroundRemovalFixtureMutation::DeformOffset,
            "deform-offset",
            true,
        ),
        (
            BackgroundRemovalFixtureMutation::DeformMask,
            "deform-mask",
            true,
        ),
        (
            BackgroundRemovalFixtureMutation::AsppDilatedBranch,
            "aspp-dilated-branch",
            true,
        ),
        (
            BackgroundRemovalFixtureMutation::AsppGlobalPool,
            "aspp-global-pool",
            true,
        ),
        (
            BackgroundRemovalFixtureMutation::UnusedDecoderHead,
            "unused-decoder-head",
            false,
        ),
    ] {
        let mutated = NativeBackgroundRemovalResource::deterministic_reduced_test_fixture(
            &backend, &context, mutation,
        )?;
        assert_ne!(
            mutated.semantic_digest_sha256(),
            resource.semantic_digest_sha256(),
            "{mutation:?} did not change resource identity"
        );
        let mutated_output = mutated.encode_image(&backend, &image, &context)?;
        let mutated_bits = sim_tensor::generated_sim_operator_indirection_01::tensor_to_f32_with_context_exact_native(
            &backend,
            &mutated_output,
            &context,
        )?
        .iter()
        .map(|value| value.to_bits())
        .collect::<Vec<_>>();
        let expected_mutated_bits = fixture_raw_bits(
            mutation_oracles
                .get(mutation_name)
                .and_then(|value| value.get("output_bits"))
                .ok_or("background-removal mutation oracle is missing")?,
        )?;
        assert_eq!(
            mutated_bits, expected_mutated_bits,
            "{mutation:?} diverged from the independent source-equation oracle"
        );
        assert_eq!(
            mutated_bits != output_bits,
            changes_output,
            "{mutation:?} output disposition changed"
        );
    }

    let payload =
        NativeModelPayload::background_removal_test_fixture(resource.clone(), &cancellation)?;
    assert_eq!(
        payload
            .background_removal_resource()
            .ok_or("background-removal resource projection is missing")?
            .semantic_digest_sha256(),
        resource.semantic_digest_sha256()
    );
    assert_eq!(
        payload.resident_parts()?.resident_bytes()?,
        payload.resident_bytes()
    );

    let memory_before_cancellation = backend.memory_snapshot();
    let cancelled = CancellationToken::default();
    cancelled.cancel();
    assert!(matches!(
        resource.encode_image(
            &backend,
            &image,
            &backend.execution_context(
                StreamId::DEFAULT,
                authority.authorize_workspace(workspace_bytes)?,
                &cancelled,
            ),
        ),
        Err(NativeBackgroundRemovalError::Cancelled)
    ));
    assert!(matches!(
        NativeModelPayload::background_removal_test_fixture(resource, &cancelled),
        Err(NativeModelPayloadError::Tensor(
            sim_tensor::TensorError::Cancelled
        ))
    ));
    assert_eq!(backend.memory_snapshot(), memory_before_cancellation);
    Ok(())
}

fn assert_depth_anything_3_checkpoint_projection(
    oracle: &serde_json::Value,
    profile: &str,
    dtype: &str,
    resource: &NativeDepthAnything3Resource,
    cancellation: &CancellationToken,
) -> Result<(), Box<dyn Error>> {
    let expected = oracle
        .pointer(&format!("/checkpoint_projection/{profile}/{dtype}"))
        .ok_or("DA3 checkpoint projection oracle is missing")?;
    assert_eq!(
        expected.get("ordering").and_then(serde_json::Value::as_str),
        Some("utf8-key-ascending")
    );
    let actual = reduced_depth_anything_3_checkpoint_parity_for_fixture(resource, cancellation)?;
    assert_eq!(
        u64::try_from(actual.states.len())?,
        expected
            .get("key_count")
            .and_then(serde_json::Value::as_u64)
            .ok_or("DA3 checkpoint projection key count is missing")?
    );
    let expected_states = expected
        .get("states")
        .and_then(serde_json::Value::as_array)
        .ok_or("DA3 checkpoint state projection list is missing")?;
    assert_eq!(actual.states.len(), expected_states.len());
    for (actual, expected) in actual.states.iter().zip(expected_states) {
        assert_eq!(
            actual.key,
            expected
                .get("key")
                .and_then(serde_json::Value::as_str)
                .ok_or("DA3 projected checkpoint key is missing")?
        );
        let expected_shape = expected
            .get("shape")
            .and_then(serde_json::Value::as_array)
            .ok_or("DA3 projected checkpoint shape is missing")?
            .iter()
            .map(|dimension| {
                dimension
                    .as_u64()
                    .ok_or("DA3 projected checkpoint dimension is invalid")
            })
            .collect::<Result<Vec<_>, _>>()?;
        assert_eq!(actual.shape, expected_shape);
        assert_eq!(
            actual.source_sha256,
            expected
                .get("source_sha256")
                .and_then(serde_json::Value::as_str)
                .ok_or("DA3 checkpoint state source digest is missing")?
        );
        assert_eq!(
            actual.projected_f32_sha256,
            expected
                .get("projected_f32_sha256")
                .and_then(serde_json::Value::as_str)
                .ok_or("DA3 checkpoint state projected digest is missing")?
        );
    }
    assert_eq!(
        actual.source_sha256,
        expected
            .get("source_sha256")
            .and_then(serde_json::Value::as_str)
            .ok_or("DA3 checkpoint source digest is missing")?
    );
    assert_eq!(
        actual.projected_f32_sha256,
        expected
            .get("projected_f32_sha256")
            .and_then(serde_json::Value::as_str)
            .ok_or("DA3 projected checkpoint digest is missing")?
    );
    Ok(())
}

#[test]
fn native_depth_anything_3_reduced_resources_execute_and_publish_typed_geometry()
-> Result<(), Box<dyn Error>> {
    let manifest: serde_json::Value = serde_json::from_str(DEPTH_ANYTHING_3_RESOURCE_FIXTURE)?;
    let oracle: serde_json::Value = serde_json::from_str(DEPTH_ANYTHING_3_RESOURCE_ORACLE)?;
    let provenance: serde_json::Value = serde_json::from_str(DEPTH_ANYTHING_3_RESOURCE_PROVENANCE)?;
    assert_eq!(
        manifest
            .get("oracle_domain")
            .and_then(serde_json::Value::as_str),
        oracle.get("format").and_then(serde_json::Value::as_str)
    );
    let generator_sha256 = format!("{:x}", Sha256::digest(DEPTH_ANYTHING_3_RESOURCE_GENERATOR));
    let source_graph_sha256 = format!(
        "{:x}",
        Sha256::digest(DEPTH_ANYTHING_3_RESOURCE_SOURCE_GRAPH)
    );
    let oracle_sha256 = format!("{:x}", Sha256::digest(DEPTH_ANYTHING_3_RESOURCE_ORACLE));
    for document in [&manifest, &provenance] {
        assert_eq!(
            document
                .get("generator_sha256")
                .and_then(serde_json::Value::as_str),
            Some(generator_sha256.as_str())
        );
        assert_eq!(
            (if cfg!(all(
                target_os = "linux",
                target_arch = "x86_64",
                target_env = "gnu"
            )) {
                document.pointer("/oracle_platform_sha256/oracle-linux-gnu-x86_64.json")
            } else {
                document.get("oracle_sha256")
            })
            .and_then(serde_json::Value::as_str),
            Some(oracle_sha256.as_str())
        );
        assert_eq!(
            document
                .get("source_graph_sha256")
                .and_then(serde_json::Value::as_str),
            Some(source_graph_sha256.as_str())
        );
    }
    assert_eq!(
        provenance
            .get("transcendental_boundary")
            .and_then(serde_json::Value::as_str),
        Some(
            "F32 camera atan, DPT positional sin/cos/pow, and canonical exponential oracle bits call the pinned macOS host libc atanf/sinf/cosf/powf/expf through Python ctypes; they are not claimed portable to another libc or platform."
        )
    );
    let expected_sources = BTreeMap::from([
        (
            "projects/comfy/ComfyUI/comfy_extras/nodes_depth_anything_3.py",
            sim_model::NODES_DEPTH_ANYTHING_3_SOURCE_SHA256,
        ),
        (
            "projects/comfy/ComfyUI/comfy/ldm/depth_anything_3/model.py",
            sim_model::DEPTH_ANYTHING_3_MODEL_SOURCE_SHA256,
        ),
        (
            "projects/comfy/ComfyUI/comfy/ldm/depth_anything_3/preprocess.py",
            sim_model::DEPTH_ANYTHING_3_PREPROCESS_SOURCE_SHA256,
        ),
        (
            "projects/comfy/ComfyUI/comfy/ldm/depth_anything_3/dpt.py",
            sim_model::DEPTH_ANYTHING_3_DPT_SOURCE_SHA256,
        ),
        (
            "projects/comfy/ComfyUI/comfy/ldm/depth_anything_3/camera.py",
            sim_model::DEPTH_ANYTHING_3_CAMERA_SOURCE_SHA256,
        ),
        (
            "projects/comfy/ComfyUI/comfy/ldm/depth_anything_3/ray_pose.py",
            sim_model::DEPTH_ANYTHING_3_RAY_POSE_SOURCE_SHA256,
        ),
        (
            "projects/comfy/ComfyUI/comfy/ldm/depth_anything_3/reference_view_selector.py",
            sim_model::DEPTH_ANYTHING_3_REFERENCE_VIEW_SOURCE_SHA256,
        ),
        (
            "projects/comfy/ComfyUI/comfy/ldm/depth_anything_3/transform.py",
            sim_model::DEPTH_ANYTHING_3_TRANSFORM_SOURCE_SHA256,
        ),
        (
            "projects/comfy/ComfyUI/comfy/image_encoders/dino2.py",
            sim_model::DEPTH_ANYTHING_3_DINO2_SOURCE_SHA256,
        ),
        (
            "projects/comfy/ComfyUI/comfy/model_detection.py",
            sim_model::DEPTH_ANYTHING_3_MODEL_DETECTION_SOURCE_SHA256,
        ),
        (
            "projects/comfy/ComfyUI/comfy/text_encoders/bert.py",
            "3f1f32353da95790285a10f452959a871aa949aab15a89b646a95abc6165955c",
        ),
        (
            "projects/comfy/ComfyUI/comfy/ldm/modules/attention.py",
            "436e1d91f8d5d84c5667e051cdf3ab2f91d8db25b66d88a084c89a202de0579e",
        ),
        (
            "projects/comfy/ComfyUI/comfy/utils.py",
            "8b8805ca837e20c922a846854156d10e214654f69df96be90969522f9def2bdb",
        ),
        (
            "projects/comfy/ComfyUI/comfy/ops.py",
            "9d8a4ec8357a9bfcd98dddbf06fcc2a0244643a392aacbe0970d945462c86a42",
        ),
        (
            "projects/comfy/ComfyUI/comfy/model_management.py",
            "c2ca243c80a5262ecafe19feb15cec22d4003c16e523b5376f543f0f75acabaa",
        ),
        (
            "projects/comfy/ComfyUI/comfy/supported_models.py",
            "3801a60d15fe0abf8573cfa60f90e796d773450370f80784f2e0603cda3ffd69",
        ),
        (
            "projects/comfy/ComfyUI/comfy/model_base.py",
            "99dc53baee665eca1a6aea70cfb9ab071d55784dff339b5e919dc14ae4fde8bd",
        ),
    ]);
    for document in [&oracle, &provenance] {
        let pinned = document
            .get("pinned_sources")
            .and_then(serde_json::Value::as_object)
            .ok_or("DA3 pinned sources are missing")?;
        assert_eq!(pinned.len(), expected_sources.len());
        for (path, digest) in &expected_sources {
            assert_eq!(
                pinned.get(*path).and_then(serde_json::Value::as_str),
                Some(*digest)
            );
        }
    }
    assert_ne!(
        oracle
            .pointer("/reference_fixture/saddle_balanced")
            .and_then(serde_json::Value::as_u64),
        oracle
            .pointer("/reference_fixture/saddle_sim_range")
            .and_then(serde_json::Value::as_u64),
        "the independent reference fixture must discriminate both saddle strategies"
    );
    let reference_tokens = fixture_raw_bits(
        oracle
            .pointer("/reference_fixture/token_bits")
            .ok_or("DA3 reference tokens are missing")?,
    )?
    .into_iter()
    .map(f32::from_bits)
    .collect::<Vec<_>>();
    for (name, strategy) in [
        ("first", NativeDepthAnything3ReferenceStrategy::First),
        ("middle", NativeDepthAnything3ReferenceStrategy::Middle),
        (
            "saddle_balanced",
            NativeDepthAnything3ReferenceStrategy::SaddleBalanced,
        ),
        (
            "saddle_sim_range",
            NativeDepthAnything3ReferenceStrategy::SaddleSimRange,
        ),
    ] {
        assert_eq!(
            u64::try_from(select_reduced_depth_anything_3_reference_for_fixture(
                &reference_tokens,
                4,
                strategy,
                &CancellationToken::default(),
            )?)?,
            oracle
                .pointer(&format!("/reference_fixture/{name}"))
                .and_then(serde_json::Value::as_u64)
                .ok_or("DA3 reference index is missing")?,
            "production reference selection diverged for {name}"
        );
    }

    let workspace_bytes = 256 * 1024 * 1024;
    let (backend, authority) = CpuWorkspaceAuthority::create_backend(workspace_bytes)?;
    let cancellation = CancellationToken::default();
    let context = backend.execution_context(
        StreamId::DEFAULT,
        authority.authorize_workspace(workspace_bytes)?,
        &cancellation,
    );
    let tensor_bits = |tensor: &Tensor,
                       context: &ExecutionContext<'_>|
     -> Result<Vec<u32>, Box<dyn Error>> {
        Ok(sim_tensor::generated_sim_operator_indirection_01::tensor_to_f32_with_context_exact_native(
            &backend,
            tensor,
            context,
        )?
        .into_iter()
        .map(f32::to_bits)
        .collect())
    };
    let image_bits = fixture_raw_bits(
        oracle
            .get("input_bits")
            .ok_or("DA3 input oracle is missing")?,
    )?;
    let image_values = image_bits
        .into_iter()
        .map(f32::from_bits)
        .collect::<Vec<_>>();
    let image = ImageTensor::from_f32(&backend, &context, 1, 4, 4, 3, &image_values)?;
    let mut dtype_identities = BTreeSet::new();
    let mut f32_resource = None;
    let mut resources = Vec::new();
    for dtype in [DType::F16, DType::Bf16, DType::F32] {
        let resource = NativeDepthAnything3Resource::from_reduced_fixture(
            &backend,
            deterministic_reduced_depth_anything_3_checkpoint(
                &backend,
                DepthAnything3FixtureProfile::Dpt,
                dtype,
                workspace_bytes,
                &context,
            )?,
            &context,
        )?;
        let dtype_name = match dtype {
            DType::F16 => "f16",
            DType::Bf16 => "bf16",
            DType::F32 => "f32",
            _ => return Err("unexpected DA3 fixture dtype".into()),
        };
        assert_depth_anything_3_checkpoint_projection(
            &oracle,
            "dpt",
            dtype_name,
            &resource,
            &cancellation,
        )?;
        let resource = Arc::new(resource);
        dtype_identities.insert(resource.semantic_digest_sha256().to_owned());
        if dtype == DType::F32 {
            f32_resource = Some(resource.clone());
        }
        resources.push((dtype, resource));
    }
    assert_eq!(dtype_identities.len(), 3);
    let resource = f32_resource.ok_or("F32 DA3 fixture was not retained")?;
    for (dtype, resource) in &resources {
        let dtype_name = match dtype {
            DType::F16 => "f16",
            DType::Bf16 => "bf16",
            DType::F32 => "f32",
            _ => return Err("unexpected DA3 execution dtype".into()),
        };
        let geometry = resource.execute(
            &backend,
            NativeDepthAnything3Invocation {
                image: &image,
                views_per_sample: 1,
                process_resolution: 4,
                resize_method: NativeDepthAnything3ResizeMethod::UpperBound,
                reference_strategy: NativeDepthAnything3ReferenceStrategy::First,
                use_ray_pose: false,
                ransac_seed: 17,
                extrinsics: None,
                intrinsics: None,
            },
            &context,
        )?;
        assert_eq!(geometry.depth.descriptor().shape(), &[1, 4, 4]);
        assert!(geometry.confidence.is_none());
        assert_eq!(
            geometry
                .sky
                .as_ref()
                .map(|value| value.descriptor().shape()),
            Some([1, 4, 4].as_slice())
        );
        for (actual, field) in [
            (&geometry.depth, "depth"),
            (
                geometry.sky.as_ref().ok_or("DA3 sky output is missing")?,
                "sky",
            ),
        ] {
            let pointer = if *dtype == DType::F32 {
                format!("/reduced_dpt/{field}/bits")
            } else {
                format!("/reduced_dpt/low_precision/{dtype_name}/{field}/bits")
            };
            assert_eq!(
                tensor_bits(actual, &context)?,
                fixture_raw_bits(
                    oracle
                        .pointer(&pointer)
                        .ok_or_else(|| format!("missing DA3 execution oracle {pointer}"))?,
                )?,
                "{dtype_name} projected execution diverged"
            );
        }
    }
    let nonsquare_values = fixture_raw_bits(
        oracle
            .pointer("/nonsquare_resize_projection/input_bits")
            .ok_or("DA3 non-square input oracle is missing")?,
    )?
    .into_iter()
    .map(f32::from_bits)
    .collect::<Vec<_>>();
    let nonsquare = ImageTensor::from_f32(&backend, &context, 1, 2, 4, 3, &nonsquare_values)?;
    for (name, resize_method) in [
        ("upper_bound", NativeDepthAnything3ResizeMethod::UpperBound),
        ("lower_bound", NativeDepthAnything3ResizeMethod::LowerBound),
    ] {
        let resized_geometry = resource.execute(
            &backend,
            NativeDepthAnything3Invocation {
                image: &nonsquare,
                views_per_sample: 1,
                process_resolution: 6,
                resize_method,
                reference_strategy: NativeDepthAnything3ReferenceStrategy::First,
                use_ray_pose: false,
                ransac_seed: 17,
                extrinsics: None,
                intrinsics: None,
            },
            &context,
        )?;
        assert_eq!(resized_geometry.depth.descriptor().shape(), &[1, 2, 4]);
        for (actual, field) in [
            (&resized_geometry.depth, "depth"),
            (
                resized_geometry
                    .sky
                    .as_ref()
                    .ok_or("DA3 non-square sky output is missing")?,
                "sky",
            ),
        ] {
            let pointer = format!("/nonsquare_resize_projection/cases/{name}/{field}/bits");
            assert_eq!(
                tensor_bits(actual, &context)?,
                fixture_raw_bits(
                    oracle
                        .pointer(&pointer)
                        .ok_or_else(|| format!("missing DA3 resize oracle {pointer}"))?,
                )?,
                "{name} preprocessing/final projection diverged"
            );
        }
    }
    let payload =
        NativeModelPayload::depth_anything_3_test_fixture(resource.clone(), &cancellation)?;
    assert_eq!(
        payload
            .depth_anything_3_resource()
            .map(|value| value.semantic_digest_sha256()),
        Some(resource.semantic_digest_sha256())
    );
    assert_eq!(
        payload.resident_parts()?.resident_bytes()?,
        payload.resident_bytes()
    );

    let multiview_values = fixture_raw_bits(
        oracle
            .get("multiview_input_bits")
            .ok_or("DA3 multiview input oracle is missing")?,
    )?
    .into_iter()
    .map(f32::from_bits)
    .collect::<Vec<_>>();
    let multiview = ImageTensor::from_f32(&backend, &context, 3, 4, 4, 3, &multiview_values)?;
    let dual = Arc::new(NativeDepthAnything3Resource::from_reduced_fixture(
        &backend,
        deterministic_reduced_depth_anything_3_checkpoint(
            &backend,
            DepthAnything3FixtureProfile::DualDpt,
            DType::F32,
            workspace_bytes,
            &context,
        )?,
        &context,
    )?);
    assert_depth_anything_3_checkpoint_projection(&oracle, "dualdpt", "f32", &dual, &cancellation)?;
    let dual_geometry = dual.execute(
        &backend,
        NativeDepthAnything3Invocation {
            image: &multiview,
            views_per_sample: 3,
            process_resolution: 4,
            resize_method: NativeDepthAnything3ResizeMethod::LowerBound,
            reference_strategy: NativeDepthAnything3ReferenceStrategy::SaddleSimRange,
            use_ray_pose: false,
            ransac_seed: 17,
            extrinsics: None,
            intrinsics: None,
        },
        &context,
    )?;
    assert_eq!(dual_geometry.depth.descriptor().shape(), &[3, 4, 4]);
    assert_eq!(
        dual_geometry
            .confidence
            .as_ref()
            .map(|value| value.descriptor().shape()),
        Some([3, 4, 4].as_slice())
    );
    assert!(dual_geometry.sky.is_none());
    assert_eq!(
        dual_geometry
            .extrinsics
            .as_ref()
            .map(|value| value.descriptor().shape()),
        Some([1, 3, 3, 4].as_slice())
    );
    assert_eq!(
        dual_geometry
            .intrinsics
            .as_ref()
            .map(|value| value.descriptor().shape()),
        Some([1, 3, 3, 3].as_slice())
    );
    assert_eq!(
        tensor_bits(&dual_geometry.depth, &context)?,
        fixture_raw_bits(
            oracle
                .pointer("/reduced_dualdpt/depth/bits")
                .ok_or("DA3 DualDPT depth oracle is missing")?,
        )?
    );
    assert_eq!(
        tensor_bits(
            dual_geometry
                .confidence
                .as_ref()
                .ok_or("DA3 DualDPT confidence output is missing")?,
            &context,
        )?,
        fixture_raw_bits(
            oracle
                .pointer("/reduced_dualdpt/confidence/bits")
                .ok_or("DA3 DualDPT confidence oracle is missing")?,
        )?
    );
    for (name, strategy) in [
        ("first", NativeDepthAnything3ReferenceStrategy::First),
        ("middle", NativeDepthAnything3ReferenceStrategy::Middle),
        (
            "saddle_balanced",
            NativeDepthAnything3ReferenceStrategy::SaddleBalanced,
        ),
        (
            "saddle_sim_range",
            NativeDepthAnything3ReferenceStrategy::SaddleSimRange,
        ),
    ] {
        let strategy_geometry = dual.execute(
            &backend,
            NativeDepthAnything3Invocation {
                image: &multiview,
                views_per_sample: 3,
                process_resolution: 4,
                resize_method: NativeDepthAnything3ResizeMethod::LowerBound,
                reference_strategy: strategy,
                use_ray_pose: false,
                ransac_seed: 17,
                extrinsics: None,
                intrinsics: None,
            },
            &context,
        )?;
        for (actual, field) in [
            (&strategy_geometry.depth, "depth"),
            (
                strategy_geometry
                    .confidence
                    .as_ref()
                    .ok_or("DA3 strategy confidence is missing")?,
                "confidence",
            ),
            (
                strategy_geometry
                    .extrinsics
                    .as_ref()
                    .ok_or("DA3 strategy extrinsics are missing")?,
                "camera/extrinsics",
            ),
            (
                strategy_geometry
                    .intrinsics
                    .as_ref()
                    .ok_or("DA3 strategy intrinsics are missing")?,
                "camera/intrinsics",
            ),
        ] {
            let pointer = format!("/reduced_dualdpt/reference_strategies/{name}/{field}/bits");
            assert_eq!(
                tensor_bits(actual, &context)?,
                fixture_raw_bits(
                    oracle
                        .pointer(&pointer)
                        .ok_or_else(|| format!("missing DA3 strategy oracle {pointer}"))?,
                )?,
                "reference strategy {name} did not preserve source reorder/restore"
            );
        }
    }
    assert_eq!(
        tensor_bits(
            dual_geometry
                .extrinsics
                .as_ref()
                .ok_or("DA3 decoded extrinsics are missing")?,
            &context,
        )?,
        fixture_raw_bits(
            oracle
                .pointer("/reduced_dualdpt/camera/extrinsics/bits")
                .ok_or("DA3 decoded extrinsics oracle is missing")?,
        )?
    );
    assert_eq!(
        tensor_bits(
            dual_geometry
                .intrinsics
                .as_ref()
                .ok_or("DA3 decoded intrinsics are missing")?,
            &context,
        )?,
        fixture_raw_bits(
            oracle
                .pointer("/reduced_dualdpt/camera/intrinsics/bits")
                .ok_or("DA3 decoded intrinsics oracle is missing")?,
        )?
    );

    let oracle_tensor = |pointer: &str, shape: &[u64]| -> Result<Tensor, Box<dyn Error>> {
        let values = fixture_raw_bits(
            oracle
                .pointer(pointer)
                .ok_or_else(|| format!("missing DA3 tensor oracle {pointer}"))?,
        )?
        .into_iter()
        .map(f32::from_bits)
        .collect::<Vec<_>>();
        Ok(tensor_from_f32_with_context_exact_native(
            &backend,
            shape,
            &values,
            DType::F32,
            backend.device(),
            &context,
        )?)
    };
    let camera_extrinsics = oracle_tensor("/camera_inputs/extrinsics/bits", &[1, 3, 3, 4])?;
    let camera_intrinsics = oracle_tensor("/camera_inputs/intrinsics/bits", &[1, 3, 3, 3])?;
    let supplied_camera_geometry = dual
        .execute(
            &backend,
            NativeDepthAnything3Invocation {
                image: &multiview,
                views_per_sample: 3,
                process_resolution: 4,
                resize_method: NativeDepthAnything3ResizeMethod::LowerBound,
                reference_strategy: NativeDepthAnything3ReferenceStrategy::SaddleSimRange,
                use_ray_pose: false,
                ransac_seed: 17,
                extrinsics: Some(&camera_extrinsics),
                intrinsics: Some(&camera_intrinsics),
            },
            &context,
        )
        .map_err(|error| -> Box<dyn Error> {
            format!("DA3 supplied-camera execution failed: {error}").into()
        })?;
    for (actual, pointer) in [
        (
            &supplied_camera_geometry.depth,
            "/reduced_dualdpt/supplied_camera_depth/bits",
        ),
        (
            supplied_camera_geometry
                .confidence
                .as_ref()
                .ok_or("DA3 supplied-camera confidence is missing")?,
            "/reduced_dualdpt/supplied_camera_confidence/bits",
        ),
        (
            supplied_camera_geometry
                .extrinsics
                .as_ref()
                .ok_or("DA3 supplied-camera extrinsics are missing")?,
            "/reduced_dualdpt/supplied_camera/extrinsics/bits",
        ),
        (
            supplied_camera_geometry
                .intrinsics
                .as_ref()
                .ok_or("DA3 supplied-camera intrinsics are missing")?,
            "/reduced_dualdpt/supplied_camera/intrinsics/bits",
        ),
    ] {
        assert_eq!(
            tensor_bits(actual, &context)?,
            fixture_raw_bits(
                oracle
                    .pointer(pointer)
                    .ok_or_else(|| format!("missing DA3 supplied-camera oracle {pointer}"))?,
            )?,
            "{pointer}: supplied-camera output diverged"
        );
    }

    let ransac_address = RngStreamAddress::new(
        "task390",
        "fixture",
        "depth-anything-3-ray-pose",
        0,
        "reduced-ray-pose",
        0,
        0,
        RetryRngPolicy::Replay,
    )?;
    let ray_context = ExecutionContext {
        stream: context.stream,
        scratch: context.scratch.clone(),
        rng_phase: Some(&ransac_address),
        cancellation: context.cancellation,
    };
    let (ray_geometry, ray_trace) = dual.execute_with_test_trace(
        &backend,
        NativeDepthAnything3Invocation {
            image: &multiview,
            views_per_sample: 3,
            process_resolution: 4,
            resize_method: NativeDepthAnything3ResizeMethod::LowerBound,
            reference_strategy: NativeDepthAnything3ReferenceStrategy::SaddleSimRange,
            use_ray_pose: true,
            ransac_seed: 17,
            extrinsics: None,
            intrinsics: None,
        },
        &ray_context,
    )?;
    for (actual, pointer) in [
        (
            &ray_trace.raw_ray,
            "/reduced_dualdpt/ray_pose_trace/pre_geometry_ray/bits",
        ),
        (
            &ray_trace.raw_ray_confidence,
            "/reduced_dualdpt/ray_pose_trace/pre_geometry_confidence/bits",
        ),
    ] {
        let document_pointer = pointer
            .strip_suffix("/bits")
            .ok_or("DA3 ray trace pointer has no bits suffix")?;
        let mut expected_shape = oracle
            .pointer(&format!("{document_pointer}/shape"))
            .and_then(Value::as_array)
            .ok_or_else(|| format!("missing DA3 ray trace shape {document_pointer}"))?
            .iter()
            .map(|value| {
                value
                    .as_u64()
                    .ok_or_else(|| format!("invalid DA3 ray trace shape {document_pointer}"))
            })
            .collect::<Result<Vec<_>, _>>()?;
        expected_shape.insert(0, 1);
        assert_eq!(actual.descriptor().shape(), expected_shape);
        require_exact_fixture_bits(
            pointer,
            &tensor_bits(actual, &ray_context)?,
            &fixture_raw_bits(
                oracle
                    .pointer(pointer)
                    .ok_or_else(|| format!("missing DA3 ray trace oracle {pointer}"))?,
            )?,
        )?;
    }
    let raw_ray_values =
        sim_tensor::generated_sim_operator_indirection_01::tensor_to_f32_with_context_exact_native(
            &backend,
            &ray_trace.raw_ray,
            &ray_context,
        )?;
    let raw_confidence_values =
        sim_tensor::generated_sim_operator_indirection_01::tensor_to_f32_with_context_exact_native(
            &backend,
            &ray_trace.raw_ray_confidence,
            &ray_context,
        )?;
    let admission = oracle
        .pointer("/reduced_dualdpt/ray_pose_trace/admission")
        .ok_or("DA3 ray-pose admission trace is missing")?;
    assert_eq!(
        admission.get("candidate_count").and_then(Value::as_u64),
        Some(76)
    );
    assert_eq!(
        admission
            .pointer("/confidence_ordering/source")
            .and_then(Value::as_str),
        Some("torch.argsort(descending=True, stable=False-default)")
    );
    assert_eq!(
        admission
            .pointer("/confidence_ordering/native_owner")
            .and_then(Value::as_str),
        Some("argsort_with_context_exact_native(descending=true, stable=false)")
    );
    assert_eq!(
        admission
            .pointer("/confidence_ordering/tied_order_pinned")
            .and_then(Value::as_bool),
        Some(false)
    );
    let admission_views = admission
        .get("views")
        .and_then(Value::as_array)
        .ok_or("DA3 ray-pose admission views are missing")?;
    assert_eq!(admission_views.len(), 3);
    for (view, expected) in admission_views.iter().enumerate() {
        let confidence_start = view * 256;
        let confidence_end = confidence_start + 256;
        let confidence = raw_confidence_values
            .get(confidence_start..confidence_end)
            .ok_or("DA3 ray confidence view is unavailable")?;
        assert_eq!(
            expected.get("confidence_count").and_then(Value::as_u64),
            Some(256)
        );
        assert_eq!(
            expected
                .get("confidence_all_finite_positive")
                .and_then(Value::as_bool),
            Some(true)
        );
        assert_eq!(
            expected
                .get("confidence_all_bit_distinct")
                .and_then(Value::as_bool),
            Some(true)
        );
        assert!(
            confidence
                .iter()
                .all(|value| value.is_finite() && *value > 0.0)
        );
        let mut sorted_confidence = confidence.to_vec();
        sorted_confidence.sort_by(f32::total_cmp);
        assert!(
            sorted_confidence
                .windows(2)
                .all(|pair| pair[0].to_bits() != pair[1].to_bits())
        );
        let minimum_ulp_gap = sorted_confidence
            .windows(2)
            .map(|pair| pair[1].to_bits() - pair[0].to_bits())
            .min()
            .ok_or("DA3 ray confidence ULP gap is unavailable")?;
        let minimum_value_gap = sorted_confidence
            .windows(2)
            .map(|pair| pair[1] - pair[0])
            .min_by(f32::total_cmp)
            .ok_or("DA3 ray confidence value gap is unavailable")?;
        assert_eq!(
            u64::from(minimum_ulp_gap),
            expected
                .get("minimum_adjacent_ulp_gap")
                .and_then(Value::as_u64)
                .ok_or("DA3 ray confidence ULP gap oracle is missing")?
        );
        assert_eq!(
            u64::from(minimum_value_gap.to_bits()),
            expected
                .get("minimum_adjacent_value_gap_bits")
                .and_then(Value::as_u64)
                .ok_or("DA3 ray confidence value gap oracle is missing")?
        );
        let ray_start = view * 256 * 6;
        let ray_end = ray_start + 256 * 6;
        let ray_z = raw_ray_values
            .get(ray_start..ray_end)
            .ok_or("DA3 ray view is unavailable")?
            .chunks_exact(6)
            .map(|ray| {
                ray.get(2)
                    .copied()
                    .ok_or("DA3 ray z lane is unavailable")
                    .map(f32::abs)
            })
            .collect::<Result<Vec<_>, _>>()?;
        assert_eq!(ray_z.len(), 256);
        assert_eq!(
            expected.get("ray_z_all_valid").and_then(Value::as_bool),
            Some(true)
        );
        assert!(
            ray_z
                .iter()
                .all(|value| value.is_finite() && *value > 1.0e-4)
        );
        let minimum_ray_z = ray_z
            .into_iter()
            .min_by(f32::total_cmp)
            .ok_or("DA3 ray z minimum is unavailable")?;
        assert_eq!(
            u64::from(minimum_ray_z.to_bits()),
            expected
                .get("minimum_ray_z_abs_bits")
                .and_then(Value::as_u64)
                .ok_or("DA3 ray z minimum oracle is missing")?
        );
    }
    let expected_samples = oracle
        .pointer("/reduced_dualdpt/ray_pose_trace/samples")
        .and_then(Value::as_array)
        .ok_or("DA3 RANSAC samples are missing")?
        .iter()
        .map(|row| {
            row.as_array()
                .ok_or("DA3 RANSAC sample row is invalid")?
                .iter()
                .map(|value| value.as_u64().ok_or("DA3 RANSAC sample is invalid"))
                .collect::<Result<Vec<_>, _>>()
        })
        .collect::<Result<Vec<_>, _>>()?;
    assert_eq!(ray_trace.ransac_samples, expected_samples);
    let index_rows_sha256 = |domain: &str, rows: &[Vec<u64>]| {
        let mut digest = Sha256::new();
        digest.update((domain.len() as u64).to_le_bytes());
        digest.update(domain.as_bytes());
        digest.update((rows.len() as u64).to_le_bytes());
        for row in rows {
            digest.update((row.len() as u64).to_le_bytes());
            for value in row {
                digest.update(value.to_le_bytes());
            }
        }
        format!("{:x}", digest.finalize())
    };
    let samples_domain = oracle
        .pointer("/reduced_dualdpt/ray_pose_trace/samples_sha256_domain")
        .and_then(Value::as_str)
        .ok_or("DA3 RANSAC sample SHA domain is missing")?;
    assert_eq!(
        index_rows_sha256(samples_domain, &ray_trace.ransac_samples),
        oracle
            .pointer("/reduced_dualdpt/ray_pose_trace/samples_sha256")
            .and_then(Value::as_str)
            .ok_or("DA3 RANSAC sample SHA is missing")?
    );
    assert_eq!(
        oracle
            .pointer("/reduced_dualdpt/ray_pose_trace/profile_version")
            .and_then(Value::as_u64),
        Some(2)
    );
    assert_eq!(
        oracle
            .pointer("/reduced_dualdpt/ray_pose_trace/algorithm")
            .and_then(Value::as_str),
        Some("mt19937")
    );
    assert_eq!(
        oracle
            .pointer("/reduced_dualdpt/ray_pose_trace/seed")
            .and_then(Value::as_u64),
        Some(17)
    );
    for (pointer, expected) in [
        ("workflow", "task390"),
        ("attempt", "fixture"),
        ("node", "depth-anything-3-ray-pose"),
        ("phase", "reduced-ray-pose"),
        ("retry_policy", "replay"),
        ("device_kind", "cpu"),
    ] {
        assert_eq!(
            oracle
                .pointer(&format!(
                    "/reduced_dualdpt/ray_pose_trace/address/{pointer}"
                ))
                .and_then(Value::as_str),
            Some(expected)
        );
    }
    let expected_views = oracle
        .pointer("/reduced_dualdpt/ray_pose_trace/views")
        .and_then(Value::as_array)
        .ok_or("DA3 RANSAC view traces are missing")?;
    assert_eq!(ray_trace.ransac_views.len(), expected_views.len());
    for (actual, expected) in ray_trace.ransac_views.iter().zip(expected_views) {
        let candidates = expected
            .get("candidate_indices")
            .and_then(Value::as_array)
            .ok_or("DA3 RANSAC candidates are missing")?
            .iter()
            .map(|value| value.as_u64().ok_or("DA3 RANSAC candidate is invalid"))
            .collect::<Result<Vec<_>, _>>()?;
        assert_eq!(actual.candidate_indices, candidates);
        assert_eq!(
            actual.best_iteration,
            expected
                .get("best_iteration")
                .and_then(Value::as_u64)
                .ok_or("DA3 RANSAC best iteration is missing")?
        );
        assert_eq!(
            actual.best_inliers.len() as u64,
            expected
                .get("best_inlier_count")
                .and_then(Value::as_u64)
                .ok_or("DA3 RANSAC inlier count is missing")?
        );
        assert_eq!(
            u64::from(actual.best_score_bits),
            expected
                .get("best_score_bits")
                .and_then(Value::as_u64)
                .ok_or("DA3 RANSAC best score is missing")?
        );
        assert_eq!(
            actual.fallback,
            expected
                .get("fallback")
                .and_then(Value::as_bool)
                .ok_or("DA3 RANSAC fallback disposition is missing")?
        );
        for (phase, actual_values) in [
            (
                "normalized_homography_bits",
                actual.normalized_homography.as_slice(),
            ),
            (
                "homography_post_sign_bits",
                actual.signed_homography.as_slice(),
            ),
            ("rotation_bits", actual.rotation.as_slice()),
            ("lower_bits", actual.lower.as_slice()),
            ("c2w_pre_inverse_bits", actual.c2w_pre_inverse.as_slice()),
        ] {
            let expected_values = fixture_raw_bits(
                expected
                    .get(phase)
                    .ok_or_else(|| format!("DA3 RANSAC {phase} is missing"))?,
            )?
            .into_iter()
            .map(f32::from_bits)
            .collect::<Vec<_>>();
            assert_eq!(actual_values.len(), expected_values.len());
            for (lane, (actual_value, expected_value)) in actual_values
                .iter()
                .copied()
                .zip(expected_values)
                .enumerate()
            {
                let tolerance = 2.5e-3_f32.max(expected_value.abs() * 2.5e-3);
                assert!(
                    (actual_value - expected_value).abs() <= tolerance,
                    "DA3 RANSAC view phase {phase}[{lane}]: {actual_value} != {expected_value}"
                );
            }
        }
        let inlier_domain = expected
            .get("best_inliers_sha256_domain")
            .and_then(Value::as_str)
            .ok_or("DA3 RANSAC inlier SHA domain is missing")?;
        assert_eq!(
            index_rows_sha256(inlier_domain, std::slice::from_ref(&actual.best_inliers)),
            expected
                .get("best_inliers_sha256")
                .and_then(Value::as_str)
                .ok_or("DA3 RANSAC inlier SHA is missing")?
        );
    }
    assert_eq!(
        tensor_bits(&ray_geometry.depth, &ray_context)?,
        fixture_raw_bits(
            oracle
                .pointer("/reduced_dualdpt/ray_depth/bits")
                .ok_or("DA3 ray depth oracle is missing")?,
        )?
    );
    assert_eq!(
        tensor_bits(
            ray_geometry
                .confidence
                .as_ref()
                .ok_or("DA3 ray confidence is missing")?,
            &ray_context,
        )?,
        fixture_raw_bits(
            oracle
                .pointer("/reduced_dualdpt/ray_confidence/bits")
                .ok_or("DA3 ray confidence oracle is missing")?,
        )?
    );
    for (actual, pointer) in [
        (
            ray_geometry
                .extrinsics
                .as_ref()
                .ok_or("DA3 ray extrinsics are missing")?,
            "/reduced_dualdpt/ray_extrinsics/bits",
        ),
        (
            ray_geometry
                .intrinsics
                .as_ref()
                .ok_or("DA3 ray intrinsics are missing")?,
            "/reduced_dualdpt/ray_intrinsics/bits",
        ),
    ] {
        let expected = fixture_raw_bits(
            oracle
                .pointer(pointer)
                .ok_or_else(|| format!("missing DA3 ray geometry oracle {pointer}"))?,
        )?
        .into_iter()
        .map(f32::from_bits)
        .collect::<Vec<_>>();
        let actual = sim_tensor::generated_sim_operator_indirection_01::tensor_to_f32_with_context_exact_native(
            &backend,
            actual,
            &ray_context,
        )?;
        assert_eq!(actual.len(), expected.len());
        for (actual, expected) in actual.into_iter().zip(expected) {
            let tolerance = 2.5e-3_f32.max(expected.abs() * 2.5e-3);
            assert!(
                (actual - expected).abs() <= tolerance,
                "{pointer}: {actual} != {expected}"
            );
        }
    }

    let public_geometry_identity = |geometry: &sim_model::NativeDepthAnything3Geometry,
                                    context: &ExecutionContext<'_>|
     -> Result<String, Box<dyn Error>> {
        let mut hasher = Sha256::new();
        for tensor in [
            Some(&geometry.depth),
            geometry.confidence.as_ref(),
            geometry.sky.as_ref(),
            geometry.extrinsics.as_ref(),
            geometry.intrinsics.as_ref(),
        ]
        .into_iter()
        .flatten()
        {
            for value in sim_tensor::generated_sim_operator_indirection_01::tensor_to_f32_with_context_exact_native(
                &backend,
                tensor,
                context,
            )? {
                hasher.update(value.to_le_bytes());
            }
        }
        Ok(format!("{:x}", hasher.finalize()))
    };
    let mutations = oracle
        .get("full_path_mutations")
        .and_then(serde_json::Value::as_object)
        .ok_or("DA3 full-path mutations are missing")?;
    for (name, mutation) in mutations {
        let execution = mutation
            .get("execution")
            .and_then(serde_json::Value::as_str)
            .ok_or("DA3 mutation execution is missing")?;
        let profile = if execution == "dpt" {
            DepthAnything3FixtureProfile::Dpt
        } else {
            DepthAnything3FixtureProfile::DualDpt
        };
        let mut checkpoint = deterministic_reduced_depth_anything_3_checkpoint(
            &backend,
            profile,
            DType::F32,
            workspace_bytes,
            &context,
        )?;
        mutate_reduced_depth_anything_3_checkpoint(
            &backend,
            &mut checkpoint,
            DepthAnything3FixtureMutation {
                state_key: mutation
                    .get("state_key")
                    .and_then(serde_json::Value::as_str)
                    .ok_or("DA3 mutation state key is missing")?,
                lane: usize::try_from(
                    mutation
                        .get("lane")
                        .and_then(serde_json::Value::as_u64)
                        .ok_or("DA3 mutation lane is missing")?,
                )?,
                delta: f32::from_bits(u32::try_from(
                    mutation
                        .get("delta_bits")
                        .and_then(serde_json::Value::as_u64)
                        .ok_or("DA3 mutation delta is missing")?,
                )?),
            },
            &context,
        )?;
        let mutated =
            NativeDepthAnything3Resource::from_reduced_fixture(&backend, checkpoint, &context)?;
        let (input, views, camera, use_ray, execution_context) = match execution {
            "dpt" => (&image, 1, None, false, &context),
            "camera" => (
                &multiview,
                3,
                Some((&camera_extrinsics, &camera_intrinsics)),
                false,
                &context,
            ),
            "ray" => (&multiview, 3, None, true, &ray_context),
            "dual" => (&multiview, 3, None, false, &context),
            _ => return Err(format!("unknown DA3 mutation execution {execution}").into()),
        };
        let invocation = NativeDepthAnything3Invocation {
            image: input,
            views_per_sample: views,
            process_resolution: 4,
            resize_method: NativeDepthAnything3ResizeMethod::LowerBound,
            reference_strategy: NativeDepthAnything3ReferenceStrategy::SaddleSimRange,
            use_ray_pose: use_ray,
            ransac_seed: 17,
            extrinsics: camera.map(|camera| camera.0),
            intrinsics: camera.map(|camera| camera.1),
        };
        let (geometry, mutation_trace) = if execution == "ray" {
            let (geometry, trace) =
                mutated.execute_with_test_trace(&backend, invocation, execution_context)?;
            (geometry, Some(trace))
        } else {
            (
                mutated.execute(&backend, invocation, execution_context)?,
                None,
            )
        };
        let actual_identity = public_geometry_identity(&geometry, execution_context)?;
        if execution != "ray" {
            assert_eq!(
                Some(actual_identity.as_str()),
                mutation
                    .get("output_identity_sha256")
                    .and_then(serde_json::Value::as_str),
                "DA3 mutation {name} diverged from the source-equation oracle"
            );
        }
        let changes_output = mutation
            .get("changes_output")
            .and_then(serde_json::Value::as_bool)
            .ok_or("DA3 mutation disposition is missing")?;
        if execution == "ray" {
            assert!(changes_output, "{name}");
            let trace = mutation_trace
                .as_ref()
                .ok_or("DA3 ray mutation trace is unavailable")?;
            let confidence = geometry
                .confidence
                .as_ref()
                .ok_or("DA3 ray mutation confidence is unavailable")?;
            for (phase, actual) in [
                ("depth", &geometry.depth),
                ("confidence", confidence),
                ("raw_ray", &trace.raw_ray),
                ("raw_ray_confidence", &trace.raw_ray_confidence),
            ] {
                require_exact_fixture_bits(
                    &format!("DA3 ray mutation {phase}"),
                    &tensor_bits(actual, execution_context)?,
                    &fixture_raw_bits(
                        mutation
                            .get(phase)
                            .and_then(|value| value.get("bits"))
                            .ok_or("DA3 ray mutation exact phase is missing")?,
                    )?,
                )?;
            }
            assert_ne!(
                tensor_bits(&trace.raw_ray, execution_context)?,
                tensor_bits(&ray_trace.raw_ray, &ray_context)?,
                "DA3 ray mutation must change the production raw ray"
            );
            assert_eq!(
                mutation
                    .get("source_raw_ray_changed")
                    .and_then(serde_json::Value::as_bool),
                Some(true)
            );
            assert_eq!(
                mutation
                    .get("source_geometry_changed")
                    .and_then(serde_json::Value::as_bool),
                Some(true)
            );
            let expected_trace = mutation
                .get("ransac_trace")
                .ok_or("DA3 ray mutation RANSAC trace is missing")?;
            let expected_samples = expected_trace
                .get("samples")
                .and_then(Value::as_array)
                .ok_or("DA3 ray mutation samples are missing")?
                .iter()
                .map(|row| {
                    row.as_array()
                        .ok_or("DA3 ray mutation sample row is invalid")?
                        .iter()
                        .map(|value| value.as_u64().ok_or("DA3 ray mutation sample is invalid"))
                        .collect::<Result<Vec<_>, _>>()
                })
                .collect::<Result<Vec<_>, _>>()?;
            assert_eq!(trace.ransac_samples, expected_samples);
            let expected_views = expected_trace
                .get("views")
                .and_then(Value::as_array)
                .ok_or("DA3 ray mutation view traces are missing")?;
            assert_eq!(trace.ransac_views.len(), expected_views.len());
            for (actual, expected) in trace.ransac_views.iter().zip(expected_views) {
                let candidates = expected
                    .get("candidate_indices")
                    .and_then(Value::as_array)
                    .ok_or("DA3 ray mutation candidates are missing")?
                    .iter()
                    .map(|value| {
                        value
                            .as_u64()
                            .ok_or("DA3 ray mutation candidate is invalid")
                    })
                    .collect::<Result<Vec<_>, _>>()?;
                assert_eq!(actual.candidate_indices, candidates);
                assert_eq!(
                    actual.best_iteration,
                    expected
                        .get("best_iteration")
                        .and_then(Value::as_u64)
                        .ok_or("DA3 ray mutation best iteration is missing")?
                );
                assert_eq!(
                    actual.best_inliers.len() as u64,
                    expected
                        .get("best_inlier_count")
                        .and_then(Value::as_u64)
                        .ok_or("DA3 ray mutation inlier count is missing")?
                );
                assert_eq!(
                    u64::from(actual.best_score_bits),
                    expected
                        .get("best_score_bits")
                        .and_then(Value::as_u64)
                        .ok_or("DA3 ray mutation best score is missing")?
                );
                assert_eq!(
                    actual.fallback,
                    expected
                        .get("fallback")
                        .and_then(Value::as_bool)
                        .ok_or("DA3 ray mutation fallback is missing")?
                );
                let inlier_domain = expected
                    .get("best_inliers_sha256_domain")
                    .and_then(Value::as_str)
                    .ok_or("DA3 ray mutation inlier domain is missing")?;
                assert_eq!(
                    index_rows_sha256(inlier_domain, std::slice::from_ref(&actual.best_inliers)),
                    expected
                        .get("best_inliers_sha256")
                        .and_then(Value::as_str)
                        .ok_or("DA3 ray mutation inlier SHA is missing")?
                );
                for (phase, actual_values) in [
                    (
                        "normalized_homography_bits",
                        actual.normalized_homography.as_slice(),
                    ),
                    (
                        "homography_post_sign_bits",
                        actual.signed_homography.as_slice(),
                    ),
                    ("rotation_bits", actual.rotation.as_slice()),
                    ("lower_bits", actual.lower.as_slice()),
                    ("c2w_pre_inverse_bits", actual.c2w_pre_inverse.as_slice()),
                ] {
                    let expected_values = fixture_raw_bits(
                        expected
                            .get(phase)
                            .ok_or("DA3 ray mutation continuous phase is missing")?,
                    )?
                    .into_iter()
                    .map(f32::from_bits)
                    .collect::<Vec<_>>();
                    assert_eq!(actual_values.len(), expected_values.len());
                    for (lane, (actual, expected)) in actual_values
                        .iter()
                        .copied()
                        .zip(expected_values)
                        .enumerate()
                    {
                        let tolerance = 2.5e-3_f32.max(expected.abs() * 2.5e-3);
                        assert!(
                            (actual - expected).abs() <= tolerance,
                            "DA3 ray mutation {phase}[{lane}]: {actual} != {expected}"
                        );
                    }
                }
            }
            for (actual, field) in [
                (
                    geometry
                        .extrinsics
                        .as_ref()
                        .ok_or("DA3 mutated ray extrinsics are missing")?,
                    "extrinsics",
                ),
                (
                    geometry
                        .intrinsics
                        .as_ref()
                        .ok_or("DA3 mutated ray intrinsics are missing")?,
                    "intrinsics",
                ),
            ] {
                let actual = sim_tensor::generated_sim_operator_indirection_01::tensor_to_f32_with_context_exact_native(
                    &backend,
                    actual,
                    execution_context,
                )?;
                let expected = fixture_raw_bits(
                    mutation
                        .pointer(&format!("/geometry/{field}/bits"))
                        .ok_or("DA3 ray mutation geometry is missing")?,
                )?
                .into_iter()
                .map(f32::from_bits)
                .collect::<Vec<_>>();
                assert_eq!(actual.len(), expected.len());
                for (lane, (actual, expected)) in actual.into_iter().zip(expected).enumerate() {
                    let tolerance = 2.5e-3_f32.max(expected.abs() * 2.5e-3);
                    assert!(
                        (actual - expected).abs() <= tolerance,
                        "DA3 ray mutation {field}[{lane}]: {actual} != {expected}"
                    );
                }
            }
            let baseline_actual_identity = public_geometry_identity(&ray_geometry, &ray_context)?;
            assert_ne!(actual_identity, baseline_actual_identity, "{name}");
        } else {
            let baseline_identity = match execution {
                "dpt" => oracle.pointer("/reduced_dpt/output_identity_sha256"),
                "camera" => {
                    oracle.pointer("/reduced_dualdpt/supplied_camera_output_identity_sha256")
                }
                _ => oracle.pointer("/reduced_dualdpt/output_identity_sha256"),
            }
            .and_then(serde_json::Value::as_str)
            .ok_or("DA3 mutation baseline identity is missing")?;
            assert_eq!(
                actual_identity != baseline_identity,
                changes_output,
                "{name}"
            );
        }
        if !changes_output {
            let baseline_digest = match profile {
                DepthAnything3FixtureProfile::Dpt => resource.semantic_digest_sha256(),
                DepthAnything3FixtureProfile::DualDpt => dual.semantic_digest_sha256(),
            };
            assert_ne!(
                mutated.semantic_digest_sha256(),
                baseline_digest,
                "forward-unused retained state must still change resource identity"
            );
        }
    }
    Ok(())
}

#[test]
fn val_node_closure_001() -> anyhow::Result<()> {
    use anyhow::{Context as _, ensure};
    use sim_nodes::{
        INACTIVE_NODE_CATALOG, NODE_CONTRACT_CATALOG, NodeRegistry, ObjectInfoRegistry,
        REGISTERED_NODE_CATALOG,
    };
    use sim_runtime::{
        NativeNodeBindingDisposition, PromptCompileError, PromptCompiler,
        generated_native_frontend_contracts,
    };
    use sim_types::PromptSubmission;

    let catalog = NodeRegistry::built_in()?;
    let object_info = ObjectInfoRegistry::from_node_registry(&catalog)?;
    let default_frontend = generated_native_frontend_contracts(None)?;
    let observe_profile = |provider: Option<Arc<dyn NativeDiffusionProvider>>| -> anyhow::Result<BTreeMap<String, Value>> {
        let frontend = provider.is_none().then_some(&default_frontend);
        let registry = generated_native_node_registry_projection(provider)?;
        registry.validate_comprehensive_bindings()?;
        ensure!(
            frontend.is_none_or(|frontend| frontend.len() == registry.descriptor_len()),
            "native frontend and runtime registries differ in size"
        );
        let compiler = PromptCompiler::new(&registry);
        let validate_rejection = |name: &str, expected: PromptCompileError| -> anyhow::Result<()> {
            let prompt: PromptSubmission = serde_json::from_value(json!({
                "prompt": {"1": {"class_type": name, "inputs": {}}}
            }))?;
            let actual = compiler.compile(prompt).err();
            ensure!(
                actual.as_ref() == Some(&expected),
                "{name} admission differed: {actual:?}"
            );
            Ok(())
        };
        let mut observations = BTreeMap::new();
        for (name, catalog_node) in catalog.registered().iter().chain(catalog.inactive()) {
            let source = object_info
                .nodes()
                .get(name)
                .with_context(|| format!("{name} has no source object-info projection"))?;
            ensure!(
                source.feature_id == catalog_node.feature_id
                    && source.source_schema.as_ref() == catalog.source_schema(name),
                "{name} source projection differs"
            );
            let runtime = registry.descriptor(name);
            if let Some(frontend) = frontend {
                let presentation = frontend.get(name);
                ensure!(presentation.is_some() == runtime.is_some(), "{name} is present in only one native projection");
                if let Some(presentation) = presentation {
                    ensure!(
                        Some(&presentation.runtime) == runtime
                            && presentation.graph.type_name == *name
                            && Some(presentation.disposition) == registry.binding_disposition(name)
                            && presentation.unavailable_reason.as_deref() == registry.unavailable_reason(name),
                        "{name} frontend and runtime projections differ"
                    );
                }
            }
            let Some(runtime) = runtime else {
                validate_rejection(
                    name,
                    PromptCompileError::UnknownNodeType {
                        node: NodeId::from("1"),
                        class_type: name.clone(),
                    },
                )?;
                let (admission, behavior) = if catalog_node.is_registered() {
                    ("missing_descriptor", "runtime_descriptor_missing")
                } else {
                    ensure!(
                        source.inactive_reason.as_ref().is_some_and(|reason| !reason.is_empty()),
                        "{name} has no source reason for its descriptor-only state"
                    );
                    ("descriptor_only", "source_inactive_rejected")
                };
                observations.insert(
                    name.clone(),
                    json!({
                        "runtime_admission": admission,
                        "compiler_rejection": "unknown_node_type",
                        "behavior": behavior,
                    }),
                );
                continue;
            };
            runtime
                .validate_exact_schema_v2()
                .with_context(|| format!("{name} has no exact runtime schema"))?;
            let disposition = registry
                .binding_disposition(name)
                .with_context(|| format!("{name} has no runtime binding"))?;
            let is_bound = registry.descriptor_is_bound(name);
            let admission = match disposition {
                NativeNodeBindingDisposition::Executable => {
                    ensure!(
                        catalog_node.is_registered() && is_bound,
                        "{name} has an invalid executable binding"
                    );
                    "executable"
                }
                NativeNodeBindingDisposition::ProviderRequired
                | NativeNodeBindingDisposition::Unavailable => {
                    ensure!(!is_bound, "{name} has an unavailable execution binding");
                    let reason = registry
                        .unavailable_reason(name)
                        .with_context(|| format!("{name} has no unavailable reason"))?;
                    validate_rejection(
                        name,
                        PromptCompileError::UnavailableNode {
                            node: NodeId::from("1"),
                            class_type: name.clone(),
                            reason: reason.to_owned(),
                        },
                    )?;
                    match disposition {
                        NativeNodeBindingDisposition::ProviderRequired => "provider_required",
                        _ => "unavailable",
                    }
                }
            };
            let behavior = if catalog_node.is_registered() {
                "source_execution_comparison_pending"
            } else {
                ensure!(
                    admission == "unavailable",
                    "{name} must remain descriptor-only"
                );
                "source_inactive_rejected"
            };
            observations.insert(
                name.clone(),
                json!({
                    "runtime_admission": admission,
                    "unavailable_reason": registry.unavailable_reason(name),
                    "implementation_namespace": registry.binding_implementation_namespace(name),
                    "runtime_schema_sha256": format!("{:x}", Sha256::digest(serde_json::to_vec(runtime)?)),
                    "behavior": behavior,
                }),
            );
        }

        Ok(observations)
    };
    let default = observe_profile(None)?;
    let diffusion_fixture = observe_profile(Some(Arc::new(NativeDiffusionFixture::checked_in())))?;
    let cases = catalog
        .registered()
        .iter()
        .chain(catalog.inactive())
        .map(|(name, descriptor)| {
            let source = object_info
                .nodes()
                .get(name)
                .with_context(|| format!("{name} is absent from source object-info"))?;
            let default = default
                .get(name)
                .with_context(|| format!("{name} is absent from the default profile report"))?;
            let diffusion_fixture = diffusion_fixture
                .get(name)
                .with_context(|| format!("{name} is absent from the diffusion profile report"))?;
            Ok((
                name,
                json!({
                    "feature_id": descriptor.feature_id,
                    "registered": descriptor.is_registered(),
                    "source_object_info_sha256": format!("{:x}", Sha256::digest(serde_json::to_vec(source)?)),
                    "profiles": {"default": default, "diffusion_fixture": diffusion_fixture},
                }),
            ))
        })
        .collect::<anyhow::Result<BTreeMap<_, _>>>()?;

    if let Some(path) = std::env::var_os("SIM_NODE_CLOSURE_RECEIPT") {
        let fixture_digests = [
            ("backend-nodes.csv", REGISTERED_NODE_CATALOG.as_bytes()),
            (
                "backend-inactive-nodes.csv",
                INACTIVE_NODE_CATALOG.as_bytes(),
            ),
            ("backend-node-contracts.json", NODE_CONTRACT_CATALOG),
        ]
        .into_iter()
        .map(|(name, bytes)| (name, format!("{:x}", Sha256::digest(bytes))))
        .collect::<BTreeMap<_, _>>();
        let report = json!({
            "validation_id": "VAL-NODE-CLOSURE-001",
            "fixture_digests": fixture_digests,
            "environment": {
                "operating_system": std::env::consts::OS,
                "architecture": std::env::consts::ARCH,
                "backend_identity": "native-rust-cpu-registry-projection",
                "frontend_projection": "default",
                "diffusion_provider": "checked_in_test_fixture",
            },
            "cases": cases,
        });
        fs::write(path, serde_json::to_vec_pretty(&report)?)?;
    }
    Ok(())
}

#[test]
fn generated_registry_frontend_compiler_and_worker_dispatch_share_one_path()
-> Result<(), Box<dyn Error>> {
    let registry = generated_native_node_registry_projection(None)?;
    registry.validate_comprehensive_bindings()?;
    let early = native_image_registry_projection()?;
    assert!(
        early
            .descriptors()
            .all(|(class_type, _)| registry.descriptor(class_type).is_some())
    );

    let frontend = generated_native_frontend_descriptors(None)?;
    assert_eq!(frontend.len(), registry.descriptor_len());
    assert!(
        registry
            .descriptors()
            .all(|(class_type, _)| frontend.contains_key(class_type))
    );

    let workflow = sim_runtime::WorkflowFormatDocument::parse(WORKFLOW_FIXTURE)?;
    let submission = graph_to_prompt(&workflow, &frontend, "task367-generated-native")?;
    let mut plan = compile_generated_native_prompt(submission, None)?;
    plan.prompt_id = PromptId(Uuid::from_u128(0x3671));
    assert_eq!(plan.nodes.len(), 5);
    assert_eq!(
        plan.output_nodes,
        vec![NodeId("4".to_owned()), NodeId("5".to_owned())]
    );

    let input_bytes = encode_png_frame(
        &[0.25, 0.5, 0.75],
        1,
        1,
        1,
        3,
        0,
        &BTreeMap::new(),
        PngLimits::default(),
    )?;
    let worker_plan = NativeImageWorkerPlan::new(
        plan.clone(),
        BTreeMap::from([("fixture.png".to_owned(), input_bytes)]),
        true,
        0,
    )?;
    let directory = tempfile::tempdir()?;
    let worker_directory = directory.path().join("worker");
    fs::create_dir(&worker_directory)?;
    let mut launch = WorkerLaunchConfig::new(
        env!("CARGO_BIN_EXE_sim_native_image_worker_fixture"),
        PROFILE_ID,
        WorkerId(Uuid::from_u128(0x3672)),
        NATIVE_IMAGE_REGISTRY_VERSION,
        1024 * 1024 * 1024,
    );
    launch.working_directory = Some(worker_directory);
    launch.environment = vec![("PATH".to_owned(), String::new())];
    launch.policy = SupervisorPolicy {
        heartbeat_interval: Duration::from_secs(30),
        missed_heartbeat_limit: 3,
        shutdown_timeout: Duration::from_secs(3),
        ready_timeout: Duration::from_secs(60),
        maximum_automatic_restarts: 0,
        restart_backoff: Duration::from_millis(1),
    };
    let mut supervisor = smol::block_on(RuntimeSupervisor::start(launch))
        .map_err(|error| format!("generated registry worker startup: {error}"))?;
    assert_eq!(supervisor.snapshot().health, WorkerHealth::BackendReady);
    smol::block_on(supervisor.execute(
        plan.prompt_id,
        AttemptId(Uuid::from_u128(0x3673)),
        worker_plan.encode_for_worker()?,
    ))
    .map_err(|error| format!("generated registry worker dispatch: {error}"))?;
    let terminal = smol::block_on(await_terminal_worker_event(&supervisor))
        .map_err(|error| format!("generated registry worker completion: {error}"))?;
    let NativeImageWorkerEvent::Completed { result } = terminal else {
        return Err(format!("generated plan did not complete in the worker: {terminal:?}").into());
    };
    assert_eq!(result.report.state, AttemptState::Succeeded);
    assert_eq!(result.executed_node_count, 5);
    smol::block_on(supervisor.shutdown())?;
    Ok(())
}

#[test]
fn portable_values_dynamic_ports_and_attempt_handles_fail_closed() -> Result<(), Box<dyn Error>> {
    let image_type = NativeHandleType::new(NativeHandleKind::Image, "IMAGE")?;
    let union = NativeTypeUnion::new([
        NativeValueType::Primitive(NativePrimitiveType::Integer),
        NativeValueType::Primitive(NativePrimitiveType::String),
        NativeValueType::Handle(image_type.clone()),
    ])?;
    let descriptor = NativeNodeDescriptor {
        schema_version: sim_nodes::NATIVE_NODE_CONTRACT_SCHEMA_VERSION,
        class_type: "Task367PortableProbe".to_owned(),
        implementation_version: "1".to_owned(),
        source_schema: Some(sim_nodes::NativeDescriptorSchemaMetadata::synthetic(
            ["value".to_owned()],
            [sim_nodes::NativeDynamicSchemaMetadata::compatibility(
                "value_{index}",
                1,
                1,
                8,
                sim_nodes::NativeInputSchemaMetadata::compatibility("value", "ANY"),
            )],
            std::iter::empty(),
        )),
        inputs: vec![NativeInputDescriptor {
            name: "value".to_owned(),
            accepted_types: union.clone(),
            required: true,
            hidden: false,
            lazy: true,
            cardinality: NativePortCardinality::Mapped,
            allows_literal: true,
        }],
        dynamic_inputs: vec![sim_runtime::NativeDynamicInputDescriptor {
            name_template: "value_{index}".to_owned(),
            start_index: 1,
            minimum_count: 1,
            maximum_count: 8,
            input: NativeInputDescriptor {
                name: "value".to_owned(),
                accepted_types: union.clone(),
                required: false,
                hidden: false,
                lazy: false,
                cardinality: NativePortCardinality::List,
                allows_literal: true,
            },
        }],
        outputs: Vec::new(),
        output_node: true,
        effect: sim_runtime::NativeEffectClass::WritesArtifact,
        cache: sim_runtime::NativeCachePolicy::Never,
    };
    descriptor.validate()?;

    let scalar = NativeValue::Primitive {
        value: NativePrimitive::Integer(7),
    };
    let list = NativeValue::List {
        values: vec![
            scalar.clone(),
            NativeValue::Primitive {
                value: NativePrimitive::String("seven".to_owned()),
            },
        ],
    };
    assert!(union.accepts(&scalar));
    list.validate()?;
    let restored: NativeValue = serde_json::from_slice(&serde_json::to_vec(&list)?)?;
    assert_eq!(restored, list);

    let first_generation = NativeHandleStoreGeneration::with_capacities(4, 1024)?;
    let attempt_id = AttemptId(Uuid::from_u128(0x3674));
    let first_store = first_generation.handle_store_for_attempt(attempt_id);
    let (backend, workspace_authority) = CpuWorkspaceAuthority::create_backend(1024 * 1024)?;
    let image_cancellation = CancellationToken::default();
    let image_context = backend.execution_context(
        StreamId::DEFAULT,
        workspace_authority.authorize_workspace(1024 * 1024)?,
        &image_cancellation,
    );
    let image = ImageTensor::from_f32(&backend, &image_context, 1, 1, 1, 3, &[0.25, 0.5, 0.75])?;
    let payload = NativeStoredPayload::Tensor(Arc::new(NativeTensorPayload::from_image(
        NativeTensorRole::Image,
        image,
    )?));
    let handle = first_store.publish(payload.clone(), &CancellationToken::default())?;
    let handle_value = NativeValue::Handle {
        value: handle.clone(),
    };
    assert!(union.accepts(&handle_value));
    assert!(
        first_store
            .resolve(&handle, &image_type, &CancellationToken::default())
            .is_ok()
    );

    let recovered_generation = NativeHandleStoreGeneration::with_capacities(4, 1024)?;
    let recovered_store = recovered_generation.handle_store_for_attempt(attempt_id);
    assert!(matches!(
        recovered_store.resolve(&handle, &image_type, &CancellationToken::default()),
        Err(NativeHandleStoreError::WrongStore | NativeHandleStoreError::WrongGeneration)
    ));
    let cancellation = CancellationToken::default();
    cancellation.cancel();
    assert!(matches!(
        first_store.publish(payload, &cancellation),
        Err(NativeHandleStoreError::Cancelled)
    ));

    let effect = NativePreparedEffectRequest::checked(
        Uuid::from_u128(0x3674),
        Uuid::from_u128(0x3675),
        NativePreparedEffectKind::Output,
        "0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef",
    )?;
    effect.validate()?;
    NativeNodeOutcome::Values {
        outputs: vec![list],
        ui: Some(json!({"task": 367})),
        effects: vec![effect],
    }
    .validate()?;
    NativeNodeOutcome::Blocked {
        reason: "provider activation required".to_owned(),
    }
    .validate()?;
    assert!(
        NativeNodeOutcome::Expansion {
            prompt: sim_types::ApiPrompt::default(),
            output_node: NodeId("missing".to_owned()),
        }
        .validate()
        .is_err()
    );
    let failure = NativeNodeFailure {
        code: "task367_failure".to_owned(),
        message: "deterministic failure".to_owned(),
        kind: NativeNodeFailureKind::Failure,
        retryable: false,
    };
    failure.validate()?;
    assert_eq!(
        serde_json::from_slice::<NativeNodeFailure>(&serde_json::to_vec(&failure)?)?,
        failure
    );
    Ok(())
}

#[test]
fn source_structured_values_keep_resolved_handles_typed_across_recovery()
-> Result<(), Box<dyn Error>> {
    let schema = built_in_source_schema("ResizeImageMaskNode")?;
    let resize_type = schema
        .inputs
        .iter()
        .find(|input| input.schema.name == "resize_type")
        .ok_or("ResizeImageMaskNode has no resize_type input")?;
    let match_size = resize_type
        .schema
        .structured_options()?
        .into_iter()
        .find(|option| option.selector == "match size")
        .ok_or("ResizeImageMaskNode has no match size option")?;
    assert!(match_size.fields.iter().any(|field| {
        field.path.as_slice() == ["match"]
            && field.schema.source_type_names.as_slice() == ["IMAGE", "MASK"]
    }));

    let generation = NativeHandleStoreGeneration::with_capacities(4, 1024)?;
    let attempt_id = AttemptId(Uuid::from_u128(0x3760));
    let store = generation.handle_store_for_attempt(attempt_id);
    let (backend, workspace_authority) = CpuWorkspaceAuthority::create_backend(1024 * 1024)?;
    let cancellation = CancellationToken::default();
    let context = backend.execution_context(
        StreamId::DEFAULT,
        workspace_authority.authorize_workspace(1024 * 1024)?,
        &cancellation,
    );
    let image = ImageTensor::from_f32(&backend, &context, 1, 1, 1, 3, &[0.1, 0.2, 0.3])?;
    let payload = NativeStoredPayload::Tensor(Arc::new(NativeTensorPayload::from_image(
        NativeTensorRole::Image,
        image,
    )?));
    let handle = store.publish(payload, &cancellation)?;
    let structured = NativeStructuredValue::checked(
        "COMFY_DYNAMICCOMBO_V3",
        BTreeMap::from([
            (
                "resize_type".to_owned(),
                NativeValue::Primitive {
                    value: NativePrimitive::String("match size".to_owned()),
                },
            ),
            (
                "crop".to_owned(),
                NativeValue::Primitive {
                    value: NativePrimitive::String("center".to_owned()),
                },
            ),
            (
                "match".to_owned(),
                NativeValue::Handle {
                    value: handle.clone(),
                },
            ),
        ]),
    )?;
    let value = structured.into_native_value();
    let expected = NativeTypeUnion::new([NativeValueType::NamedPreservedUnknown(
        "COMFY_DYNAMICCOMBO_V3".to_owned(),
    )])?;
    assert!(expected.accepts(&value));
    let restored: NativeValue = serde_json::from_slice(&serde_json::to_vec(&value)?)?;
    let restored = NativeStructuredValue::from_native_value(&restored)?
        .ok_or("structured value lost its typed representation")?;
    assert_eq!(
        restored.get("match"),
        Some(&NativeValue::Handle {
            value: handle.clone(),
        })
    );
    let image_type = NativeHandleType::new(NativeHandleKind::Image, "IMAGE")?;
    store.resolve(&handle, &image_type, &cancellation)?;

    let recovered =
        NativeHandleStoreGeneration::with_capacities(4, 1024)?.handle_store_for_attempt(attempt_id);
    assert!(matches!(
        recovered.resolve(&handle, &image_type, &cancellation),
        Err(NativeHandleStoreError::WrongStore | NativeHandleStoreError::WrongGeneration)
    ));
    let cancelled = CancellationToken::default();
    cancelled.cancel();
    assert!(matches!(
        store.resolve(&handle, &image_type, &cancelled),
        Err(NativeHandleStoreError::Cancelled)
    ));
    Ok(())
}

#[test]
fn task403_conditioning_publication_is_distinct_rollback_safe_and_restart_safe()
-> Result<(), Box<dyn Error>> {
    let cancellation = CancellationToken::default();
    let (backend, authority) = CpuWorkspaceAuthority::create_backend(1024 * 1024)?;
    let context = ExecutionContext {
        stream: StreamId::DEFAULT,
        scratch: authority.authorize_workspace(1024 * 1024)?,
        rng_phase: None,
        cancellation: &cancellation,
    };
    let tensor = tensor_from_f32_with_context_exact_native(
        &backend,
        &[1, 2],
        &[1.0, 2.0],
        DType::F32,
        DeviceId::CPU,
        &context,
    )?;
    let identity = ConditioningIdentity::new(
        "task403-publication",
        sd15_model_family_identity()?,
        sd15_latent_format_identity()?,
    )?;
    let entry = ConditioningEntry::checked(
        "entry",
        ConditioningValue::regular(tensor)?,
        ConditioningEntryOptions::default(),
    )?;
    let base = ConditioningSet::checked(identity, vec![entry], &cancellation)?;
    let metadata = |digest: &str| {
        ConditioningMetadataMap::checked([(
            ConditioningMetadataKey::Control,
            ConditioningMetadataValue::Control(ConditioningControlBinding::checked(digest, false)?),
        )])
    };
    let positive = base.with_entry_metadata(
        vec![metadata(
            "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa",
        )?],
        &cancellation,
    )?;
    let negative = base.with_entry_metadata(
        vec![metadata(
            "bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb",
        )?],
        &cancellation,
    )?;
    assert_ne!(positive.digest(), negative.digest());

    let generation = NativeHandleStoreGeneration::with_capacities(2, 4 * 1024 * 1024)?;
    let attempt = AttemptId(Uuid::from_u128(0x403));
    let store = generation.handle_store_for_attempt(attempt);
    let positive_handle = store.publish(
        NativeStoredPayload::Conditioning(Arc::new(positive.clone())),
        &cancellation,
    )?;
    let negative_handle = store.publish(
        NativeStoredPayload::Conditioning(Arc::new(negative.clone())),
        &cancellation,
    )?;
    assert_ne!(
        positive_handle.digest_sha256(),
        negative_handle.digest_sha256()
    );
    let persisted: NativeOpaqueHandle =
        serde_json::from_slice(&serde_json::to_vec(&positive_handle)?)?;
    let conditioning_type = NativeHandleType::new(NativeHandleKind::Conditioning, "CONDITIONING")?;
    store.resolve(&persisted, &conditioning_type, &cancellation)?;

    assert!(matches!(
        store.publish(
            NativeStoredPayload::Conditioning(Arc::new(base)),
            &cancellation,
        ),
        Err(NativeHandleStoreError::Rejected(_))
    ));
    store.revoke(&negative_handle, &cancellation)?;
    store.revoke(&positive_handle, &cancellation)?;
    assert!(generation.is_empty());

    let recovered = store.publish(
        NativeStoredPayload::Conditioning(Arc::new(positive.clone())),
        &cancellation,
    )?;
    let restarted = generation
        .fresh_generation()?
        .handle_store_for_attempt(attempt);
    assert!(matches!(
        restarted.resolve(&recovered, &conditioning_type, &cancellation),
        Err(NativeHandleStoreError::WrongGeneration)
    ));
    let fresh = restarted.publish(
        NativeStoredPayload::Conditioning(Arc::new(positive)),
        &cancellation,
    )?;
    restarted.resolve(&fresh, &conditioning_type, &cancellation)?;
    let cancelled = CancellationToken::default();
    assert!(cancelled.cancel());
    let before = generation.len();
    assert!(matches!(
        store.publish(
            NativeStoredPayload::Conditioning(Arc::new(negative)),
            &cancelled,
        ),
        Err(NativeHandleStoreError::Cancelled)
    ));
    assert_eq!(generation.len(), before);
    Ok(())
}

#[test]
fn sdpose_model_resource_handle_is_sealed_alias_aware_and_restart_safe()
-> Result<(), Box<dyn Error>> {
    let payload = reduced_sdpose_stored_payload()?;
    payload.validate()?;
    let handle_type = payload.handle_type()?;
    assert_eq!(handle_type.kind, NativeHandleKind::Model);
    assert_eq!(handle_type.type_id, "MODEL");
    let byte_capacity = payload.resident_bytes()?;
    let generation = NativeHandleStoreGeneration::with_capacities(3, byte_capacity)?;
    let attempt_id = AttemptId(Uuid::from_u128(0x4030));
    let store = generation.handle_store_for_attempt(attempt_id);
    let cancellation = CancellationToken::default();
    let first = store.publish(payload.clone(), &cancellation)?;
    let first_bytes = generation.resident_bytes();
    assert_eq!(first_bytes, byte_capacity);
    let second = store.publish(payload, &cancellation)?;
    assert_eq!(generation.len(), 2);
    assert_eq!(generation.resident_bytes(), first_bytes);

    let resolved = store.resolve(&first, &handle_type, &cancellation)?;
    let NativeStoredPayload::Model(model) = resolved.as_ref() else {
        return Err("SDPose MODEL handle resolved to another stored payload kind".into());
    };
    assert!(model.model_payload().sdpose_model_resource().is_some());
    assert_eq!(Some(model.digest_sha256()), first.digest_sha256());

    let distinct = reduced_sdpose_stored_payload()?;
    assert_eq!(distinct.digest_sha256(), model.digest_sha256());
    assert!(matches!(
        store.publish(distinct, &cancellation),
        Err(NativeHandleStoreError::Rejected(message)) if message.contains("capacity is exhausted")
    ));
    assert_eq!(generation.len(), 2);
    assert_eq!(generation.resident_bytes(), first_bytes);

    let forged = NativeOpaqueHandle::new(
        handle_type.clone(),
        first.store_identity(),
        first.identifier(),
        first.generation(),
        Some("bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb".to_owned()),
    )?;
    assert!(matches!(
        store.resolve(&forged, &handle_type, &cancellation),
        Err(NativeHandleStoreError::DigestMismatch)
    ));

    let restarted = NativeHandleStoreGeneration::with_capacities(2, byte_capacity)?
        .handle_store_for_attempt(attempt_id);
    assert!(matches!(
        restarted.resolve(&first, &handle_type, &cancellation),
        Err(NativeHandleStoreError::WrongStore | NativeHandleStoreError::WrongGeneration)
    ));

    let cancelled = CancellationToken::default();
    cancelled.cancel();
    let before_len = generation.len();
    let before_bytes = generation.resident_bytes();
    assert!(matches!(
        store.publish(reduced_sdpose_stored_payload()?, &cancelled),
        Err(NativeHandleStoreError::Cancelled)
    ));
    assert_eq!(generation.len(), before_len);
    assert_eq!(generation.resident_bytes(), before_bytes);
    assert_ne!(first.identifier(), second.identifier());
    Ok(())
}

#[test]
fn frame_interpolation_resource_handle_is_concrete_alias_aware_and_restart_safe()
-> Result<(), Box<dyn Error>> {
    let payload = reduced_frame_interpolation_stored_payload()?;
    payload.validate()?;
    let handle_type = payload.handle_type()?;
    assert_eq!(handle_type.kind, NativeHandleKind::Model);
    assert_eq!(handle_type.type_id, "INTERP_MODEL");
    let byte_capacity = payload.resident_bytes()?;
    let generation = NativeHandleStoreGeneration::with_capacities(3, byte_capacity)?;
    let attempt_id = AttemptId(Uuid::from_u128(0x4080));
    let store = generation.handle_store_for_attempt(attempt_id);
    let cancellation = CancellationToken::default();
    let first = store.publish(payload.clone(), &cancellation)?;
    let first_bytes = generation.resident_bytes();
    let second = store.publish(payload, &cancellation)?;
    assert_eq!(generation.len(), 2);
    assert_eq!(generation.resident_bytes(), first_bytes);

    let resolved = store.resolve(&first, &handle_type, &cancellation)?;
    let NativeStoredPayload::Model(model) = resolved.as_ref() else {
        return Err("INTERP_MODEL handle resolved to another stored payload kind".into());
    };
    assert!(
        model
            .model_payload()
            .frame_interpolation_resource()
            .is_some()
    );
    assert_eq!(Some(model.digest_sha256()), first.digest_sha256());

    let distinct = reduced_frame_interpolation_stored_payload()?;
    assert_eq!(distinct.digest_sha256(), model.digest_sha256());
    assert!(matches!(
        store.publish(distinct, &cancellation),
        Err(NativeHandleStoreError::Rejected(message)) if message.contains("capacity is exhausted")
    ));
    assert_eq!(generation.len(), 2);
    assert_eq!(generation.resident_bytes(), first_bytes);

    let forged = NativeOpaqueHandle::new(
        handle_type.clone(),
        first.store_identity(),
        first.identifier(),
        first.generation(),
        Some("bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb".to_owned()),
    )?;
    assert!(matches!(
        store.resolve(&forged, &handle_type, &cancellation),
        Err(NativeHandleStoreError::DigestMismatch)
    ));
    let restarted = NativeHandleStoreGeneration::with_capacities(2, byte_capacity)?
        .handle_store_for_attempt(attempt_id);
    assert!(matches!(
        restarted.resolve(&first, &handle_type, &cancellation),
        Err(NativeHandleStoreError::WrongStore | NativeHandleStoreError::WrongGeneration)
    ));
    assert_ne!(first.identifier(), second.identifier());
    Ok(())
}

#[test]
fn native_moge_resources_execute_source_oracle_and_publish_typed_geometry()
-> Result<(), Box<dyn Error>> {
    let oracle: Value = serde_json::from_str(MOGE_RESOURCE_ORACLE)?;
    let manifest: Value = serde_json::from_str(MOGE_RESOURCE_FIXTURE)?;
    let provenance: Value = serde_json::from_str(MOGE_RESOURCE_PROVENANCE)?;
    let sha256 = |bytes: &[u8]| format!("{:x}", Sha256::digest(bytes));
    assert_eq!(
        manifest["oracle_sha256"],
        sha256(MOGE_RESOURCE_ORACLE.as_bytes())
    );
    assert_eq!(
        manifest["generator_sha256"],
        sha256(MOGE_RESOURCE_GENERATOR.as_bytes())
    );
    assert_eq!(
        manifest["source_graph_sha256"],
        sha256(MOGE_RESOURCE_SOURCE_GRAPH.as_bytes())
    );
    assert_eq!(provenance["oracle_sha256"], manifest["oracle_sha256"]);
    assert_eq!(
        provenance["command"],
        "PYTHONDONTWRITEBYTECODE=1 python3 crates/sim_test_support/fixtures/models/moge-resource-foundation/generate_oracle.py --check"
    );
    let canonical_exp_max_ulp = u32::try_from(
        oracle["numeric_contract"]["canonical_exp_max_ulp"]
            .as_u64()
            .ok_or("MoGe exponential ULP contract is missing")?,
    )?;
    let max_plus_one = u32::try_from(
        oracle["numeric_contract"]["max_plus_one_must_reject"]
            .as_u64()
            .ok_or("MoGe exponential max+1 discriminator is missing")?,
    )?;
    let derived_geometry_distinct_nonzero_ulp_bounds =
        oracle["numeric_contract"]["derived_geometry_distinct_nonzero_ulp_bounds"]
            .as_array()
            .ok_or("MoGe derived geometry ULP contracts are missing")?
            .iter()
            .map(|value| -> Result<u32, Box<dyn Error>> {
                Ok(u32::try_from(value.as_u64().ok_or(
                    "MoGe derived geometry ULP contract is not an integer",
                )?)?)
            })
            .collect::<Result<Vec<u32>, Box<dyn Error>>>()?;
    assert_eq!(
        derived_geometry_distinct_nonzero_ulp_bounds,
        [1, 2, 4, 6, 8, 10, 11, 14, 16, 18]
    );
    for bound in derived_geometry_distinct_nonzero_ulp_bounds {
        let accepted = 0x3f80_0000u32
            .checked_add(bound)
            .ok_or("MoGe admitted ULP witness overflowed")?;
        let rejected = accepted
            .checked_add(1)
            .ok_or("MoGe rejected ULP witness overflowed")?;
        assert_eq!(
            require_fixture_ulp_bound(
                &format!("moge/derived-geometry-{bound}-admitted"),
                &[accepted],
                &[0x3f80_0000],
                bound,
            )?,
            bound
        );
        assert!(
            require_fixture_ulp_bound(
                &format!("moge/derived-geometry-{bound}-plus-one"),
                &[rejected],
                &[0x3f80_0000],
                bound,
            )
            .is_err()
        );
    }
    assert_eq!(max_plus_one, canonical_exp_max_ulp + 1);
    assert!(
        require_fixture_ulp_bound(
            "moge/exp-max-plus-one",
            &[0x3f80_0000 + max_plus_one],
            &[0x3f80_0000],
            canonical_exp_max_ulp,
        )
        .is_err()
    );

    let workspace_bytes = 256 * 1024 * 1024;
    let (backend, authority) = CpuWorkspaceAuthority::create_backend(workspace_bytes)?;
    let cancellation = CancellationToken::default();
    let context = backend.execution_context(
        StreamId::DEFAULT,
        authority.authorize_workspace(workspace_bytes)?,
        &cancellation,
    );
    let exp_probe_inputs =
        fixture_raw_bits(&oracle["numeric_contract"]["canonical_exp_probe_input_bits"])?;
    let exp_probe_expected =
        fixture_raw_bits(&oracle["numeric_contract"]["source_exp_probe_output_bits"])?;
    assert!(!exp_probe_inputs.is_empty());
    assert_eq!(exp_probe_inputs.len(), exp_probe_expected.len());
    let exp_probe_tensor = tensor_from_f32_with_context_exact_native(
        &backend,
        &[u64::try_from(exp_probe_inputs.len())?],
        &exp_probe_inputs
            .iter()
            .copied()
            .map(f32::from_bits)
            .collect::<Vec<_>>(),
        DType::F32,
        sim_tensor::DeviceId::CPU,
        &context,
    )?;
    let exp_probe_actual = tensor_to_f32_with_context_exact_native(
        &backend,
        &exp_with_context_exact_native(&backend, &exp_probe_tensor, &context)?,
        &context,
    )?
    .into_iter()
    .map(f32::to_bits)
    .collect::<Vec<_>>();
    require_fixture_ulp_bound(
        "moge/canonical-exp-admitted-range",
        &exp_probe_actual,
        &exp_probe_expected,
        canonical_exp_max_ulp,
    )?;
    let input_values = fixture_raw_bits(&oracle["input_bits"])?
        .into_iter()
        .map(f32::from_bits)
        .collect::<Vec<_>>();
    let image = ImageTensor::from_f32(&backend, &context, 1, 4, 4, 3, &input_values)?;
    let tensor_bits = |tensor: &Tensor| -> Result<Vec<u32>, Box<dyn Error>> {
        Ok(
            tensor_to_f32_with_context_exact_native(&backend, tensor, &context)?
                .into_iter()
                .map(f32::to_bits)
                .collect(),
        )
    };
    let compare_output = |phase: &str,
                          geometry: &sim_model::NativeMogeGeometry,
                          expected: &Value|
     -> Result<(), Box<dyn Error>> {
        assert_eq!(
            geometry.image().tensor().storage_id(),
            image.tensor().storage_id(),
            "{phase}/source-image"
        );
        for (name, tensor) in [
            ("depth", geometry.depth()),
            ("points", geometry.points()),
            ("intrinsics", geometry.intrinsics()),
            ("mask", geometry.mask()),
        ] {
            let tensor = tensor.ok_or_else(|| format!("{phase}/{name}: missing tensor"))?;
            let expected_shape = expected[format!("{name}_shape")]
                .as_array()
                .ok_or_else(|| format!("{phase}/{name}: missing shape"))?
                .iter()
                .map(|value| value.as_u64().ok_or("fixture shape is not an integer"))
                .collect::<Result<Vec<_>, _>>()?;
            assert_eq!(
                tensor.descriptor().shape(),
                expected_shape,
                "{phase}/{name}"
            );
            assert_eq!(
                tensor.descriptor().dtype(),
                if name == "mask" {
                    DType::Bool
                } else {
                    DType::F32
                },
                "{phase}/{name} dtype"
            );
            assert_eq!(
                tensor.descriptor().device(),
                sim_tensor::DeviceId::CPU,
                "{phase}/{name} device"
            );
            assert_eq!(
                tensor.descriptor().stream(),
                context.stream,
                "{phase}/{name} stream"
            );
            let actual = tensor_bits(tensor)?;
            assert!(
                actual
                    .iter()
                    .copied()
                    .map(f32::from_bits)
                    .all(f32::is_finite),
                "{phase}/{name} unexpectedly contains a non-finite value"
            );
            let bound = if name == "mask" {
                None
            } else {
                Some(u32::try_from(
                    expected["output_ulp_bounds"][name]
                        .as_u64()
                        .ok_or_else(|| format!("{phase}/{name}: ULP bound is missing"))?,
                )?)
            };
            let expected = fixture_raw_bits(&expected[format!("{name}_bits")])?;
            if let Some(bound) = bound {
                if bound == 0 {
                    require_exact_fixture_bits(&format!("{phase}/{name}"), &actual, &expected)?;
                } else {
                    // The source bound remains an upper limit when a platform
                    // produces a smaller rounding error than the fixture host.
                    require_fixture_ulp_bound(
                        &format!("{phase}/{name}"),
                        &actual,
                        &expected,
                        bound,
                    )?;
                }
            } else {
                require_exact_fixture_bits(&format!("{phase}/{name}"), &actual, &expected)?;
            }
        }
        if let Some(tensor) = geometry.normal() {
            assert_eq!(tensor.descriptor().dtype(), DType::F32);
            assert_eq!(tensor.descriptor().device(), sim_tensor::DeviceId::CPU);
            assert_eq!(tensor.descriptor().stream(), context.stream);
            assert!(
                tensor_bits(tensor)?
                    .into_iter()
                    .map(f32::from_bits)
                    .all(f32::is_finite),
                "{phase}/normal unexpectedly contains a non-finite value"
            );
        }
        match (geometry.normal(), expected["normal_bits"].is_null()) {
            (None, true) => {}
            (Some(tensor), false) => {
                let bound = u32::try_from(
                    expected["output_ulp_bounds"]["normal"]
                        .as_u64()
                        .ok_or_else(|| format!("{phase}/normal: ULP bound is missing"))?,
                )?;
                let actual = tensor_bits(tensor)?;
                let expected = fixture_raw_bits(&expected["normal_bits"])?;
                if bound == 0 {
                    require_exact_fixture_bits(&format!("{phase}/normal"), &actual, &expected)?;
                } else {
                    require_fixture_ulp_bound(
                        &format!("{phase}/normal"),
                        &actual,
                        &expected,
                        bound,
                    )?;
                }
            }
            _ => return Err(format!("{phase}/normal: option disposition differs").into()),
        }
        Ok(())
    };

    for (profile_name, profile) in [
        ("v1", MogeFixtureProfile::V1),
        ("v2", MogeFixtureProfile::V2),
    ] {
        for (dtype_name, dtype) in [
            ("f32", DType::F32),
            ("f16", DType::F16),
            ("bf16", DType::Bf16),
        ] {
            let resource = Arc::new(NativeMogeResource::from_reduced_fixture(
                &backend,
                deterministic_reduced_moge_checkpoint(
                    &backend,
                    profile,
                    dtype,
                    workspace_bytes,
                    &context,
                )?,
                &context,
            )?);
            resource.validate(&cancellation)?;
            let reconstructed = resource.reconstruct_checkpoint(&cancellation)?;
            let reconstructed_resource =
                NativeMogeResource::from_reduced_fixture(&backend, reconstructed, &context)?;
            assert_eq!(
                reconstructed_resource.semantic_digest_sha256(),
                resource.semantic_digest_sha256()
            );
            let payload = NativeModelPayload::moge_test_fixture(resource.clone(), &cancellation)?;
            payload.validate()?;
            assert_eq!(
                payload.identity().role(),
                NativeModelResourceRole::MogeModel
            );
            assert_eq!(payload.identity().format(), "zed-native-moge-v1");
            assert!(payload.moge_resource().is_some());
            let geometry = resource.execute(
                &backend,
                NativeMogeInvocation {
                    image: &image,
                    resolution_level: 9,
                    fov_x_degrees: Some(60.0),
                    force_projection: true,
                    apply_mask: false,
                    apply_metric_scale: true,
                },
                &context,
            )?;
            compare_output(
                &format!("{profile_name}/{dtype_name}"),
                &geometry,
                &oracle["profiles"][profile_name][dtype_name],
            )?;
        }
    }

    for (mutation_name, mutation) in oracle["mutations"]
        .as_object()
        .ok_or("MoGe mutations are not an object")?
    {
        let profile_name = mutation["profile"]
            .as_str()
            .ok_or("MoGe mutation profile is missing")?;
        let profile = match profile_name {
            "v1" => MogeFixtureProfile::V1,
            "v2" => MogeFixtureProfile::V2,
            _ => return Err("unknown MoGe mutation profile".into()),
        };
        let mut checkpoint = deterministic_reduced_moge_checkpoint(
            &backend,
            profile,
            DType::F32,
            workspace_bytes,
            &context,
        )?;
        mutate_reduced_moge_checkpoint(
            &backend,
            &mut checkpoint,
            MogeFixtureMutation {
                state_key: mutation["state_key"]
                    .as_str()
                    .ok_or("MoGe mutation state key is missing")?,
                lane: usize::try_from(
                    mutation["lane"]
                        .as_u64()
                        .ok_or("MoGe mutation lane is missing")?,
                )?,
                delta: mutation["delta"]
                    .as_f64()
                    .ok_or("MoGe mutation delta is missing")? as f32,
            },
            &context,
        )?;
        let resource = NativeMogeResource::from_reduced_fixture(&backend, checkpoint, &context)?;
        let geometry = resource.execute(
            &backend,
            NativeMogeInvocation {
                image: &image,
                resolution_level: 9,
                fov_x_degrees: Some(60.0),
                force_projection: true,
                apply_mask: false,
                apply_metric_scale: true,
            },
            &context,
        )?;
        compare_output(
            &format!("mutation/{mutation_name}"),
            &geometry,
            &mutation["output"],
        )?;
    }
    Ok(())
}

async fn await_terminal_worker_event(
    supervisor: &RuntimeSupervisor,
) -> Result<NativeImageWorkerEvent, Box<dyn Error>> {
    let deadline = Instant::now() + Duration::from_secs(60);
    loop {
        let remaining = deadline.saturating_duration_since(Instant::now());
        if remaining.is_zero() {
            return Err("generated native worker dispatch timed out".into());
        }
        let envelope = supervisor.next_event(remaining).await?;
        if let WorkerMessage::Event { event } = envelope.message
            && let Ok(event) = postcard::from_bytes::<NativeImageWorkerEvent>(&event)
            && matches!(
                event,
                NativeImageWorkerEvent::Completed { .. }
                    | NativeImageWorkerEvent::BackendUnavailable { .. }
                    | NativeImageWorkerEvent::Failed { .. }
            )
        {
            return Ok(event);
        }
    }
}

const MODEL_RESOURCE_SERVICE_ORACLE: &[u8] =
    include_bytes!("../fixtures/models/conditioning-auxiliary-resource-foundation/oracle.json");

#[derive(Deserialize)]
struct ModelResourceServiceOracle {
    style: ModelResourceDtypeProfiles,
    photomaker: ModelResourceDtypeProfiles,
    gligen: ModelResourceGligenProfile,
}

#[derive(Deserialize)]
struct ModelResourceDtypeProfiles {
    dtypes: BTreeMap<String, ModelResourceState>,
}

#[derive(Deserialize)]
struct ModelResourceState {
    state: Vec<ModelResourceStateEntry>,
}

#[derive(Deserialize)]
struct ModelResourceGligenProfile {
    state: Vec<ModelResourceStateEntry>,
}

#[derive(Deserialize)]
struct ModelResourceStateEntry {
    key: String,
    shape: Vec<u64>,
}

#[derive(Clone)]
struct ModelResourceFixture {
    manifest: WorkerModelSourceManifest,
    tensors: Vec<ModelResourceTensorFixture>,
    auxiliary_artifacts: BTreeMap<u32, Vec<u8>>,
}

#[derive(Clone)]
enum ModelResourceTensorFixture {
    Zero(u64),
    Bytes(Vec<u8>),
}

fn serve_model_resource_transport(
    host: sim_runtime::NativeModelSourceTransportHost,
    fixtures: Arc<BTreeMap<(String, String), Arc<ModelResourceFixture>>>,
) -> Result<(usize, usize, usize), WorkerModelSourceError> {
    let mut active = BTreeMap::<Uuid, Vec<Arc<ModelResourceFixture>>>::new();
    let mut open_count = 0;
    let mut read_count = 0;
    let mut close_count = 0;
    while let Ok(call) = smol::block_on(host.receive()) {
        let request = call.request().clone();
        let response = match request.operation {
            WorkerModelSourceOperation::Open {
                folder_category,
                source_names,
            } => {
                open_count += 1;
                if request.call_ordinal != 1 || source_names.is_empty() {
                    return Err(WorkerModelSourceError::InvalidOrder);
                }
                let selected = source_names
                    .into_iter()
                    .enumerate()
                    .map(|(source_ordinal, source_name)| {
                        let fixture = fixtures
                            .get(&(folder_category.clone(), source_name))
                            .cloned()
                            .ok_or(WorkerModelSourceError::InvalidSourceSelection)?;
                        let mut fixture = (*fixture).clone();
                        fixture.manifest.source_ordinal = u32::try_from(source_ordinal)
                            .map_err(|_| WorkerModelSourceError::InvalidSourceOrdinal)?;
                        Ok(Arc::new(fixture))
                    })
                    .collect::<Result<Vec<_>, WorkerModelSourceError>>()?;
                let opened_sources = selected
                    .iter()
                    .map(|fixture| fixture.manifest.clone())
                    .collect();
                active.insert(request.context.session_id, selected);
                WorkerModelSourceResponse::Opened(WorkerModelSourceOpened::checked(
                    request.context.session_id,
                    request.call_ordinal,
                    request.context.ordered_source_identity_sha256.clone(),
                    opened_sources,
                )?)
            }
            WorkerModelSourceOperation::Read {
                source_ordinal,
                tensor_ordinal,
                byte_offset,
                byte_length,
            } => {
                read_count += 1;
                let selected = active
                    .get(&request.context.session_id)
                    .ok_or(WorkerModelSourceError::Closed)?;
                let fixture = selected
                    .get(
                        usize::try_from(source_ordinal)
                            .map_err(|_| WorkerModelSourceError::InvalidSourceOrdinal)?,
                    )
                    .ok_or(WorkerModelSourceError::InvalidSourceOrdinal)?;
                let tensor = fixture
                    .tensors
                    .get(
                        usize::try_from(tensor_ordinal)
                            .map_err(|_| WorkerModelSourceError::InvalidTensorOrdinal)?,
                    )
                    .ok_or(WorkerModelSourceError::InvalidTensorOrdinal)?;
                let start =
                    usize::try_from(byte_offset).map_err(|_| WorkerModelSourceError::RangeLimit)?;
                let end = start
                    .checked_add(
                        usize::try_from(byte_length)
                            .map_err(|_| WorkerModelSourceError::RangeLimit)?,
                    )
                    .ok_or(WorkerModelSourceError::RangeLimit)?;
                let bytes = match tensor {
                    ModelResourceTensorFixture::Zero(tensor_byte_length) => {
                        if end
                            > usize::try_from(*tensor_byte_length)
                                .map_err(|_| WorkerModelSourceError::RangeLimit)?
                        {
                            return Err(WorkerModelSourceError::RangeLimit);
                        }
                        vec![
                            0;
                            usize::try_from(byte_length)
                                .map_err(|_| WorkerModelSourceError::RangeLimit)?
                        ]
                    }
                    ModelResourceTensorFixture::Bytes(bytes) => bytes
                        .get(start..end)
                        .ok_or(WorkerModelSourceError::RangeLimit)?
                        .to_vec(),
                };
                WorkerModelSourceResponse::Chunk(WorkerModelSourceChunk::checked(
                    request.context.session_id,
                    request.call_ordinal,
                    source_ordinal,
                    tensor_ordinal,
                    byte_offset,
                    bytes,
                )?)
            }
            WorkerModelSourceOperation::Close => {
                close_count += 1;
                active
                    .remove(&request.context.session_id)
                    .ok_or(WorkerModelSourceError::Closed)?;
                WorkerModelSourceResponse::Closed(WorkerModelSourceClosed::checked(
                    request.context.session_id,
                    request.call_ordinal,
                )?)
            }
            WorkerModelSourceOperation::ReadArtifact {
                source_ordinal,
                artifact_ordinal,
                artifact_sha256,
                byte_offset,
                byte_length,
            } => {
                read_count += 1;
                let selected = active
                    .get(&request.context.session_id)
                    .ok_or(WorkerModelSourceError::Closed)?;
                let fixture = selected
                    .get(
                        usize::try_from(source_ordinal)
                            .map_err(|_| WorkerModelSourceError::InvalidSourceOrdinal)?,
                    )
                    .ok_or(WorkerModelSourceError::InvalidSourceOrdinal)?;
                let bytes = fixture
                    .auxiliary_artifacts
                    .get(&artifact_ordinal)
                    .ok_or(WorkerModelSourceError::InvalidSourceOrdinal)?;
                let artifact = fixture
                    .manifest
                    .artifacts
                    .get(
                        usize::try_from(artifact_ordinal)
                            .map_err(|_| WorkerModelSourceError::InvalidSourceOrdinal)?,
                    )
                    .ok_or(WorkerModelSourceError::InvalidSourceOrdinal)?;
                if artifact.sha256 != artifact_sha256 {
                    return Err(WorkerModelSourceError::DigestMismatch);
                }
                let start =
                    usize::try_from(byte_offset).map_err(|_| WorkerModelSourceError::RangeLimit)?;
                let end = start
                    .checked_add(
                        usize::try_from(byte_length)
                            .map_err(|_| WorkerModelSourceError::RangeLimit)?,
                    )
                    .ok_or(WorkerModelSourceError::RangeLimit)?;
                let chunk = bytes
                    .get(start..end)
                    .ok_or(WorkerModelSourceError::RangeLimit)?
                    .to_vec();
                WorkerModelSourceResponse::ArtifactChunk(WorkerModelSourceArtifactChunk::checked(
                    request.context.session_id,
                    request.call_ordinal,
                    source_ordinal,
                    artifact_ordinal,
                    artifact_sha256,
                    byte_offset,
                    chunk,
                )?)
            }
        };
        let call_id = call.call_id();
        smol::block_on(call.respond(call_id, response))?;
    }
    if active.is_empty() {
        Ok((open_count, read_count, close_count))
    } else {
        Err(WorkerModelSourceError::Closed)
    }
}

fn model_resource_fixture(
    category: &str,
    state: &[ModelResourceStateEntry],
) -> Result<Arc<ModelResourceFixture>, Box<dyn Error>> {
    let typed_state = state
        .iter()
        .map(|entry| (entry.key.clone(), entry.shape.clone(), DType::F32))
        .collect::<Vec<_>>();
    model_resource_typed_fixture(category, &typed_state)
}

fn model_resource_typed_fixture(
    category: &str,
    state: &[(String, Vec<u64>, DType)],
) -> Result<Arc<ModelResourceFixture>, Box<dyn Error>> {
    let mut tensors = Vec::new();
    let mut tensor_manifests = Vec::new();
    let mut aggregate_tensor_bytes = 0_u64;
    let mut maximum_tensor_bytes = 0_u64;
    for (name, shape, data_type) in state {
        let element_count = shape.iter().try_fold(1_u64, |count, dimension| {
            count
                .checked_mul(*dimension)
                .ok_or("fixture shape overflow")
        })?;
        let byte_length = element_count
            .checked_mul(data_type.byte_width())
            .ok_or("fixture tensor byte count overflow")?;
        let byte_offset = aggregate_tensor_bytes;
        aggregate_tensor_bytes = aggregate_tensor_bytes
            .checked_add(byte_length)
            .ok_or("fixture aggregate tensor byte count overflow")?;
        maximum_tensor_bytes = maximum_tensor_bytes.max(byte_length);
        tensors.push(ModelResourceTensorFixture::Zero(byte_length));
        tensor_manifests.push(WorkerModelSourceTensor {
            name: name.clone(),
            data_type: format!("{data_type:?}"),
            shape: shape.clone(),
            artifact_ordinal: 0,
            byte_offset,
            byte_length,
        });
    }
    let artifact_sha256 = WorkerSha256Digest::new(format!(
        "{:x}",
        Sha256::digest(format!("task400:{category}:artifact"))
    ))?;
    let manifest = WorkerModelSourceManifest {
        source_ordinal: 0,
        model_identity_sha256: WorkerSha256Digest::new(format!(
            "{:x}",
            Sha256::digest(format!("task400:{category}:model"))
        ))?,
        artifacts: vec![WorkerModelSourceArtifact {
            sha256: artifact_sha256,
            byte_size: aggregate_tensor_bytes,
            format: WorkerModelSourceFormat::Safetensors,
            nested_state_disposition: WorkerModelSourceNestedStateDisposition::Flat,
        }],
        tensors: tensor_manifests,
        aggregate_tensor_bytes,
        maximum_read_bytes: maximum_tensor_bytes.max(512 * 1024),
        parser_limits: WorkerModelSourceParserLimits {
            version: 1,
            manifest_bytes: 64 * 1024 * 1024,
            maximum_depth: 64,
            maximum_tensors: 10_000,
            maximum_tensor_bytes: maximum_tensor_bytes.max(512 * 1024),
            maximum_aggregate_tensor_bytes: aggregate_tensor_bytes.max(512 * 1024),
            maximum_name_bytes: 16 * 1024,
            maximum_archive_entries: 10_000,
            maximum_metadata_values: 1_000_000,
        },
    };
    Ok(Arc::new(ModelResourceFixture {
        manifest,
        tensors,
        auxiliary_artifacts: BTreeMap::new(),
    }))
}

fn auraflow_model_resource_fixture(
    source_form: NativeModelRecipeSourceForm,
) -> Result<Arc<ModelResourceFixture>, Box<dyn Error>> {
    let state = auraflow_recipe_fixture_state_schema(source_form)?
        .into_iter()
        .map(|(key, shape)| ModelResourceStateEntry { key, shape })
        .collect::<Vec<_>>();
    model_resource_fixture(
        match source_form {
            NativeModelRecipeSourceForm::Checkpoint => "auraflow-checkpoint",
            NativeModelRecipeSourceForm::Standalone => "auraflow-standalone",
        },
        &state,
    )
}

fn model_resource_fixture_with_auxiliary(
    fixture: Arc<ModelResourceFixture>,
    format: WorkerModelSourceFormat,
    bytes: Vec<u8>,
) -> Result<Arc<ModelResourceFixture>, Box<dyn Error>> {
    let mut fixture = (*fixture).clone();
    let artifact_ordinal = u32::try_from(fixture.manifest.artifacts.len())?;
    let sha256 = WorkerSha256Digest::new(format!("{:x}", Sha256::digest(&bytes)))?;
    fixture.manifest.artifacts.push(WorkerModelSourceArtifact {
        sha256,
        byte_size: u64::try_from(bytes.len())?,
        format,
        nested_state_disposition: WorkerModelSourceNestedStateDisposition::Flat,
    });
    fixture.auxiliary_artifacts.insert(artifact_ordinal, bytes);
    Ok(Arc::new(fixture))
}

fn clip_recipe_state(prefix: &str) -> Vec<ModelResourceStateEntry> {
    let mut state = vec![
        (
            "text_model.embeddings.token_embedding.weight",
            vec![49_408, 2],
        ),
        (
            "text_model.embeddings.position_embedding.weight",
            vec![77, 2],
        ),
        ("text_model.final_layer_norm.weight", vec![2]),
        ("text_model.final_layer_norm.bias", vec![2]),
        ("text_projection.weight", vec![2, 2]),
    ]
    .into_iter()
    .map(|(key, shape)| ModelResourceStateEntry {
        key: format!("{prefix}{key}"),
        shape,
    })
    .collect::<Vec<_>>();
    for layer in 0..2 {
        for (name, shape) in [
            ("layer_norm1.weight", vec![2]),
            ("layer_norm1.bias", vec![2]),
            ("self_attn.q_proj.weight", vec![2, 2]),
            ("self_attn.q_proj.bias", vec![2]),
            ("self_attn.k_proj.weight", vec![2, 2]),
            ("self_attn.k_proj.bias", vec![2]),
            ("self_attn.v_proj.weight", vec![2, 2]),
            ("self_attn.v_proj.bias", vec![2]),
            ("self_attn.out_proj.weight", vec![2, 2]),
            ("self_attn.out_proj.bias", vec![2]),
            ("layer_norm2.weight", vec![2]),
            ("layer_norm2.bias", vec![2]),
            ("mlp.fc1.weight", vec![2, 2]),
            ("mlp.fc1.bias", vec![2]),
            ("mlp.fc2.weight", vec![2, 2]),
            ("mlp.fc2.bias", vec![2]),
        ] {
            state.push(ModelResourceStateEntry {
                key: format!("{prefix}text_model.encoder.layers.{layer}.{name}"),
                shape,
            });
        }
    }
    state
}

fn clip_json_tokenizer_fixture() -> Result<Vec<u8>, Box<dyn Error>> {
    let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .and_then(std::path::Path::parent)
        .ok_or("workspace root is unavailable")?;
    let fixture = root.join("crates/sim_test_support/fixtures/models/sd15-tiny-v1");
    let vocabulary: serde_json::Value =
        serde_json::from_slice(&fs::read(fixture.join("vocab.json"))?)?;
    let merges = fs::read_to_string(fixture.join("merges.txt"))?
        .lines()
        .filter(|line| !line.is_empty() && !line.starts_with("#version"))
        .map(str::to_owned)
        .collect::<Vec<_>>();
    Ok(serde_json::to_vec(&json!({
        "model": { "vocab": vocabulary, "merges": merges }
    }))?)
}

fn clip_model_resource_fixture(
    identity: &str,
    projection_dimension: u64,
    prefix: &str,
) -> Result<Arc<ModelResourceFixture>, Box<dyn Error>> {
    let state = clip_recipe_state(prefix);
    let fixture = model_resource_fixture(identity, &state)?;
    let configuration = serde_json::to_vec(&json!({
        "model_type": "clip",
        "hidden_size": 2,
        "projection_dim": projection_dimension,
    }))?;
    let fixture = model_resource_fixture_with_auxiliary(
        fixture,
        WorkerModelSourceFormat::JsonConfig,
        configuration,
    )?;
    model_resource_fixture_with_auxiliary(
        fixture,
        WorkerModelSourceFormat::JsonTokenizer,
        clip_json_tokenizer_fixture()?,
    )
}

fn open_clip_recipe_state(prefix: &str) -> Vec<ModelResourceStateEntry> {
    let mut state = vec![
        ("token_embedding.weight", vec![49_408, 2]),
        ("positional_embedding", vec![77, 2]),
        ("ln_final.weight", vec![2]),
        ("ln_final.bias", vec![2]),
        ("text_projection", vec![2, 2]),
    ]
    .into_iter()
    .map(|(key, shape)| ModelResourceStateEntry {
        key: format!("{prefix}{key}"),
        shape,
    })
    .collect::<Vec<_>>();
    for layer in 0..2 {
        for (name, shape) in [
            ("ln_1.weight", vec![2]),
            ("ln_1.bias", vec![2]),
            ("attn.in_proj_weight", vec![6, 2]),
            ("attn.in_proj_bias", vec![6]),
            ("attn.out_proj.weight", vec![2, 2]),
            ("attn.out_proj.bias", vec![2]),
            ("ln_2.weight", vec![2]),
            ("ln_2.bias", vec![2]),
            ("mlp.c_fc.weight", vec![2, 2]),
            ("mlp.c_fc.bias", vec![2]),
            ("mlp.c_proj.weight", vec![2, 2]),
            ("mlp.c_proj.bias", vec![2]),
        ] {
            state.push(ModelResourceStateEntry {
                key: format!("{prefix}transformer.resblocks.{layer}.{name}"),
                shape,
            });
        }
    }
    state
}

fn mixed_sdxl_checkpoint_resource_fixture() -> Result<Arc<ModelResourceFixture>, Box<dyn Error>> {
    let mut state = clip_recipe_state("conditioner.embedders.0.transformer.");
    state.extend(open_clip_recipe_state("conditioner.embedders.1.model."));
    let fixture = model_resource_fixture("clip-checkpoint-sdxl", &state)?;
    let fixture = model_resource_fixture_with_auxiliary(
        fixture,
        WorkerModelSourceFormat::ClipConfiguration { target_ordinal: 0 },
        serde_json::to_vec(&json!({
            "model_type": "clip",
            "hidden_size": 2,
            "projection_dim": 768,
        }))?,
    )?;
    let fixture = model_resource_fixture_with_auxiliary(
        fixture,
        WorkerModelSourceFormat::ClipTokenizerJson { target_ordinal: 0 },
        clip_json_tokenizer_fixture()?,
    )?;
    let fixture = model_resource_fixture_with_auxiliary(
        fixture,
        WorkerModelSourceFormat::ClipConfiguration { target_ordinal: 1 },
        serde_json::to_vec(&json!({
            "model_type": "clip",
            "hidden_size": 2,
            "projection_dim": 1_280,
        }))?,
    )?;
    model_resource_fixture_with_auxiliary(
        fixture,
        WorkerModelSourceFormat::ClipTokenizerJson { target_ordinal: 1 },
        clip_json_tokenizer_fixture()?,
    )
}

fn metadata_backed_ltx_vae_fixture() -> Result<Arc<ModelResourceFixture>, Box<dyn Error>> {
    let fixture = model_resource_typed_fixture(
        "vae-ltx-metadata",
        &[(
            "decoder.up_blocks.0.res_blocks.0.conv1.conv.weight".to_owned(),
            vec![512],
            DType::F32,
        )],
    )?;
    let configuration = serde_json::to_string(&json!({
        "vae": {
            "timestep_conditioning": false,
            "causal_decoder": true,
        }
    }))?;
    model_resource_fixture_with_auxiliary(
        fixture,
        WorkerModelSourceFormat::SafetensorsMetadata {
            source_artifact_ordinal: 0,
        },
        serde_json::to_vec(&BTreeMap::from([("config", configuration)]))?,
    )
}

fn protobuf_varint_fixture(mut value: u64, output: &mut Vec<u8>) {
    loop {
        let mut byte = (value & 0x7f) as u8;
        value >>= 7;
        if value != 0 {
            byte |= 0x80;
        }
        output.push(byte);
        if value == 0 {
            break;
        }
    }
}

fn sentence_piece_fixture() -> Vec<u8> {
    let mut model = Vec::new();
    for (piece, piece_type) in [("<unk>", 2_u64), ("</s>", 1), ("▁", 1)] {
        let mut record = Vec::new();
        record.push(0x0a);
        protobuf_varint_fixture(piece.len() as u64, &mut record);
        record.extend_from_slice(piece.as_bytes());
        record.push(0x15);
        record.extend_from_slice(&0.0_f32.to_bits().to_le_bytes());
        record.push(0x18);
        protobuf_varint_fixture(piece_type, &mut record);
        model.push(0x0a);
        protobuf_varint_fixture(record.len() as u64, &mut model);
        model.extend(record);
    }
    model
}

fn t5_model_resource_fixture() -> Result<Arc<ModelResourceFixture>, Box<dyn Error>> {
    let state = [
        ("shared.weight", vec![3, 4]),
        ("encoder.block.0.layer.0.layer_norm.weight", vec![4]),
        ("encoder.block.0.layer.0.SelfAttention.q.weight", vec![4, 4]),
        ("encoder.block.0.layer.0.SelfAttention.k.weight", vec![4, 4]),
        ("encoder.block.0.layer.0.SelfAttention.v.weight", vec![4, 4]),
        ("encoder.block.0.layer.0.SelfAttention.o.weight", vec![4, 4]),
        (
            "encoder.block.0.layer.0.SelfAttention.relative_attention_bias.weight",
            vec![32, 1],
        ),
        ("encoder.block.0.layer.1.layer_norm.weight", vec![4]),
        (
            "encoder.block.0.layer.1.DenseReluDense.wi_0.weight",
            vec![8, 4],
        ),
        (
            "encoder.block.0.layer.1.DenseReluDense.wi_1.weight",
            vec![8, 4],
        ),
        (
            "encoder.block.0.layer.1.DenseReluDense.wo.weight",
            vec![4, 8],
        ),
        ("encoder.final_layer_norm.weight", vec![4]),
    ]
    .into_iter()
    .map(|(key, shape)| ModelResourceStateEntry {
        key: key.to_owned(),
        shape,
    })
    .collect::<Vec<_>>();
    let fixture = model_resource_fixture("clip-t5", &state)?;
    let fixture = model_resource_fixture_with_auxiliary(
        fixture,
        WorkerModelSourceFormat::JsonConfig,
        serde_json::to_vec(&json!({
            "vocab_size": 3,
            "d_model": 4,
            "num_heads": 1,
            "num_layers": 1,
            "d_ff": 8,
            "d_kv": 4,
            "layer_norm_epsilon": 1.0e-6,
            "feed_forward_proj": "gated-gelu",
            "relative_attention_max_distance": 128,
        }))?,
    )?;
    model_resource_fixture_with_auxiliary(
        fixture,
        WorkerModelSourceFormat::SentencePiece,
        sentence_piece_fixture(),
    )
}

fn llama_model_resource_fixture() -> Result<Arc<ModelResourceFixture>, Box<dyn Error>> {
    let state = [
        ("model.embed_tokens.weight", vec![128_256, 4]),
        ("model.layers.0.input_layernorm.weight", vec![4]),
        ("model.layers.0.self_attn.q_proj.weight", vec![4, 4]),
        ("model.layers.0.self_attn.k_proj.weight", vec![4, 4]),
        ("model.layers.0.self_attn.v_proj.weight", vec![4, 4]),
        ("model.layers.0.self_attn.o_proj.weight", vec![4, 4]),
        ("model.layers.0.post_attention_layernorm.weight", vec![4]),
        ("model.layers.0.mlp.gate_proj.weight", vec![8, 4]),
        ("model.layers.0.mlp.up_proj.weight", vec![8, 4]),
        ("model.layers.0.mlp.down_proj.weight", vec![4, 8]),
        ("model.norm.weight", vec![4]),
    ]
    .into_iter()
    .map(|(key, shape)| ModelResourceStateEntry {
        key: key.to_owned(),
        shape,
    })
    .collect::<Vec<_>>();
    let fixture = model_resource_fixture("clip-llama", &state)?;
    let fixture = model_resource_fixture_with_auxiliary(
        fixture,
        WorkerModelSourceFormat::JsonConfig,
        serde_json::to_vec(&json!({
            "vocab_size": 128_256,
            "max_position_embeddings": 2048,
            "hidden_size": 4,
            "intermediate_size": 8,
            "num_hidden_layers": 1,
            "num_attention_heads": 1,
            "num_key_value_heads": 1,
            "rms_norm_eps": 1.0e-5,
            "rope_theta": 10_000.0,
        }))?,
    )?;
    let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .and_then(std::path::Path::parent)
        .ok_or("workspace root is unavailable")?;
    model_resource_fixture_with_auxiliary(
        fixture,
        WorkerModelSourceFormat::JsonTokenizer,
        fs::read(
            root.join("projects/comfy/ComfyUI/comfy/text_encoders/llama_tokenizer/tokenizer.json"),
        )?,
    )
}

fn clip_vision_model_resource_fixture() -> Result<Arc<ModelResourceFixture>, Box<dyn Error>> {
    let mut state = vec![
        (
            "vision_model.embeddings.patch_embedding.weight",
            vec![2, 3, 1, 1],
        ),
        ("vision_model.embeddings.class_embedding", vec![2]),
        (
            "vision_model.embeddings.position_embedding.weight",
            vec![5, 2],
        ),
        ("vision_model.pre_layrnorm.weight", vec![2]),
        ("vision_model.pre_layrnorm.bias", vec![2]),
        ("vision_model.post_layernorm.weight", vec![2]),
        ("vision_model.post_layernorm.bias", vec![2]),
    ]
    .into_iter()
    .map(|(key, shape)| ModelResourceStateEntry {
        key: key.to_owned(),
        shape,
    })
    .collect::<Vec<_>>();
    let prefix = "vision_model.encoder.layers.0";
    for (name, shape) in [
        ("layer_norm1.weight", vec![2]),
        ("layer_norm1.bias", vec![2]),
        ("self_attn.q_proj.weight", vec![2, 2]),
        ("self_attn.q_proj.bias", vec![2]),
        ("self_attn.k_proj.weight", vec![2, 2]),
        ("self_attn.k_proj.bias", vec![2]),
        ("self_attn.v_proj.weight", vec![2, 2]),
        ("self_attn.v_proj.bias", vec![2]),
        ("self_attn.out_proj.weight", vec![2, 2]),
        ("self_attn.out_proj.bias", vec![2]),
        ("layer_norm2.weight", vec![2]),
        ("layer_norm2.bias", vec![2]),
        ("mlp.fc1.weight", vec![2, 2]),
        ("mlp.fc1.bias", vec![2]),
        ("mlp.fc2.weight", vec![2, 2]),
        ("mlp.fc2.bias", vec![2]),
    ] {
        state.push(ModelResourceStateEntry {
            key: format!("{prefix}.{name}"),
            shape,
        });
    }
    let fixture = model_resource_fixture("clip-vision", &state)?;
    model_resource_fixture_with_auxiliary(
        fixture,
        WorkerModelSourceFormat::JsonConfig,
        serde_json::to_vec(&json!({
            "model_type": "clip",
            "hidden_size": 2,
            "intermediate_size": 2,
            "num_attention_heads": 1,
            "num_hidden_layers": 1,
            "image_size": 2,
            "patch_size": 1,
            "num_channels": 3,
            "max_num_patches": 4,
            "hidden_act": "quick_gelu",
        }))?,
    )
}

fn push_parameter(
    state: &mut Vec<ModelResourceStateEntry>,
    prefix: impl Into<String>,
    weight_shape: Vec<u64>,
    bias_shape: Vec<u64>,
) {
    let prefix = prefix.into();
    state.push(ModelResourceStateEntry {
        key: format!("{prefix}.weight"),
        shape: weight_shape,
    });
    state.push(ModelResourceStateEntry {
        key: format!("{prefix}.bias"),
        shape: bias_shape,
    });
}

fn latent_upscale_model_resource_fixture() -> Result<Arc<ModelResourceFixture>, Box<dyn Error>> {
    let mut state = Vec::new();
    push_parameter(&mut state, "initial_conv", vec![32, 4, 3, 3], vec![32]);
    push_parameter(&mut state, "initial_norm", vec![32], vec![32]);
    for family in ["res_blocks", "post_upsample_res_blocks"] {
        for convolution in ["conv1", "conv2"] {
            push_parameter(
                &mut state,
                format!("{family}.0.{convolution}"),
                vec![32, 32, 3, 3],
                vec![32],
            );
        }
        for normalization in ["norm1", "norm2"] {
            push_parameter(
                &mut state,
                format!("{family}.0.{normalization}"),
                vec![32],
                vec![32],
            );
        }
    }
    push_parameter(&mut state, "upsampler.0", vec![128, 32, 3, 3], vec![128]);
    push_parameter(&mut state, "final_conv", vec![4, 32, 3, 3], vec![4]);
    let fixture = model_resource_fixture("latent-upscale", &state)?;
    model_resource_fixture_with_auxiliary(
        fixture,
        WorkerModelSourceFormat::JsonConfig,
        serde_json::to_vec(&json!({
            "_class_name": "LatentUpsampler",
            "in_channels": 4,
            "mid_channels": 32,
            "num_blocks_per_stage": 1,
            "dims": 2,
            "spatial_upsample": true,
            "temporal_upsample": false,
            "spatial_scale": 2.0,
            "rational_resampler": false,
        }))?,
    )
}

fn frame_interpolation_model_resource_fixture() -> Result<Arc<ModelResourceFixture>, Box<dyn Error>>
{
    let mut state = Vec::new();
    push_parameter(&mut state, "encode.cnn0", vec![16, 3, 3, 3], vec![16]);
    push_parameter(&mut state, "encode.cnn1", vec![16, 16, 3, 3], vec![16]);
    push_parameter(&mut state, "encode.cnn2", vec![16, 16, 3, 3], vec![16]);
    push_parameter(&mut state, "encode.cnn3", vec![16, 2, 4, 4], vec![2]);
    for block in 0..5 {
        let input = if block == 0 { 11 } else { 24 };
        push_parameter(
            &mut state,
            format!("blocks.{block}.conv0.0.0"),
            vec![1, input, 3, 3],
            vec![1],
        );
        push_parameter(
            &mut state,
            format!("blocks.{block}.conv0.1.0"),
            vec![2, 1, 3, 3],
            vec![2],
        );
        for residual in 0..8 {
            push_parameter(
                &mut state,
                format!("blocks.{block}.convblock.{residual}.conv"),
                vec![2, 2, 3, 3],
                vec![2],
            );
            state.push(ModelResourceStateEntry {
                key: format!("blocks.{block}.convblock.{residual}.beta"),
                shape: vec![1, 2, 1, 1],
            });
        }
        push_parameter(
            &mut state,
            format!("blocks.{block}.lastconv.0"),
            vec![2, 52, 4, 4],
            vec![52],
        );
    }
    model_resource_fixture("frame-interpolation", &state)
}

fn audio_encoder_model_resource_fixture() -> Result<Arc<ModelResourceFixture>, Box<dyn Error>> {
    let width = 768_u64;
    let convolution_width = 512_u64;
    let feed_forward_width = 3_072_u64;
    let mut state = Vec::new();
    for (index, (input_channels, kernel)) in [
        (1, 10),
        (512, 3),
        (512, 3),
        (512, 3),
        (512, 3),
        (512, 2),
        (512, 2),
    ]
    .into_iter()
    .enumerate()
    {
        state.push(ModelResourceStateEntry {
            key: format!("feature_extractor.conv_layers.{index}.conv.weight"),
            shape: vec![convolution_width, input_channels, kernel],
        });
        if index == 0 {
            state.push(ModelResourceStateEntry {
                key: format!("feature_extractor.conv_layers.{index}.layer_norm.weight"),
                shape: vec![convolution_width],
            });
            state.push(ModelResourceStateEntry {
                key: format!("feature_extractor.conv_layers.{index}.layer_norm.bias"),
                shape: vec![convolution_width],
            });
        }
    }
    push_parameter(
        &mut state,
        "feature_projection.layer_norm",
        vec![convolution_width],
        vec![convolution_width],
    );
    push_parameter(
        &mut state,
        "feature_projection.projection",
        vec![width, convolution_width],
        vec![width],
    );
    state.push(ModelResourceStateEntry {
        key: "encoder.pos_conv_embed.conv.parametrizations.weight.original0".to_owned(),
        shape: vec![1, 1, 128],
    });
    state.push(ModelResourceStateEntry {
        key: "encoder.pos_conv_embed.conv.parametrizations.weight.original1".to_owned(),
        shape: vec![width, width / 16, 128],
    });
    state.push(ModelResourceStateEntry {
        key: "encoder.pos_conv_embed.conv.bias".to_owned(),
        shape: vec![width],
    });
    for layer in 0..12 {
        let prefix = format!("encoder.layers.{layer}");
        for projection in ["k_proj", "v_proj", "q_proj", "out_proj"] {
            push_parameter(
                &mut state,
                format!("{prefix}.attention.{projection}"),
                vec![width, width],
                vec![width],
            );
        }
        for normalization in ["layer_norm", "final_layer_norm"] {
            push_parameter(
                &mut state,
                format!("{prefix}.{normalization}"),
                vec![width],
                vec![width],
            );
        }
        push_parameter(
            &mut state,
            format!("{prefix}.feed_forward.intermediate_dense"),
            vec![feed_forward_width, width],
            vec![feed_forward_width],
        );
        push_parameter(
            &mut state,
            format!("{prefix}.feed_forward.output_dense"),
            vec![width, feed_forward_width],
            vec![width],
        );
    }
    push_parameter(&mut state, "encoder.layer_norm", vec![width], vec![width]);
    model_resource_fixture("audio-encoder", &state)
}

fn model_resource_tensor_fixture(
    category: &str,
    ordered_state: &[(String, Tensor)],
) -> Result<Arc<ModelResourceFixture>, Box<dyn Error>> {
    let mut tensors = Vec::new();
    let mut tensor_manifests = Vec::new();
    let mut aggregate_tensor_bytes = 0_u64;
    let mut maximum_tensor_bytes = 0_u64;
    for (name, tensor) in ordered_state {
        let bytes = tensor.contiguous_bytes()?.to_vec();
        let byte_length = u64::try_from(bytes.len())?;
        let byte_offset = aggregate_tensor_bytes;
        aggregate_tensor_bytes = aggregate_tensor_bytes
            .checked_add(byte_length)
            .ok_or("fixture aggregate tensor byte count overflow")?;
        maximum_tensor_bytes = maximum_tensor_bytes.max(byte_length);
        tensor_manifests.push(WorkerModelSourceTensor {
            name: name.clone(),
            data_type: format!("{:?}", tensor.descriptor().dtype()),
            shape: tensor.descriptor().shape().to_vec(),
            artifact_ordinal: 0,
            byte_offset,
            byte_length,
        });
        tensors.push(ModelResourceTensorFixture::Bytes(bytes));
    }
    let maximum_read_bytes = maximum_tensor_bytes.max(512 * 1024);
    Ok(Arc::new(ModelResourceFixture {
        manifest: WorkerModelSourceManifest {
            source_ordinal: 0,
            model_identity_sha256: WorkerSha256Digest::new(format!(
                "{:x}",
                Sha256::digest(format!("task401:{category}:model"))
            ))?,
            artifacts: vec![WorkerModelSourceArtifact {
                sha256: WorkerSha256Digest::new(format!(
                    "{:x}",
                    Sha256::digest(format!("task401:{category}:artifact"))
                ))?,
                byte_size: aggregate_tensor_bytes,
                format: WorkerModelSourceFormat::Safetensors,
                nested_state_disposition: WorkerModelSourceNestedStateDisposition::Flat,
            }],
            tensors: tensor_manifests,
            aggregate_tensor_bytes,
            maximum_read_bytes,
            parser_limits: WorkerModelSourceParserLimits {
                version: 1,
                manifest_bytes: 64 * 1024 * 1024,
                maximum_depth: 64,
                maximum_tensors: 10_000,
                maximum_tensor_bytes: maximum_read_bytes,
                maximum_aggregate_tensor_bytes: aggregate_tensor_bytes.max(512 * 1024),
                maximum_name_bytes: 16 * 1024,
                maximum_archive_entries: 10_000,
                maximum_metadata_values: 1_000_000,
            },
        },
        tensors,
        auxiliary_artifacts: BTreeMap::new(),
    }))
}

#[derive(Debug)]
enum ModelResourceMatrixError {
    Service(sim_nodes::NativeModelResourceServiceError),
    Node(NativeNodeFailure),
}

impl std::fmt::Display for ModelResourceMatrixError {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Service(error) => write!(formatter, "{error}"),
            Self::Node(error) => formatter.write_str(&error.message),
        }
    }
}

impl Error for ModelResourceMatrixError {}

fn model_resource_matrix_error_matches(error: &ModelResourceMatrixError, expected: &str) -> bool {
    match (error, expected) {
        (
            ModelResourceMatrixError::Service(
                sim_nodes::NativeModelResourceServiceError::Unavailable,
            ),
            "unavailable",
        ) => true,
        (
            ModelResourceMatrixError::Service(
                sim_nodes::NativeModelResourceServiceError::InvalidRequest,
            ),
            "invalid",
        ) => true,
        (
            ModelResourceMatrixError::Service(
                sim_nodes::NativeModelResourceServiceError::Cancelled,
            ),
            "cancelled",
        ) => true,
        (ModelResourceMatrixError::Node(error), "unavailable") => {
            error.code == "native_model_resource_unavailable"
        }
        (ModelResourceMatrixError::Node(error), "invalid") => {
            error.code == "native_model_resource_invalid"
        }
        (ModelResourceMatrixError::Node(error), "cancelled") => {
            error.code == "native_model_resource_cancelled"
        }
        _ => false,
    }
}

#[allow(clippy::too_many_arguments)]
fn load_model_resource_for_matrix<R>(
    exercise_execution_boundary: bool,
    prompt_id: PromptId,
    attempt_id: AttemptId,
    node_id: NodeId,
    cancellation: CancellationToken,
    scratch: sim_tensor::ScratchReservation,
    handle_store: Arc<dyn sim_nodes::NativeHandleStore>,
    binding: NativeModelSourceWorkerBinding,
    backend: Arc<CpuBackend>,
    request: NativeModelResourceRequest,
    host_operation: impl FnOnce(
        sim_runtime::NativeModelSourceTransportHost,
    ) -> Result<R, WorkerModelSourceError>
    + Send
    + 'static,
) -> Result<(Result<Arc<NativeModelPayload>, ModelResourceMatrixError>, R), Box<dyn Error>>
where
    R: Send + 'static,
{
    if exercise_execution_boundary {
        let (result, host_result) = execute_reduced_fixture_native_model_resource_for_test(
            prompt_id,
            attempt_id,
            node_id,
            cancellation,
            scratch,
            handle_store,
            binding,
            backend,
            request,
            host_operation,
        )?;
        Ok((
            result
                .map(|(payload, _evidence)| payload)
                .map_err(ModelResourceMatrixError::Node),
            host_result,
        ))
    } else {
        let (result, host_result) = load_reduced_fixture_native_model_resource_for_test(
            prompt_id,
            attempt_id,
            node_id,
            cancellation,
            scratch,
            handle_store,
            binding,
            backend,
            request,
            host_operation,
        )?;
        Ok((
            result.map_err(ModelResourceMatrixError::Service),
            host_result,
        ))
    }
}

fn model_resource_style_loader_plan(
    source_name: &str,
    prompt_id: PromptId,
) -> Result<sim_runtime::CompiledPlan, Box<dyn Error>> {
    let node_id = NodeId("model-resource-loader".to_owned());
    let registry = generated_native_node_registry_projection(None)?;
    let mut descriptor = registry
        .descriptor("StyleModelLoader")
        .cloned()
        .ok_or("generated registry omitted StyleModelLoader")?;
    descriptor.output_node = true;
    Ok(sim_runtime::CompiledPlan {
        prompt_id,
        client_id: None,
        prompt_number: None,
        extra_data: BTreeMap::new(),
        unknown: BTreeMap::new(),
        nodes: BTreeMap::from([(
            node_id.clone(),
            sim_runtime::CompiledNode {
                id: node_id.clone(),
                class_type: "StyleModelLoader".to_owned(),
                descriptor,
                inputs: BTreeMap::from([(
                    "style_model_name".to_owned(),
                    sim_runtime::InputBinding::Literal {
                        value: NativeValue::Primitive {
                            value: NativePrimitive::String(source_name.to_owned()),
                        },
                    },
                )]),
                unknown: BTreeMap::new(),
            },
        )]),
        topological_order: vec![node_id.clone()],
        static_required_nodes: BTreeSet::from([node_id.clone()]),
        output_nodes: vec![node_id],
        provider_execution: None,
        persistence_unknown_fields: BTreeMap::new(),
    })
}

#[test]
fn audio_encoder_loader_production_combo_retains_full_source_profile_and_cache()
-> Result<(), Box<dyn Error>> {
    let source_name = "full-base.safetensors";
    let fixture = audio_encoder_model_resource_fixture()?;
    let source_bytes = fixture.manifest.aggregate_tensor_bytes;
    assert!(source_bytes > 256 * 1024 * 1024);
    let fixtures = Arc::new(BTreeMap::from([(
        ("audio_encoders".to_owned(), source_name.to_owned()),
        fixture,
    )]));
    let memory_bytes = 2 * 1024 * 1024 * 1024;
    let (backend, authority) = CpuWorkspaceAuthority::create_backend(memory_bytes)?;
    let backend = Arc::new(backend);
    let binding =
        NativeModelSourceWorkerBinding::checked_for_test(Uuid::from_u128(0x634_310), 1, 1, 1)?;
    let (executor, host) = NativeImageExecutor::new_with_generated_registry(
        ProfileId(Uuid::from_u128(0x634_311)),
        BTreeMap::new(),
        true,
        backend,
    )?
    .with_model_source_worker(binding)?;
    let generation = executor.handle_store_generation_for_test();
    let projection = generated_native_node_registry_projection(None)?;
    let mut descriptor = projection
        .descriptor("AudioEncoderLoader")
        .cloned()
        .ok_or("AudioEncoderLoader descriptor missing")?;
    descriptor.output_node = true;
    let mut registry = sim_runtime::NativeNodeRegistry::default();
    registry.register_descriptor(descriptor)?;
    let node_id = NodeId("full-audio-loader".to_owned());
    let plan =
        sim_runtime::PromptCompiler::new(&registry).compile(sim_types::PromptSubmission {
            prompt: sim_types::ApiPrompt(BTreeMap::from([(
                node_id.clone(),
                sim_types::PromptNode {
                    class_type: "AudioEncoderLoader".to_owned(),
                    inputs: BTreeMap::from([("audio_encoder_name".to_owned(), json!(source_name))]),
                    unknown: BTreeMap::new(),
                },
            )])),
            prompt_id: Some(PromptId(Uuid::from_u128(0x634_312))),
            client_id: None,
            number: None,
            extra_data: BTreeMap::new(),
            unknown: BTreeMap::new(),
        })?;
    plan.validate_integrity()?;
    let node = plan.nodes.get(&node_id).ok_or("compiled loader missing")?;
    assert!(
        matches!(node.inputs.get("audio_encoder_name"), Some(InputBinding::Literal {
        value: NativeValue::PreservedUnknown { type_name, value }
    }) if type_name == "COMBO" && value == source_name)
    );
    let host_thread = std::thread::spawn(move || serve_model_resource_transport(host, fixtures));
    let cancellation = CancellationToken::default();
    let first_attempt = AttemptId(Uuid::from_u128(0x634_313));
    let first = executor.execute_blocking(
        &plan,
        first_attempt,
        cancellation.clone(),
        0,
        authority.authorize_workspace(memory_bytes)?,
    )?;
    assert_eq!(
        first.report.state,
        AttemptState::Succeeded,
        "{:?}",
        first.report.error
    );
    assert_eq!(first.report.cache_hits, 0);
    assert_eq!(first.report.ui_outputs.len(), 1);
    let evidence: Vec<PersistedNativeModelResourceEvidence> = serde_json::from_value(
        first
            .report
            .ui_outputs
            .get(&node_id)
            .and_then(|output| output.get("native_model_resource_evidence"))
            .cloned()
            .ok_or("audio loader omitted reconstruction evidence")?,
    )?;
    assert_eq!(evidence.len(), 1);
    let evidence = evidence
        .first()
        .ok_or("audio reconstruction evidence absent")?;
    evidence.validate()?;
    assert_eq!(evidence.node_id, node_id);
    assert!(first.output_proposals.is_empty());
    let handle = match first
        .report
        .outputs
        .get(&node_id)
        .and_then(|values| values.first())
    {
        Some(NativeValue::Handle { value }) => value.clone(),
        _ => return Err("production audio loader did not publish its handle".into()),
    };
    {
        let store = generation.handle_store_for_attempt(first_attempt);
        let resolved = store.resolve(&handle, handle.handle_type(), &cancellation)?;
        let NativeStoredPayload::Model(model) = resolved.as_ref() else {
            return Err("audio output is not a canonical model payload".into());
        };
        let audio = model
            .model_payload()
            .audio_encoder_resource()
            .ok_or("audio output omitted concrete backing")?;
        assert_eq!(
            audio.architecture(),
            sim_model::audio_encoder::NativeAudioEncoderArchitecture::Wav2Vec2Base
        );
        let resident = audio
            .resident_tensor_allocations()?
            .iter()
            .try_fold(0_u64, |sum, (_, bytes)| {
                sum.checked_add(*bytes).ok_or("resident byte overflow")
            })?;
        assert!(resident >= source_bytes);
        audio.validate(&cancellation)?;
        assert_eq!(
            &evidence.resource_identity,
            model.model_payload().identity()
        );
        assert!(audio.diagnostic().unexpected_state_keys().is_empty());
    }
    let cached = executor.execute_blocking(
        &plan,
        AttemptId(Uuid::from_u128(0x634_314)),
        CancellationToken::default(),
        0,
        authority.authorize_workspace(memory_bytes)?,
    )?;
    assert_eq!(cached.report.state, AttemptState::Succeeded);
    assert_eq!(cached.report.cache_hits, 1);
    assert_eq!(cached.report.ui_outputs, first.report.ui_outputs);
    assert!(
        matches!(cached.report.outputs.get(&node_id).and_then(|values| values.first()), Some(NativeValue::Handle { value }) if value == &handle)
    );
    assert!(cached.output_proposals.is_empty());
    drop(cached);
    drop(first);
    drop(executor);
    let counts = host_thread
        .join()
        .map_err(|_| "full audio loader host panicked")??;
    assert!(counts.0 > 0 && counts.1 > 0);
    assert_eq!(counts.0, counts.2);
    assert!(generation.is_empty());
    Ok(())
}

fn model_resource_execution_cache_boundary(
    fixtures: Arc<BTreeMap<(String, String), Arc<ModelResourceFixture>>>,
    backend: Arc<CpuBackend>,
    workspace_authority: &CpuWorkspaceAuthority,
    workspace_bytes: u64,
) -> Result<(), Box<dyn Error>> {
    let first_fixture = fixtures
        .get(&("style_models".to_owned(), "style.safetensors".to_owned()))
        .cloned()
        .ok_or("style cache fixture is missing")?;
    let mut cache_fixtures = (*fixtures).clone();
    cache_fixtures.insert(
        (
            "style_models".to_owned(),
            "style-eviction.safetensors".to_owned(),
        ),
        first_fixture,
    );
    let cache_fixtures = Arc::new(cache_fixtures);
    let binding =
        NativeModelSourceWorkerBinding::checked_for_test(Uuid::from_u128(0x402_200), 1, 1, 1)?;
    let (executor, host) = NativeImageExecutor::new_with_generated_registry(
        ProfileId(Uuid::from_u128(0x402_201)),
        BTreeMap::new(),
        true,
        backend,
    )?
    .with_model_source_worker(binding)?;
    let executor = executor
        .with_reduced_fixture_model_resources()
        .with_cache_capacity_for_test(1)?;
    let generation = executor.handle_store_generation_for_test();
    let host_thread =
        std::thread::spawn(move || serve_model_resource_transport(host, cache_fixtures));
    let first_plan = model_resource_style_loader_plan(
        "style.safetensors",
        PromptId(Uuid::from_u128(0x402_202)),
    )?;
    let first = executor.execute_blocking(
        &first_plan,
        AttemptId(Uuid::from_u128(0x402_203)),
        CancellationToken::default(),
        0,
        workspace_authority.authorize_workspace(workspace_bytes)?,
    )?;
    assert_eq!(first.report.state, AttemptState::Succeeded);
    assert_eq!(first.report.cache_hits, 0);
    let old_handle = match first
        .report
        .outputs
        .get(&NodeId("model-resource-loader".to_owned()))
        .and_then(|outputs| outputs.first())
    {
        Some(NativeValue::Handle { value }) => value.clone(),
        _ => return Err("style loader did not publish a native handle".into()),
    };
    drop(first);

    let cached = executor.execute_blocking(
        &first_plan,
        AttemptId(Uuid::from_u128(0x402_204)),
        CancellationToken::default(),
        0,
        workspace_authority.authorize_workspace(workspace_bytes)?,
    )?;
    assert_eq!(cached.report.state, AttemptState::Succeeded);
    assert_eq!(cached.report.cache_hits, 1);
    assert!(matches!(
        cached
            .report
            .outputs
            .get(&NodeId("model-resource-loader".to_owned()))
            .and_then(|outputs| outputs.first()),
        Some(NativeValue::Handle { value }) if value == &old_handle
    ));
    drop(cached);

    let eviction_plan = model_resource_style_loader_plan(
        "style-eviction.safetensors",
        PromptId(Uuid::from_u128(0x402_205)),
    )?;
    let evicted = executor.execute_blocking(
        &eviction_plan,
        AttemptId(Uuid::from_u128(0x402_206)),
        CancellationToken::default(),
        0,
        workspace_authority.authorize_workspace(workspace_bytes)?,
    )?;
    assert_eq!(evicted.report.state, AttemptState::Succeeded);
    assert_eq!(evicted.report.cache_hits, 0);
    let probe_store = generation.handle_store_for_attempt(AttemptId(Uuid::from_u128(0x402_207)));
    assert!(matches!(
        probe_store.resolve(
            &old_handle,
            old_handle.handle_type(),
            &CancellationToken::default(),
        ),
        Err(NativeHandleStoreError::Missing(_))
    ));
    drop(evicted);
    drop(executor);
    let counts = host_thread
        .join()
        .map_err(|_| "model-resource cache host thread panicked")??;
    assert_eq!(counts.0, 7);
    assert!(counts.1 > 0);
    assert_eq!(counts.2, 7);
    Ok(())
}

#[test]
fn native_model_resource_service_recipe_matrix() -> Result<(), Box<dyn Error>> {
    run_native_model_resource_service_recipe_matrix(false)
}

#[test]
fn native_model_resource_execution_matrix() -> Result<(), Box<dyn Error>> {
    run_native_model_resource_service_recipe_matrix(true)
}

#[test]
fn native_model_resource_execution_cache_uses_generated_loader() -> Result<(), Box<dyn Error>> {
    let oracle: ModelResourceServiceOracle = serde_json::from_slice(MODEL_RESOURCE_SERVICE_ORACLE)?;
    let style = oracle
        .style
        .dtypes
        .get("float32")
        .ok_or("style float32 fixture is missing")?;
    let fixtures = Arc::new(BTreeMap::from([(
        ("style_models".to_owned(), "style.safetensors".to_owned()),
        model_resource_fixture("style_models", &style.state)?,
    )]));
    let workspace_bytes = 1024 * 1024 * 1024;
    let (backend, workspace_authority) = CpuWorkspaceAuthority::create_backend(workspace_bytes)?;
    model_resource_execution_cache_boundary(
        fixtures,
        Arc::new(backend),
        &workspace_authority,
        workspace_bytes,
    )
}

#[test]
fn native_model_resource_execution_rejects_persisted_identity_before_publication()
-> Result<(), Box<dyn Error>> {
    let oracle: ModelResourceServiceOracle = serde_json::from_slice(MODEL_RESOURCE_SERVICE_ORACLE)?;
    let style = oracle
        .style
        .dtypes
        .get("float32")
        .ok_or("style float32 fixture is missing")?;
    let fixtures = Arc::new(BTreeMap::from([(
        ("style_models".to_owned(), "style.safetensors".to_owned()),
        model_resource_fixture("style_models", &style.state)?,
    )]));
    let workspace_bytes = 1024 * 1024 * 1024;
    let (backend, workspace_authority) = CpuWorkspaceAuthority::create_backend(workspace_bytes)?;
    let backend = Arc::new(backend);
    let node_id = NodeId("model-resource-loader".to_owned());
    let plan = model_resource_style_loader_plan(
        "style.safetensors",
        PromptId(Uuid::from_u128(0x402_310)),
    )?;

    let (first_executor, first_host) = NativeImageExecutor::new_with_generated_registry(
        ProfileId(Uuid::from_u128(0x402_311)),
        BTreeMap::new(),
        true,
        backend.clone(),
    )?
    .with_model_source_worker(NativeModelSourceWorkerBinding::checked_for_test(
        Uuid::from_u128(0x402_312),
        1,
        1,
        1,
    )?)?;
    let first_executor = first_executor.with_reduced_fixture_model_resources();
    let first_fixtures = fixtures.clone();
    let first_host_thread =
        std::thread::spawn(move || serve_model_resource_transport(first_host, first_fixtures));
    let first = first_executor.execute_blocking(
        &plan,
        AttemptId(Uuid::from_u128(0x402_313)),
        CancellationToken::default(),
        0,
        workspace_authority.authorize_workspace(workspace_bytes)?,
    )?;
    assert_eq!(first.report.state, AttemptState::Succeeded);
    let mut evidence: Vec<PersistedNativeModelResourceEvidence> = serde_json::from_value(
        first
            .report
            .ui_outputs
            .get(&node_id)
            .and_then(|output| output.get("native_model_resource_evidence"))
            .cloned()
            .ok_or("style execution omitted reconstruction evidence")?,
    )?;
    assert_eq!(evidence.len(), 1);
    drop(first);
    drop(first_executor);
    first_host_thread
        .join()
        .map_err(|_| "initial reconstruction host panicked")??;

    evidence[0].resource_identity = NativeModelResourceIdentity::checked(
        NativeModelResourceRole::StyleModel,
        "persisted-style-identity-mismatch",
        "zed-native-style-model-v1",
        "a".repeat(64),
        "b".repeat(64),
    )?;
    evidence[0].validate()?;
    let binding =
        NativeModelSourceWorkerBinding::checked_for_test(Uuid::from_u128(0x402_314), 2, 2, 2)?
            .with_model_resource_reconstruction_for_test(BTreeMap::from([(node_id, evidence)]))?
            .with_reduced_fixture_model_resources_for_test();
    let (executor, host) = NativeImageExecutor::new_with_generated_registry(
        ProfileId(Uuid::from_u128(0x402_315)),
        BTreeMap::new(),
        true,
        backend,
    )?
    .with_model_source_worker(binding)?;
    let generation = executor.handle_store_generation_for_test();
    let mismatch_fixtures = fixtures;
    let host_thread =
        std::thread::spawn(move || serve_model_resource_transport(host, mismatch_fixtures));
    let mismatch = executor.execute_blocking(
        &plan,
        AttemptId(Uuid::from_u128(0x402_316)),
        CancellationToken::default(),
        0,
        workspace_authority.authorize_workspace(workspace_bytes)?,
    )?;
    assert_eq!(mismatch.report.state, AttemptState::Failed);
    assert!(mismatch.report.outputs.is_empty());
    assert!(mismatch.report.ui_outputs.is_empty());
    assert!(mismatch.output_proposals.is_empty());
    assert!(
        mismatch
            .report
            .error
            .as_deref()
            .is_some_and(|error| error.contains("source changed"))
    );
    assert_eq!(mismatch.report.cache_hits, 0);
    assert_eq!(executor.cache_len_for_test(), 0);
    assert!(generation.is_empty());
    drop(mismatch);
    drop(executor);
    let counts = host_thread
        .join()
        .map_err(|_| "mismatched reconstruction host panicked")??;
    assert_eq!(counts.0, 3);
    assert!(counts.1 > 0);
    assert_eq!(counts.2, 3);
    Ok(())
}

fn run_native_model_resource_service_recipe_matrix(
    exercise_execution_boundary: bool,
) -> Result<(), Box<dyn Error>> {
    let oracle: ModelResourceServiceOracle = serde_json::from_slice(MODEL_RESOURCE_SERVICE_ORACLE)?;
    let style = oracle
        .style
        .dtypes
        .get("float32")
        .ok_or("style float32 fixture is missing")?;
    let photomaker = oracle
        .photomaker
        .dtypes
        .get("float32")
        .ok_or("PhotoMaker float32 fixture is missing")?;
    let malformed_style_state = [ModelResourceStateEntry {
        key: "invalid.weight".to_owned(),
        shape: vec![1],
    }];
    let workspace_bytes = 1024 * 1024 * 1024;
    let (backend, workspace_authority) = CpuWorkspaceAuthority::create_backend(workspace_bytes)?;
    let fixture_cancellation = CancellationToken::default();
    let fixture_scratch = workspace_authority.authorize_workspace(workspace_bytes)?;
    let fixture_context =
        backend.execution_context(StreamId::DEFAULT, fixture_scratch, &fixture_cancellation);
    let background = deterministic_reduced_test_checkpoint(
        &backend,
        &fixture_context,
        BackgroundRemovalFixtureMutation::None,
    )?;
    let background_fixture =
        model_resource_tensor_fixture("background_removal", &background.ordered_state)?;
    drop(background);
    let da3 = deterministic_reduced_depth_anything_3_checkpoint(
        &backend,
        DepthAnything3FixtureProfile::Dpt,
        DType::F32,
        workspace_bytes,
        &fixture_context,
    )?;
    let da3_fixture = model_resource_tensor_fixture("depth-anything-3", &da3.ordered_state)?;
    drop(da3);
    let moge = deterministic_reduced_moge_checkpoint(
        &backend,
        MogeFixtureProfile::V1,
        DType::F32,
        workspace_bytes,
        &fixture_context,
    )?;
    let moge_fixture = model_resource_tensor_fixture("moge", &moge.ordered_state)?;
    drop(moge);
    let raft = raft_large_exact_native(false, false, &fixture_cancellation)?;
    let raft_state = raft
        .state_schema()
        .iter()
        .map(|specification| {
            (
                specification.name.clone(),
                specification.shape.clone(),
                specification.dtype,
            )
        })
        .collect::<Vec<_>>();
    let raft_fixture = model_resource_typed_fixture("optical-flow", &raft_state)?;
    drop(raft);
    drop(fixture_context);
    let image_vae_fixture = model_resource_typed_fixture(
        "vae-image",
        &[("taesd_decoder.1.weight".to_owned(), vec![1, 4], DType::F32)],
    )?;
    let checkpoint_image_vae_fixture = model_resource_typed_fixture(
        "vae-image-checkpoint",
        &[(
            "first_stage_model.taesd_decoder.1.weight".to_owned(),
            vec![1, 4],
            DType::F32,
        )],
    )?;
    let video_vae_fixture = model_resource_typed_fixture(
        "vae-video",
        &[
            ("decoder.1.weight".to_owned(), vec![1, 32], DType::F16),
            ("decoder.22.bias".to_owned(), vec![12], DType::F16),
        ],
    )?;
    let audio_vae_fixture = model_resource_typed_fixture(
        "vae-audio",
        &[(
            "decoder.layers.1.layers.0.beta".to_owned(),
            vec![1],
            DType::F16,
        )],
    )?;
    let structured_vae_fixture = model_resource_typed_fixture(
        "vae-structured",
        &[(
            "geo_decoder.cross_attn_decoder.ln_1.bias".to_owned(),
            vec![1],
            DType::F16,
        )],
    )?;
    let fixtures = Arc::new(BTreeMap::from([
        (
            ("style_models".to_owned(), "style.safetensors".to_owned()),
            model_resource_fixture("style_models", &style.state)?,
        ),
        (
            ("photomaker".to_owned(), "photo.safetensors".to_owned()),
            model_resource_fixture("photomaker", &photomaker.state)?,
        ),
        (
            ("gligen".to_owned(), "gligen.safetensors".to_owned()),
            model_resource_fixture("gligen", &oracle.gligen.state)?,
        ),
        (
            (
                "style_models".to_owned(),
                "malformed.safetensors".to_owned(),
            ),
            model_resource_fixture("style_models-malformed", &malformed_style_state)?,
        ),
        (
            (
                "background_removal".to_owned(),
                "birefnet.safetensors".to_owned(),
            ),
            background_fixture,
        ),
        (
            (
                "geometry_estimation".to_owned(),
                "da3.safetensors".to_owned(),
            ),
            da3_fixture,
        ),
        (
            (
                "geometry_estimation".to_owned(),
                "moge.safetensors".to_owned(),
            ),
            moge_fixture,
        ),
        (
            (
                "checkpoints".to_owned(),
                "clip-checkpoint.safetensors".to_owned(),
            ),
            mixed_sdxl_checkpoint_resource_fixture()?,
        ),
        (
            ("text_encoders".to_owned(), "clip-l.safetensors".to_owned()),
            clip_model_resource_fixture("clip-l", 768, "")?,
        ),
        (
            ("text_encoders".to_owned(), "clip-g.safetensors".to_owned()),
            clip_model_resource_fixture("clip-g", 1_280, "")?,
        ),
        (
            ("text_encoders".to_owned(), "t5.safetensors".to_owned()),
            t5_model_resource_fixture()?,
        ),
        (
            ("text_encoders".to_owned(), "llama.safetensors".to_owned()),
            llama_model_resource_fixture()?,
        ),
        (
            ("vae".to_owned(), "image.safetensors".to_owned()),
            image_vae_fixture,
        ),
        (
            (
                "checkpoints".to_owned(),
                "image-checkpoint.safetensors".to_owned(),
            ),
            checkpoint_image_vae_fixture,
        ),
        (
            ("vae".to_owned(), "video.safetensors".to_owned()),
            video_vae_fixture,
        ),
        (
            ("vae".to_owned(), "audio.safetensors".to_owned()),
            audio_vae_fixture,
        ),
        (
            ("vae".to_owned(), "structured.safetensors".to_owned()),
            structured_vae_fixture,
        ),
        (
            ("vae".to_owned(), "ltx-metadata.safetensors".to_owned()),
            metadata_backed_ltx_vae_fixture()?,
        ),
        (
            (
                "clip_vision".to_owned(),
                "clip-vision.safetensors".to_owned(),
            ),
            clip_vision_model_resource_fixture()?,
        ),
        (
            (
                "latent_upscale_models".to_owned(),
                "latent.safetensors".to_owned(),
            ),
            latent_upscale_model_resource_fixture()?,
        ),
        (
            (
                "frame_interpolation".to_owned(),
                "rife.safetensors".to_owned(),
            ),
            frame_interpolation_model_resource_fixture()?,
        ),
        (
            ("optical_flow".to_owned(), "raft.safetensors".to_owned()),
            raft_fixture,
        ),
        (
            (
                "audio_encoders".to_owned(),
                "wav2vec.safetensors".to_owned(),
            ),
            audio_encoder_model_resource_fixture()?,
        ),
        (
            (
                "checkpoints".to_owned(),
                "auraflow-checkpoint.safetensors".to_owned(),
            ),
            auraflow_model_resource_fixture(NativeModelRecipeSourceForm::Checkpoint)?,
        ),
        (
            (
                "diffusion_models".to_owned(),
                "auraflow.safetensors".to_owned(),
            ),
            auraflow_model_resource_fixture(NativeModelRecipeSourceForm::Standalone)?,
        ),
    ]));
    let backend = Arc::new(backend);
    let attempt_id = AttemptId(Uuid::from_u128(0x4001));
    let handle_store_generation = NativeHandleStoreGeneration::new()?;
    let handle_store = handle_store_generation.handle_store_for_attempt(attempt_id);
    let binding =
        NativeModelSourceWorkerBinding::checked_for_test(Uuid::from_u128(0x4002), 1, 1, 1)?;
    let mut open_count = 0;
    let mut read_count = 0;
    let mut close_count = 0;
    for (index, (category, source_name)) in [
        ("checkpoints", "auraflow-checkpoint.safetensors"),
        ("diffusion_models", "auraflow.safetensors"),
    ]
    .into_iter()
    .enumerate()
    {
        let fixtures = fixtures.clone();
        let (payload, counts) = load_model_resource_for_matrix(
            exercise_execution_boundary,
            PromptId(Uuid::from_u128(0x40122)),
            attempt_id,
            NodeId(format!("resource-model-{index}")),
            CancellationToken::default(),
            workspace_authority.authorize_workspace(workspace_bytes)?,
            handle_store.clone(),
            binding.clone(),
            backend.clone(),
            NativeModelResourceRequest::checked(
                NativeModelResourceRole::Model,
                category,
                vec![source_name.to_owned()],
            )?,
            move |host| serve_model_resource_transport(host, fixtures),
        )?;
        let payload = payload
            .map_err(|error| format!("{category} MODEL service construction failed: {error}"))?;
        assert_eq!(payload.identity().role(), NativeModelResourceRole::Model);
        let resource = payload
            .native_family_model_resource()
            .ok_or("MODEL payload omitted concrete family backing")?;
        assert_eq!(resource.family_identity()?.identifier(), "AuraFlow");
        open_count += counts.0;
        read_count += counts.1;
        close_count += counts.2;
    }
    for (index, (role, category, source_name)) in [
        (
            NativeModelResourceRole::StyleModel,
            "style_models",
            "style.safetensors",
        ),
        (
            NativeModelResourceRole::Photomaker,
            "photomaker",
            "photo.safetensors",
        ),
        (
            NativeModelResourceRole::Gligen,
            "gligen",
            "gligen.safetensors",
        ),
        (
            NativeModelResourceRole::BackgroundRemoval,
            "background_removal",
            "birefnet.safetensors",
        ),
        (
            NativeModelResourceRole::Da3Model,
            "geometry_estimation",
            "da3.safetensors",
        ),
        (
            NativeModelResourceRole::MogeModel,
            "geometry_estimation",
            "moge.safetensors",
        ),
    ]
    .into_iter()
    .enumerate()
    {
        let fixtures = fixtures.clone();
        let (payload, counts) = load_model_resource_for_matrix(
            exercise_execution_boundary,
            PromptId(Uuid::from_u128(0x4003)),
            attempt_id,
            NodeId(format!("resource-{index}")),
            CancellationToken::default(),
            workspace_authority.authorize_workspace(workspace_bytes)?,
            handle_store.clone(),
            binding.clone(),
            backend.clone(),
            NativeModelResourceRequest::checked(role, category, vec![source_name.to_owned()])?,
            move |host| serve_model_resource_transport(host, fixtures),
        )
        .map_err(|error| format!("{role:?} model-resource load failed: {error}"))?;
        let payload = payload
            .map_err(|error| format!("{role:?} model-resource construction failed: {error}"))?;
        assert_eq!(payload.identity().role(), role);
        open_count += counts.0;
        read_count += counts.1;
        close_count += counts.2;
    }
    for (index, (category, source_names, expected_components)) in [
        ("checkpoints", vec!["clip-checkpoint.safetensors"], 2_usize),
        ("text_encoders", vec!["clip-l.safetensors"], 1),
        (
            "text_encoders",
            vec!["clip-l.safetensors", "clip-g.safetensors"],
            2,
        ),
        (
            "text_encoders",
            vec!["clip-l.safetensors", "clip-g.safetensors", "t5.safetensors"],
            3,
        ),
        (
            "text_encoders",
            vec![
                "clip-l.safetensors",
                "clip-g.safetensors",
                "t5.safetensors",
                "llama.safetensors",
            ],
            4,
        ),
    ]
    .into_iter()
    .enumerate()
    {
        let fixtures = fixtures.clone();
        let (payload, counts) = load_model_resource_for_matrix(
            exercise_execution_boundary,
            PromptId(Uuid::from_u128(0x40120)),
            attempt_id,
            NodeId(format!("resource-clip-{index}")),
            CancellationToken::default(),
            workspace_authority.authorize_workspace(workspace_bytes)?,
            handle_store.clone(),
            binding.clone(),
            backend.clone(),
            NativeModelResourceRequest::checked(
                NativeModelResourceRole::Clip,
                category,
                source_names.into_iter().map(str::to_owned).collect(),
            )?,
            move |host| serve_model_resource_transport(host, fixtures),
        )?;
        let payload = payload.map_err(|error| {
            format!("{expected_components}-component CLIP service construction failed: {error}")
        })?;
        assert_eq!(payload.identity().role(), NativeModelResourceRole::Clip);
        assert_eq!(
            payload
                .native_clip_resource()
                .ok_or("CLIP payload omitted concrete backing")?
                .components()
                .len(),
            expected_components
        );
        open_count += counts.0;
        read_count += counts.1;
        close_count += counts.2;
    }
    for (index, (role, category, source_name)) in [
        (NativeModelResourceRole::Vae, "vae", "image.safetensors"),
        (
            NativeModelResourceRole::Vae,
            "checkpoints",
            "image-checkpoint.safetensors",
        ),
        (NativeModelResourceRole::Vae, "vae", "video.safetensors"),
        (NativeModelResourceRole::Vae, "vae", "audio.safetensors"),
        (
            NativeModelResourceRole::Vae,
            "vae",
            "structured.safetensors",
        ),
        (
            NativeModelResourceRole::Vae,
            "vae",
            "ltx-metadata.safetensors",
        ),
        (
            NativeModelResourceRole::ClipVision,
            "clip_vision",
            "clip-vision.safetensors",
        ),
        (
            NativeModelResourceRole::LatentUpscaleModel,
            "latent_upscale_models",
            "latent.safetensors",
        ),
        (
            NativeModelResourceRole::FrameInterpolation,
            "frame_interpolation",
            "rife.safetensors",
        ),
        (
            NativeModelResourceRole::OpticalFlow,
            "optical_flow",
            "raft.safetensors",
        ),
        (
            NativeModelResourceRole::AudioEncoder,
            "audio_encoders",
            "wav2vec.safetensors",
        ),
    ]
    .into_iter()
    .enumerate()
    {
        let fixtures = fixtures.clone();
        let (payload, counts) = load_model_resource_for_matrix(
            exercise_execution_boundary,
            PromptId(Uuid::from_u128(0x40121)),
            attempt_id,
            NodeId(format!("resource-extra-{index}")),
            CancellationToken::default(),
            workspace_authority.authorize_workspace(workspace_bytes)?,
            handle_store.clone(),
            binding.clone(),
            backend.clone(),
            NativeModelResourceRequest::checked(role, category, vec![source_name.to_owned()])?,
            move |host| serve_model_resource_transport(host, fixtures),
        )?;
        let payload =
            payload.map_err(|error| format!("{role:?} service construction failed: {error}"))?;
        assert_eq!(payload.identity().role(), role);
        match role {
            NativeModelResourceRole::Vae => {
                if source_name == "structured.safetensors" {
                    let vae = payload
                        .structured_vae()
                        .ok_or("structured VAE payload omitted concrete backing")?;
                    assert_eq!(
                        vae.descriptor().boundary().kind(),
                        VaeBoundaryKind::StructuredOutput
                    );
                    assert_eq!(
                        vae.descriptor().identity().profile(),
                        &VaeKernelProfile::HunyuanShapeV1
                    );
                    assert!(payload.vae().is_none());
                } else {
                    let vae = payload
                        .vae()
                        .ok_or("VAE payload omitted concrete backing")?;
                    let (expected_boundary, expected_profile) = match source_name {
                        "image.safetensors" | "image-checkpoint.safetensors" => {
                            (VaeBoundaryKind::Image, VaeKernelProfile::TaesdV1)
                        }
                        "video.safetensors" => {
                            (VaeBoundaryKind::Video, VaeKernelProfile::LightTaeHv15V1)
                        }
                        "audio.safetensors" => (
                            VaeBoundaryKind::Audio,
                            VaeKernelProfile::AudioOobleck44KhzV1,
                        ),
                        "ltx-metadata.safetensors" => (
                            VaeBoundaryKind::Video,
                            VaeKernelProfile::LtxVideoV0 {
                                configuration_sha256: match vae.descriptor().identity().profile() {
                                    VaeKernelProfile::LtxVideoV0 {
                                        configuration_sha256,
                                    } => configuration_sha256.clone(),
                                    actual => {
                                        return Err(format!(
                                            "metadata-backed LTX selected {actual:?}"
                                        )
                                        .into());
                                    }
                                },
                            },
                        ),
                        _ => return Err("unexpected native VAE fixture".into()),
                    };
                    assert_eq!(vae.descriptor().boundary().kind(), expected_boundary);
                    assert_eq!(vae.descriptor().identity().profile(), &expected_profile);
                    if source_name == "ltx-metadata.safetensors" {
                        assert!(matches!(
                            vae.descriptor().identity().loader_configuration(),
                            VaeLoaderConfiguration::LtxVideo {
                                configuration_sha256: Some(_),
                                configuration_json: Some(_),
                            }
                        ));
                    }
                    assert!(payload.structured_vae().is_none());
                }
            }
            NativeModelResourceRole::ClipVision => {
                assert!(payload.clip_vision_resource().is_some());
            }
            NativeModelResourceRole::LatentUpscaleModel => {
                assert!(payload.latent_upscale_model_resource().is_some());
            }
            NativeModelResourceRole::FrameInterpolation => {
                assert!(payload.frame_interpolation_resource().is_some());
            }
            NativeModelResourceRole::OpticalFlow => {
                assert!(payload.optical_flow_resource().is_some());
            }
            NativeModelResourceRole::AudioEncoder => {
                assert!(payload.audio_encoder_resource().is_some());
            }
            _ => return Err("unexpected extra model resource role".into()),
        }
        open_count += counts.0;
        read_count += counts.1;
        close_count += counts.2;
    }
    assert_eq!(handle_store_generation.len(), 0);
    let failure_fixtures = fixtures;
    let (rejected, counts) = load_model_resource_for_matrix(
        exercise_execution_boundary,
        PromptId(Uuid::from_u128(0x4004)),
        attempt_id,
        NodeId("resource-invalid".to_owned()),
        CancellationToken::default(),
        workspace_authority.authorize_workspace(workspace_bytes)?,
        handle_store.clone(),
        binding.clone(),
        backend.clone(),
        NativeModelResourceRequest::checked(
            NativeModelResourceRole::StyleModel,
            "style_models",
            vec!["malformed.safetensors".to_owned()],
        )?,
        move |host| serve_model_resource_transport(host, failure_fixtures),
    )?;
    assert!(rejected.is_err());
    assert_eq!(handle_store_generation.len(), 0);
    open_count += counts.0;
    read_count += counts.1;
    close_count += counts.2;
    assert_eq!(
        open_count,
        if exercise_execution_boundary { 50 } else { 25 }
    );
    assert!(read_count >= 4);
    assert_eq!(
        close_count,
        if exercise_execution_boundary { 50 } else { 25 }
    );

    let unavailable_recipes = [
        (
            "controlnet",
            NativeModelResourceRole::ControlNet,
            "controlnet",
        ),
        (
            "face-detection",
            NativeModelResourceRole::FaceDetection,
            "face_detection",
        ),
        ("hooks", NativeModelResourceRole::Hooks, "hooks"),
        (
            "hook-keyframes",
            NativeModelResourceRole::HookKeyframes,
            "hook_keyframes",
        ),
        (
            "latent-operation",
            NativeModelResourceRole::LatentOperation,
            "latent_operations",
        ),
        ("lora", NativeModelResourceRole::LoraModel, "loras"),
        (
            "model-patch",
            NativeModelResourceRole::ModelPatch,
            "model_patches",
        ),
        (
            "upscale-model",
            NativeModelResourceRole::UpscaleModel,
            "upscale_models",
        ),
    ];
    for (case, role, category) in unavailable_recipes {
        let fixtures = Arc::new(BTreeMap::new());
        let (result, counts) = load_model_resource_for_matrix(
            exercise_execution_boundary,
            PromptId(Uuid::from_u128(0x40110)),
            attempt_id,
            NodeId(format!("resource-unavailable-{case}")),
            CancellationToken::default(),
            workspace_authority.authorize_workspace(workspace_bytes)?,
            handle_store.clone(),
            binding.clone(),
            backend.clone(),
            NativeModelResourceRequest::checked(
                role,
                category,
                vec![format!("{case}.safetensors")],
            )?,
            move |host| serve_model_resource_transport(host, fixtures),
        )?;
        let error = result
            .err()
            .ok_or("unavailable recipe unexpectedly loaded")?;
        assert!(model_resource_matrix_error_matches(&error, "unavailable"));
        assert_eq!(counts, (0, 0, 0));
        assert_eq!(handle_store_generation.len(), 0);
    }

    for (case, request, cancellation, expected) in [
        (
            "wrong-category",
            NativeModelResourceRequest::checked(
                NativeModelResourceRole::StyleModel,
                "checkpoints",
                vec!["style.safetensors".to_owned()],
            )?,
            CancellationToken::default(),
            "invalid",
        ),
        (
            "cancelled",
            NativeModelResourceRequest::checked(
                NativeModelResourceRole::StyleModel,
                "style_models",
                vec!["style.safetensors".to_owned()],
            )?,
            {
                let cancellation = CancellationToken::default();
                cancellation.cancel();
                cancellation
            },
            "cancelled",
        ),
    ] {
        let fixtures = Arc::new(BTreeMap::new());
        let (result, counts) = load_model_resource_for_matrix(
            exercise_execution_boundary,
            PromptId(Uuid::from_u128(0x40110)),
            attempt_id,
            NodeId(format!("resource-{case}")),
            cancellation,
            workspace_authority.authorize_workspace(workspace_bytes)?,
            handle_store.clone(),
            binding.clone(),
            backend.clone(),
            request,
            move |host| serve_model_resource_transport(host, fixtures),
        )?;
        let error = result.err().ok_or("negative recipe unexpectedly loaded")?;
        assert!(model_resource_matrix_error_matches(&error, expected));
        assert_eq!(counts, (0, 0, 0));
        assert_eq!(handle_store_generation.len(), 0);
    }
    Ok(())
}

fn task408_compile_workflow(backends: &[&str]) -> Result<Vec<u8>, Box<dyn Error>> {
    if backends.is_empty() {
        return Err("Task408 compile workflow requires at least one compile node".into());
    }
    let mut workflow: Value =
        serde_json::from_slice(include_bytes!("../fixtures/native_diffusion/workflow.json"))?;
    let nodes = workflow
        .get_mut("nodes")
        .and_then(Value::as_array_mut)
        .ok_or("native diffusion workflow nodes are missing")?;
    let loader = nodes
        .iter_mut()
        .find(|node| node.get("id").and_then(Value::as_str) == Some("1"))
        .ok_or("native diffusion workflow loader is missing")?;
    let model_links = loader
        .get_mut("outputs")
        .and_then(Value::as_array_mut)
        .and_then(|outputs| outputs.first_mut())
        .and_then(|output| output.get_mut("links"))
        .ok_or("native diffusion workflow model links are missing")?;
    *model_links = json!([10]);
    let sampler = nodes
        .iter_mut()
        .find(|node| node.get("id").and_then(Value::as_str) == Some("5"))
        .ok_or("native diffusion workflow sampler is missing")?;
    let sampler_widgets = sampler
        .get_mut("widgets_values")
        .and_then(Value::as_array_mut)
        .ok_or("native diffusion workflow sampler widgets are missing")?;
    *sampler_widgets
        .get_mut(1)
        .ok_or("native diffusion workflow sampler step widget is missing")? = json!(1);

    let compile_count = backends.len();
    for (index, backend) in backends.iter().enumerate() {
        let node_id = (8usize + index).to_string();
        let input_link_id = 10usize + index;
        let output_link_id = if index + 1 == compile_count {
            3usize
        } else {
            11usize + index
        };
        nodes.push(json!({
            "id": node_id,
            "type": "TorchCompileModel",
            "pos": [280 + index * 12, -280],
            "size": [240, 100],
            "inputs": [{"name": "model", "type": "MODEL", "link": input_link_id}],
            "outputs": [{"name": "model", "type": "MODEL", "links": [output_link_id]}],
            "properties": {"widget_input_names": ["backend"]},
            "widgets_values": [backend],
        }));
    }

    let links = workflow
        .get_mut("links")
        .and_then(Value::as_array_mut)
        .ok_or("native diffusion workflow links are missing")?;
    let sampler_model_link = links
        .iter_mut()
        .find(|link| {
            link.as_array()
                .and_then(|fields| fields.first())
                .and_then(Value::as_u64)
                == Some(3)
        })
        .ok_or("native diffusion workflow sampler model link is missing")?;
    let sampler_model_fields = sampler_model_link
        .as_array_mut()
        .ok_or("native diffusion workflow sampler model link is invalid")?;
    let last_compile_id = (7usize + compile_count).to_string();
    *sampler_model_fields
        .get_mut(1)
        .ok_or("native diffusion workflow sampler model source is missing")? =
        Value::String(last_compile_id);
    for index in 0..compile_count {
        let input_link_id = 10usize + index;
        let source_id = if index == 0 {
            "1".to_owned()
        } else {
            (7usize + index).to_string()
        };
        let compile_id = (8usize + index).to_string();
        links.push(json!([input_link_id, source_id, 0, compile_id, 0, "MODEL"]));
    }
    workflow["last_node_id"] = json!(7usize + compile_count);
    workflow["last_link_id"] = json!(9usize + compile_count);
    Ok(serde_json::to_vec(&workflow)?)
}

fn task408_compile_apg_workflow() -> Result<Vec<u8>, Box<dyn Error>> {
    let mut workflow: Value = serde_json::from_slice(&task408_compile_workflow(&["inductor"])?)?;
    let nodes = workflow
        .get_mut("nodes")
        .and_then(Value::as_array_mut)
        .ok_or("Task408 workflow nodes are missing")?;
    let compile = nodes
        .iter_mut()
        .find(|node| node.get("id").and_then(Value::as_str) == Some("8"))
        .ok_or("Task408 compile node is missing")?;
    *compile
        .get_mut("outputs")
        .and_then(Value::as_array_mut)
        .and_then(|outputs| outputs.first_mut())
        .and_then(|output| output.get_mut("links"))
        .ok_or("Task408 compile output links are missing")? = json!([20]);
    nodes.push(json!({
        "id": "9",
        "type": "APG",
        "pos": [520, -280],
        "size": [240, 120],
        "inputs": [{"name": "model", "type": "MODEL", "link": 20}],
        "outputs": [{"name": "model", "type": "MODEL", "links": [3]}],
        "properties": {"widget_input_names": ["eta", "norm_threshold", "momentum"]},
        "widgets_values": [1.0, 5.0, 0.0],
    }));
    let links = workflow
        .get_mut("links")
        .and_then(Value::as_array_mut)
        .ok_or("Task408 workflow links are missing")?;
    let sampler_model_link = links
        .iter_mut()
        .find(|link| {
            link.as_array()
                .and_then(|fields| fields.first())
                .and_then(Value::as_u64)
                == Some(3)
        })
        .and_then(Value::as_array_mut)
        .ok_or("Task408 sampler MODEL link is missing")?;
    *sampler_model_link
        .get_mut(1)
        .ok_or("Task408 sampler MODEL source is missing")? = json!("9");
    links.push(json!([20, "8", 0, "9", 0, "MODEL"]));
    workflow["last_node_id"] = json!(9);
    workflow["last_link_id"] = json!(20);
    Ok(serde_json::to_vec(&workflow)?)
}

fn task408_compile_handle_plan(
    mut descriptor: NativeNodeDescriptor,
    handle: NativeOpaqueHandle,
    prompt_id: PromptId,
) -> Result<CompiledPlan, Box<dyn Error>> {
    descriptor.output_node = true;
    let node_id = NodeId("task408-compile-handle".to_owned());
    let plan = CompiledPlan {
        prompt_id,
        client_id: None,
        prompt_number: None,
        extra_data: BTreeMap::new(),
        unknown: BTreeMap::new(),
        nodes: BTreeMap::from([(
            node_id.clone(),
            CompiledNode {
                id: node_id.clone(),
                class_type: "TorchCompileModel".to_owned(),
                descriptor,
                inputs: BTreeMap::from([
                    (
                        "model".to_owned(),
                        InputBinding::Literal {
                            value: NativeValue::Handle { value: handle },
                        },
                    ),
                    (
                        "backend".to_owned(),
                        InputBinding::Literal {
                            value: NativeValue::Primitive {
                                value: NativePrimitive::String("inductor".to_owned()),
                            },
                        },
                    ),
                ]),
                unknown: BTreeMap::new(),
            },
        )]),
        topological_order: vec![node_id.clone()],
        static_required_nodes: BTreeSet::from([node_id.clone()]),
        output_nodes: vec![node_id],
        provider_execution: None,
        persistence_unknown_fields: BTreeMap::new(),
    };
    plan.validate_integrity()?;
    Ok(plan)
}

fn task408_compile_custom_sampler_plan(
    mut plan: CompiledPlan,
    provider: Arc<dyn NativeDiffusionProvider>,
) -> Result<(CompiledPlan, NodeId), Box<dyn Error>> {
    plan.prompt_id = PromptId(Uuid::from_u128(0x408_00c));
    let registry = generated_native_node_registry_projection(Some(provider))?;
    let guider_descriptor = registry
        .descriptor("CFGGuider")
        .cloned()
        .ok_or("Task408 registry omitted CFGGuider")?;
    let custom_descriptor = registry
        .descriptor("SamplerCustomAdvanced")
        .cloned()
        .ok_or("Task408 registry omitted SamplerCustomAdvanced")?;
    let inputs_descriptor = task407_custom_sampler_inputs_fixture_descriptor_for_test()?;
    let inputs_id = NodeId("task408-custom-inputs".to_owned());
    let guider_id = NodeId("task408-cfg-guider".to_owned());
    let custom_id = NodeId("task408-custom-sampler".to_owned());
    plan.nodes.insert(
        inputs_id.clone(),
        CompiledNode {
            id: inputs_id.clone(),
            class_type: "Task407CustomSamplerInputsFixture".to_owned(),
            descriptor: inputs_descriptor,
            inputs: BTreeMap::new(),
            unknown: BTreeMap::new(),
        },
    );
    plan.nodes.insert(
        guider_id.clone(),
        CompiledNode {
            id: guider_id.clone(),
            class_type: "CFGGuider".to_owned(),
            descriptor: guider_descriptor,
            inputs: BTreeMap::from([
                (
                    "model".to_owned(),
                    InputBinding::Link {
                        source: NodeId("8".to_owned()),
                        output_index: 0,
                        lazy: false,
                        mode: NativePortCardinality::Scalar,
                    },
                ),
                (
                    "positive".to_owned(),
                    InputBinding::Link {
                        source: NodeId("2".to_owned()),
                        output_index: 0,
                        lazy: false,
                        mode: NativePortCardinality::Scalar,
                    },
                ),
                (
                    "negative".to_owned(),
                    InputBinding::Link {
                        source: NodeId("3".to_owned()),
                        output_index: 0,
                        lazy: false,
                        mode: NativePortCardinality::Scalar,
                    },
                ),
                (
                    "cfg".to_owned(),
                    InputBinding::Literal {
                        value: NativeValue::Primitive {
                            value: NativePrimitive::Number(5.5),
                        },
                    },
                ),
            ]),
            unknown: BTreeMap::new(),
        },
    );
    plan.nodes.insert(
        custom_id.clone(),
        CompiledNode {
            id: custom_id.clone(),
            class_type: "SamplerCustomAdvanced".to_owned(),
            descriptor: custom_descriptor,
            inputs: BTreeMap::from([
                (
                    "noise".to_owned(),
                    InputBinding::Link {
                        source: inputs_id.clone(),
                        output_index: 0,
                        lazy: false,
                        mode: NativePortCardinality::Scalar,
                    },
                ),
                (
                    "guider".to_owned(),
                    InputBinding::Link {
                        source: guider_id,
                        output_index: 0,
                        lazy: false,
                        mode: NativePortCardinality::Scalar,
                    },
                ),
                (
                    "sampler".to_owned(),
                    InputBinding::Link {
                        source: inputs_id.clone(),
                        output_index: 1,
                        lazy: false,
                        mode: NativePortCardinality::Scalar,
                    },
                ),
                (
                    "sigmas".to_owned(),
                    InputBinding::Link {
                        source: inputs_id,
                        output_index: 2,
                        lazy: false,
                        mode: NativePortCardinality::Scalar,
                    },
                ),
                (
                    "latent_image".to_owned(),
                    InputBinding::Link {
                        source: NodeId("4".to_owned()),
                        output_index: 0,
                        lazy: false,
                        mode: NativePortCardinality::Scalar,
                    },
                ),
            ]),
            unknown: BTreeMap::new(),
        },
    );
    let sampler_id = NodeId("5".to_owned());
    plan.nodes.remove(&sampler_id);
    plan.static_required_nodes.remove(&sampler_id);
    let decode_node = plan
        .nodes
        .get_mut(&NodeId("6".to_owned()))
        .ok_or("Task408 plan omitted VAEDecode")?;
    let samples_input = decode_node
        .descriptor
        .inputs
        .iter()
        .find(|input| input.name == "samples")
        .ok_or("Task408 VAEDecode descriptor omitted samples")?;
    let samples_lazy = samples_input.lazy;
    let samples_cardinality = samples_input.cardinality;
    decode_node.inputs.insert(
        "samples".to_owned(),
        InputBinding::Link {
            source: custom_id.clone(),
            output_index: 0,
            lazy: samples_lazy,
            mode: samples_cardinality,
        },
    );
    let mut incoming = plan
        .nodes
        .keys()
        .map(|node_id| (node_id.clone(), 0_usize))
        .collect::<BTreeMap<_, _>>();
    let mut outgoing = BTreeMap::<NodeId, BTreeSet<NodeId>>::new();
    for node in plan.nodes.values() {
        let dependencies = node
            .inputs
            .values()
            .filter_map(|input| match input {
                InputBinding::Link { source, .. } => Some(source),
                InputBinding::Literal { .. } => None,
            })
            .collect::<BTreeSet<_>>();
        incoming.insert(node.id.clone(), dependencies.len());
        for dependency in dependencies {
            outgoing
                .entry(dependency.clone())
                .or_default()
                .insert(node.id.clone());
        }
    }
    let mut ready = incoming
        .iter()
        .filter(|(_, count)| **count == 0)
        .map(|(node_id, _)| node_id.clone())
        .collect::<BTreeSet<_>>();
    let mut topological_order = Vec::with_capacity(plan.nodes.len());
    while let Some(node_id) = ready.pop_first() {
        topological_order.push(node_id.clone());
        if let Some(dependents) = outgoing.get(&node_id) {
            for dependent in dependents {
                let count = incoming
                    .get_mut(dependent)
                    .ok_or("Task408 topological dependency disappeared")?;
                *count = count
                    .checked_sub(1)
                    .ok_or("Task408 topological dependency underflowed")?;
                if *count == 0 {
                    ready.insert(dependent.clone());
                }
            }
        }
    }
    if topological_order.len() != plan.nodes.len() {
        return Err("Task408 custom sampler plan contains a cycle".into());
    }
    plan.topological_order = topological_order;
    let mut required = BTreeSet::new();
    let mut pending = plan.output_nodes.clone();
    while let Some(node_id) = pending.pop() {
        if !required.insert(node_id.clone()) {
            continue;
        }
        if let Some(node) = plan.nodes.get(&node_id) {
            pending.extend(node.inputs.values().filter_map(|input| match input {
                InputBinding::Link {
                    source,
                    lazy: false,
                    ..
                } => Some(source.clone()),
                InputBinding::Literal { .. } | InputBinding::Link { lazy: true, .. } => None,
            }));
        }
    }
    plan.static_required_nodes = required;
    plan.validate_integrity()
        .map_err(|error| format!("Task408 custom sampler plan integrity failed: {error:?}"))?;
    Ok((plan, custom_id))
}

#[test]
fn task408_compile_custom_sampler_plan_is_integral() -> Result<(), Box<dyn Error>> {
    let provider = Arc::new(NativeDiffusionFixture::checked_in());
    let workflow = task408_compile_workflow(&["inductor"])?;
    let plan = compile_native_diffusion_workflow(&workflow, &BTreeSet::new(), provider.clone())?;
    let provider_interface: Arc<dyn NativeDiffusionProvider> = provider;
    task408_compile_custom_sampler_plan(plan, provider_interface)?;
    Ok(())
}

#[test]
fn task594_compile_node_runtime_presentation_preserves_source_flags() -> Result<(), Box<dyn Error>>
{
    let registry = generated_native_node_registry_projection(Some(Arc::new(
        NativeDiffusionFixture::checked_in(),
    )))?;
    let presentation = registry
        .presentation("TorchCompileModel")
        .ok_or("compile-node runtime presentation missing")?;
    let source = built_in_source_schema("TorchCompileModel")?;
    assert!(source.presentation.is_experimental);
    assert_eq!(
        presentation.is_experimental,
        source.presentation.is_experimental
    );
    assert_eq!(
        presentation.is_deprecated,
        source.presentation.is_deprecated
    );
    let descriptor = registry
        .descriptor("TorchCompileModel")
        .ok_or("compile-node runtime descriptor missing")?;
    descriptor.validate_exact_schema_v2()?;
    Ok(())
}

#[test]
fn task594_compile_node_reconstructs_from_workflow_and_rejects_previous_store_handles()
-> Result<(), Box<dyn Error>> {
    let provider = Arc::new(NativeDiffusionFixture::checked_in());
    let workflow = task408_compile_workflow(&["inductor"])?;
    let persisted: Value = serde_json::from_slice(&workflow)?;
    let restored = serde_json::to_vec(&persisted)?;
    let mut plan =
        compile_native_diffusion_workflow(&restored, &BTreeSet::new(), provider.clone())?;
    let compile_node_id = NodeId("8".to_owned());
    plan.output_nodes = vec![compile_node_id.clone()];
    plan.static_required_nodes = BTreeSet::from([NodeId("1".to_owned()), compile_node_id.clone()]);
    plan.nodes
        .retain(|node_id, _| plan.static_required_nodes.contains(node_id));
    plan.topological_order
        .retain(|node_id| plan.static_required_nodes.contains(node_id));
    // Observe the compiled handle directly so recovery does not require a sampler invocation.
    plan.nodes
        .get_mut(&compile_node_id)
        .ok_or("compile descriptor missing")?
        .descriptor
        .output_node = true;
    plan.validate_integrity()?;
    let workspace_bytes = 2 * 1024 * 1024 * 1024;
    let (backend, authority) = CpuWorkspaceAuthority::create_backend(workspace_bytes)?;
    let backend = Arc::new(backend);
    let make_executor = || {
        NativeImageExecutor::new_with_diffusion_provider(
            ProfileId(Uuid::from_u128(0x594_001)),
            BTreeMap::new(),
            true,
            backend.clone(),
            provider.clone(),
        )
    };
    let executor = make_executor()?;
    let first = executor.execute_blocking(
        &plan,
        AttemptId(Uuid::from_u128(0x594_002)),
        CancellationToken::default(),
        0,
        authority.authorize_workspace(workspace_bytes)?,
    )?;
    assert_eq!(
        first.report.state,
        AttemptState::Succeeded,
        "{:?}",
        first.report.error
    );
    let previous_handle = match first
        .report
        .outputs
        .get(&compile_node_id)
        .and_then(|outputs| outputs.first())
    {
        Some(NativeValue::Handle { value }) => value.clone(),
        _ => return Err("compile-only workflow did not publish its MODEL".into()),
    };
    let descriptor = plan
        .nodes
        .get(&compile_node_id)
        .ok_or("compile descriptor missing")?
        .descriptor
        .clone();
    drop(executor);
    let executor = make_executor()?;
    let stale_plan = task408_compile_handle_plan(
        descriptor,
        previous_handle.clone(),
        PromptId(Uuid::from_u128(0x594_003)),
    )?;
    let stale = executor.execute_blocking(
        &stale_plan,
        AttemptId(Uuid::from_u128(0x594_004)),
        CancellationToken::default(),
        0,
        authority.authorize_workspace(workspace_bytes)?,
    )?;
    assert_eq!(stale.report.state, AttemptState::Failed);
    assert!(stale.report.outputs.is_empty());
    assert!(stale.report.ui_outputs.is_empty());
    assert!(stale.output_proposals.is_empty());
    let recovered = executor.execute_blocking(
        &plan,
        AttemptId(Uuid::from_u128(0x594_005)),
        CancellationToken::default(),
        0,
        authority.authorize_workspace(workspace_bytes)?,
    )?;
    assert_eq!(
        recovered.report.state,
        AttemptState::Succeeded,
        "{:?}",
        recovered.report.error
    );
    let recovered_handle = match recovered
        .report
        .outputs
        .get(&compile_node_id)
        .and_then(|outputs| outputs.first())
    {
        Some(NativeValue::Handle { value }) => value,
        _ => return Err("reconstructed workflow did not publish its MODEL".into()),
    };
    assert_ne!(
        recovered_handle.store_identity(),
        previous_handle.store_identity()
    );
    assert_eq!(
        recovered_handle.digest_sha256(),
        previous_handle.digest_sha256()
    );
    assert_eq!(
        recovered.report.ui_outputs.get(&compile_node_id),
        first.report.ui_outputs.get(&compile_node_id)
    );
    Ok(())
}

#[test]
fn task408_torch_compile_model_production_cache_and_atomic_failures() -> Result<(), Box<dyn Error>>
{
    let provider = Arc::new(NativeDiffusionFixture::checked_in());
    let workflow = task408_compile_workflow(&["inductor"])?;
    let plan = compile_native_diffusion_workflow(&workflow, &BTreeSet::new(), provider.clone())?;
    let compile_node_id = NodeId("8".to_owned());
    let workspace_bytes = 2 * 1024 * 1024 * 1024;
    let (backend, workspace_authority) = CpuWorkspaceAuthority::create_backend(workspace_bytes)?;
    let executor = NativeImageExecutor::new_with_diffusion_provider(
        ProfileId(Uuid::from_u128(0x408_001)),
        BTreeMap::new(),
        true,
        Arc::new(backend),
        provider.clone(),
    )?;

    let first = executor.execute_blocking(
        &plan,
        AttemptId(Uuid::from_u128(0x408_002)),
        CancellationToken::default(),
        0,
        workspace_authority.authorize_workspace(workspace_bytes)?,
    )?;
    assert_eq!(first.report.state, AttemptState::Succeeded);
    let first_ui = first
        .report
        .ui_outputs
        .get(&compile_node_id)
        .ok_or("TorchCompileModel did not publish compile evidence")?;
    assert_eq!(
        first_ui.get("backend").and_then(Value::as_str),
        Some("inductor")
    );
    let policy_sha256 = first_ui
        .get("compile_policy_sha256")
        .and_then(Value::as_str)
        .ok_or("TorchCompileModel omitted policy identity")?;
    assert_eq!(policy_sha256.len(), 64);
    assert_ne!(
        first_ui.get("source_model_sha256"),
        first_ui.get("compiled_model_sha256")
    );
    let sampler_ui = first
        .report
        .ui_outputs
        .get(&NodeId("5".to_owned()))
        .ok_or("KSampler omitted compiled-wrapper invocation evidence")?;
    assert_eq!(
        sampler_ui
            .get("compiled_model_policy_sha256")
            .and_then(Value::as_str),
        Some(policy_sha256)
    );
    assert!(
        sampler_ui
            .get("compiled_model_invocations")
            .and_then(Value::as_u64)
            .is_some_and(|invocations| invocations > 0)
    );
    let compiled_handle = match first
        .report
        .outputs
        .get(&compile_node_id)
        .and_then(|outputs| outputs.first())
    {
        Some(NativeValue::Handle { value }) => value.clone(),
        _ => return Err("TorchCompileModel did not publish a MODEL handle".into()),
    };

    let cached = executor.execute_blocking(
        &plan,
        AttemptId(Uuid::from_u128(0x408_003)),
        CancellationToken::default(),
        0,
        workspace_authority.authorize_workspace(workspace_bytes)?,
    )?;
    assert_eq!(cached.report.state, AttemptState::Succeeded);
    assert!(cached.report.cache_hits > 0);
    assert_eq!(
        cached.report.ui_outputs.get(&compile_node_id),
        Some(first_ui)
    );

    let apg_workflow = task408_compile_apg_workflow()?;
    let apg_plan =
        compile_native_diffusion_workflow(&apg_workflow, &BTreeSet::new(), provider.clone())?;
    let apg = executor.execute_blocking(
        &apg_plan,
        AttemptId(Uuid::from_u128(0x408_00a)),
        CancellationToken::default(),
        0,
        workspace_authority.authorize_workspace(workspace_bytes)?,
    )?;
    assert_eq!(
        apg.report.state,
        AttemptState::Succeeded,
        "compile→APG→KSampler failed: {:?}",
        apg.report.error
    );
    let apg_sampler_ui = apg
        .report
        .ui_outputs
        .get(&NodeId("5".to_owned()))
        .ok_or("compile→APG→KSampler omitted sampler evidence")?;
    assert!(
        apg_sampler_ui
            .get("compiled_model_invocations")
            .and_then(Value::as_u64)
            .is_some_and(|invocations| invocations > 0)
    );
    assert_eq!(
        apg_sampler_ui
            .get("guidance_modifier_count")
            .and_then(Value::as_u64),
        Some(1)
    );

    let custom_source = task408_compile_workflow(&["inductor"])?;
    let custom_base =
        compile_native_diffusion_workflow(&custom_source, &BTreeSet::new(), provider.clone())?;
    let provider_interface: Arc<dyn NativeDiffusionProvider> = provider.clone();
    let (custom_plan, custom_id) =
        task408_compile_custom_sampler_plan(custom_base, provider_interface)?;
    let custom = executor.execute_blocking(
        &custom_plan,
        AttemptId(Uuid::from_u128(0x408_00b)),
        CancellationToken::default(),
        0,
        workspace_authority.authorize_workspace(workspace_bytes)?,
    )?;
    assert_eq!(
        custom.report.state,
        AttemptState::Succeeded,
        "compile→CFGGuider→SamplerCustomAdvanced failed: {:?}",
        custom.report.error
    );
    let custom_sampler_ui = custom
        .report
        .ui_outputs
        .get(&custom_id)
        .ok_or("compiled custom sampler omitted invocation evidence")?;
    assert_eq!(
        custom_sampler_ui.get("guider_kind").and_then(Value::as_str),
        Some("cfg")
    );
    assert!(
        custom_sampler_ui
            .get("compiled_model_invocations")
            .and_then(Value::as_u64)
            .is_some_and(|invocations| invocations > 0)
    );

    let invalid_workflow = task408_compile_workflow(&["python"])?;
    assert!(
        compile_native_diffusion_workflow(&invalid_workflow, &BTreeSet::new(), provider.clone(),)
            .is_err()
    );

    let cudagraph_workflow = task408_compile_workflow(&["cudagraphs"])?;
    let cudagraph_plan =
        compile_native_diffusion_workflow(&cudagraph_workflow, &BTreeSet::new(), provider.clone())?;
    let cudagraph = executor.execute_blocking(
        &cudagraph_plan,
        AttemptId(Uuid::from_u128(0x408_004)),
        CancellationToken::default(),
        0,
        workspace_authority.authorize_workspace(workspace_bytes)?,
    )?;
    assert_eq!(cudagraph.report.state, AttemptState::Failed);
    assert!(cudagraph.report.outputs.is_empty());
    assert!(cudagraph.report.ui_outputs.is_empty());
    assert!(cudagraph.output_proposals.is_empty());
    let cudagraph_error = cudagraph
        .report
        .error
        .as_deref()
        .ok_or("cudagraph rejection omitted its diagnostic")?;
    assert!(
        cudagraph_error.contains("native_model_compile_failed"),
        "unexpected cudagraph rejection: {cudagraph_error}"
    );

    let stale_handle = NativeOpaqueHandle::new(
        compiled_handle.handle_type().clone(),
        compiled_handle.store_identity(),
        compiled_handle.identifier(),
        compiled_handle
            .generation()
            .checked_add(1)
            .ok_or("compiled handle generation overflow")?,
        compiled_handle.digest_sha256().map(str::to_owned),
    )?;
    let compile_descriptor = plan
        .nodes
        .get(&compile_node_id)
        .map(|node| node.descriptor.clone())
        .ok_or("compiled TorchCompileModel descriptor is missing")?;
    let stale_plan = task408_compile_handle_plan(
        compile_descriptor,
        stale_handle,
        PromptId(Uuid::from_u128(0x408_005)),
    )?;
    let stale = executor.execute_blocking(
        &stale_plan,
        AttemptId(Uuid::from_u128(0x408_006)),
        CancellationToken::default(),
        0,
        workspace_authority.authorize_workspace(workspace_bytes)?,
    )?;
    assert_eq!(stale.report.state, AttemptState::Failed);
    assert!(stale.report.outputs.is_empty());
    assert!(stale.report.ui_outputs.is_empty());
    assert!(stale.output_proposals.is_empty());

    let replacement_workflow = task408_compile_workflow(&["inductor", "inductor"])?;
    let replacement_plan =
        compile_native_diffusion_workflow(&replacement_workflow, &BTreeSet::new(), provider)?;
    let replacement = executor.execute_blocking(
        &replacement_plan,
        AttemptId(Uuid::from_u128(0x408_007)),
        CancellationToken::default(),
        0,
        workspace_authority.authorize_workspace(workspace_bytes)?,
    )?;
    assert_eq!(
        replacement.report.state,
        AttemptState::Succeeded,
        "sequential compile replacement failed: {:?}",
        replacement.report.error
    );
    let replacement_sampler_ui = replacement
        .report
        .ui_outputs
        .get(&NodeId("5".to_owned()))
        .ok_or("replacement KSampler omitted compiled-wrapper evidence")?;
    assert!(
        replacement_sampler_ui
            .get("compiled_model_invocations")
            .and_then(Value::as_u64)
            .is_some_and(|invocations| invocations > 0)
    );

    let cancellation = CancellationToken::default();
    cancellation.cancel();
    assert!(
        executor
            .execute_blocking(
                &plan,
                AttemptId(Uuid::from_u128(0x408_008)),
                cancellation,
                0,
                workspace_authority.authorize_workspace(workspace_bytes)?,
            )
            .is_err()
    );
    Ok(())
}

fn task410_audio_plan(
    prompt_id: PromptId,
    sample_rate: i64,
) -> Result<CompiledPlan, Box<dyn Error>> {
    let node_id = NodeId("task410-audio".to_owned());
    let descriptor = task410_audio_fixture_descriptor_for_test()?;
    let plan = CompiledPlan {
        prompt_id,
        client_id: None,
        prompt_number: None,
        extra_data: BTreeMap::new(),
        unknown: BTreeMap::new(),
        nodes: BTreeMap::from([(
            node_id.clone(),
            CompiledNode {
                id: node_id.clone(),
                class_type: descriptor.class_type.clone(),
                descriptor,
                inputs: BTreeMap::from([(
                    "sample_rate".to_owned(),
                    InputBinding::Literal {
                        value: NativeValue::Primitive {
                            value: NativePrimitive::Integer(sample_rate),
                        },
                    },
                )]),
                unknown: BTreeMap::new(),
            },
        )]),
        topological_order: vec![node_id.clone()],
        static_required_nodes: BTreeSet::from([node_id.clone()]),
        output_nodes: vec![node_id],
        provider_execution: None,
        persistence_unknown_fields: BTreeMap::new(),
    };
    plan.validate_integrity()?;
    Ok(plan)
}

#[test]
fn task410_zero_sample_audio_is_exact_recoverable_and_atomic() -> Result<(), Box<dyn Error>> {
    fn audio_tensor(
        backend: &CpuBackend,
        context: &ExecutionContext<'_>,
        shape: &[u64],
        values: &[f32],
    ) -> Result<Tensor, Box<dyn Error>> {
        Ok(tensor_from_f32_with_context_exact_native(
            backend,
            shape,
            values,
            DType::F32,
            backend.device(),
            context,
        )?)
    }

    let (backend, authority) = CpuWorkspaceAuthority::create_backend(1024 * 1024)?;
    let cancellation = CancellationToken::default();
    let context = backend.execution_context(
        StreamId::DEFAULT,
        authority.authorize_workspace(1024 * 1024)?,
        &cancellation,
    );
    let empty = NativeAudioPayload::checked(audio_tensor(&backend, &context, &[1, 1, 0], &[])?, 1)?;
    assert_eq!(empty.waveform().descriptor().shape(), [1, 1, 0]);
    assert_eq!(empty.waveform().contiguous_bytes()?.len(), 0);

    let one_second = audio_tensor(&backend, &context, &[1, 1, 8], &[0.0; 8])?;
    let requested_start = 16_u64;
    let clamped_start = requested_start.min(one_second.descriptor().shape()[2]);
    let beyond_duration = one_second.narrow_read_only(2, i64::try_from(clamped_start)?, 0)?;
    let sliced = NativeAudioPayload::checked(beyond_duration, 8)?;
    assert_eq!(sliced.waveform().descriptor().shape(), [1, 1, 0]);
    assert_eq!(sliced.waveform().contiguous_bytes()?.len(), 0);

    let maximum_rate =
        NativeAudioPayload::checked(audio_tensor(&backend, &context, &[1, 1, 0], &[])?, 384_000)?;
    let stereo =
        NativeAudioPayload::checked(audio_tensor(&backend, &context, &[1, 2, 0], &[])?, 192_000)?;
    assert_ne!(
        empty.semantic_digest_sha256(),
        maximum_rate.semantic_digest_sha256()
    );
    assert_ne!(
        empty.semantic_digest_sha256(),
        stereo.semantic_digest_sha256()
    );
    assert_eq!(
        empty.resident_parts()?.resident_bytes()?,
        empty.resident_bytes()
    );
    assert_eq!(
        stereo.resident_parts()?.resident_bytes()?,
        stereo.resident_bytes()
    );
    assert!(audio_tensor(&backend, &context, &[1, 1, 1], &[]).is_err());

    let audio_type = NativeHandleType::new(NativeHandleKind::Audio, "AUDIO")?;
    let attempt_id = AttemptId(Uuid::from_u128(0x4100));
    let generation = NativeHandleStoreGeneration::with_capacities(8, 1024 * 1024)?;
    let store = generation.handle_store_for_attempt(attempt_id);
    let handle = store.publish(
        NativeStoredPayload::Audio(Arc::new(empty.clone())),
        &cancellation,
    )?;
    let resolved = store.resolve(&handle, &audio_type, &cancellation)?;
    let NativeStoredPayload::Audio(resolved_audio) = &*resolved else {
        return Err("AUDIO handle resolved to a different payload kind".into());
    };
    assert_eq!(resolved_audio.waveform().descriptor().shape(), [1, 1, 0]);
    assert_eq!(resolved_audio.sample_rate(), 1);

    let list = NativeValue::List {
        values: vec![NativeValue::Handle {
            value: handle.clone(),
        }],
    };
    list.validate()?;
    let persisted_list: NativeValue = serde_json::from_slice(&serde_json::to_vec(&list)?)?;
    assert_eq!(persisted_list, list);

    let evidence =
        PersistedNativeAudioEvidence::checked(NodeId("task410-audio".to_owned()), &empty)?;
    let persisted_evidence: PersistedNativeAudioEvidence =
        serde_json::from_slice(&serde_json::to_vec(&evidence)?)?;
    persisted_evidence.validate()?;
    assert_eq!(persisted_evidence, evidence);
    let persisted_transport =
        ProviderTransportResponse::from_bytes(&persisted_evidence.transport_bytes)?;
    assert_eq!(persisted_transport.ports().len(), 2);
    assert_eq!(persisted_transport.ports()[0].values().len(), 1);
    assert_eq!(persisted_transport.ports()[1].values().len(), 1);

    let executor_workspace_bytes = 1024 * 1024;
    let (executor_backend, executor_authority) =
        CpuWorkspaceAuthority::create_backend(executor_workspace_bytes)?;
    let executor = NativeImageExecutor::new_with_generated_registry(
        ProfileId(Uuid::from_u128(0x4102)),
        BTreeMap::new(),
        true,
        Arc::new(executor_backend),
    )?;
    let plan = task410_audio_plan(PromptId(Uuid::from_u128(0x4103)), 1)?;
    let first_attempt = AttemptId(Uuid::from_u128(0x4104));
    let first = executor.execute_blocking(
        &plan,
        first_attempt,
        CancellationToken::default(),
        0,
        executor_authority.authorize_workspace(executor_workspace_bytes)?,
    )?;
    assert_eq!(first.report.state, AttemptState::Succeeded);
    assert_eq!(first.report.cache_hits, 0);
    let second = executor.execute_blocking(
        &plan,
        AttemptId(Uuid::from_u128(0x4105)),
        CancellationToken::default(),
        0,
        executor_authority.authorize_workspace(executor_workspace_bytes)?,
    )?;
    assert_eq!(second.report.state, AttemptState::Succeeded);
    assert_eq!(second.report.cache_hits, 1);
    let cached_outputs = second
        .report
        .outputs
        .get(&NodeId("task410-audio".to_owned()))
        .ok_or("Task410 cache omitted AUDIO outputs")?;
    let [
        NativeValue::Handle {
            value: cached_audio,
        },
        NativeValue::List { values },
    ] = cached_outputs.as_slice()
    else {
        return Err("Task410 cache changed AUDIO/list output types".into());
    };
    let [
        NativeValue::Handle {
            value: cached_list_audio,
        },
    ] = values.as_slice()
    else {
        return Err("Task410 cache changed AUDIO list cardinality".into());
    };
    assert_eq!(cached_audio, cached_list_audio);
    let cached_store = executor
        .handle_store_generation_for_test()
        .handle_store_for_attempt(first_attempt);
    let cached = cached_store.resolve(cached_audio, &audio_type, &cancellation)?;
    let NativeStoredPayload::Audio(cached) = cached.as_ref() else {
        return Err("Task410 cache changed AUDIO payload kind".into());
    };
    assert_eq!(cached.sample_rate(), 1);
    assert_eq!(cached.waveform().descriptor().shape(), [1, 1, 0]);

    let restarted_generation = generation.fresh_generation()?;
    let restarted_store = restarted_generation.handle_store_for_attempt(attempt_id);
    assert!(matches!(
        restarted_store.resolve(&handle, &audio_type, &cancellation),
        Err(NativeHandleStoreError::WrongGeneration)
    ));

    let oom_generation = NativeHandleStoreGeneration::with_capacities(1, 1)?;
    let oom_store = oom_generation.handle_store_for_attempt(AttemptId(Uuid::from_u128(0x4101)));
    assert!(matches!(
        oom_store.publish(
            NativeStoredPayload::Audio(Arc::new(maximum_rate)),
            &cancellation,
        ),
        Err(NativeHandleStoreError::Rejected(message)) if message.contains("capacity")
    ));
    assert!(oom_generation.is_empty());

    let cancelled = CancellationToken::default();
    cancelled.cancel();
    let before = restarted_generation.len();
    assert!(matches!(
        restarted_store.publish(NativeStoredPayload::Audio(Arc::new(stereo)), &cancelled,),
        Err(NativeHandleStoreError::Cancelled)
    ));
    assert_eq!(restarted_generation.len(), before);
    Ok(())
}

#[test]
fn task595_attention_clip_executes_reconstructs_and_rejects_stale_handles()
-> Result<(), Box<dyn Error>> {
    let memory_limit = 128 * 1024 * 1024;
    let (backend, authority) = CpuWorkspaceAuthority::create_backend(memory_limit)?;
    let backend = Arc::new(backend);
    let cancellation = CancellationToken::default();
    let execution = backend.execution_context(
        StreamId::DEFAULT,
        authority.authorize_workspace(memory_limit)?,
        &cancellation,
    );
    let resource = sim_model::clip::native_clip_transform_fixture(&backend, &execution)?;
    let payload = NativeStoredPayload::Model(Arc::new(NativeStoredModelPayload::model_resource(
        Arc::new(NativeModelPayload::native_clip(Arc::new(resource))?),
    )?));
    let input_digest = payload.digest_sha256();
    let generation = NativeHandleStoreGeneration::with_capacities(16, 64 * 1024 * 1024)?;
    let attempt = AttemptId(Uuid::from_u128(0x59501));
    let store = generation.handle_store_for_attempt(attempt);
    let handle = store.publish(payload.clone(), &cancellation)?;
    let registry = generated_native_node_registry_projection(None)?;
    let node = registry
        .node("CLIPAttentionMultiply")
        .ok_or("attention node missing")?;
    let make_context = |store: Arc<dyn sim_nodes::NativeHandleStore>,
                        cancellation: CancellationToken|
     -> Result<sim_nodes::NativeNodeContext, Box<dyn Error>> {
        let scratch = authority.authorize_workspace(memory_limit)?;
        let node_id = NodeId("attention".to_owned());
        let identity = sim_nodes::NativeNodeServiceIdentity::checked(
            Uuid::from_u128(0x59502),
            attempt,
            node_id.clone(),
        )?;
        let compute = sim_nodes::NativeNodeComputeSession::checked(
            identity,
            backend.clone(),
            StreamId::DEFAULT,
            &scratch,
        )?;
        Ok(sim_nodes::NativeNodeContext::new_with_services(
            PromptId(Uuid::from_u128(0x59503)),
            attempt,
            node_id,
            cancellation,
            scratch,
            store,
            sim_nodes::NativeNodeServices::checked(None, None, Some(compute))?,
        )?)
    };
    let inputs = |handle: NativeOpaqueHandle, scale: f64| {
        let mut inputs =
            BTreeMap::from([("clip".to_owned(), NativeValue::Handle { value: handle })]);
        for name in ["q", "k", "v", "out"] {
            inputs.insert(
                name.to_owned(),
                NativeValue::Primitive {
                    value: NativePrimitive::Number(scale),
                },
            );
        }
        inputs
    };
    let first_inputs = inputs(handle.clone(), 2.0);
    let context = make_context(store.clone(), cancellation.clone())?;
    assert!(
        node.demanded_lazy_inputs(&context, &first_inputs)?
            .is_empty()
    );
    let dependencies = node.cache_dependencies(&context, &first_inputs)?;
    assert_eq!(
        dependencies.artifact_digests.get("attention-stored-model"),
        Some(&input_digest)
    );
    let result = smol::block_on(node.execute(context, first_inputs.clone()))?;
    let NativeNodeOutcome::Values {
        outputs,
        ui,
        effects,
    } = result
    else {
        return Err("attention values absent".into());
    };
    assert!(ui.is_none() && effects.is_empty());
    let Some(NativeValue::Handle { value: output }) = outputs.first() else {
        return Err("attention handle absent".into());
    };
    assert_ne!(output.digest_sha256(), handle.digest_sha256());
    let resolved = store.resolve(output, output.handle_type(), &cancellation)?;
    let NativeStoredPayload::Model(transformed) = resolved.as_ref() else {
        return Err("attention model absent".into());
    };
    let component = transformed
        .model_payload()
        .native_clip_resource()
        .and_then(|resource| resource.components().first())
        .ok_or("attention component absent")?;
    assert_eq!(
        component
            .patch_graph()
            .semantic_operations()
            .iter()
            .filter(|operation| operation.identifier.starts_with("scale-matching:"))
            .count(),
        8
    );
    assert_eq!(
        store
            .resolve(&handle, handle.handle_type(), &cancellation)?
            .as_ref()
            .digest_sha256(),
        input_digest
    );
    let persisted_parameters = serde_json::to_vec(&first_inputs)?;
    let recovered_inputs: BTreeMap<String, NativeValue> =
        serde_json::from_slice(&persisted_parameters)?;
    let recovered_generation = generation.fresh_generation()?;
    let recovered_store = recovered_generation.handle_store_for_attempt(attempt);
    let error = smol::block_on(node.execute(
        make_context(recovered_store.clone(), cancellation.clone())?,
        recovered_inputs,
    ))
    .expect_err("previous generation handles must fail");
    assert_eq!(error.kind, NativeNodeFailureKind::Failure);
    assert!(recovered_generation.is_empty());
    let fresh_handle = recovered_store.publish(payload, &cancellation)?;
    let reconstructed = smol::block_on(node.execute(
        make_context(recovered_store.clone(), cancellation.clone())?,
        inputs(fresh_handle, 2.0),
    ))?;
    let NativeNodeOutcome::Values {
        outputs: recovered, ..
    } = reconstructed
    else {
        return Err("recovered values absent".into());
    };
    let Some(NativeValue::Handle { value: recovered }) = recovered.first() else {
        return Err("recovered handle absent".into());
    };
    assert_eq!(recovered.digest_sha256(), output.digest_sha256());
    assert_ne!(recovered.store_identity(), output.store_identity());
    let before = generation.len();
    let cancelled = CancellationToken::default();
    cancelled.cancel();
    let error = smol::block_on(node.execute(
        make_context(store.clone(), cancelled)?,
        first_inputs.clone(),
    ))
    .expect_err("cancelled attention must fail");
    assert_eq!(error.kind, NativeNodeFailureKind::Interrupted);
    assert_eq!(generation.len(), before);
    store.revoke(&handle, &cancellation)?;
    assert!(
        smol::block_on(node.execute(make_context(store, cancellation)?, first_inputs)).is_err()
    );
    Ok(())
}

#[test]
fn task606_sdpose_face_nodes_match_source_and_recover_without_partial_publication()
-> Result<(), Box<dyn Error>> {
    use sim_media::{
        NativePoseFrame, NativePoseKeypoint, NativePoseKeypointPayload, NativePosePerson,
    };
    let fixture: Value = serde_json::from_str(include_str!(
        "../fixtures/nodes/image-detection-comfy-node-0607/fixture.json"
    ))?;
    let cases = fixture["face_reference"]["cases"]
        .as_array()
        .ok_or("missing face cases")?;
    assert_eq!(cases.len(), 48);
    let registry = generated_native_node_registry_projection(None)?;
    let node = registry
        .node("SDPoseFaceBBoxes")
        .ok_or("missing face node")?;
    let (_, authority) = CpuWorkspaceAuthority::create_backend(16 * 1024 * 1024)?;
    let attempt = AttemptId(Uuid::from_u128(0x60601));
    let generation = NativeHandleStoreGeneration::with_capacities(128, 16 * 1024 * 1024)?;
    let store = generation.handle_store_for_attempt(attempt);
    let cancellation = CancellationToken::default();
    let context = |store: Arc<dyn sim_nodes::NativeHandleStore>,
                   cancellation: CancellationToken|
     -> Result<sim_nodes::NativeNodeContext, Box<dyn Error>> {
        Ok(sim_nodes::NativeNodeContext::new(
            PromptId(Uuid::from_u128(0x60602)),
            attempt,
            NodeId("face".to_owned()),
            cancellation,
            authority.authorize_workspace(16 * 1024 * 1024)?,
            store,
        )?)
    };
    let mut reviewed = Vec::new();
    for case in cases {
        let mut frames = Vec::new();
        for frame in case["frames"].as_array().ok_or("frames absent")? {
            let mut people = Vec::new();
            for person in frame["people"].as_array().ok_or("people absent")? {
                let flat = person["face_keypoints_2d"]
                    .as_array()
                    .ok_or("face absent")?;
                let face = flat
                    .chunks_exact(3)
                    .map(|values| {
                        NativePoseKeypoint::checked(
                            values[0].as_f64().ok_or("x absent")?,
                            values[1].as_f64().ok_or("y absent")?,
                            values[2].as_f64().ok_or("score absent")?,
                        )
                        .map_err(Into::into)
                    })
                    .collect::<Result<Vec<_>, Box<dyn Error>>>()?;
                let point = NativePoseKeypoint::checked(-1.0, -1.0, 0.0)?;
                people.push(NativePosePerson::checked(
                    vec![point; 18],
                    vec![point; 6],
                    face,
                    vec![point; 21],
                    vec![point; 21],
                )?);
            }
            frames.push(NativePoseFrame::checked(
                u32::try_from(frame["canvas_width"].as_u64().ok_or("width absent")?)?,
                u32::try_from(frame["canvas_height"].as_u64().ok_or("height absent")?)?,
                people,
            )?);
        }
        let payload = NativeStoredPayload::PoseKeypoint(Arc::new(
            NativePoseKeypointPayload::checked(frames)?,
        ));
        let digest = payload.digest_sha256();
        let handle = store.publish(payload.clone(), &cancellation)?;
        let inputs = BTreeMap::from([
            (
                "keypoints".to_owned(),
                NativeValue::Handle {
                    value: handle.clone(),
                },
            ),
            (
                "scale".to_owned(),
                NativeValue::Primitive {
                    value: NativePrimitive::Number(case["scale"].as_f64().ok_or("scale absent")?),
                },
            ),
            (
                "force_square".to_owned(),
                NativeValue::Primitive {
                    value: NativePrimitive::Boolean(
                        case["force_square"].as_bool().ok_or("square absent")?,
                    ),
                },
            ),
        ]);
        let invocation = context(store.clone(), cancellation.clone())?;
        assert!(node.demanded_lazy_inputs(&invocation, &inputs)?.is_empty());
        assert_eq!(
            node.cache_dependencies(&invocation, &inputs)?
                .artifact_digests
                .get("keypoints"),
            Some(&digest)
        );
        let NativeNodeOutcome::Values {
            outputs,
            effects,
            ui,
        } = smol::block_on(node.execute(invocation, inputs.clone()))?
        else {
            return Err("face output absent".into());
        };
        assert!(effects.is_empty() && ui.is_none());
        let Some(NativeValue::Handle { value: output }) = outputs.first() else {
            return Err("face handle absent".into());
        };
        let resolved = store.resolve(output, output.handle_type(), &cancellation)?;
        let NativeStoredPayload::BoundingBox(boxes) = resolved.as_ref() else {
            return Err("boxes absent".into());
        };
        let actual = boxes.frames().iter().map(|frame| frame.iter().map(|value| json!({"x":value.x() as u64,"y":value.y() as u64,"width":value.width() as u64,"height":value.height() as u64})).collect::<Vec<_>>()).collect::<Vec<_>>();
        assert_eq!(
            serde_json::to_value(&actual)?,
            case["expected"],
            "{}",
            case["id"]
        );
        assert_eq!(
            store
                .resolve(&handle, handle.handle_type(), &cancellation)?
                .digest_sha256(),
            digest
        );
        reviewed.push(json!({"id":case["id"],"frames":case["frames"],"scale":case["scale"],"force_square":case["force_square"],"actual":actual}));
        if case["id"] == "rectangle-scale-1.5-square-True" {
            let tight = NativeHandleStoreGeneration::with_capacities(1, 16 * 1024 * 1024)?;
            let tight_store = tight.handle_store_for_attempt(attempt);
            let tight_input = tight_store.publish(payload.clone(), &cancellation)?;
            let mut tight_inputs = inputs.clone();
            tight_inputs.insert(
                "keypoints".to_owned(),
                NativeValue::Handle {
                    value: tight_input.clone(),
                },
            );
            assert!(
                smol::block_on(node.execute(
                    context(tight_store.clone(), cancellation.clone())?,
                    tight_inputs
                ))
                .is_err()
            );
            assert_eq!(tight.len(), 1);
            assert_eq!(
                tight_store
                    .resolve(&tight_input, tight_input.handle_type(), &cancellation)?
                    .digest_sha256(),
                digest
            );
        }
        let persisted = serde_json::to_vec(&inputs)?;
        let restored: BTreeMap<String, NativeValue> = serde_json::from_slice(&persisted)?;
        let recovery = generation.fresh_generation()?;
        let recovered_store = recovery.handle_store_for_attempt(attempt);
        assert!(
            smol::block_on(node.execute(
                context(recovered_store.clone(), cancellation.clone())?,
                restored
            ))
            .is_err()
        );
        assert!(recovery.is_empty());
        let fresh = recovered_store.publish(payload, &cancellation)?;
        let mut recovered_inputs = inputs.clone();
        recovered_inputs.insert("keypoints".to_owned(), NativeValue::Handle { value: fresh });
        let NativeNodeOutcome::Values {
            outputs: recovered, ..
        } = smol::block_on(node.execute(
            context(recovered_store, cancellation.clone())?,
            recovered_inputs,
        ))?
        else {
            return Err("recovered face output absent".into());
        };
        let Some(NativeValue::Handle { value: recovered }) = recovered.first() else {
            return Err("recovered face handle absent".into());
        };
        assert_eq!(recovered.digest_sha256(), output.digest_sha256());
        let before = generation.len();
        let cancelled = CancellationToken::default();
        cancelled.cancel();
        assert_eq!(
            smol::block_on(node.execute(context(store.clone(), cancelled)?, inputs.clone()))
                .expect_err("cancelled face node")
                .kind,
            NativeNodeFailureKind::Interrupted
        );
        assert_eq!(generation.len(), before);
        store.revoke(&handle, &cancellation)?;
        assert!(
            smol::block_on(node.execute(context(store.clone(), cancellation.clone())?, inputs))
                .is_err()
        );
        store.revoke(output, &cancellation)?;
    }
    fs::write(
        std::env::temp_dir().join("sim-sdpose-native-face-review.json"),
        serde_json::to_vec_pretty(&reviewed)?,
    )?;
    Ok(())
}

#[test]
fn task606_sdpose_extractor_engine_reuses_canonical_owner_and_rejects_wrong_model()
-> Result<(), Box<dyn Error>> {
    use sim_media::{NativeBoundingBox, NativeBoundingBoxPayload};
    use sim_sampler::NativeDiffusionPayload;
    let memory_limit = 256 * 1024 * 1024;
    let (backend, authority) = CpuWorkspaceAuthority::create_backend(memory_limit)?;
    let backend = Arc::new(backend);
    let cancellation = CancellationToken::default();
    let execution = backend.execution_context(
        StreamId::DEFAULT,
        authority.authorize_workspace(memory_limit)?,
        &cancellation,
    );
    let bundle = NativeDiffusionFixture::checked_in()
        .load_bundle_with_context(backend.clone(), &execution)?;
    let vae = NativeStoredPayload::Model(Arc::new(NativeStoredModelPayload::native_diffusion(
        Arc::new(NativeDiffusionPayload::vae(Arc::new(
            NativeModelPayload::native_vae(bundle.vae().clone())?,
        ))?),
    )?));
    let image = ImageTensor::from_tensor(tensor_from_f32_with_context_exact_native(
        &backend,
        &[2, 8, 8, 3],
        &vec![0.25; 2 * 8 * 8 * 3],
        DType::F32,
        DeviceId::CPU,
        &execution,
    )?)?;
    let image = NativeStoredPayload::Tensor(Arc::new(NativeTensorPayload::from_image(
        NativeTensorRole::Image,
        image,
    )?));
    let boxes =
        NativeStoredPayload::BoundingBox(Arc::new(NativeBoundingBoxPayload::checked(vec![vec![
            NativeBoundingBox::checked(8.0, 0.0, 1.0, 1.0, None, None)?,
        ]])?));
    let model = reduced_sdpose_stored_payload()?;
    let model_digest = model.digest_sha256();
    let executor = NativeImageExecutor::new_with_generated_registry(
        ProfileId(Uuid::from_u128(0x60610)),
        BTreeMap::new(),
        true,
        backend.clone(),
    )?;
    let attempt = AttemptId(Uuid::from_u128(0x60611));
    let store = executor
        .handle_store_generation_for_test()
        .handle_store_for_attempt(attempt);
    let input_payloads = [model, vae, image, boxes];
    let handles = input_payloads
        .iter()
        .cloned()
        .map(|payload| store.publish(payload, &cancellation))
        .collect::<Result<Vec<_>, _>>()?;
    let mut inputs = ["model", "vae", "image", "bboxes"]
        .into_iter()
        .zip(handles.iter().cloned())
        .map(|(name, value)| {
            (
                name.to_owned(),
                InputBinding::Literal {
                    value: NativeValue::Handle { value },
                },
            )
        })
        .collect::<BTreeMap<_, _>>();
    inputs.insert(
        "batch_size".to_owned(),
        InputBinding::Literal {
            value: NativeValue::Primitive {
                value: NativePrimitive::Integer(1),
            },
        },
    );
    let registry = generated_native_node_registry_projection(None)?;
    let mut descriptor = registry
        .descriptor("SDPoseKeypointExtractor")
        .ok_or("extractor descriptor absent")?
        .clone();
    descriptor.output_node = true;
    let node_id = NodeId("extract".to_owned());
    let mut plan = CompiledPlan {
        prompt_id: PromptId(Uuid::from_u128(0x60612)),
        client_id: None,
        prompt_number: None,
        extra_data: BTreeMap::new(),
        unknown: BTreeMap::new(),
        nodes: BTreeMap::from([(
            node_id.clone(),
            CompiledNode {
                id: node_id.clone(),
                class_type: "SDPoseKeypointExtractor".to_owned(),
                descriptor,
                inputs,
                unknown: BTreeMap::new(),
            },
        )]),
        topological_order: vec![node_id.clone()],
        static_required_nodes: BTreeSet::from([node_id.clone()]),
        output_nodes: vec![node_id.clone()],
        provider_execution: None,
        persistence_unknown_fields: BTreeMap::new(),
    };
    plan.validate_integrity()?;
    let result = executor.execute_blocking(
        &plan,
        attempt,
        cancellation.clone(),
        0,
        authority.authorize_workspace(memory_limit)?,
    )?;
    assert_eq!(
        result.report.state,
        AttemptState::Succeeded,
        "{:?}",
        result.report.error
    );
    let Some(NativeValue::Handle { value: output }) = result
        .report
        .outputs
        .get(&node_id)
        .and_then(|values| values.first())
    else {
        return Err("pose output missing".into());
    };
    let resolved = store.resolve(output, output.handle_type(), &cancellation)?;
    let NativeStoredPayload::PoseKeypoint(pose) = resolved.as_ref() else {
        return Err("wrong pose output".into());
    };
    assert_eq!(pose.frames().len(), 2);
    assert!(pose.frames().iter().all(|frame| frame.canvas_width() == 8
        && frame.canvas_height() == 8
        && frame.people().is_empty()));
    assert_eq!(
        input_payloads
            .first()
            .ok_or("model payload missing")?
            .digest_sha256(),
        model_digest
    );
    let wrong_conditioning = sim_sampler::NativeConditioningPayload::checked_sd15(
        bundle.model_digest(),
        bundle.model().as_ref(),
        bundle.conditioning().patch_graph().clone(),
        None,
    )?;
    let wrong_model = NativeStoredPayload::Model(Arc::new(
        NativeStoredModelPayload::native_diffusion(Arc::new(NativeDiffusionPayload::model(
            Arc::new(NativeModelPayload::sd15_model(bundle.model().clone())?),
            Arc::new(wrong_conditioning),
        )?))?,
    ));
    let attempt = AttemptId(Uuid::from_u128(0x60613));
    let store = executor
        .handle_store_generation_for_test()
        .handle_store_for_attempt(attempt);
    for (index, (name, payload)) in ["model", "vae", "image", "bboxes"]
        .into_iter()
        .zip(input_payloads)
        .enumerate()
    {
        let payload = if index == 0 {
            wrong_model.clone()
        } else {
            payload
        };
        let handle = store.publish(payload, &cancellation)?;
        plan.nodes
            .get_mut(&node_id)
            .ok_or("plan node absent")?
            .inputs
            .insert(
                name.to_owned(),
                InputBinding::Literal {
                    value: NativeValue::Handle { value: handle },
                },
            );
    }
    let result = executor.execute_blocking(
        &plan,
        attempt,
        cancellation.clone(),
        0,
        authority.authorize_workspace(memory_limit)?,
    )?;
    assert_eq!(result.report.state, AttemptState::Failed);
    assert!(result.report.outputs.is_empty());
    Ok(())
}

#[test]
fn task606_sdpose_fixture_executes_timestep_embedding_and_heatmap_head()
-> Result<(), Box<dyn Error>> {
    let memory_limit = 64 * 1024 * 1024;
    let (backend, authority) = CpuWorkspaceAuthority::create_backend(memory_limit)?;
    let cancellation = CancellationToken::default();
    let context = backend.execution_context(
        StreamId::DEFAULT,
        authority.authorize_workspace(memory_limit)?,
        &cancellation,
    );
    let NativeStoredPayload::Model(payload) = sdpose_stored_payload_fixture(
        SdPoseSd2Configuration::reduced_fixture(2, 1024, 1, 1, 8, 8)?,
        SdPoseHeatmapHeadConfiguration::reduced_fixture(4, 2, 133)?,
    )?
    else {
        return Err("SDPose model fixture absent".into());
    };
    let model = payload
        .model_payload()
        .sdpose_model_resource()
        .ok_or("SDPose resource absent")?;
    let latent = sdpose_tensor(&backend, &[1, 4, 8, 8], &context)?;
    let (conditioning, adm) =
        sim_model::sdpose::prepare_lotus_sdpose_conditioning(&backend, 1, DType::F32, &context)?;
    let output =
        model
            .denoiser()
            .forward(&backend, &latent, &[999.0], &conditioning, &adm, &context)?;
    let heatmaps = model
        .heatmap_head()
        .forward(&backend, output.feature_640(), &context)?;
    assert_eq!(heatmaps.descriptor().shape(), &[1, 133, 16, 16]);
    assert!(heatmaps.contiguous_bytes()?.iter().all(|value| *value == 0));
    Ok(())
}

#[test]
fn task606_sdpose_keypoint_extractor_runs_canonical_inference() -> Result<(), Box<dyn Error>> {
    sdpose_extraction_fixture(false)
}

#[test]
fn task606_sdpose_keypoint_extractor_failure_boundaries() -> Result<(), Box<dyn Error>> {
    sdpose_extraction_fixture(true)
}

fn sdpose_extraction_fixture(boundaries_only: bool) -> Result<(), Box<dyn Error>> {
    use sim_nodes::{
        NativeNodeComputeSession, NativeNodeContext, NativeNodeServiceIdentity, NativeNodeServices,
    };
    use sim_runtime::NativeRuntimeSdPoseService;
    let memory_limit = 4 * 1024 * 1024 * 1024;
    let (backend, authority) = CpuWorkspaceAuthority::create_backend(memory_limit)?;
    let backend = Arc::new(backend);
    let cancellation = CancellationToken::default();
    let execution = backend.execution_context(
        StreamId::DEFAULT,
        authority.authorize_workspace(memory_limit)?,
        &cancellation,
    );
    let model = sdpose_stored_payload_fixture(
        SdPoseSd2Configuration::reduced_fixture(2, 1024, 1, 1, 128, 96)?,
        SdPoseHeatmapHeadConfiguration::reduced_fixture(4, 2, 133)?,
    )?;
    let mut vae_state = Vec::new();
    for specification in sim_model::vae_image::image_vae_source_state_schema(
        &VaeKernelProfile::TaesdV1,
        &VaeLoaderConfiguration::Automatic,
        DType::F32,
    )? {
        let tensor = if specification.name == "vae_scale" {
            tensor_from_f32_with_context_exact_native(
                &backend,
                &[],
                &[1.0],
                DType::F32,
                DeviceId::CPU,
                &execution,
            )?
        } else {
            sdpose_tensor(&backend, &specification.shape, &execution)?
        };
        vae_state.push((specification.name, tensor));
    }
    let sim_model::vae::NativeVaeRecipeResource::Native(vae) =
        sim_model::vae::load_native_vae_recipe(
            NativeModelRecipeSourceForm::Standalone,
            &"6".repeat(64),
            vae_state,
            None,
            &backend,
            &execution,
        )?
    else {
        return Err("image VAE fixture absent".into());
    };
    let vae = NativeStoredPayload::Model(Arc::new(NativeStoredModelPayload::native_diffusion(
        Arc::new(sim_sampler::NativeDiffusionPayload::vae(Arc::new(
            NativeModelPayload::native_vae(Arc::new(vae))?,
        ))?),
    )?));
    let image = ImageTensor::from_f32(&backend, &execution, 1, 8, 8, 3, &vec![0.25; 8 * 8 * 3])?;
    let image = NativeStoredPayload::Tensor(Arc::new(NativeTensorPayload::from_image(
        NativeTensorRole::Image,
        image,
    )?));
    let attempt = AttemptId(Uuid::from_u128(0x60620));
    let generation = NativeHandleStoreGeneration::with_capacities(16, 128 * 1024 * 1024)?;
    let store = generation.handle_store_for_attempt(attempt);
    let mut inputs = BTreeMap::new();
    for (name, payload) in [("model", model), ("vae", vae), ("image", image)] {
        inputs.insert(
            name.to_owned(),
            NativeValue::Handle {
                value: store.publish(payload, &cancellation)?,
            },
        );
    }
    inputs.insert(
        "batch_size".to_owned(),
        NativeValue::Primitive {
            value: NativePrimitive::Integer(1),
        },
    );
    let node_id = NodeId("extract".to_owned());
    let identity =
        NativeNodeServiceIdentity::checked(Uuid::from_u128(0x60621), attempt, node_id.clone())?;
    let scratch = authority.authorize_workspace(memory_limit)?;
    let compute = NativeNodeComputeSession::checked(
        identity.clone(),
        backend.clone(),
        StreamId::DEFAULT,
        &scratch,
    )?;
    let context = NativeNodeContext::new_with_services(
        PromptId(Uuid::from_u128(0x60622)),
        attempt,
        node_id,
        cancellation.clone(),
        scratch,
        store.clone(),
        NativeNodeServices::checked(None, None, Some(compute))?
            .with_sdpose(Arc::new(NativeRuntimeSdPoseService::new(identity)))?,
    )?;
    let registry = generated_native_node_registry_projection(None)?;
    let node = registry
        .node("SDPoseKeypointExtractor")
        .ok_or("extractor absent")?;
    let original_count = generation.len();
    let mut cancelled_context = context.clone();
    cancelled_context.cancellation = CancellationToken::default();
    cancelled_context.cancellation.cancel();
    assert_eq!(
        smol::block_on(node.execute(cancelled_context, inputs.clone()))
            .expect_err("cancelled extraction")
            .kind,
        NativeNodeFailureKind::Interrupted
    );
    assert_eq!(generation.len(), original_count);
    let mut invalid_inputs = inputs.clone();
    invalid_inputs.insert(
        "batch_size".to_owned(),
        NativeValue::Primitive {
            value: NativePrimitive::Integer(0),
        },
    );
    assert!(smol::block_on(node.execute(context.clone(), invalid_inputs)).is_err());
    assert_eq!(generation.len(), original_count);
    for size in [-1, 0, 10_001] {
        let mut invalid_inputs = inputs.clone();
        invalid_inputs.insert(
            "batch_size".to_owned(),
            NativeValue::Primitive {
                value: NativePrimitive::Integer(size),
            },
        );
        assert!(node.cache_change_token(&invalid_inputs).is_err());
    }
    let mut upper_bound = inputs.clone();
    upper_bound.insert(
        "batch_size".to_owned(),
        NativeValue::Primitive {
            value: NativePrimitive::Integer(10_000),
        },
    );
    node.cache_change_token(&upper_bound)?;
    let mut list_input = inputs.clone();
    list_input.insert("image".to_owned(), NativeValue::List { values: Vec::new() });
    assert!(node.cache_change_token(&list_input).is_err());
    let missing_service = NativeNodeContext::new(
        context.prompt_id,
        attempt,
        context.node_id.clone(),
        cancellation.clone(),
        authority.authorize_workspace(memory_limit)?,
        store.clone(),
    )?;
    assert_eq!(
        smol::block_on(node.execute(missing_service, inputs.clone()))
            .expect_err("missing SDPose service")
            .code,
        "native_sdpose_unavailable"
    );
    assert_eq!(generation.len(), original_count);
    let stale_identity = NativeNodeServiceIdentity::checked(
        Uuid::from_u128(0x60623),
        AttemptId(Uuid::from_u128(0x60624)),
        NodeId("extract".to_owned()),
    )?;
    let stale_context = NativeNodeContext::new_with_services(
        context.prompt_id,
        attempt,
        context.node_id.clone(),
        cancellation.clone(),
        authority.authorize_workspace(memory_limit)?,
        store.clone(),
        NativeNodeServices::default()
            .with_sdpose(Arc::new(NativeRuntimeSdPoseService::new(stale_identity)))?,
    )?;
    assert_eq!(
        smol::block_on(node.execute(stale_context, inputs.clone()))
            .expect_err("stale extraction service")
            .code,
        "native_sdpose_stale_service"
    );
    assert_eq!(generation.len(), original_count);
    #[derive(Debug)]
    struct CancelAfterExtraction(NativeNodeServiceIdentity, bool);
    impl sim_nodes::NativeSdPoseService for CancelAfterExtraction {
        fn identity(&self) -> &NativeNodeServiceIdentity {
            &self.0
        }
        fn extract(
            &self,
            context: &NativeNodeContext,
            _request: &sim_nodes::NativeSdPoseRequest,
        ) -> Result<sim_media::NativePoseKeypointPayload, NativeNodeFailure> {
            context.cancellation.cancel();
            if self.1 {
                return Err(NativeNodeFailure {
                    code: "fixture_failed_after_cancel".to_owned(),
                    message: "Injected failure after cancellation".to_owned(),
                    kind: NativeNodeFailureKind::Failure,
                    retryable: false,
                });
            }
            sim_media::NativePoseKeypointPayload::checked(Vec::new()).map_err(|error| {
                NativeNodeFailure {
                    code: "fixture_pose_invalid".to_owned(),
                    message: error.to_string(),
                    kind: NativeNodeFailureKind::Failure,
                    retryable: false,
                }
            })
        }
    }
    let identity = NativeNodeServiceIdentity::checked(
        Uuid::from_u128(0x60626),
        attempt,
        context.node_id.clone(),
    )?;
    for fail in [false, true] {
        let post_cancel_context = NativeNodeContext::new_with_services(
            context.prompt_id,
            attempt,
            context.node_id.clone(),
            CancellationToken::default(),
            authority.authorize_workspace(memory_limit)?,
            store.clone(),
            NativeNodeServices::default()
                .with_sdpose(Arc::new(CancelAfterExtraction(identity.clone(), fail)))?,
        )?;
        assert_eq!(
            smol::block_on(node.execute(post_cancel_context, inputs.clone()))
                .expect_err("cancelled result publication")
                .kind,
            NativeNodeFailureKind::Interrupted
        );
        assert_eq!(generation.len(), original_count);
    }
    let tiny_scratch = authority.authorize_workspace(1)?;
    let identity = NativeNodeServiceIdentity::checked(
        Uuid::from_u128(0x60625),
        attempt,
        context.node_id.clone(),
    )?;
    let tiny_compute = NativeNodeComputeSession::checked(
        identity.clone(),
        backend.clone(),
        StreamId::DEFAULT,
        &tiny_scratch,
    )?;
    let tiny_context = NativeNodeContext::new_with_services(
        context.prompt_id,
        attempt,
        context.node_id.clone(),
        cancellation.clone(),
        tiny_scratch,
        store.clone(),
        NativeNodeServices::checked(None, None, Some(tiny_compute))?
            .with_sdpose(Arc::new(NativeRuntimeSdPoseService::new(identity)))?,
    )?;
    assert!(smol::block_on(node.execute(tiny_context, inputs.clone())).is_err());
    assert_eq!(generation.len(), original_count);
    if boundaries_only {
        return Ok(());
    }
    let NativeNodeOutcome::Values {
        outputs,
        effects,
        ui,
    } = smol::block_on(node.execute(context, inputs))?
    else {
        return Err("pose output absent".into());
    };
    assert!(effects.is_empty() && ui.is_none());
    let Some(NativeValue::Handle { value: output }) = outputs.first() else {
        return Err("pose handle absent".into());
    };
    let resolved = store.resolve(output, output.handle_type(), &cancellation)?;
    let NativeStoredPayload::PoseKeypoint(pose) = resolved.as_ref() else {
        return Err("pose payload absent".into());
    };
    assert_eq!(pose.frames().len(), 1);
    let frame = pose.frames().first().ok_or("frame absent")?;
    assert_eq!((frame.canvas_width(), frame.canvas_height()), (8, 8));
    assert_eq!(frame.people().len(), 1);
    let person = frame.people().first().ok_or("person absent")?;
    assert_eq!(
        (
            person.pose().len(),
            person.foot().len(),
            person.face().len(),
            person.hand_left().len(),
            person.hand_right().len()
        ),
        (18, 6, 70, 21, 21)
    );
    for point in person
        .pose()
        .iter()
        .chain(person.foot())
        .chain(person.face())
        .chain(person.hand_left())
        .chain(person.hand_right())
    {
        assert_eq!((point.x(), point.y(), point.score()), (-1.0, -1.0, 0.0));
    }
    assert_eq!(generation.len(), 4);
    Ok(())
}

#[test]
fn task679_color_picker_matches_pinned_source_and_cancellation() -> Result<(), Box<dyn Error>> {
    let registry = generated_native_node_registry_projection(None)?;
    let node = registry
        .node("ColorToRGBInt")
        .ok_or("missing registered native Color Picker")?;
    let descriptor = registry
        .descriptor("ColorToRGBInt")
        .ok_or("missing native Color Picker descriptor")?;
    let schema = descriptor
        .source_schema
        .as_ref()
        .ok_or("missing Color Picker schema")?;
    assert_eq!(schema.inputs.len(), 1);
    let input = schema.inputs.first().ok_or("missing Color Picker input")?;
    assert_eq!(input.source_type_names, ["COLOR"]);
    let output_types: Vec<_> = schema
        .outputs
        .iter()
        .map(|output| output.source_type_name.as_str())
        .collect();
    assert_eq!(output_types, ["INT", "COLOR"]);
    assert_eq!(
        descriptor.cache,
        sim_nodes::NativeCachePolicy::InputIdentity
    );
    assert_eq!(descriptor.effect, sim_nodes::NativeEffectClass::Pure);
    assert!(!descriptor.output_node);

    let source_bytes =
        include_bytes!("../fixtures/nodes/utilities-comfy-node-0077/color-picker-source.json");
    assert_eq!(
        format!("{:x}", Sha256::digest(source_bytes)),
        "51819a89d14273dcd604930e9cf63d6e918835368c64fedf4a0ad6b7cb1cf4f5"
    );
    let source: Value = serde_json::from_slice(source_bytes)?;
    assert_eq!(source["format"], "sim.source.color-picker.v1");
    let cases = source["cases"]
        .as_array()
        .ok_or("missing Color Picker cases")?;
    assert_eq!(cases.len(), 34);

    let (_, authority) = CpuWorkspaceAuthority::create_backend(1)?;
    let attempt_id = AttemptId(Uuid::from_u128(0x67901));
    let generation = NativeHandleStoreGeneration::with_capacities(1, 1)?;
    let store = generation.handle_store_for_attempt(attempt_id);
    let context = |cancellation| {
        Ok::<_, Box<dyn Error>>(sim_nodes::NativeNodeContext::new(
            PromptId(Uuid::from_u128(0x67902)),
            attempt_id,
            NodeId("color-picker".to_owned()),
            cancellation,
            authority.authorize_workspace(0)?,
            store.clone(),
        )?)
    };
    let inputs = |color: &str| {
        BTreeMap::from([(
            "color".to_owned(),
            NativeValue::Primitive {
                value: NativePrimitive::String(color.to_owned()),
            },
        )])
    };
    for case in cases {
        let color = case["input"].as_str().ok_or("missing source color")?;
        let result =
            smol::block_on(node.execute(context(CancellationToken::default())?, inputs(color)));
        if let Some(expected) = case["error"].as_str() {
            let failure = result.expect_err("invalid source color");
            assert_eq!(failure.message, expected, "{color:?}");
            assert_eq!(failure.kind, NativeNodeFailureKind::Failure);
            continue;
        }
        let expected = case["outputs"].as_array().ok_or("missing source outputs")?;
        let NativeNodeOutcome::Values {
            outputs,
            ui,
            effects,
        } = result?
        else {
            return Err("Color Picker produced no values".into());
        };
        assert_eq!(
            outputs,
            vec![
                NativeValue::Primitive {
                    value: NativePrimitive::Integer(
                        expected[0].as_i64().ok_or("missing source RGB integer")?
                    ),
                },
                NativeValue::Primitive {
                    value: NativePrimitive::String(
                        expected[1]
                            .as_str()
                            .ok_or("missing source color output")?
                            .to_owned()
                    ),
                },
            ],
            "{color:?}"
        );
        assert!(ui.is_none() && effects.is_empty());
    }
    let cancellation = CancellationToken::default();
    assert!(cancellation.cancel());
    let failure = smol::block_on(node.execute(context(cancellation)?, inputs("#aabbcc")))
        .expect_err("cancelled Color Picker");
    assert_eq!(failure.kind, NativeNodeFailureKind::Interrupted);
    Ok(())
}

fn numeric_fixture_value(value: &Value) -> Result<NativeValue, Box<dyn Error>> {
    let value = match value {
        Value::Bool(value) => NativePrimitive::Boolean(*value),
        Value::String(value) => NativePrimitive::String(value.clone()),
        Value::Number(number) => {
            if let Some(value) = number.as_i64() {
                NativePrimitive::Integer(value)
            } else if let Some(value) = number.as_u64() {
                NativePrimitive::UnsignedInteger(value)
            } else {
                NativePrimitive::Number(number.as_f64().ok_or("invalid numeric fixture")?)
            }
        }
        _ => return Err("expected a primitive utility fixture".into()),
    };
    Ok(NativeValue::Primitive { value })
}

#[test]
fn task679_numeric_utilities_match_pinned_source_and_cancellation() -> Result<(), Box<dyn Error>> {
    let source_bytes =
        include_bytes!("../fixtures/nodes/utilities-comfy-node-0077/numeric-utilities-source.json");
    assert_eq!(
        format!("{:x}", Sha256::digest(source_bytes)),
        "8a6d9d4f588f09d9171035f2b119c3ec3655950e96c43b7002bf317bc2b8ca1d"
    );
    let source: Value = serde_json::from_slice(source_bytes)?;
    verify_numeric_source(&generated_native_node_registry_projection(None)?, &source)?;
    let provider = Arc::new(NativeDiffusionFixture::checked_in());
    verify_numeric_source(
        &generated_native_node_registry_projection(Some(provider))?,
        &source,
    )
}

fn verify_numeric_source(
    registry: &sim_runtime::NativeNodeRegistry,
    source: &Value,
) -> Result<(), Box<dyn Error>> {
    let (_, authority) = CpuWorkspaceAuthority::create_backend(1)?;
    let attempt = AttemptId(Uuid::from_u128(0x67903));
    let generation = NativeHandleStoreGeneration::with_capacities(1, 1)?;
    let store = generation.handle_store_for_attempt(attempt);
    for (name, count) in [("ComfyNumberConvert", 33), ("ResolutionSelector", 56)] {
        let node = registry.node(name).ok_or("missing utility binding")?;
        let descriptor = registry
            .descriptor(name)
            .ok_or("missing utility descriptor")?;
        descriptor.validate_exact_schema_v2()?;
        assert_eq!(
            descriptor.cache,
            sim_nodes::NativeCachePolicy::InputIdentity
        );
        assert_eq!(descriptor.effect, sim_nodes::NativeEffectClass::Pure);
        assert!(!descriptor.output_node);
        let context = |cancellation| {
            Ok::<_, Box<dyn Error>>(sim_nodes::NativeNodeContext::new(
                PromptId(Uuid::from_u128(0x67904)),
                attempt,
                NodeId(name.to_owned()),
                cancellation,
                authority.authorize_workspace(0)?,
                store.clone(),
            )?)
        };
        let inputs = |case: &Value| {
            descriptor
                .inputs
                .iter()
                .map(|input| {
                    Ok((
                        input.name.clone(),
                        numeric_fixture_value(&case[&input.name])?,
                    ))
                })
                .collect::<Result<BTreeMap<_, _>, Box<dyn Error>>>()
        };
        let cases = source[name].as_array().ok_or("missing numeric cases")?;
        assert_eq!(cases.len(), count);
        if name == "ResolutionSelector" {
            let ratio = descriptor
                .source_schema
                .as_ref()
                .and_then(|schema| schema.inputs.first())
                .ok_or("missing ratio schema")?;
            let labels = cases
                .iter()
                .step_by(7)
                .map(|case| sim_nodes::NativeSchemaValue::String {
                    value: case["aspect_ratio"]
                        .as_str()
                        .expect("ratio label")
                        .to_owned(),
                })
                .collect::<Vec<_>>();
            assert_eq!(ratio.choices, labels);
            assert_eq!(ratio.default.as_ref(), labels.first());
        }
        for case in cases {
            let result =
                smol::block_on(node.execute(context(CancellationToken::default())?, inputs(case)?));
            if let Some(expected) = case["error"].as_str() {
                let failure = result.expect_err("malformed numeric input");
                assert_eq!(failure.message, expected, "{case}");
                assert_eq!(failure.kind, NativeNodeFailureKind::Failure);
                continue;
            }
            let NativeNodeOutcome::Values {
                outputs,
                ui,
                effects,
            } = result?
            else {
                return Err("utility produced no values".into());
            };
            let expected = case["outputs"]
                .as_array()
                .ok_or("missing utility outputs")?
                .iter()
                .map(numeric_fixture_value)
                .collect::<Result<Vec<_>, _>>()?;
            assert_eq!(outputs, expected, "{case}");
            if let Some(NativeValue::Primitive {
                value: NativePrimitive::Number(number),
            }) = outputs.first()
            {
                assert_eq!(
                    number.to_bits(),
                    case["outputs"][0]
                        .as_f64()
                        .ok_or("missing FLOAT")?
                        .to_bits()
                );
            }
            assert!(ui.is_none() && effects.is_empty());
        }
        let invalid = if name == "ResolutionSelector" {
            vec![
                json!({"aspect_ratio":"1:1", "megapixels":1.0, "multiple":8}),
                json!({"aspect_ratio":"1:1 (Square)", "megapixels":16.01, "multiple":8}),
                json!({"aspect_ratio":"1:1 (Square)", "megapixels":0.09, "multiple":8}),
                json!({"aspect_ratio":"1:1 (Square)", "megapixels":1.0, "multiple":7}),
                json!({"aspect_ratio":"1:1 (Square)", "megapixels":1.0, "multiple":129}),
            ]
        } else {
            vec![
                json!({"value":"18446744073709551616"}),
                json!({"value":"-9223372036854775809"}),
                json!({"value":"1e40"}),
                json!({"value":"\n".repeat(600_000) + "abc"}),
            ]
        };
        for case in invalid {
            let failure = smol::block_on(
                node.execute(context(CancellationToken::default())?, inputs(&case)?),
            )
            .expect_err("out of range native input");
            failure.validate()?;
            assert_eq!(failure.code, "invalid_node_inputs");
        }
        let cancellation = CancellationToken::default();
        assert!(cancellation.cancel());
        let failure = smol::block_on(node.execute(
            context(cancellation)?,
            inputs(cases.first().ok_or("no cases")?)?,
        ))
        .expect_err("cancelled utility");
        assert_eq!(failure.kind, NativeNodeFailureKind::Interrupted);
    }
    Ok(())
}

#[test]
fn task679_preview_matches_pinned_source_and_cancellation() -> Result<(), Box<dyn Error>> {
    let bytes =
        include_bytes!("../fixtures/nodes/utilities-comfy-node-0077/preview-any-source.json");
    assert_eq!(
        format!("{:x}", Sha256::digest(bytes)),
        "eb44edc6748257374cbb87823fffc086ba36e4f9633e7e364cfce3bc82dbed5a"
    );
    let fixture: Value = serde_json::from_slice(bytes)?;
    let cases = fixture["cases"].as_array().ok_or("missing preview cases")?;
    assert_eq!(cases.len(), 14);
    let registry = generated_native_node_registry_projection(None)?;
    let node = registry.node("PreviewAny").ok_or("missing PreviewAny")?;
    let descriptor = registry
        .descriptor("PreviewAny")
        .ok_or("missing preview descriptor")?;
    assert!(descriptor.output_node);
    assert_eq!(descriptor.effect, sim_nodes::NativeEffectClass::Pure);
    assert_eq!(
        descriptor.cache,
        sim_nodes::NativeCachePolicy::InputIdentity
    );
    let input = descriptor.inputs.first().ok_or("missing source")?;
    assert_eq!(input.cardinality, NativePortCardinality::Mapped);
    assert_eq!(input.accepted_types.members(), &[NativeValueType::Any]);
    let (_, authority) = CpuWorkspaceAuthority::create_backend(1)?;
    let attempt = AttemptId(Uuid::from_u128(0x67948));
    let generation = NativeHandleStoreGeneration::with_capacities(1, 1)?;
    let store = generation.handle_store_for_attempt(attempt);
    let context = |cancellation| {
        Ok::<_, Box<dyn Error>>(sim_nodes::NativeNodeContext::new(
            PromptId(Uuid::from_u128(0x67949)),
            attempt,
            NodeId::from("preview"),
            cancellation,
            authority.authorize_workspace(0)?,
            store.clone(),
        )?)
    };
    let cancelled = CancellationToken::default();
    assert!(cancelled.cancel());
    let error = smol::block_on(node.execute(context(cancelled)?, BTreeMap::new()))
        .expect_err("cancelled preview");
    assert_eq!(error.kind, NativeNodeFailureKind::Interrupted);
    let invalid =
        smol::block_on(node.execute(context(CancellationToken::default())?, BTreeMap::new()))
            .expect_err("missing source");
    assert_eq!(invalid.code, "invalid_node_inputs");
    for case in cases {
        let source = match &case["input"] {
            Value::Null => NativeValue::Primitive {
                value: NativePrimitive::Null,
            },
            value @ (Value::Object(_) | Value::Array(_)) => NativeValue::PreservedUnknown {
                type_name: "zed.json@1".to_owned(),
                value: value.clone(),
            },
            value => numeric_fixture_value(value)?,
        };
        let NativeNodeOutcome::Values {
            outputs,
            ui,
            effects,
        } = smol::block_on(node.execute(
            context(CancellationToken::default())?,
            BTreeMap::from([("source".to_owned(), source)]),
        ))?
        else {
            return Err("unexpected preview outcome".into());
        };
        assert_eq!(
            outputs,
            vec![numeric_fixture_value(&case["result"][0])?],
            "{case}"
        );
        assert_eq!(ui.as_ref(), Some(&case["ui"]));
        assert!(effects.is_empty());
    }
    Ok(())
}

#[test]
fn task679_tensor_previews_match_source_and_reject_foreign_handles() -> Result<(), Box<dyn Error>> {
    #[derive(Deserialize)]
    struct PreviewCase {
        shape: Vec<u64>,
        pattern: Vec<f32>,
        text: String,
    }
    #[derive(Deserialize)]
    struct Fixture {
        cases: Vec<PreviewCase>,
    }
    let bytes =
        include_bytes!("../fixtures/nodes/utilities-comfy-node-0077/preview-any-tensors.json");
    assert_eq!(
        format!("{:x}", Sha256::digest(bytes)),
        "e616bad4f9703e3ce36abb54adec41a785d7875c59e8d997ba13594b81ec23b3"
    );
    let reference: Fixture = serde_json::from_slice(bytes)?;
    assert_eq!(reference.cases.len(), 8);
    let registry = generated_native_node_registry_projection(None)?;
    let node = registry.node("PreviewAny").ok_or("missing PreviewAny")?;
    let (backend, authority) = CpuWorkspaceAuthority::create_backend(1024 * 1024)?;
    let generation = NativeHandleStoreGeneration::with_capacities(16, 1024 * 1024)?;
    let foreign = NativeHandleStoreGeneration::with_capacities(16, 1024 * 1024)?;
    let attempt = AttemptId(Uuid::from_u128(0x67960));
    let store = generation.handle_store_for_attempt(attempt);
    let context = |store, cancellation| {
        Ok::<_, Box<dyn Error>>(sim_nodes::NativeNodeContext::new(
            PromptId(Uuid::from_u128(0x67961)),
            attempt,
            NodeId::from("preview"),
            cancellation,
            authority.authorize_workspace(0)?,
            store,
        )?)
    };
    for case in reference.cases {
        let cancellation = CancellationToken::default();
        let execution = backend.execution_context(
            StreamId::DEFAULT,
            authority.authorize_workspace(1024 * 1024)?,
            &cancellation,
        );
        let count = usize::try_from(case.shape.iter().product::<u64>())?;
        let pixels = case
            .pattern
            .into_iter()
            .cycle()
            .take(count)
            .collect::<Vec<_>>();
        let tensor = if let &[batch, height, width, channels] = case.shape.as_slice() {
            NativeTensorPayload::from_image(
                NativeTensorRole::Image,
                ImageTensor::from_f32(
                    &backend, &execution, batch, height, width, channels, &pixels,
                )?,
            )?
        } else {
            let role = if case.shape.len() == 1 {
                NativeTensorRole::Sigmas
            } else {
                NativeTensorRole::Mask
            };
            NativeTensorPayload::from_tensor(
                role,
                tensor_from_f32_with_context_exact_native(
                    &backend,
                    &case.shape,
                    &pixels,
                    DType::F32,
                    DeviceId::CPU,
                    &execution,
                )?,
            )?
        };
        let handle = store.publish(NativeStoredPayload::Tensor(Arc::new(tensor)), &cancellation)?;
        let inputs = BTreeMap::from([("source".to_owned(), NativeValue::Handle { value: handle })]);
        let failure = smol::block_on(node.execute(
            context(
                foreign.handle_store_for_attempt(attempt),
                cancellation.clone(),
            )?,
            inputs.clone(),
        ))
        .expect_err("foreign tensor handle");
        assert_eq!(failure.code, "invalid_node_inputs");
        let outcome =
            smol::block_on(node.execute(context(store.clone(), cancellation.clone())?, inputs))?;
        outcome.validate()?;
        let NativeNodeOutcome::Values {
            outputs,
            ui,
            effects,
        } = outcome
        else {
            return Err("unexpected tensor preview outcome".into());
        };
        assert_eq!(ui, Some(json!({"text": [&case.text]})), "{:?}", case.shape);
        assert_eq!(
            outputs,
            [NativeValue::Primitive {
                value: NativePrimitive::String(case.text)
            }]
        );
        assert!(effects.is_empty());
    }
    Ok(())
}

#[test]
fn task679_custom_combo_matches_pinned_choice_and_index() -> Result<(), Box<dyn Error>> {
    let bytes =
        include_bytes!("../fixtures/nodes/utilities-comfy-node-0077/custom-combo-source.json");
    assert_eq!(
        format!("{:x}", Sha256::digest(bytes)),
        "25165b4f73bb02b1678d451be7d6fa8575414b7772e4149c93802cffd00883d1"
    );
    let cases: Vec<Value> = serde_json::from_slice(bytes)?;
    let registry = generated_native_node_registry_projection(None)?;
    let node = registry.node("CustomCombo").ok_or("missing CustomCombo")?;
    let descriptor = registry
        .descriptor("CustomCombo")
        .ok_or("missing combo descriptor")?;
    assert!(
        registry
            .presentation("CustomCombo")
            .is_some_and(|presentation| presentation.is_experimental)
    );
    assert!(
        matches!(descriptor.inputs.as_slice(), [choice,index] if choice.name == "choice" && !choice.hidden && choice.required && index.name=="index" && !index.required && index.hidden)
    );
    let (_, authority) = CpuWorkspaceAuthority::create_backend(1)?;
    let attempt = AttemptId(Uuid::from_u128(0x67957));
    let generation = NativeHandleStoreGeneration::with_capacities(1, 1)?;
    let store = generation.handle_store_for_attempt(attempt);
    let context = |cancellation| {
        Ok::<_, Box<dyn Error>>(sim_nodes::NativeNodeContext::new(
            PromptId(Uuid::from_u128(0x67958)),
            attempt,
            NodeId::from("7"),
            cancellation,
            authority.authorize_workspace(0)?,
            store.clone(),
        )?)
    };
    assert_eq!(cases.len(), 6);
    for case in cases {
        let mut inputs = BTreeMap::new();
        for (name, value) in case["inputs"].as_object().ok_or("missing inputs")? {
            inputs.insert(name.clone(), numeric_fixture_value(value)?);
        }
        let NativeNodeOutcome::Values {
            outputs,
            ui,
            effects,
        } = smol::block_on(node.execute(context(CancellationToken::default())?, inputs))?
        else {
            return Err("unexpected combo outcome".into());
        };
        let expected = case["result"]
            .as_array()
            .ok_or("missing combo output")?
            .iter()
            .map(numeric_fixture_value)
            .collect::<Result<Vec<_>, _>>()?;
        assert_eq!(outputs, expected, "{case}");
        assert!(ui.is_none() && effects.is_empty());
    }
    let malformed = BTreeMap::from([
        ("choice".to_owned(), numeric_fixture_value(&json!("x"))?),
        ("index".to_owned(), numeric_fixture_value(&json!("1"))?),
    ]);
    for inputs in [BTreeMap::new(), malformed] {
        let error = smol::block_on(node.execute(context(CancellationToken::default())?, inputs))
            .expect_err("invalid combo");
        assert_eq!(error.code, "invalid_node_inputs");
    }
    let cancelled = CancellationToken::default();
    assert!(cancelled.cancel());
    let error = smol::block_on(node.execute(context(cancelled)?, BTreeMap::new()))
        .expect_err("cancelled combo");
    assert_eq!(error.kind, NativeNodeFailureKind::Interrupted);
    Ok(())
}

#[test]
fn task679_custom_combo_edits_persist_and_execute_selected_index() -> Result<(), Box<dyn Error>> {
    use sim_runtime::{
        GraphCommand, GraphCommandEngine, GraphDocument, GraphIdentifier, GraphWidgetKind,
        WorkflowFormatDocument,
    };
    let bytes =
        include_bytes!("../fixtures/nodes/utilities-comfy-node-0077/custom-combo-workflow.json");
    let workflow = WorkflowFormatDocument::parse(bytes)?;
    let frontend = generated_native_frontend_descriptors(None)?;
    let submission = graph_to_prompt(&workflow, &frontend, "task679-combo")?;
    let combo = NodeId::from("7");
    let inputs = &submission
        .prompt
        .0
        .get(&combo)
        .ok_or("missing combo")?
        .inputs;
    assert_eq!(inputs.get("option2"), Some(&json!("blue")));
    assert_eq!(inputs.get("index"), Some(&json!(1)));
    let plan = compile_generated_native_prompt(submission.clone(), None)?;
    verify_preview_plan(
        plan,
        json!({"text":["blue"]}),
        numeric_fixture_value(&json!("blue"))?,
    )?;
    let mut engine = GraphCommandEngine::new(GraphDocument::from_workflow(&workflow)?)?;
    let identifier = GraphIdentifier::from("7");
    let widgets = &engine
        .document
        .root
        .nodes
        .get(&identifier)
        .ok_or("missing combo node")?
        .widgets;
    assert!(
        matches!(widgets.as_slice(), [choice, index, ..] if matches!(choice.kind, GraphWidgetKind::Combo{..}) && !index.visible)
    );
    let edit = |name: &str, value: &str| GraphCommand::SetWidget {
        node: identifier.clone(),
        widget: name.to_owned(),
        value: json!(value),
    };
    engine.apply(edit("choice", "red"))?;
    let saved = engine.document.to_workflow_bytes()?;
    let restored = WorkflowFormatDocument::parse(&saved)?;
    let mut submission = graph_to_prompt(&restored, &frontend, "task679-combo-edit")?;
    let inputs = &submission
        .prompt
        .0
        .get(&combo)
        .ok_or("missing edited combo")?
        .inputs;
    assert_eq!(inputs.get("choice"), Some(&json!("red")));
    assert_eq!(inputs.get("index"), Some(&json!(0)));
    let preview = submission
        .prompt
        .0
        .get_mut(&NodeId::from("8"))
        .ok_or("missing preview")?;
    preview.inputs.insert("source".to_owned(), json!(["7", 1]));
    let plan = compile_generated_native_prompt(submission, None)?;
    verify_preview_plan(
        plan,
        json!({"text":["0"]}),
        numeric_fixture_value(&json!("0"))?,
    )?;
    assert!(engine.undo());
    engine.apply(edit("option3", "green"))?;
    engine.apply(edit("choice", "green"))?;
    let value = engine.document.to_workflow_value()?;
    let widgets = value["nodes"]
        .as_array()
        .and_then(|nodes| nodes.iter().find(|node| node["type"] == "CustomCombo"))
        .ok_or("missing custom combo")?;
    assert_eq!(
        widgets["widgets_values"],
        json!(["green", 2, "red", "blue", "green", ""])
    );
    engine.apply(edit("option3", ""))?;
    let saved = engine.document.to_workflow_bytes()?;
    let restored = WorkflowFormatDocument::parse(&saved)?;
    let submission = graph_to_prompt(&restored, &frontend, "task679-combo-fallback")?;
    let inputs = &submission
        .prompt
        .0
        .get(&combo)
        .ok_or("missing combo")?
        .inputs;
    assert_eq!(inputs.get("choice"), Some(&json!("red")));
    assert_eq!(inputs.get("index"), Some(&json!(0)));
    assert!(!inputs.contains_key("option4"));
    engine.apply(edit("option2", "red"))?;
    engine.apply(edit("option3", "green"))?;
    let widgets = &engine
        .document
        .root
        .nodes
        .get(&identifier)
        .ok_or("missing combo")?
        .widgets;
    let [choice, index, first, second, ..] = widgets.as_slice() else {
        return Err("missing duplicate options".into());
    };
    assert_eq!(index.prompt_value, json!(0));
    assert_eq!(first.value, second.value);
    assert!(
        matches!(&choice.kind, GraphWidgetKind::Combo { values, .. } if values == &["red", "green"])
    );
    Ok(())
}

#[test]
fn task679_math_matches_pinned_source_and_limits() -> Result<(), Box<dyn Error>> {
    let bytes = include_bytes!("../fixtures/nodes/utilities-comfy-node-0077/math-source.json");
    assert_eq!(
        format!("{:x}", Sha256::digest(bytes)),
        "a18ca1e1072da1ba1f3bf3225b114cf0182fd6f88f109c791f77f885059ca69b"
    );
    let fixture: Value = serde_json::from_slice(bytes)?;
    let registry = generated_native_node_registry_projection(None)?;
    let node = registry
        .node("ComfyMathExpression")
        .ok_or("missing math node")?;
    let descriptor = registry
        .descriptor("ComfyMathExpression")
        .ok_or("missing math descriptor")?;
    let [dynamic] = descriptor.dynamic_inputs.as_slice() else {
        return Err("expected one math input group".into());
    };
    assert_eq!((dynamic.minimum_count, dynamic.maximum_count), (1, 26));
    assert_eq!(dynamic.input.cardinality, NativePortCardinality::Mapped);
    let (_, authority) = CpuWorkspaceAuthority::create_backend(1)?;
    let attempt = AttemptId(Uuid::from_u128(0x67955));
    let generation = NativeHandleStoreGeneration::with_capacities(1, 1)?;
    let store = generation.handle_store_for_attempt(attempt);
    let context = |cancellation| {
        Ok::<_, Box<dyn Error>>(sim_nodes::NativeNodeContext::new(
            PromptId(Uuid::from_u128(0x67956)),
            attempt,
            NodeId::from("10"),
            cancellation,
            authority.authorize_workspace(0)?,
            store.clone(),
        )?)
    };
    let mut inputs = BTreeMap::new();
    for (name, value) in fixture["inputs"].as_object().ok_or("missing variables")? {
        inputs.insert(format!("values.{name}"), numeric_fixture_value(value)?);
    }
    let cases = fixture["cases"].as_array().ok_or("missing math cases")?;
    assert_eq!(cases.len(), 80);
    for case in cases {
        inputs.insert(
            "expression".to_owned(),
            numeric_fixture_value(&case["expression"])?,
        );
        let outcome =
            smol::block_on(node.execute(context(CancellationToken::default())?, inputs.clone()));
        if case.get("error").is_some() {
            assert_eq!(
                outcome
                    .expect_err(&format!("invalid expression {case}"))
                    .code,
                "invalid_node_inputs",
                "{case}"
            );
            continue;
        }
        let NativeNodeOutcome::Values {
            outputs,
            ui,
            effects,
        } = outcome.map_err(|error| format!("{case}: {error}"))?
        else {
            return Err("unexpected math outcome".into());
        };
        let expected = case["result"]
            .as_array()
            .ok_or("missing math result")?
            .iter()
            .map(numeric_fixture_value)
            .collect::<Result<Vec<_>, _>>()?;
        assert_eq!(outputs, expected, "{case}");
        assert!(ui.is_none() && effects.is_empty());
    }
    for expression in [
        "a.real".to_owned(),
        "other(a)".to_owned(),
        "a; b".to_owned(),
        "a+".repeat(80) + "b",
        "a".repeat(16_385),
        "2 ** 10000".to_owned(),
        "2 << 128".to_owned(),
    ] {
        inputs.insert(
            "expression".to_owned(),
            numeric_fixture_value(&json!(expression))?,
        );
        let error =
            smol::block_on(node.execute(context(CancellationToken::default())?, inputs.clone()))
                .expect_err("unsupported expression");
        assert_eq!(error.code, "invalid_node_inputs");
    }
    let cancelled = CancellationToken::default();
    assert!(cancelled.cancel());
    let error =
        smol::block_on(node.execute(context(cancelled)?, inputs)).expect_err("cancelled math");
    assert_eq!(error.kind, NativeNodeFailureKind::Interrupted);
    Ok(())
}

#[test]
fn task679_math_workflow_survives_cache_and_restart() -> Result<(), Box<dyn Error>> {
    let workflow = sim_runtime::WorkflowFormatDocument::parse(include_bytes!(
        "../fixtures/nodes/utilities-comfy-node-0077/math-workflow.json"
    ))?;
    assert!(workflow.validation_issues().is_empty());
    let frontend = generated_native_frontend_descriptors(None)?;
    let submission = graph_to_prompt(&workflow, &frontend, "task679-math")?;
    let plan = compile_generated_native_prompt(submission.clone(), None)?;
    verify_preview_plan(
        plan,
        json!({"text":["271.625"]}),
        numeric_fixture_value(&json!("271.625"))?,
    )?;
    let mut mapped = submission;
    let node = mapped
        .prompt
        .0
        .get_mut(&NodeId::from("10"))
        .ok_or("missing math")?;
    node.inputs.insert("values.a".to_owned(), json!([1, 2, 3]));
    node.inputs.insert("values.b".to_owned(), json!([100]));
    let plan = compile_generated_native_prompt(mapped, None)?;
    verify_preview_plan(
        plan,
        json!([{"text":["101.0"]},{"text":["102.0"]},{"text":["103.0"]}]),
        NativeValue::List {
            values: ["101.0", "102.0", "103.0"]
                .into_iter()
                .map(|text| numeric_fixture_value(&json!(text)))
                .collect::<Result<_, _>>()?,
        },
    )
}

#[test]
fn task679_create_list_matches_source_and_enforces_port_bounds() -> Result<(), Box<dyn Error>> {
    let bytes =
        include_bytes!("../fixtures/nodes/utilities-comfy-node-0077/create-list-source.json");
    assert_eq!(
        format!("{:x}", Sha256::digest(bytes)),
        "9fc3e6dac2b7b476883bbde2eed7568c20a04724290b321266cedc9c773c0f5e"
    );
    let fixture: Value = serde_json::from_slice(bytes)?;
    let registry = generated_native_node_registry_projection(None)?;
    let node = registry.node("CreateList").ok_or("missing CreateList")?;
    let descriptor = registry
        .descriptor("CreateList")
        .ok_or("missing list descriptor")?;
    let [dynamic] = descriptor.dynamic_inputs.as_slice() else {
        return Err("expected one autogrow group".into());
    };
    assert_eq!(fixture["minimum"], dynamic.minimum_count);
    let ports = (dynamic.start_index..dynamic.start_index + dynamic.maximum_count)
        .map(|index| dynamic.name_template.replace("{index}", &index.to_string()))
        .collect::<Vec<_>>();
    assert_eq!(fixture["ports"], json!(ports));
    assert!(dynamic.input.required && !dynamic.input.allows_literal && !dynamic.input.lazy);
    assert_eq!(dynamic.input.cardinality, NativePortCardinality::List);
    assert_eq!(
        dynamic.input.accepted_types.members(),
        &[NativeValueType::Any]
    );
    assert!(
        matches!(descriptor.outputs.as_slice(), [output] if output.is_list && output.produced_type == NativeValueType::Any)
    );
    let (_, authority) = CpuWorkspaceAuthority::create_backend(1)?;
    let attempt = AttemptId(Uuid::from_u128(0x67953));
    let generation = NativeHandleStoreGeneration::with_capacities(1, 1)?;
    let store = generation.handle_store_for_attempt(attempt);
    let context = |cancellation| {
        Ok::<_, Box<dyn Error>>(sim_nodes::NativeNodeContext::new(
            PromptId(Uuid::from_u128(0x67954)),
            attempt,
            NodeId::from("10"),
            cancellation,
            authority.authorize_workspace(0)?,
            store.clone(),
        )?)
    };
    let list = |source: &Value| -> Result<NativeValue, Box<dyn Error>> {
        Ok(NativeValue::List {
            values: source
                .as_array()
                .ok_or("missing list values")?
                .iter()
                .map(numeric_fixture_value)
                .collect::<Result<_, _>>()?,
        })
    };
    let cases = fixture["cases"].as_array().ok_or("missing list cases")?;
    assert_eq!(cases.len(), 4);
    for case in cases {
        let mut inputs = BTreeMap::new();
        for (name, values) in case["inputs"].as_object().ok_or("missing inputs")? {
            inputs.insert(format!("inputs.{name}"), list(values)?);
        }
        let NativeNodeOutcome::Values {
            outputs,
            ui,
            effects,
        } = smol::block_on(node.execute(context(CancellationToken::default())?, inputs))?
        else {
            return Err("unexpected list outcome".into());
        };
        assert_eq!(outputs, vec![list(&case["result"])?]);
        assert!(ui.is_none() && effects.is_empty());
    }
    let first = "inputs.input0".to_owned();
    for inputs in [
        BTreeMap::from([("inputs.input1".to_owned(), list(&json!([]))?)]),
        BTreeMap::from([(first.clone(), numeric_fixture_value(&json!(1))?)]),
        BTreeMap::from([
            (first, list(&json!([]))?),
            ("inputs.input10".to_owned(), list(&json!([]))?),
        ]),
    ] {
        let error = smol::block_on(node.execute(context(CancellationToken::default())?, inputs))
            .expect_err("invalid input");
        assert_eq!(error.code, "invalid_node_inputs");
    }
    let cancelled = CancellationToken::default();
    assert!(cancelled.cancel());
    let error = smol::block_on(node.execute(context(cancelled)?, BTreeMap::new()))
        .expect_err("cancelled list");
    assert_eq!(error.kind, NativeNodeFailureKind::Interrupted);
    Ok(())
}

#[test]
fn task679_create_list_maps_saved_links_through_cache_and_restart() -> Result<(), Box<dyn Error>> {
    let workflow = sim_runtime::WorkflowFormatDocument::parse(include_bytes!(
        "../fixtures/nodes/utilities-comfy-node-0077/create-list-workflow.json"
    ))?;
    assert!(workflow.validation_issues().is_empty());
    let frontend = generated_native_frontend_descriptors(None)?;
    let submission = graph_to_prompt(&workflow, &frontend, "task679-list")?;
    let list = NodeId::from("10");
    let plan = compile_generated_native_prompt(submission.clone(), None)?;
    let mut incomplete = plan.clone();
    incomplete
        .nodes
        .get_mut(&list)
        .ok_or("missing list node")?
        .inputs
        .remove("inputs.input0");
    assert!(incomplete.validate_integrity().is_err());
    for name in [
        "inputs.input01",
        "inputs.input+1",
        "input1",
        "inputs.input10",
        "inputs.input-1",
    ] {
        let mut invalid = submission.clone();
        let node = invalid.prompt.0.get_mut(&list).ok_or("missing list")?;
        let link = node
            .inputs
            .remove("inputs.input1")
            .ok_or("missing second input")?;
        node.inputs.insert(name.to_owned(), link);
        assert!(
            compile_generated_native_prompt(invalid, None).is_err(),
            "{name}"
        );
    }
    verify_preview_plan(
        plan,
        json!([{"text":["314.125"]},{"text":["-42.5"]}]),
        NativeValue::List {
            values: vec![
                numeric_fixture_value(&json!("314.125"))?,
                numeric_fixture_value(&json!("-42.5"))?,
            ],
        },
    )
}

#[test]
fn task679_list_types_reach_mapped_inputs_and_revalidate_after_restore()
-> Result<(), Box<dyn Error>> {
    let workflow = sim_runtime::WorkflowFormatDocument::parse(include_bytes!(
        "../fixtures/nodes/utilities-comfy-node-0077/list-math-workflow.json"
    ))?;
    assert!(workflow.validation_issues().is_empty());
    let frontend = generated_native_frontend_descriptors(None)?;
    let mut submission = graph_to_prompt(&workflow, &frontend, "task679-list-math")?;
    let plan = compile_generated_native_prompt(submission.clone(), None)?;
    let mut mismatched = plan.clone();
    let Some(InputBinding::Link { output_index, .. }) = mismatched
        .nodes
        .get_mut(&NodeId::from("10"))
        .and_then(|node| node.inputs.get_mut("inputs.input1"))
    else {
        return Err("missing list link".into());
    };
    *output_index = 1;
    assert!(mismatched.validate_integrity().is_err());
    let check = |plan, expected: [&str; 2]| {
        verify_preview_plan(
            plan,
            json!([{"text":[expected[0]]},{"text":[expected[1]]}]),
            NativeValue::List {
                values: expected
                    .into_iter()
                    .map(|text| numeric_fixture_value(&json!(text)))
                    .collect::<Result<_, _>>()?,
            },
        )
    };
    check(plan, ["628.25", "-85.0"])?;
    let mut converted = submission.clone();
    let convert = converted
        .prompt
        .0
        .get_mut(&NodeId::from("11"))
        .ok_or("missing conversion target")?;
    convert.class_type = "ComfyNumberConvert".into();
    convert.inputs = BTreeMap::from([("value".to_owned(), json!(["10", 0]))]);
    check(
        compile_generated_native_prompt(converted, None)?,
        ["314.125", "-42.5"],
    )?;
    let mut resolutions = submission.clone();
    for (node, value) in [("7", 1), ("9", 4)] {
        resolutions
            .prompt
            .0
            .get_mut(&NodeId::from(node))
            .ok_or("missing list source")?
            .inputs
            .insert("value".into(), json!(value));
    }
    let list_inputs = &mut resolutions
        .prompt
        .0
        .get_mut(&NodeId::from("10"))
        .ok_or("missing integer list")?
        .inputs;
    list_inputs.insert("inputs.input0".into(), json!(["7", 1]));
    list_inputs.insert("inputs.input1".into(), json!(["9", 1]));
    let resolution = resolutions
        .prompt
        .0
        .get_mut(&NodeId::from("11"))
        .ok_or("missing resolution target")?;
    resolution.class_type = "ResolutionSelector".into();
    resolution.inputs = BTreeMap::from([
        ("megapixels".into(), json!(["10", 0])),
        ("aspect_ratio".into(), json!("1:1 (Square)")),
        ("multiple".into(), json!(16)),
    ]);
    check(
        compile_generated_native_prompt(resolutions, None)?,
        ["1024", "2048"],
    )?;
    let list = NodeId::from("10");
    submission
        .prompt
        .0
        .get_mut(&list)
        .ok_or("missing list")?
        .inputs
        .insert("inputs.input1".into(), json!(["9", 1]));
    assert!(compile_generated_native_prompt(submission.clone(), None).is_err());
    submission
        .prompt
        .0
        .get_mut(&list)
        .ok_or("missing list")?
        .inputs
        .insert("inputs.input0".into(), json!(["7", 1]));
    let mut nested = submission
        .prompt
        .0
        .get(&list)
        .ok_or("missing list")?
        .clone();
    nested.inputs = BTreeMap::from([("inputs.input0".to_owned(), json!(["10", 0]))]);
    submission.prompt.0.insert(NodeId::from("12"), nested);
    submission
        .prompt
        .0
        .get_mut(&NodeId::from("11"))
        .ok_or("missing math")?
        .inputs
        .insert("values.a".into(), json!(["12", 0]));
    check(
        compile_generated_native_prompt(submission.clone(), None)?,
        ["628.0", "-84.0"],
    )?;
    let incompatible = submission
        .prompt
        .0
        .get_mut(&NodeId::from("11"))
        .ok_or("missing math")?;
    incompatible
        .inputs
        .insert("expression".into(), json!(["12", 0]));
    assert!(compile_generated_native_prompt(submission, None).is_err());
    Ok(())
}

#[test]
fn task679_preview_workflow_survives_cache_and_restart() -> Result<(), Box<dyn Error>> {
    let workflow = sim_runtime::WorkflowFormatDocument::parse(include_bytes!(
        "../fixtures/nodes/utilities-comfy-node-0077/preview-any-workflow.json"
    ))?;
    assert!(workflow.validation_issues().is_empty());
    let frontend = generated_native_frontend_descriptors(None)?;
    let submission = graph_to_prompt(&workflow, &frontend, "task679-preview")?;
    let plan = compile_generated_native_prompt(submission, None)?;
    verify_preview_plan(
        plan,
        json!({"text":["314.125"]}),
        numeric_fixture_value(&json!("314.125"))?,
    )
}

fn verify_preview_plan(
    plan: CompiledPlan,
    expected_ui: Value,
    expected_output: NativeValue,
) -> Result<(), Box<dyn Error>> {
    let persisted: CompiledPlan = serde_json::from_slice(&serde_json::to_vec(&plan)?)?;
    persisted.validate_integrity()?;
    let preview = NodeId::from("8");
    assert_eq!(
        persisted.output_nodes.as_slice(),
        std::slice::from_ref(&preview)
    );
    let (backend, authority) = CpuWorkspaceAuthority::create_backend(1024)?;
    let backend = Arc::new(backend);
    let executor = || {
        NativeImageExecutor::new_with_generated_registry(
            PROFILE_ID,
            BTreeMap::new(),
            true,
            backend.clone(),
        )
    };
    let run = |executor: &NativeImageExecutor, plan: &CompiledPlan, attempt| {
        Ok::<_, Box<dyn Error>>(executor.execute_blocking(
            plan,
            AttemptId(Uuid::from_u128(attempt)),
            CancellationToken::default(),
            0,
            authority.authorize_workspace(0)?,
        )?)
    };
    let original = executor()?;
    let first = run(&original, &plan, 0x67950)?;
    let cached = run(&original, &persisted, 0x67951)?;
    let recovered = run(&executor()?, &persisted, 0x67952)?;
    for execution in [&first, &cached, &recovered] {
        assert_eq!(
            execution.report.state,
            AttemptState::Succeeded,
            "{:?}",
            execution.report.error
        );
        assert_eq!(
            execution.report.ui_outputs.get(&preview),
            Some(&expected_ui)
        );
        assert_eq!(
            execution.report.outputs.get(&preview),
            Some(&vec![expected_output.clone()])
        );
        assert!(execution.output_proposals.is_empty());
    }
    assert!(cached.report.cache_hits > first.report.cache_hits);
    Ok(())
}

#[test]
fn task679_numeric_workflow_preserves_links_cache_and_png_output() -> Result<(), Box<dyn Error>> {
    let workflow = sim_runtime::WorkflowFormatDocument::parse(include_bytes!(
        "../fixtures/nodes/utilities-comfy-node-0077/numeric-utilities-workflow.json"
    ))?;
    assert!(workflow.validation_issues().is_empty());
    let frontend = generated_native_frontend_descriptors(None)?;
    let submission = graph_to_prompt(&workflow, &frontend, "task679-numeric")?;
    let plan = compile_generated_native_prompt(submission, None)?;
    for (target, input, origin, port) in [
        ("6", "megapixels", "7", 0),
        ("2", "width", "6", 0),
        ("2", "height", "6", 1),
    ] {
        assert!(matches!(
            plan.nodes.get(&NodeId::from(target)).and_then(|node| node.inputs.get(input)),
            Some(InputBinding::Link { source, output_index, .. }) if source == &NodeId::from(origin) && *output_index == port
        ));
    }
    verify_utility_workflow(
        plan,
        (768, 512),
        vec![
            numeric_fixture_value(&json!(768))?,
            numeric_fixture_value(&json!(512))?,
        ],
    )
}

#[test]
fn task679_resolution_accepts_integer_literals_on_float_ports() -> Result<(), Box<dyn Error>> {
    verify_integer_megapixels(json!(1))
}

#[test]
fn task679_resolution_accepts_integer_links_on_float_ports() -> Result<(), Box<dyn Error>> {
    verify_integer_megapixels(json!(["7", 1]))
}

fn verify_integer_megapixels(megapixels: Value) -> Result<(), Box<dyn Error>> {
    let workflow = sim_runtime::WorkflowFormatDocument::parse(include_bytes!(
        "../fixtures/nodes/utilities-comfy-node-0077/numeric-utilities-workflow.json"
    ))?;
    let frontend = generated_native_frontend_descriptors(None)?;
    let mut submission = graph_to_prompt(&workflow, &frontend, "task679-integer")?;
    let nodes = &mut submission.prompt.0;
    let converter = nodes
        .get_mut(&NodeId::from("7"))
        .ok_or("missing converter")?;
    converter.inputs.insert("value".to_owned(), json!("1"));
    let selector = nodes
        .get_mut(&NodeId::from("6"))
        .ok_or("missing selector")?;
    selector.inputs.insert("megapixels".to_owned(), megapixels);
    selector
        .inputs
        .insert("aspect_ratio".to_owned(), json!("1:1 (Square)"));
    let plan = compile_generated_native_prompt(submission, None)?;
    verify_utility_workflow(
        plan,
        (1024, 1024),
        vec![numeric_fixture_value(&json!(1024))?; 2],
    )
}

#[test]
fn task679_color_picker_workflow_preserves_links_cache_and_png_output() -> Result<(), Box<dyn Error>>
{
    let workflow = sim_runtime::WorkflowFormatDocument::parse(include_bytes!(
        "../fixtures/nodes/utilities-comfy-node-0077/color-picker-workflow.json"
    ))?;
    assert!(workflow.validation_issues().is_empty());
    let frontend = generated_native_frontend_descriptors(None)?;
    let submission = graph_to_prompt(&workflow, &frontend, "task679-color-picker")?;
    let plan = compile_generated_native_prompt(submission, None)?;
    let color_node = NodeId::from("6");
    assert!(matches!(
        plan.nodes.get(&NodeId::from("2")).and_then(|node| node.inputs.get("width")),
        Some(InputBinding::Link { source, output_index: 0, .. }) if source == &color_node
    ));
    let expected_color = vec![
        NativeValue::Primitive {
            value: NativePrimitive::Integer(32),
        },
        NativeValue::Primitive {
            value: NativePrimitive::String("#000020".to_owned()),
        },
    ];
    verify_utility_workflow(plan, (32, 16), expected_color)
}

fn verify_utility_workflow(
    plan: CompiledPlan,
    dimensions: (u32, u32),
    expected_values: Vec<NativeValue>,
) -> Result<(), Box<dyn Error>> {
    let persisted: CompiledPlan = serde_json::from_slice(&serde_json::to_vec(&plan)?)?;
    persisted.validate_integrity()?;

    let input = encode_png_frame(
        &[0.25, 0.5, 0.75, 1.0, 0.0, 0.5],
        1,
        1,
        2,
        3,
        0,
        &BTreeMap::new(),
        PngLimits::default(),
    )?;
    let assets = BTreeMap::from([("fixture.png".to_owned(), input)]);
    let (backend, authority) = CpuWorkspaceAuthority::create_backend(128 * 1024 * 1024)?;
    let backend = Arc::new(backend);
    let executor = NativeImageExecutor::new_with_generated_registry(
        PROFILE_ID,
        assets.clone(),
        true,
        backend.clone(),
    )?;
    let run = |executor: &NativeImageExecutor, plan: &CompiledPlan, attempt| {
        Ok::<_, Box<dyn Error>>(executor.execute_blocking(
            plan,
            AttemptId(Uuid::from_u128(attempt)),
            CancellationToken::default(),
            0,
            authority.authorize_workspace(64 * 1024 * 1024)?,
        )?)
    };
    let first = run(&executor, &plan, 0x67910)?;
    let cached = run(&executor, &persisted, 0x67911)?;
    let replacement =
        NativeImageExecutor::new_with_generated_registry(PROFILE_ID, assets, true, backend)?;
    let recovered = run(&replacement, &persisted, 0x67912)?;
    assert!(cached.report.cache_hits > first.report.cache_hits);

    let mut first_pngs = Vec::new();
    for (index, execution) in [first, cached, recovered].into_iter().enumerate() {
        assert_eq!(
            execution.report.state,
            AttemptState::Succeeded,
            "{:?}",
            execution.report.error
        );
        assert_eq!(
            execution.report.outputs.get(&NodeId::from("6")),
            Some(&expected_values)
        );
        assert_eq!(execution.output_proposals.len(), 2);
        let pngs: Vec<_> = execution
            .output_proposals
            .iter()
            .map(|proposal| proposal.output().content().to_vec())
            .collect();
        for png in &pngs {
            let image = sim_media::decode_png(png, PngLimits::default())?;
            assert_eq!((image.width, image.height), dimensions);
        }
        if index == 0 {
            first_pngs = pngs;
        } else {
            assert_eq!(first_pngs, pngs);
        }
    }
    Ok(())
}

#[derive(Deserialize)]
struct BoundingBoxCase {
    width: u64,
    height: u64,
    editor_state: Value,
    background: Option<[u64; 4]>,
    pixels: Value,
    elements: Value,
    ui: Value,
    shape: [u64; 4],
    rgb_sha256: String,
}

fn box_reference() -> Result<Vec<BoundingBoxCase>, Box<dyn Error>> {
    let bytes =
        include_bytes!("../fixtures/nodes/utilities-comfy-node-0077/bounding-boxes-source.json");
    assert_eq!(
        format!("{:x}", Sha256::digest(bytes)),
        "63429eb66ec98b13ddfcc17f2a1c2f7d09dcc2eab5dd7f1ce0a7f94e484c7648"
    );
    Ok(serde_json::from_slice(bytes)?)
}

fn preview_digest(pixels: &[f32]) -> String {
    let rgb = pixels
        .iter()
        .map(|value| (value * 255.).round() as u8)
        .collect::<Vec<_>>();
    format!("{:x}", Sha256::digest(rgb))
}

#[test]
fn task679_boxes_match_source_and_revoke_partial_results() -> Result<(), Box<dyn Error>> {
    let registry = generated_native_node_registry_projection(None)?;
    let node = registry
        .node("CreateBoundingBoxes")
        .ok_or("missing CreateBoundingBoxes")?;
    let memory_limit = 64 * 1024 * 1024;
    let (backend, authority) = CpuWorkspaceAuthority::create_backend(memory_limit)?;
    let backend = Arc::new(backend);
    let attempt = AttemptId(Uuid::from_u128(0x67981));
    let make_context =
        |generation: &NativeHandleStoreGeneration, cancellation| -> Result<_, Box<dyn Error>> {
            let scratch = authority.authorize_workspace(memory_limit)?;
            let node_id = NodeId::from("boxes");
            let identity = sim_nodes::NativeNodeServiceIdentity::checked(
                Uuid::from_u128(0x67982),
                attempt,
                node_id.clone(),
            )?;
            let compute = sim_nodes::NativeNodeComputeSession::checked(
                identity,
                backend.clone(),
                StreamId::DEFAULT,
                &scratch,
            )?;
            Ok(sim_nodes::NativeNodeContext::new_with_services(
                PromptId(Uuid::from_u128(0x67983)),
                attempt,
                node_id,
                cancellation,
                scratch,
                generation.handle_store_for_attempt(attempt),
                sim_nodes::NativeNodeServices::checked(None, None, Some(compute))?,
            )?)
        };
    for (index, case) in box_reference()?.into_iter().enumerate() {
        let generation = NativeHandleStoreGeneration::with_capacities(3, memory_limit as usize)?;
        let store = generation.handle_store_for_attempt(attempt);
        let cancellation = CancellationToken::default();
        let mut inputs = BTreeMap::from([
            (
                "width".to_owned(),
                numeric_fixture_value(&json!(case.width))?,
            ),
            (
                "height".to_owned(),
                numeric_fixture_value(&json!(case.height))?,
            ),
            (
                "editor_state".to_owned(),
                NativeValue::PreservedUnknown {
                    type_name: "BOUNDING_BOXES".into(),
                    value: case.editor_state,
                },
            ),
        ]);
        if index == 0 {
            let tiny = NativeHandleStoreGeneration::with_capacity(1)?;
            assert!(
                smol::block_on(
                    node.execute(make_context(&tiny, cancellation.clone())?, inputs.clone())
                )
                .is_err()
            );
            assert!(tiny.is_empty());
            let cancelled = CancellationToken::default();
            assert!(cancelled.cancel());
            assert!(matches!(
                smol::block_on(node.execute(make_context(&generation, cancelled)?, inputs.clone())),
                Err(NativeNodeFailure {
                    kind: NativeNodeFailureKind::Interrupted,
                    ..
                })
            ));
            for (key, value) in [
                ("width", numeric_fixture_value(&json!(63))?),
                ("height", numeric_fixture_value(&json!(16385))?),
                (
                    "editor_state",
                    NativeValue::PreservedUnknown {
                        type_name: "BOUNDING_BOXES".into(),
                        value: json!([{"width":"invalid"}]),
                    },
                ),
                ("background", numeric_fixture_value(&json!(1))?),
            ] {
                let mut invalid = inputs.clone();
                invalid.insert(key.to_owned(), value);
                assert!(
                    smol::block_on(
                        node.execute(make_context(&generation, cancellation.clone())?, invalid)
                    )
                    .is_err()
                );
                assert!(generation.is_empty());
            }
        }
        if let Some(shape @ [batch, height, width, channels]) = case.background {
            let execution = backend.execution_context(
                StreamId::DEFAULT,
                authority.authorize_workspace(memory_limit)?,
                &cancellation,
            );
            let values = (0..shape.iter().product::<u64>())
                .map(|index| (index % 256) as f32 / 255.)
                .collect::<Vec<_>>();
            let image = ImageTensor::from_f32(
                &backend, &execution, batch, height, width, channels, &values,
            )?;
            let value = store.publish(
                NativeStoredPayload::Tensor(Arc::new(NativeTensorPayload::from_image(
                    NativeTensorRole::Image,
                    image,
                )?)),
                &cancellation,
            )?;
            inputs.insert("background".into(), NativeValue::Handle { value });
        }
        let result =
            smol::block_on(node.execute(make_context(&generation, cancellation.clone())?, inputs))?;
        result.validate()?;
        let NativeNodeOutcome::Values {
            outputs,
            ui,
            effects,
        } = result
        else {
            return Err("missing bounding box values".into());
        };
        assert!(effects.is_empty());
        assert_eq!(ui, Some(case.ui));
        let [
            NativeValue::Handle { value: preview },
            NativeValue::Handle { value: boxes },
            elements,
        ] = outputs.as_slice()
        else {
            return Err("unexpected box outputs".into());
        };
        assert_eq!(
            elements,
            &NativeValue::PreservedUnknown {
                type_name: "ARRAY".into(),
                value: case.elements
            }
        );
        let boxes = store.resolve(
            boxes,
            &NativeHandleType::new(NativeHandleKind::StructuredCompute, "BOUNDING_BOX")?,
            &cancellation,
        )?;
        let NativeStoredPayload::BoundingBox(boxes) = boxes.as_ref() else {
            return Err("missing box frames".into());
        };
        let frames=boxes.frames().iter().map(|frame|frame.iter().map(|item|json!({"x":item.x() as i64,"y":item.y() as i64,"width":item.width() as i64,"height":item.height() as i64})).collect::<Vec<_>>()).collect::<Vec<_>>();
        assert_eq!(json!(frames), case.pixels);
        let preview = store.resolve(
            preview,
            &NativeHandleType::new(NativeHandleKind::Image, "IMAGE")?,
            &cancellation,
        )?;
        let NativeStoredPayload::Tensor(tensor) = preview.as_ref() else {
            return Err("missing box preview".into());
        };
        let image = tensor.image().ok_or("missing preview image")?;
        let [batch, height, width, channels] = case.shape;
        assert_eq!(image.dimensions()?, (batch, height, width, channels));
        assert_eq!(
            preview_digest(image.as_f32_slice()?),
            case.rgb_sha256,
            "case {index}"
        );
    }
    Ok(())
}

#[test]
fn task679_boxes_workflow_survives_cache_and_restart() -> Result<(), Box<dyn Error>> {
    verify_box_workflow(
        include_bytes!("../fixtures/nodes/utilities-comfy-node-0077/bounding-boxes-workflow.json"),
        "task679-boxes",
        None,
    )
}

#[test]
fn task605_draw_workflow_survives_cache_and_restart() -> Result<(), Box<dyn Error>> {
    let expected = detection_cases()?
        .into_iter()
        .nth(1)
        .ok_or("missing drawing case")?;
    verify_box_workflow(
        include_bytes!("../fixtures/nodes/image-detection-comfy-node-0136/draw-workflow.json"),
        "task605-draw",
        Some(expected),
    )
}

fn verify_box_workflow(
    bytes: &[u8],
    name: &str,
    drawn: Option<DetectionCase>,
) -> Result<(), Box<dyn Error>> {
    let workflow = sim_runtime::WorkflowFormatDocument::parse(bytes)?;
    assert!(workflow.validation_issues().is_empty());
    let frontend = generated_native_frontend_descriptors(None)?;
    let submission = graph_to_prompt(&workflow, &frontend, name)?;
    let plan = compile_generated_native_prompt(submission, None)?;
    let persisted: CompiledPlan = serde_json::from_slice(&serde_json::to_vec(&plan)?)?;
    persisted.validate_integrity()?;
    let (backend, authority) = CpuWorkspaceAuthority::create_backend(64 * 1024 * 1024)?;
    let backend = Arc::new(backend);
    let executor = || {
        NativeImageExecutor::new_with_generated_registry(
            PROFILE_ID,
            BTreeMap::new(),
            true,
            backend.clone(),
        )
    };
    let run = |executor: &NativeImageExecutor, plan: &CompiledPlan, attempt| {
        Ok::<_, Box<dyn Error>>(executor.execute_blocking(
            plan,
            AttemptId(Uuid::from_u128(attempt)),
            CancellationToken::default(),
            0,
            authority.authorize_workspace(32 * 1024 * 1024)?,
        )?)
    };
    let reference = box_reference()?
        .into_iter()
        .nth(1)
        .ok_or("missing box fixture")?;
    let original = executor()?;
    let first = run(&original, &plan, 0x67984)?;
    let cached = run(&original, &persisted, 0x67985)?;
    let recovered = run(&executor()?, &persisted, 0x67986)?;
    for result in [&first, &cached, &recovered] {
        assert_eq!(
            result.report.state,
            AttemptState::Succeeded,
            "{:?}",
            result.report.error
        );
        assert_eq!(
            result.report.ui_outputs.get(&NodeId::from("1")),
            Some(&reference.ui)
        );
        let [proposal] = result.output_proposals.as_slice() else {
            return Err("missing preview PNG".into());
        };
        let png = sim_media::decode_png(proposal.output().content(), PngLimits::default())?;
        if let Some(expected) = &drawn {
            let [_, height, width, _] = expected.shape;
            assert_eq!(
                (u64::from(png.width), u64::from(png.height)),
                (width, height)
            );
            assert_eq!(preview_digest(&png.pixels_bhwc), expected.digest);
        } else {
            assert_eq!((png.width, png.height), (320, 192));
            assert_eq!(preview_digest(&png.pixels_bhwc), reference.rgb_sha256);
        }
    }
    assert!(cached.report.cache_hits > first.report.cache_hits);
    Ok(())
}

#[derive(Deserialize)]
struct CurveReference {
    histograms: Vec<HistogramReference>,
    curves: Vec<CurveCase>,
}

#[derive(Deserialize)]
struct HistogramReference {
    shape: [u64; 4],
    pixels: Vec<f32>,
    bins: [BTreeMap<usize, u64>; 5],
}

#[derive(Deserialize)]
struct CurveCase {
    input: Value,
    points: Value,
    class: String,
    lut: Vec<f32>,
}

fn curve_reference() -> Result<CurveReference, Box<dyn Error>> {
    let bytes =
        include_bytes!("../fixtures/nodes/utilities-comfy-node-0077/curve-utilities-source.json");
    assert_eq!(
        format!("{:x}", Sha256::digest(bytes)),
        "8a2fadf2282eac64279c2d0f17accc4a2596d6477679a45c51b1d037d444932d"
    );
    Ok(serde_json::from_slice(bytes)?)
}

#[test]
fn task679_histograms_and_curve_ui_match_source() -> Result<(), Box<dyn Error>> {
    let registry = generated_native_node_registry_projection(None)?;
    let histogram = registry
        .node("ImageHistogram")
        .ok_or("missing Image Histogram")?;
    let editor = registry.node("CurveEditor").ok_or("missing Curve Editor")?;
    let reference = curve_reference()?;
    let (backend, authority) = CpuWorkspaceAuthority::create_backend(1024 * 1024)?;
    let generation = NativeHandleStoreGeneration::with_capacities(8, 1024 * 1024)?;
    let attempt = AttemptId(Uuid::from_u128(0x67905));
    let store = generation.handle_store_for_attempt(attempt);
    let context = |name: &str, cancellation| {
        Ok::<_, Box<dyn Error>>(sim_nodes::NativeNodeContext::new(
            PromptId(Uuid::from_u128(0x67906)),
            attempt,
            NodeId(name.to_owned()),
            cancellation,
            authority.authorize_workspace(1024 * 1024)?,
            store.clone(),
        )?)
    };
    let curve_input = |value: Value| NativeValue::PreservedUnknown {
        type_name: "CURVE".to_owned(),
        value,
    };
    for case in &reference.histograms {
        let cancellation = CancellationToken::default();
        let execution = backend.execution_context(
            StreamId::DEFAULT,
            authority.authorize_workspace(1024 * 1024)?,
            &cancellation,
        );
        let [batch, height, width, channels] = case.shape;
        let image = ImageTensor::from_f32(
            &backend,
            &execution,
            batch,
            height,
            width,
            channels,
            &case.pixels,
        )?;
        let handle = store.publish(
            NativeStoredPayload::Tensor(Arc::new(NativeTensorPayload::from_image(
                NativeTensorRole::Image,
                image,
            )?)),
            &cancellation,
        )?;
        let inputs = BTreeMap::from([("image".to_owned(), NativeValue::Handle { value: handle })]);
        let result = smol::block_on(
            histogram.execute(context("histogram", cancellation.clone())?, inputs.clone()),
        )?;
        result.validate()?;
        let NativeNodeOutcome::Values {
            outputs,
            ui,
            effects,
        } = result
        else {
            return Err("histogram produced no values".into());
        };
        assert!(ui.is_none() && effects.is_empty());
        assert_eq!(outputs.len(), case.bins.len());
        for (value, expected) in outputs.iter().zip(&case.bins) {
            let counts = (0..256)
                .map(|index| expected.get(&index).copied().unwrap_or_default())
                .collect::<Vec<_>>();
            assert_eq!(
                value,
                &NativeValue::PreservedUnknown {
                    type_name: "HISTOGRAM".to_owned(),
                    value: json!(counts)
                }
            );
            let inputs = BTreeMap::from([
                ("curve".to_owned(), curve_input(json!([[1, 0], [0, 1]]))),
                ("histogram".to_owned(), value.clone()),
            ]);
            let result =
                smol::block_on(editor.execute(context("editor", cancellation.clone())?, inputs))?;
            result.validate()?;
            let NativeNodeOutcome::Values {
                outputs,
                ui,
                effects,
            } = result
            else {
                return Err("curve produced no values".into());
            };
            assert_eq!(ui, Some(json!({"histogram": counts})));
            assert_eq!(
                outputs,
                [curve_input(
                    json!({"points":[[0.0,1.0],[1.0,0.0]],"interpolation":"monotone_cubic"})
                )]
            );
            assert!(effects.is_empty());
        }
        assert!(cancellation.cancel());
        let failure =
            smol::block_on(histogram.execute(context("histogram", cancellation)?, inputs))
                .expect_err("cancelled histogram");
        assert_eq!(failure.kind, NativeNodeFailureKind::Interrupted);
    }
    for case in &reference.curves {
        let inputs = BTreeMap::from([("curve".to_owned(), curve_input(case.input.clone()))]);
        let result = smol::block_on(
            editor.execute(context("editor", CancellationToken::default())?, inputs),
        )?;
        let NativeNodeOutcome::Values {
            outputs,
            ui,
            effects,
        } = result
        else {
            return Err("curve produced no values".into());
        };
        assert!(ui.is_none() && effects.is_empty());
        let interpolation = match case.class.as_str() {
            "LinearCurve" => "linear",
            "MonotoneCubicCurve" => "monotone_cubic",
            _ => return Err("unsupported curve reference".into()),
        };
        assert_eq!(
            outputs,
            [curve_input(
                json!({"points":case.points,"interpolation":interpolation})
            )]
        );
    }
    let cancelled = CancellationToken::default();
    assert!(cancelled.cancel());
    let malformed = BTreeMap::from([("curve".to_owned(), curve_input(json!([[1.0]])))]);
    let failure = smol::block_on(editor.execute(context("editor", cancelled)?, malformed.clone()))
        .expect_err("cancelled editor");
    assert_eq!(failure.kind, NativeNodeFailureKind::Interrupted);
    let failure =
        smol::block_on(editor.execute(context("editor", CancellationToken::default())?, malformed))
            .expect_err("missing y coordinate");
    assert_eq!(failure.code, "invalid_node_inputs");
    Ok(())
}

#[derive(Debug)]
struct CurveProbe(Vec<f32>);

impl sim_tensor::NativeShaderExecutor for CurveProbe {
    fn configuration_identity(&self) -> String {
        "task679-curve-probe".to_owned()
    }

    fn execute(
        &self,
        request: &sim_tensor::NativeShaderRequest,
        backend: &CpuBackend,
        context: &ExecutionContext<'_>,
    ) -> Result<sim_tensor::NativeShaderResult, sim_tensor::NativeShaderError> {
        assert_eq!(request.curves.as_slice(), std::slice::from_ref(&self.0));
        let image = ImageTensor::from_f32(backend, context, 1, 1, 2, 4, &[0.5; 8])?;
        Ok(sim_tensor::NativeShaderResult {
            outputs: vec![image; sim_tensor::MAX_SHADER_OUTPUTS],
            pass_count: 1,
        })
    }
}

#[test]
fn task679_curve_reaches_shader_through_persisted_graph_and_cache() -> Result<(), Box<dyn Error>> {
    let input = encode_png_frame(
        &[0.25, 0.5, 0.75, 1.0, 0.0, 0.5],
        1,
        1,
        2,
        3,
        0,
        &BTreeMap::new(),
        PngLimits::default(),
    )?;
    let assets = BTreeMap::from([("fixture.png".to_owned(), input)]);
    let (backend, authority) = CpuWorkspaceAuthority::create_backend(128 * 1024 * 1024)?;
    let backend = Arc::new(backend);
    let frontend = generated_native_frontend_descriptors(None)?;
    let mut workflow: Value = serde_json::from_slice(include_bytes!(
        "../fixtures/nodes/utilities-comfy-node-0077/curve-utilities-workflow.json"
    ))?;
    for case in curve_reference()?.curves {
        *workflow
            .pointer_mut("/nodes/2/widgets_values/0")
            .ok_or("missing curve literal")? = case.input;
        let document = sim_runtime::WorkflowFormatDocument::parse(&serde_json::to_vec(&workflow)?)?;
        assert!(document.validation_issues().is_empty());
        let submission = graph_to_prompt(&document, &frontend, "task679-curve")?;
        let plan = compile_generated_native_prompt(submission, None)?;
        let persisted: CompiledPlan = serde_json::from_slice(&serde_json::to_vec(&plan)?)?;
        persisted.validate_integrity()?;
        let executor = || -> Result<_, Box<dyn Error>> {
            Ok(NativeImageExecutor::new_with_generated_registry(
                PROFILE_ID,
                assets.clone(),
                true,
                backend.clone(),
            )?
            .with_shader_executor(Arc::new(CurveProbe(case.lut.clone()))))
        };
        let run = |executor: &NativeImageExecutor, attempt| {
            Ok::<_, Box<dyn Error>>(executor.execute_blocking(
                &persisted,
                AttemptId(Uuid::from_u128(attempt)),
                CancellationToken::default(),
                0,
                authority.authorize_workspace(64 * 1024 * 1024)?,
            )?)
        };
        let first_executor = executor()?;
        let first = run(&first_executor, 0x67940)?;
        assert_eq!(
            first.report.state,
            AttemptState::Succeeded,
            "{:?}",
            first.report.error
        );
        let cached = run(&first_executor, 0x67941)?;
        let recovered = run(&executor()?, 0x67942)?;
        assert!(cached.report.cache_hits > first.report.cache_hits);
        for execution in [first, cached, recovered] {
            assert_eq!(
                execution.report.state,
                AttemptState::Succeeded,
                "{:?}",
                execution.report.error
            );
            let histogram = execution
                .report
                .outputs
                .get(&NodeId::from("2"))
                .and_then(|values| values.get(1))
                .ok_or("missing luminance")?;
            let NativeValue::PreservedUnknown { value, .. } = histogram else {
                return Err("wrong luminance type".into());
            };
            assert_eq!(
                execution.report.ui_outputs.get(&NodeId::from("3")),
                Some(&json!({"histogram":value}))
            );
        }
    }
    Ok(())
}

#[derive(Deserialize)]
struct ImageCreationCase {
    inputs: BTreeMap<String, Value>,
    shape: [u64; 4],
    dimensions: [u64; 3],
    digest: String,
}

#[derive(Deserialize)]
struct ImageScalingCase {
    name: String,
    inputs: BTreeMap<String, Value>,
    source: [u64; 4],
    shape: [u64; 4],
    stride: usize,
    samples: Vec<f32>,
}

#[test]
fn task597_creation_and_task614_scaling_match_pinned_sources() -> Result<(), Box<dyn Error>> {
    let creation = include_bytes!("../fixtures/nodes/image-comfy-node-0160/creation.json");
    let scaling = include_bytes!("../fixtures/nodes/image-upscaling-comfy-node-0262/scaling.json");
    assert_eq!(
        format!("{:x}", Sha256::digest(creation)),
        "c84a5230428635a8209753dd396173d9acc54daef343888f4dc471e306a1837f"
    );
    assert_eq!(
        format!("{:x}", Sha256::digest(scaling)),
        "25ff0bda416f6b37fafc39862653a261062e2dbc33fc2d2ed3301367a879c9f4"
    );
    let registry = generated_native_node_registry_projection(None)?;
    let memory_limit = 64 * 1024 * 1024;
    let (backend, authority) = CpuWorkspaceAuthority::create_backend(memory_limit)?;
    let backend = Arc::new(backend);
    let attempt = AttemptId(Uuid::from_u128(0x59701));
    let generation = NativeHandleStoreGeneration::with_capacities(96, memory_limit as usize)?;
    let store = generation.handle_store_for_attempt(attempt);
    let cancellation = CancellationToken::default();
    let context = |name: &str, token| {
        image_test_context(name, token, attempt, &backend, &authority, &generation)
    };
    let execute = |name: &str,
                   inputs: BTreeMap<String, NativeValue>|
     -> Result<Vec<NativeValue>, Box<dyn Error>> {
        let implementation = registry.node(name).ok_or("missing image binding")?;
        let context = context(name, cancellation.clone())?;
        assert!(
            implementation
                .demanded_lazy_inputs(&context, &inputs)?
                .is_empty()
        );
        let result = smol::block_on(implementation.execute(context, inputs))?;
        result.validate()?;
        let NativeNodeOutcome::Values {
            outputs,
            ui,
            effects,
        } = result
        else {
            return Err("missing image outputs".into());
        };
        assert!(effects.is_empty() && ui.is_none());
        Ok(outputs)
    };
    let image = |outputs: &[NativeValue]| -> Result<ImageTensor, Box<dyn Error>> {
        let [NativeValue::Handle { value }] = outputs else {
            return Err("expected one image".into());
        };
        let resolved = store.resolve(
            value,
            &NativeHandleType::new(NativeHandleKind::Image, "IMAGE")?,
            &cancellation,
        )?;
        let NativeStoredPayload::Tensor(tensor) = resolved.as_ref() else {
            return Err("expected tensor".into());
        };
        Ok(tensor.image().ok_or("missing image")?.clone())
    };
    let inputs = |values: BTreeMap<String, Value>| {
        values
            .into_iter()
            .map(|(name, value)| Ok((name, numeric_fixture_value(&value)?)))
            .collect::<Result<BTreeMap<_, _>, Box<dyn Error>>>()
    };
    for name in [
        "EmptyImage",
        "GetImageSize",
        "ImageScaleBy",
        "ImageScaleToMaxDimension",
        "ImageScaleToTotalPixels",
    ] {
        let descriptor = registry
            .descriptor(name)
            .ok_or("missing image descriptor")?;
        descriptor.validate_exact_schema_v2()?;
        assert_eq!(
            descriptor.cache,
            sim_nodes::NativeCachePolicy::InputIdentity
        );
        assert_eq!(descriptor.effect, sim_nodes::NativeEffectClass::Pure);
        assert!(
            descriptor
                .inputs
                .iter()
                .all(|port| !port.lazy && port.cardinality == NativePortCardinality::Mapped)
        );
        let token = CancellationToken::default();
        assert!(token.cancel());
        assert!(matches!(
            smol::block_on(
                registry
                    .node(name)
                    .ok_or("node")?
                    .execute(context(name, token)?, BTreeMap::new())
            ),
            Err(NativeNodeFailure {
                kind: NativeNodeFailureKind::Interrupted,
                ..
            })
        ));
        assert!(execute(name, BTreeMap::new()).is_err());
    }
    for case in serde_json::from_slice::<Vec<ImageCreationCase>>(creation)? {
        let outputs = execute("EmptyImage", inputs(case.inputs)?)?;
        let tensor = image(&outputs)?;
        assert_eq!(tensor.tensor().descriptor().shape(), case.shape);
        let mut digest = Sha256::new();
        for sample in tensor.as_f32_slice()? {
            digest.update(sample.to_le_bytes());
        }
        assert_eq!(format!("{:x}", digest.finalize()), case.digest);
        let size = execute(
            "GetImageSize",
            BTreeMap::from([("image".into(), outputs.first().ok_or("image")?.clone())]),
        )?;
        assert_eq!(
            size,
            case.dimensions.map(|value| NativeValue::Primitive {
                value: NativePrimitive::UnsignedInteger(value)
            })
        );
    }
    for case in serde_json::from_slice::<Vec<ImageScalingCase>>(scaling)? {
        let [batch, height, width, channels] = case.source;
        let pixels = (0..case.source.iter().product::<u64>())
            .map(|index| ((index * 37 + 13) % 256) as f32 / 255.)
            .collect::<Vec<_>>();
        let execution = backend.execution_context(
            StreamId::DEFAULT,
            authority.authorize_workspace(memory_limit)?,
            &cancellation,
        );
        let source = ImageTensor::from_f32(
            &backend, &execution, batch, height, width, channels, &pixels,
        )?;
        let value = store.publish(
            NativeStoredPayload::Tensor(Arc::new(NativeTensorPayload::from_image(
                NativeTensorRole::Image,
                source,
            )?)),
            &cancellation,
        )?;
        let mut parameters = inputs(case.inputs)?;
        parameters.insert("image".into(), NativeValue::Handle { value });
        let output = image(&execute(&case.name, parameters.clone())?)?;
        assert_eq!(output.tensor().descriptor().shape(), case.shape);
        let actual = output.as_f32_slice()?.iter().step_by(case.stride);
        assert_eq!(actual.len(), case.samples.len());
        let maximum_error = actual
            .zip(case.samples)
            .map(|(left, right)| (left - right).abs())
            .reduce(f32::max)
            .ok_or("no samples")?;
        assert!(output.as_f32_slice()?.iter().all(|value| value.is_finite()));
        assert!(
            maximum_error <= 0.00001,
            "{} {:?} {:?} max error {maximum_error}",
            case.name,
            case.source,
            parameters.get("upscale_method")
        );
        let (field, invalid) = match case.name.as_str() {
            "ImageScaleBy" => ("scale_by", json!(0.01)),
            "ImageScaleToMaxDimension" => ("largest_size", json!(0)),
            _ => ("resolution_steps", json!(256)),
        };
        parameters.insert(field.to_owned(), numeric_fixture_value(&invalid)?);
        assert!(execute(&case.name, parameters).is_err());
    }
    for (width, height, batch, color) in [
        (0, 1, 1, 0),
        (1, 16385, 1, 0),
        (1, 1, 4097, 0),
        (1, 1, 1, 0x1000000),
        (16384, 16384, 4096, 0),
    ] {
        assert!(
            execute(
                "EmptyImage",
                inputs(serde_json::from_value(
                    json!({"width":width,"height":height,"batch_size":batch,"color":color})
                )?)?
            )
            .is_err()
        );
    }
    Ok(())
}

#[test]
fn task597_size_and_task614_scales_survive_replay_and_restart() -> Result<(), Box<dyn Error>> {
    let workflow = sim_runtime::WorkflowFormatDocument::parse(include_bytes!(
        "../fixtures/nodes/image-comfy-node-0160/size-workflow.json"
    ))?;
    assert!(
        workflow.validation_issues().is_empty(),
        "{:?}",
        workflow.validation_issues()
    );
    let frontend = generated_native_frontend_descriptors(None)?;
    let mut submission = graph_to_prompt(&workflow, &frontend, "task597-size")?;
    let plan = compile_generated_native_prompt(submission.clone(), None)?;
    let persisted: CompiledPlan = serde_json::from_slice(&serde_json::to_vec(&plan)?)?;
    persisted.validate_integrity()?;
    let (backend, authority) = CpuWorkspaceAuthority::create_backend(64 * 1024 * 1024)?;
    let backend = Arc::new(backend);
    let executor = || {
        NativeImageExecutor::new_with_generated_registry(
            PROFILE_ID,
            BTreeMap::new(),
            true,
            backend.clone(),
        )
    };
    let run = |executor: &NativeImageExecutor, plan: &CompiledPlan, attempt| {
        Ok::<_, Box<dyn Error>>(executor.execute_blocking(
            plan,
            AttemptId(Uuid::from_u128(attempt)),
            CancellationToken::default(),
            0,
            authority.authorize_workspace(32 * 1024 * 1024)?,
        )?)
    };
    let original = executor()?;
    let first = run(&original, &plan, 0x59710)?;
    let cached = run(&original, &persisted, 0x59711)?;
    let recovered = run(&executor()?, &persisted, 0x59712)?;
    for result in [&first, &cached, &recovered] {
        assert_eq!(
            result.report.state,
            AttemptState::Succeeded,
            "{:?}",
            result.report.error
        );
        let progress = result
            .report
            .events
            .iter()
            .filter_map(|event| {
                let sim_runtime::AttemptEventKind::ProgressText { text } = &event.kind else {
                    return None;
                };
                Some((event.node_id.as_ref()?, text.as_str()))
            })
            .collect::<Vec<_>>();
        assert_eq!(
            progress,
            vec![(
                &NodeId::from("5"),
                "width: 304, height: 208\n batch size: 1"
            )]
        );
        assert_eq!(
            result.report.ui_outputs.get(&NodeId::from("6")),
            Some(&json!({"text":["304"]}))
        );
        let [proposal] = result.output_proposals.as_slice() else {
            return Err("expected one PNG".into());
        };
        let png = sim_media::decode_png(proposal.output().content(), PngLimits::default())?;
        assert_eq!((png.width, png.height), (304, 208));
        assert!(
            png.pixels_bhwc
                .chunks_exact(3)
                .all(|pixel| pixel == [32. / 255., 169. / 255., 237. / 255.])
        );
    }
    assert!(cached.report.cache_hits > first.report.cache_hits);
    let nodes = &mut submission.prompt.0;
    nodes.remove(&NodeId::from("7"));
    nodes
        .get_mut(&NodeId::from("1"))
        .ok_or("empty image")?
        .inputs
        .insert("width".into(), json!(["10", 0]));
    for (identifier, width) in [("8", 9), ("9", 6)] {
        nodes.insert(
            NodeId::from(identifier),
            sim_types::PromptNode {
                class_type: "ComfyNumberConvert".into(),
                inputs: BTreeMap::from([("value".into(), json!(width))]),
                unknown: BTreeMap::new(),
            },
        );
    }
    nodes.insert(
        NodeId::from("10"),
        sim_types::PromptNode {
            class_type: "CreateList".into(),
            inputs: BTreeMap::from([
                ("inputs.input0".into(), json!(["8", 1])),
                ("inputs.input1".into(), json!(["9", 1])),
            ]),
            unknown: BTreeMap::new(),
        },
    );
    let mapped = compile_generated_native_prompt(submission, None)?;
    for attempt in [0x59713, 0x59714] {
        let result = run(&original, &mapped, attempt)?;
        assert_eq!(
            result.report.state,
            AttemptState::Succeeded,
            "{:?}",
            result.report.error
        );
        assert_eq!(
            result.report.ui_outputs.get(&NodeId::from("6")),
            Some(&json!([{"text":["304"]},{"text":["256"]}]))
        );
        let texts = result
            .report
            .events
            .iter()
            .filter_map(|event| match &event.kind {
                sim_runtime::AttemptEventKind::ProgressText { text } => Some(text.as_str()),
                _ => None,
            })
            .collect::<Vec<_>>();
        if attempt == 0x59713 {
            assert_eq!(
                texts,
                [
                    "width: 304, height: 208\n batch size: 1",
                    "width: 256, height: 256\n batch size: 1"
                ]
            );
        } else {
            assert_eq!(texts, ["width: 256, height: 256\n batch size: 1"]);
        }
    }
    Ok(())
}

fn image_test_context(
    name: &str,
    token: CancellationToken,
    attempt: AttemptId,
    backend: &Arc<CpuBackend>,
    authority: &CpuWorkspaceAuthority,
    generation: &NativeHandleStoreGeneration,
) -> Result<sim_nodes::NativeNodeContext, Box<dyn Error>> {
    let memory_limit = 64 * 1024 * 1024;
    let scratch = authority.authorize_workspace(memory_limit)?;
    let node_id = NodeId::from(name);
    let identity = sim_nodes::NativeNodeServiceIdentity::checked(
        Uuid::from_u128(0x59702),
        attempt,
        node_id.clone(),
    )?;
    let compute = sim_nodes::NativeNodeComputeSession::checked(
        identity,
        backend.clone(),
        StreamId::DEFAULT,
        &scratch,
    )?;
    Ok(sim_nodes::NativeNodeContext::new_with_services(
        PromptId(Uuid::from_u128(0x59703)),
        attempt,
        node_id,
        token,
        scratch,
        generation.handle_store_for_attempt(attempt),
        sim_nodes::NativeNodeServices::checked(None, None, Some(compute))?,
    )?)
}

#[derive(Deserialize)]
struct DetectionBox {
    x: f64,
    y: f64,
    width: f64,
    height: f64,
    label: Option<String>,
    score: Option<f64>,
}

#[derive(Deserialize)]
struct DetectionCase {
    source: Option<[u64; 4]>,
    frames: Vec<Vec<DetectionBox>>,
    shape: [u64; 4],
    digest: String,
}

fn detection_cases() -> Result<Vec<DetectionCase>, Box<dyn Error>> {
    let data = include_bytes!("../fixtures/nodes/image-detection-comfy-node-0136/detections.json");
    assert_eq!(
        format!("{:x}", Sha256::digest(data)),
        "73147201c31cb232d475980a14a2e35641e58f469923a911413c27da641edecc"
    );
    Ok(serde_json::from_slice(data)?)
}

#[test]
fn task605_draw_boxes_matches_pillow_batches_and_clipping() -> Result<(), Box<dyn Error>> {
    let registry = generated_native_node_registry_projection(None)?;
    let name = "DrawBBoxes";
    let descriptor = registry
        .descriptor(name)
        .ok_or("missing detection descriptor")?;
    descriptor.validate_exact_schema_v2()?;
    assert_eq!(
        descriptor.cache,
        sim_nodes::NativeCachePolicy::InputIdentity
    );
    assert_eq!(descriptor.effect, sim_nodes::NativeEffectClass::Pure);
    for port in &descriptor.inputs {
        assert!(!port.lazy && !port.allows_literal);
        assert_eq!(port.required, port.name == "bboxes");
        assert_eq!(port.cardinality, NativePortCardinality::Mapped);
    }
    let implementation = registry.node(name).ok_or("missing drawing node")?;
    let memory_limit = 64 * 1024 * 1024;
    let (backend, authority) = CpuWorkspaceAuthority::create_backend(memory_limit)?;
    let backend = Arc::new(backend);
    let attempt = AttemptId(Uuid::from_u128(0x60501));
    let token = CancellationToken::default();
    for (index, case) in detection_cases()?.into_iter().enumerate() {
        let generation = NativeHandleStoreGeneration::with_capacities(3, memory_limit as usize)?;
        let store = generation.handle_store_for_attempt(attempt);
        let context =
            |token| image_test_context(name, token, attempt, &backend, &authority, &generation);
        let frames = case
            .frames
            .into_iter()
            .map(|frame| {
                frame
                    .into_iter()
                    .map(|item| {
                        sim_media::NativeBoundingBox::checked(
                            item.x,
                            item.y,
                            item.width,
                            item.height,
                            item.label,
                            item.score,
                        )
                    })
                    .collect::<Result<Vec<_>, _>>()
            })
            .collect::<Result<Vec<_>, _>>()?;
        let boxes = sim_media::NativeBoundingBoxPayload::checked(frames)?;
        let handle = store.publish(NativeStoredPayload::BoundingBox(Arc::new(boxes)), &token)?;
        let mut inputs =
            BTreeMap::from([("bboxes".to_owned(), NativeValue::Handle { value: handle })]);
        if let Some(shape @ [batch, height, width, channels]) = case.source {
            let execution = backend.execution_context(
                StreamId::DEFAULT,
                authority.authorize_workspace(memory_limit)?,
                &token,
            );
            let pixels = (0..shape.iter().product::<u64>())
                .map(|element| ((element * 37 + 13) % 256) as f32 / 255.)
                .collect::<Vec<_>>();
            let image = ImageTensor::from_f32(
                &backend, &execution, batch, height, width, channels, &pixels,
            )?;
            let value = store.publish(
                NativeStoredPayload::Tensor(Arc::new(NativeTensorPayload::from_image(
                    NativeTensorRole::Image,
                    image,
                )?)),
                &token,
            )?;
            inputs.insert("image".into(), NativeValue::Handle { value });
        }
        if index == 0 {
            let cancelled = CancellationToken::default();
            assert!(cancelled.cancel());
            assert!(matches!(
                smol::block_on(implementation.execute(context(cancelled)?, inputs.clone())),
                Err(NativeNodeFailure {
                    kind: NativeNodeFailureKind::Interrupted,
                    ..
                })
            ));
            assert!(
                smol::block_on(implementation.execute(context(token.clone())?, BTreeMap::new()))
                    .is_err()
            );
            let mut wrong = inputs.clone();
            wrong.insert(
                "image".into(),
                inputs.get("bboxes").ok_or("box handle")?.clone(),
            );
            assert!(
                smol::block_on(implementation.execute(context(token.clone())?, wrong)).is_err()
            );
        }
        let outcome = smol::block_on(implementation.execute(context(token.clone())?, inputs))?;
        outcome.validate()?;
        let NativeNodeOutcome::Values {
            outputs,
            ui: None,
            effects,
        } = outcome
        else {
            return Err("unexpected drawing results".into());
        };
        assert!(effects.is_empty());
        let [NativeValue::Handle { value }] = outputs.as_slice() else {
            return Err("missing drawn image".into());
        };
        let result = store.resolve(
            value,
            &NativeHandleType::new(NativeHandleKind::Image, "IMAGE")?,
            &token,
        )?;
        let NativeStoredPayload::Tensor(tensor) = result.as_ref() else {
            return Err("missing drawing tensor".into());
        };
        assert_eq!(tensor.tensor().descriptor().shape(), case.shape);
        assert_eq!(
            preview_digest(tensor.image().ok_or("image")?.as_f32_slice()?),
            case.digest,
            "case {index}"
        );
    }
    Ok(())
}

#[derive(Deserialize)]
struct SplatCountCase {
    batch: u64,
    padded: u64,
    counts: Option<Vec<u64>>,
    count: u64,
    text: String,
    node_id: String,
}

impl SplatCountCase {
    fn payload(
        &self,
        backend: &CpuBackend,
        execution: &ExecutionContext<'_>,
    ) -> Result<sim_media::NativeSplatPayload, Box<dyn Error>> {
        let tensor = |shape: &[u64], data: &[f32]| {
            tensor_from_f32_with_context_exact_native(
                backend,
                shape,
                data,
                DType::F32,
                backend.device(),
                execution,
            )
        };
        let mut scales = Vec::new();
        let mut rotations = Vec::new();
        for batch in 0..self.batch {
            let count = self
                .counts
                .as_ref()
                .and_then(|counts| counts.get(batch as usize))
                .copied()
                .unwrap_or(self.padded);
            for item in 0..self.padded {
                let active = if item < count { 1.0 } else { 0.0 };
                scales.extend([active; 3]);
                rotations.extend([active, 0.0, 0.0, 0.0]);
            }
        }
        let shape = |channels| [self.batch, self.padded, channels];
        Ok(sim_media::NativeSplatPayload::checked(
            sdpose_tensor(backend, &shape(3), execution)?,
            tensor(&shape(3), &scales)?,
            tensor(&shape(4), &rotations)?,
            sdpose_tensor(backend, &shape(1), execution)?,
            sdpose_tensor(backend, &[self.batch, self.padded, 1, 3], execution)?,
            self.counts.clone(),
        )?)
    }
}

#[derive(Debug, Default)]
struct RecordedProgress(std::sync::OnceLock<(AttemptId, NodeId, String)>);

impl sim_nodes::NativeProgressSink for RecordedProgress {
    fn publish(
        &self,
        context: &sim_nodes::NativeNodeContext,
        text: sim_nodes::NativeProgressText,
    ) -> Result<(), NativeNodeFailure> {
        self.0
            .set((
                context.attempt_id,
                context.node_id.clone(),
                text.as_str().to_owned(),
            ))
            .map_err(|_| NativeNodeFailure {
                kind: NativeNodeFailureKind::Failure,
                code: "duplicate_progress".into(),
                message: "Expected a single count message".into(),
                retryable: false,
            })
    }
}

#[test]
fn task585_splat_count_preserves_active_rows_handles_and_hidden_identity()
-> Result<(), Box<dyn Error>> {
    let registry = generated_native_node_registry_projection(None)?;
    let name = "GetSplatCount";
    let descriptor = registry
        .descriptor(name)
        .ok_or("missing count descriptor")?;
    descriptor.validate_exact_schema_v2()?;
    assert_eq!(
        descriptor.cache,
        sim_nodes::NativeCachePolicy::InputIdentity
    );
    let [input] = descriptor.inputs.as_slice() else {
        return Err("unexpected splat input schema".into());
    };
    assert!(!input.allows_literal && input.required && !input.lazy);
    assert_eq!(input.cardinality, NativePortCardinality::Mapped);
    let implementation = registry.node(name).ok_or("missing count node")?;
    let cases: Vec<SplatCountCase> = serde_json::from_slice(include_bytes!(
        "../fixtures/nodes/three-d-splat-comfy-node-0172/splat-count.json"
    ))?;
    assert_eq!(cases.len(), 7);
    let memory_limit = 64 * 1024 * 1024;
    let (backend, authority) = CpuWorkspaceAuthority::create_backend(memory_limit)?;
    let backend = Arc::new(backend);
    let token = CancellationToken::default();
    let execution = backend.execution_context(
        StreamId::DEFAULT,
        authority.authorize_workspace(memory_limit)?,
        &token,
    );
    for (ordinal, case) in cases.into_iter().enumerate() {
        let attempt = AttemptId(Uuid::from_u128(0x58500 + ordinal as u128));
        let generation = NativeHandleStoreGeneration::with_capacities(1, memory_limit as usize)?;
        let store = generation.handle_store_for_attempt(attempt);
        let value = store.publish(
            NativeStoredPayload::Splat(Arc::new(case.payload(&backend, &execution)?)),
            &token,
        )?;
        let handle = NativeValue::Handle { value };
        let inputs = BTreeMap::from([("splat".to_owned(), handle.clone())]);
        let progress = Arc::new(RecordedProgress::default());
        let context = |generation, token| {
            Ok::<_, Box<dyn Error>>(
                image_test_context(
                    &case.node_id,
                    token,
                    attempt,
                    &backend,
                    &authority,
                    generation,
                )?
                .with_progress_sink(progress.clone()),
            )
        };
        let cancelled = CancellationToken::default();
        assert!(cancelled.cancel());
        assert!(matches!(
            smol::block_on(
                implementation.execute(context(&generation, cancelled)?, inputs.clone())
            ),
            Err(NativeNodeFailure {
                kind: NativeNodeFailureKind::Interrupted,
                ..
            })
        ));
        let restart = NativeHandleStoreGeneration::new()?;
        assert!(
            smol::block_on(
                implementation.execute(context(&restart, token.clone())?, inputs.clone())
            )
            .is_err()
        );
        assert!(
            smol::block_on(
                implementation.execute(context(&generation, token.clone())?, BTreeMap::new())
            )
            .is_err()
        );
        assert!(progress.0.get().is_none());
        let outcome =
            smol::block_on(implementation.execute(context(&generation, token.clone())?, inputs))?;
        let NativeNodeOutcome::Values {
            outputs,
            ui,
            effects,
        } = outcome
        else {
            return Err("count failed".into());
        };
        assert!(ui.is_none() && effects.is_empty());
        assert_eq!(
            outputs,
            [
                handle,
                NativeValue::Primitive {
                    value: NativePrimitive::UnsignedInteger(case.count)
                }
            ]
        );
        assert_eq!(
            progress.0.get(),
            Some(&(attempt, NodeId(case.node_id), case.text))
        );
    }
    Ok(())
}

#[derive(Deserialize)]
struct SplatCodecs {
    source: [Vec<f32>; 5],
    cases: Vec<SplatCodecCase>,
}

#[derive(Deserialize)]
struct SplatCodecCase {
    format: String,
    length: usize,
    chunks: Vec<(usize, String)>,
    decoded: [Vec<f32>; 5],
}

impl SplatCodecCase {
    fn bytes(&self) -> Result<Vec<u8>, Box<dyn Error>> {
        let mut bytes = vec![0; self.length];
        for (offset, encoded) in &self.chunks {
            for (index, pair) in encoded.as_bytes().chunks_exact(2).enumerate() {
                *bytes.get_mut(*offset + index).ok_or("fixture offset")? =
                    u8::from_str_radix(std::str::from_utf8(pair)?, 16)?;
            }
        }
        Ok(bytes)
    }

    fn compare(
        &self,
        payload: &sim_media::NativeSplatPayload,
        backend: &CpuBackend,
        execution: &ExecutionContext<'_>,
    ) -> Result<(), Box<dyn Error>> {
        let tensors = [
            payload.positions(),
            payload.scales(),
            payload.rotations(),
            payload.opacity(),
            payload.spherical_harmonics(),
        ];
        for (tensor, expected) in tensors.into_iter().zip(&self.decoded) {
            let values = tensor_to_f32_with_context_exact_native(backend, tensor, execution)?;
            assert_eq!(values.len(), expected.len());
            for (actual, expected) in values.iter().zip(expected) {
                assert!(
                    (actual - expected).abs() < 2e-6,
                    "{} {actual} differs from {expected}",
                    self.format
                );
            }
        }
        Ok(())
    }
}

#[test]
fn task585_splat_files_match_four_pinned_readers_and_three_writers() -> Result<(), Box<dyn Error>> {
    use sim_media::{
        NativeFile3DFormat as Format, NativeFile3DPayload, NativeFile3DRole as Role,
        NativeSplatPayload,
    };
    let fixture: SplatCodecs = serde_json::from_slice(include_bytes!(
        "../fixtures/nodes/three-d-splat-comfy-node-0172/splat-codecs.json"
    ))?;
    assert_eq!(fixture.cases.len(), 4);
    let registry = generated_native_node_registry_projection(None)?;
    let memory_limit = 64 * 1024 * 1024;
    let (backend, authority) = CpuWorkspaceAuthority::create_backend(memory_limit)?;
    let backend = Arc::new(backend);
    let token = CancellationToken::default();
    let execution = backend.execution_context(
        StreamId::DEFAULT,
        authority.authorize_workspace(memory_limit)?,
        &token,
    );
    let tensor = |shape: &[u64], values: &[f32]| {
        tensor_from_f32_with_context_exact_native(
            &backend,
            shape,
            values,
            DType::F32,
            backend.device(),
            &execution,
        )
    };
    let [positions, scales, rotations, opacity, harmonics] = fixture.source;
    let source = Arc::new(NativeSplatPayload::checked(
        tensor(&[1, 2, 3], &positions)?,
        tensor(&[1, 2, 3], &scales)?,
        tensor(&[1, 2, 4], &rotations)?,
        tensor(&[1, 2, 1], &opacity)?,
        tensor(&[1, 2, 4, 3], &harmonics)?,
        None,
    )?);
    for name in ["File3DToSplat", "SplatToFile3D"] {
        let descriptor = registry
            .descriptor(name)
            .ok_or("missing splat converter descriptor")?;
        descriptor.validate_exact_schema_v2()?;
        assert!(descriptor.inputs.iter().all(|port| port.required
            && !port.lazy
            && port.allows_literal == (port.name == "format")));
    }
    for (ordinal, case) in fixture.cases.into_iter().enumerate() {
        let attempt = AttemptId(Uuid::from_u128(0x58520 + ordinal as u128));
        let generation = NativeHandleStoreGeneration::with_capacities(5, memory_limit as usize)?;
        let store = generation.handle_store_for_attempt(attempt);
        let run = |name: &str,
                   inputs: BTreeMap<String, NativeValue>|
         -> Result<sim_nodes::NativeResolvedPayload, Box<dyn Error>> {
            let implementation = registry.node(name).ok_or("missing codec")?;
            let context =
                |token| image_test_context(name, token, attempt, &backend, &authority, &generation);
            let cancelled = CancellationToken::default();
            assert!(cancelled.cancel());
            assert!(matches!(
                smol::block_on(implementation.execute(context(cancelled)?, inputs.clone())),
                Err(NativeNodeFailure {
                    kind: NativeNodeFailureKind::Interrupted,
                    ..
                })
            ));
            let invocation = context(token.clone())?;
            let scratch = invocation.scratch.clone();
            let result = smol::block_on(implementation.execute(invocation, inputs))?;
            assert_eq!(scratch.in_use_bytes(), 0);
            assert!(scratch.peak_bytes() > 0);
            let NativeNodeOutcome::Values {
                outputs,
                ui,
                effects,
            } = result
            else {
                return Err("no converter output".into());
            };
            assert!(ui.is_none() && effects.is_empty());
            let [NativeValue::Handle { value }] = outputs.as_slice() else {
                return Err("expected one handle".into());
            };
            Ok(store.resolve(value, value.handle_type(), &token)?)
        };
        let (role, format) = match case.format.as_str() {
            "ply" => (Role::Ply, Format::Ply),
            "ksplat" => (Role::Ksplat, Format::Ksplat),
            "splat" => (Role::Splat, Format::Splat),
            "spz" => (Role::Spz, Format::Spz),
            _ => return Err("unsupported fixture format".into()),
        };
        let bytes = case.bytes()?;
        let input = NativeFile3DPayload::checked(role, format, bytes.clone())?;
        let limited = backend.execution_context(
            StreamId::DEFAULT,
            authority.authorize_workspace(32)?,
            &token,
        );
        assert!(sim_media::splat_from_file(&input, &backend, &limited).is_err());
        assert_eq!(limited.scratch.in_use_bytes(), 0);
        let (other, _) = CpuWorkspaceAuthority::create_backend(memory_limit)?;
        assert!(sim_media::splat_from_file(&input, &other, &execution).is_err());
        let value = store.publish(NativeStoredPayload::File3D(Arc::new(input)), &token)?;
        let decoded = run(
            "File3DToSplat",
            BTreeMap::from([("model_3d".into(), NativeValue::Handle { value })]),
        )?;
        let NativeStoredPayload::Splat(splat) = decoded.as_ref() else {
            return Err("expected splat".into());
        };
        case.compare(splat, &backend, &execution)?;
        let value = store.publish(NativeStoredPayload::Splat(source.clone()), &token)?;
        let encode = || {
            run(
                "SplatToFile3D",
                BTreeMap::from([
                    (
                        "splat".into(),
                        NativeValue::Handle {
                            value: value.clone(),
                        },
                    ),
                    (
                        "format".into(),
                        NativeValue::Primitive {
                            value: NativePrimitive::String(case.format.clone()),
                        },
                    ),
                ]),
            )
        };
        if format == Format::Splat {
            assert!(encode().is_err());
            continue;
        }
        let encoded = encode()?;
        let NativeStoredPayload::File3D(file) = encoded.as_ref() else {
            return Err("expected 3D file".into());
        };
        assert_eq!(file.format(), format);
        assert_eq!(file.role(), Role::SplatAny);
        if format == Format::Ksplat {
            assert_eq!(file.bytes(), bytes);
        }
        let again = sim_media::splat_from_file(file, &backend, &execution)?;
        case.compare(&again, &backend, &execution)?;
        assert_eq!(
            file.bytes(),
            sim_media::splat_to_file(&source, format, &backend, &execution)?.bytes()
        );
    }
    Ok(())
}

#[derive(Deserialize)]
struct SplatBatch {
    batch: u64,
    width: u64,
    coefficients: u64,
    counts: Option<Vec<u64>>,
    fields: [Vec<f32>; 5],
}

impl SplatBatch {
    fn materialize(
        &self,
        backend: &CpuBackend,
        execution: &ExecutionContext<'_>,
    ) -> Result<sim_media::NativeSplatPayload, Box<dyn Error>> {
        let tensor = |shape: &[u64], values: &[f32]| {
            tensor_from_f32_with_context_exact_native(
                backend,
                shape,
                values,
                DType::F32,
                backend.device(),
                execution,
            )
        };
        let [positions, scales, rotations, opacity, harmonics] = &self.fields;
        let shape = |channels| [self.batch, self.width, channels];
        Ok(sim_media::NativeSplatPayload::checked(
            tensor(&shape(3), positions)?,
            tensor(&shape(3), scales)?,
            tensor(&shape(4), rotations)?,
            tensor(&shape(1), opacity)?,
            tensor(&[self.batch, self.width, self.coefficients, 3], harmonics)?,
            self.counts.clone(),
        )?)
    }
}

#[derive(Deserialize)]
struct SplatMergeCase {
    inputs: BTreeMap<String, SplatBatch>,
    output: Option<SplatBatch>,
}

#[test]
fn task585_splat_merge_respects_socket_order_active_lengths_and_sh_padding()
-> Result<(), Box<dyn Error>> {
    let registry = generated_native_node_registry_projection(None)?;
    let name = "MergeSplat";
    let descriptor = registry
        .descriptor(name)
        .ok_or("missing MergeSplat descriptor")?;
    descriptor.validate_exact_schema_v2()?;
    let [dynamic] = descriptor.dynamic_inputs.as_slice() else {
        return Err(format!("unexpected dynamic ports {descriptor:?}").into());
    };
    assert_eq!(dynamic.name_template, "splats.splat{index}");
    assert_eq!(
        (
            dynamic.start_index,
            dynamic.minimum_count,
            dynamic.maximum_count
        ),
        (0, 2, 32)
    );
    assert!(!dynamic.input.allows_literal);
    let implementation = registry.node(name).ok_or("missing merge")?;
    let cases: Vec<SplatMergeCase> = serde_json::from_slice(include_bytes!(
        "../fixtures/nodes/three-d-splat-comfy-node-0172/splat-merge.json"
    ))?;
    assert_eq!(cases.len(), 4);
    let memory_limit = 64 * 1024 * 1024;
    let (backend, authority) = CpuWorkspaceAuthority::create_backend(memory_limit)?;
    let backend = Arc::new(backend);
    let token = CancellationToken::default();
    let execution = backend.execution_context(
        StreamId::DEFAULT,
        authority.authorize_workspace(memory_limit)?,
        &token,
    );
    for (ordinal, case) in cases.into_iter().enumerate() {
        let attempt = AttemptId(Uuid::from_u128(0x58540 + ordinal as u128));
        let generation = NativeHandleStoreGeneration::with_capacities(
            case.inputs.len() + 1,
            memory_limit as usize,
        )?;
        let store = generation.handle_store_for_attempt(attempt);
        let mut inputs = BTreeMap::new();
        for (port, source) in case.inputs {
            let payload = source.materialize(&backend, &execution)?;
            let value = store.publish(NativeStoredPayload::Splat(Arc::new(payload)), &token)?;
            inputs.insert(port, NativeValue::Handle { value });
        }
        let invoke = |inputs, token| -> Result<_, Box<dyn Error>> {
            let context =
                image_test_context(name, token, attempt, &backend, &authority, &generation)?;
            let scratch = context.scratch.clone();
            let result = smol::block_on(implementation.execute(context, inputs));
            assert_eq!(scratch.in_use_bytes(), 0);
            Ok(result)
        };
        let cancelled = CancellationToken::default();
        assert!(cancelled.cancel());
        assert!(matches!(
            invoke(inputs.clone(), cancelled)?,
            Err(NativeNodeFailure {
                kind: NativeNodeFailureKind::Interrupted,
                ..
            })
        ));
        let mut missing = inputs.clone();
        missing.remove("splats.splat1");
        assert!(invoke(missing, token.clone())?.is_err());
        let mut extra = inputs.clone();
        extra.insert(
            "splats.splat32".into(),
            inputs.get("splats.splat0").ok_or("missing first")?.clone(),
        );
        assert!(invoke(extra, token.clone())?.is_err());
        let result = invoke(inputs, token.clone())?;
        let Some(expected) = case.output else {
            assert!(result.is_err_and(|error| error.message.contains("batch size")));
            continue;
        };
        let NativeNodeOutcome::Values {
            outputs,
            ui,
            effects,
        } = result?
        else {
            return Err("no merge output".into());
        };
        assert!(ui.is_none() && effects.is_empty());
        let [NativeValue::Handle { value }] = outputs.as_slice() else {
            return Err("expected a merged splat".into());
        };
        let resolved = store.resolve(value, value.handle_type(), &token)?;
        let NativeStoredPayload::Splat(actual) = resolved.as_ref() else {
            return Err("wrong merge type".into());
        };
        let expected = expected.materialize(&backend, &execution)?;
        assert_eq!(actual.counts(), expected.counts());
        assert_eq!(
            actual.semantic_digest_sha256(),
            expected.semantic_digest_sha256()
        );
    }
    Ok(())
}

#[test]
fn task585_splat_merge_validates_dynamic_inputs_on_compile_and_restore()
-> Result<(), Box<dyn Error>> {
    let projection = generated_native_node_registry_projection(None)?;
    let descriptor = |name| {
        projection
            .descriptor(name)
            .cloned()
            .ok_or("missing splat graph descriptor")
    };
    let mut source = descriptor("File3DToSplat")?;
    source.schema_version = sim_nodes::LEGACY_NATIVE_NODE_CONTRACT_SCHEMA_VERSION;
    source.source_schema = None;
    source.class_type = "SplatFixture".to_owned();
    source.inputs.clear();
    let mut registry = sim_runtime::NativeNodeRegistry::default();
    registry.register_descriptor(source)?;
    for name in ["MergeSplat", "GetSplatCount", "PreviewAny"] {
        registry.register_descriptor(descriptor(name)?)?;
    }
    let compiler = sim_runtime::PromptCompiler::new(&registry);
    let compile = |ports: &[&str]| -> Result<CompiledPlan, Box<dyn Error>> {
        let inputs = ports
            .iter()
            .map(|name| (*name, json!(["1", 0])))
            .collect::<BTreeMap<_, _>>();
        Ok(compiler.compile(serde_json::from_value(json!({"prompt":{
            "1":{"class_type":"SplatFixture","inputs":{}},
            "2":{"class_type":"MergeSplat","inputs":inputs},
            "3":{"class_type":"GetSplatCount","inputs":{"splat":["2",0]}},
            "4":{"class_type":"PreviewAny","inputs":{"source":["3",1]}}
        }}))?)?)
    };
    let plan = compile(&["splats.splat0", "splats.splat1", "splats.splat31"])?;
    let mut restored: CompiledPlan = serde_json::from_slice(&serde_json::to_vec(&plan)?)?;
    restored.validate_integrity()?;
    restored
        .nodes
        .get_mut(&NodeId("2".into()))
        .ok_or("missing merge")?
        .inputs
        .remove("splats.splat1");
    assert!(restored.validate_integrity().is_err());
    assert!(compile(&["splats.splat0"]).is_err());
    for invalid in ["splat2", "splats.splat32", "splats.splat02"] {
        assert!(
            compile(&["splats.splat0", "splats.splat1", invalid]).is_err(),
            "{invalid}"
        );
    }
    Ok(())
}

#[derive(Deserialize)]
struct SplatTransformCase {
    source: SplatBatch,
    translate: [f64; 3],
    rotate: [f64; 3],
    scale: [f64; 3],
    output: SplatBatch,
    covariance: Vec<f32>,
}

impl SplatTransformCase {
    fn compare(
        &self,
        actual: &sim_media::NativeSplatPayload,
        backend: &CpuBackend,
        execution: &ExecutionContext<'_>,
    ) -> Result<(), Box<dyn Error>> {
        assert_eq!(
            actual.positions().descriptor().shape(),
            &[self.output.batch, self.output.width, 3]
        );
        for batch in 0..usize::try_from(self.output.batch)? {
            let expected = self
                .output
                .counts
                .as_ref()
                .map_or(Some(self.output.width), |counts| counts.get(batch).copied());
            assert_eq!(actual.active_splat_count(batch), expected);
        }
        let read = |tensor| tensor_to_f32_with_context_exact_native(backend, tensor, execution);
        let [positions, scales, rotations, opacity, harmonics] = &self.output.fields;
        let near = |left: &[f32], right: &[f32]| {
            assert_eq!(left.len(), right.len());
            for (value, expected) in left.iter().zip(right) {
                assert!(
                    (value - expected).abs() <= 2e-6 + 2e-5 * expected.abs(),
                    "{value} != {expected} for scale {:?}",
                    self.scale
                );
            }
        };
        near(&read(actual.positions())?, positions);
        assert_eq!(&read(actual.opacity())?, opacity);
        assert_eq!(&read(actual.spherical_harmonics())?, harmonics);
        let radii = read(actual.scales())?;
        let quaternions = read(actual.rotations())?;
        near(&radii, scales);
        if self.scale[0] == self.scale[1] && self.scale[1] == self.scale[2] {
            near(&quaternions, rotations);
        }
        // Eigenvectors are sign-ambiguous. Compare the actual ellipsoid, including off-diagonal terms.
        assert_eq!(self.covariance.len(), radii.len() * 3);
        for ((scale, rotation), expected) in radii
            .chunks_exact(3)
            .zip(quaternions.chunks_exact(4))
            .zip(self.covariance.chunks_exact(9))
        {
            let [w, x, y, z]: [f32; 4] = rotation.try_into()?;
            let axes = [
                [
                    1. - 2. * (y * y + z * z),
                    2. * (x * y + w * z),
                    2. * (x * z - w * y),
                ],
                [
                    2. * (x * y - w * z),
                    1. - 2. * (x * x + z * z),
                    2. * (y * z + w * x),
                ],
                [
                    2. * (x * z + w * y),
                    2. * (y * z - w * x),
                    1. - 2. * (x * x + y * y),
                ],
            ];
            let mut covariance = [0.; 9];
            for (axis, radius) in axes.into_iter().zip(scale) {
                for (product, accumulator) in axis
                    .into_iter()
                    .flat_map(|a| axis.map(move |b| a * b))
                    .zip(&mut covariance)
                {
                    *accumulator += product * radius * radius;
                }
            }
            // Quaternion rounding mixes a few ulps of the largest squared radius into each matrix entry.
            let largest = scale.iter().copied().fold(0.0_f32, f32::max);
            let tolerance = 8.0 * f32::EPSILON * largest.powi(2);
            for (value, reference) in covariance.iter().zip(expected) {
                assert!(
                    (value - reference).abs() <= tolerance,
                    "covariance {value} differs from {reference} by more than {tolerance}"
                );
            }
        }
        Ok(())
    }
}

#[test]
fn task585_splat_transforms_preserve_anisotropic_covariance_and_padded_batches()
-> Result<(), Box<dyn Error>> {
    let registry = generated_native_node_registry_projection(None)?;
    let name = "TransformSplat";
    let descriptor = registry.descriptor(name).ok_or("missing TransformSplat")?;
    descriptor.validate_exact_schema_v2()?;
    assert_eq!(descriptor.inputs.len(), 10);
    assert!(
        descriptor.inputs.iter().all(|port| port.required
            && !port.lazy
            && port.allows_literal == (port.name != "splat"))
    );
    let implementation = registry.node(name).ok_or("missing transform")?;
    let cases: Vec<SplatTransformCase> = serde_json::from_slice(include_bytes!(
        "../fixtures/nodes/three-d-splat-comfy-node-0172/splat-transform.json"
    ))?;
    assert_eq!(cases.len(), 7);
    let memory_limit = 64 * 1024 * 1024;
    let (backend, authority) = CpuWorkspaceAuthority::create_backend(memory_limit)?;
    let (other, _) = CpuWorkspaceAuthority::create_backend(memory_limit)?;
    let backend = Arc::new(backend);
    let token = CancellationToken::default();
    let execution = backend.execution_context(
        StreamId::DEFAULT,
        authority.authorize_workspace(memory_limit)?,
        &token,
    );
    for (index, case) in cases.into_iter().enumerate() {
        let source = Arc::new(case.source.materialize(&backend, &execution)?);
        let transform = |backend, execution| {
            sim_media::transform_splat(
                &source,
                case.translate,
                case.rotate,
                case.scale,
                backend,
                execution,
            )
        };
        assert!(transform(&other, &execution).is_err());
        let limited = backend.execution_context(
            StreamId::DEFAULT,
            authority.authorize_workspace(16)?,
            &token,
        );
        assert!(transform(&backend, &limited).is_err());
        assert_eq!(limited.scratch.in_use_bytes(), 0);
        let attempt = AttemptId(Uuid::from_u128(0x58550 + index as u128));
        let generation = NativeHandleStoreGeneration::with_capacities(2, memory_limit as usize)?;
        let store = generation.handle_store_for_attempt(attempt);
        let handle = store.publish(NativeStoredPayload::Splat(source.clone()), &token)?;
        let mut inputs =
            BTreeMap::from([("splat".to_owned(), NativeValue::Handle { value: handle })]);
        let number = |value| NativeValue::Primitive {
            value: NativePrimitive::Number(value),
        };
        for (name, vector) in [
            ("translate", case.translate),
            ("rotate", case.rotate),
            ("scale", case.scale),
        ] {
            for (axis, value) in ["x", "y", "z"].into_iter().zip(vector) {
                inputs.insert(format!("{name}_{axis}"), number(value));
            }
        }
        let invoke = |inputs, token| -> Result<_, Box<dyn Error>> {
            let context =
                image_test_context(name, token, attempt, &backend, &authority, &generation)?;
            let scratch = context.scratch.clone();
            let result = smol::block_on(implementation.execute(context, inputs));
            assert_eq!(scratch.in_use_bytes(), 0);
            Ok(result)
        };
        let cancelled = CancellationToken::default();
        assert!(cancelled.cancel());
        assert!(matches!(
            invoke(inputs.clone(), cancelled)?,
            Err(NativeNodeFailure {
                kind: NativeNodeFailureKind::Interrupted,
                ..
            })
        ));
        for (name, value) in [
            ("translate_x", 101.),
            ("rotate_y", f64::NAN),
            ("scale_z", 0.),
        ] {
            let mut invalid = inputs.clone();
            invalid.insert(name.into(), number(value));
            assert!(invoke(invalid, token.clone())?.is_err());
        }
        let NativeNodeOutcome::Values {
            outputs,
            ui,
            effects,
        } = invoke(inputs, token.clone())??
        else {
            return Err("missing result".into());
        };
        assert!(ui.is_none() && effects.is_empty());
        let [NativeValue::Handle { value }] = outputs.as_slice() else {
            return Err("missing transform output".into());
        };
        let resolved = store.resolve(value, value.handle_type(), &token)?;
        let NativeStoredPayload::Splat(output) = resolved.as_ref() else {
            return Err("wrong transform type".into());
        };
        assert_eq!(output.opacity().storage_id(), source.opacity().storage_id());
        assert_eq!(
            output.spherical_harmonics().storage_id(),
            source.spherical_harmonics().storage_id()
        );
        case.compare(output, &backend, &execution)?;
        assert_eq!(
            output.semantic_digest_sha256(),
            transform(&backend, &execution)?.semantic_digest_sha256()
        );
    }
    Ok(())
}

#[derive(Deserialize)]
struct CameraReference {
    inputs: BTreeMap<String, Value>,
    position: [f32; 3],
    target: [f32; 3],
    quaternion: [f32; 4],
    fov: f64,
    zoom: f64,
    projection: String,
    preview: Option<String>,
}

#[test]
fn task584_camera_modes_match_source_and_reject_inactive_fields() -> Result<(), Box<dyn Error>> {
    use sim_media::{NativeCameraProjection, NativeCameraRole};
    let registry = generated_native_node_registry_projection(None)?;
    let name = "CreateCameraInfo";
    let descriptor = registry
        .descriptor(name)
        .ok_or("missing camera descriptor")?;
    descriptor.validate_exact_schema_v2()?;
    assert_eq!(descriptor.inputs.len(), 8);
    assert!(
        descriptor
            .inputs
            .iter()
            .all(|port| port.required && !port.lazy && port.allows_literal)
    );
    let implementation = registry.node(name).ok_or("missing camera implementation")?;
    let cases: Vec<CameraReference> = serde_json::from_slice(include_bytes!(
        "../fixtures/nodes/three-d-comfy-node-0115/camera-info.json"
    ))?;
    assert_eq!(cases.len(), 7);
    let memory_limit = 64 * 1024 * 1024;
    let (backend, authority) = CpuWorkspaceAuthority::create_backend(memory_limit)?;
    let backend = Arc::new(backend);
    let token = CancellationToken::default();
    for (index, case) in cases.into_iter().enumerate() {
        let mut literal = case.inputs.clone();
        let mode = literal.remove("mode").ok_or("missing camera mode")?;
        let fields = mode.as_object().ok_or("invalid mode")?;
        let mut inputs = literal
            .iter()
            .map(|(name, value)| Ok((name.clone(), numeric_fixture_value(value)?)))
            .collect::<Result<BTreeMap<_, _>, Box<dyn Error>>>()?;
        for (field, value) in fields {
            literal.insert(
                if field == "mode" {
                    field.to_owned()
                } else {
                    format!("mode.{field}")
                },
                value.clone(),
            );
        }
        let compile = |literal| -> Result<CompiledPlan, Box<dyn Error>> {
            Ok(
                sim_runtime::PromptCompiler::new(&registry).compile(serde_json::from_value(
                    json!({"prompt":{
                        "1":{"class_type":name,"inputs":literal},
                        "8":{"class_type":"PreviewAny","inputs":{"source":["1",0]}}
                    }}),
                )?)?,
            )
        };
        let plan = compile(literal.clone())?;
        let restored: CompiledPlan = serde_json::from_slice(&serde_json::to_vec(&plan)?)?;
        restored.validate_integrity()?;
        let inactive = if fields.contains_key("yaw") {
            "position_x"
        } else {
            "yaw"
        };
        literal.insert(format!("mode.{inactive}"), json!(1.0));
        assert!(compile(literal).is_err());
        let attempt = AttemptId(Uuid::from_u128(0x58410 + index as u128));
        let generation = NativeHandleStoreGeneration::with_capacities(1, memory_limit as usize)?;
        let store = generation.handle_store_for_attempt(attempt);
        let invoke = |inputs, token| -> Result<_, Box<dyn Error>> {
            let context =
                image_test_context(name, token, attempt, &backend, &authority, &generation)?;
            Ok(smol::block_on(implementation.execute(context, inputs)))
        };
        let dynamic = |value| NativeValue::PreservedUnknown {
            type_name: "COMFY_DYNAMICCOMBO_V3".into(),
            value,
        };
        let mut invalid = mode.clone();
        invalid
            .as_object_mut()
            .ok_or("mode object")?
            .insert(inactive.into(), json!(0.));
        inputs.insert("mode".into(), dynamic(invalid));
        assert!(invoke(inputs.clone(), token.clone())?.is_err());
        inputs.insert("mode".into(), dynamic(mode));
        let cancelled = CancellationToken::default();
        assert!(cancelled.cancel());
        assert!(matches!(
            invoke(inputs.clone(), cancelled)?,
            Err(NativeNodeFailure {
                kind: NativeNodeFailureKind::Interrupted,
                ..
            })
        ));
        let NativeNodeOutcome::Values {
            outputs,
            ui,
            effects,
        } = invoke(inputs, token.clone())??
        else {
            return Err("missing camera result".into());
        };
        assert!(ui.is_none() && effects.is_empty());
        let [NativeValue::Handle { value }] = outputs.as_slice() else {
            return Err("missing camera handle".into());
        };
        let resolved = store.resolve(value, value.handle_type(), &token)?;
        let NativeStoredPayload::Camera(camera) = resolved.as_ref() else {
            return Err("expected camera".into());
        };
        assert_eq!(camera.role(), NativeCameraRole::Load3D);
        let transport = sim_runtime::ProviderTransportValue::from_native_payload(
            "LOAD3D_CAMERA",
            sim_plugin_sdk::ValueFamily::Artifact,
            resolved.as_ref(),
        )?;
        let round_trip = transport.materialize_native_payload(
            value.handle_type(),
            "plugin.fixture",
            &image_test_context(
                name,
                token.clone(),
                attempt,
                &backend,
                &authority,
                &generation,
            )?,
        )?;
        assert_eq!(
            round_trip.digest_sha256(),
            resolved.as_ref().digest_sha256()
        );
        let near = |actual: &[f32], expected: &[f32]| {
            assert_eq!(actual.len(), expected.len());
            for (value, reference) in actual.iter().zip(expected) {
                assert!(
                    (value - reference).abs() < 2e-6 + reference.abs() * 1e-6,
                    "{value} != {reference} for mode {index}"
                );
            }
        };
        near(camera.position(), &case.position);
        near(camera.target(), &case.target);
        near(
            camera.orientation_wxyz().ok_or("missing orientation")?,
            &case.quaternion,
        );
        assert_eq!(camera.zoom(), case.zoom);
        let NativeCameraProjection::Viewer {
            fov_degrees,
            orthographic,
        } = camera.projection()
        else {
            return Err("expected a viewer camera".into());
        };
        assert_eq!(orthographic, case.projection == "orthographic");
        assert_eq!(fov_degrees, case.fov);
        if let Some(text) = case.preview {
            let verify = |plan| {
                verify_preview_plan(
                    plan,
                    json!({"text":[text]}),
                    numeric_fixture_value(&json!(text))?,
                )
            };
            verify(plan)?;
            let workflow = sim_runtime::WorkflowFormatDocument::parse(include_bytes!(
                "../fixtures/nodes/three-d-comfy-node-0115/camera-workflow.json"
            ))?;
            let frontend = generated_native_frontend_descriptors(None)?;
            let saved =
                sim_runtime::GraphDocument::from_workflow(&workflow)?.to_workflow_bytes()?;
            for document in [
                workflow,
                sim_runtime::WorkflowFormatDocument::parse(&saved)?,
            ] {
                let submission = graph_to_prompt(&document, &frontend, "camera")?;
                verify(compile_generated_native_prompt(submission, None)?)?;
            }
        }
    }
    Ok(())
}

#[derive(Deserialize)]
struct RenderReference {
    source: SplatBatch,
    plate: Vec<f32>,
    cases: Vec<RenderCase>,
}

#[derive(Deserialize)]
struct RenderCase {
    inputs: BTreeMap<String, Value>,
    projection: String,
    use_plate: bool,
    probes: Vec<f32>,
}

#[test]
fn task585_render_splat_outputs_match_color_clay_depth_normals_and_turntables()
-> Result<(), Box<dyn Error>> {
    let registry = generated_native_node_registry_projection(None)?;
    let name = "RenderSplat";
    let descriptor = registry
        .descriptor(name)
        .ok_or("missing render descriptor")?;
    descriptor.validate_exact_schema_v2()?;
    assert_eq!(descriptor.inputs.len(), 12);
    for port in &descriptor.inputs {
        assert_eq!(
            port.required,
            !matches!(port.name.as_str(), "camera_info" | "bg_image")
        );
        assert_eq!(
            port.allows_literal,
            !matches!(port.name.as_str(), "splat" | "camera_info" | "bg_image")
        );
        assert!(!port.lazy);
    }
    let implementation = registry.node(name).ok_or("missing RenderSplat")?;
    let reference: RenderReference = serde_json::from_slice(include_bytes!(
        "../fixtures/nodes/three-d-splat-comfy-node-0172/splat-render.json"
    ))?;
    let expected = sim_media::decode_png(
        include_bytes!("../fixtures/nodes/three-d-splat-comfy-node-0172/splat-render.png"),
        PngLimits::default(),
    )?;
    assert_eq!(reference.cases.len(), 7);
    let memory_limit = 64 * 1024 * 1024;
    let (backend, authority) = CpuWorkspaceAuthority::create_backend(memory_limit)?;
    let backend = Arc::new(backend);
    let token = CancellationToken::default();
    let execution = backend.execution_context(
        StreamId::DEFAULT,
        authority.authorize_workspace(memory_limit)?,
        &token,
    );
    let source = Arc::new(reference.source.materialize(&backend, &execution)?);
    let plate = Arc::new(NativeTensorPayload::from_image(
        NativeTensorRole::Image,
        ImageTensor::from_f32(&backend, &execution, 2, 2, 3, 3, &reference.plate)?,
    )?);
    let mut offset = 0;
    let mut differences = Vec::new();
    for (index, case) in reference.cases.iter().enumerate() {
        let attempt = AttemptId(Uuid::from_u128(0x58560 + index as u128));
        let generation = NativeHandleStoreGeneration::with_capacities(5, memory_limit as usize)?;
        let store = generation.handle_store_for_attempt(attempt);
        let mut inputs = case
            .inputs
            .iter()
            .map(|(key, value)| Ok((key.clone(), numeric_fixture_value(value)?)))
            .collect::<Result<BTreeMap<_, _>, Box<dyn Error>>>()?;
        let publish = |payload| {
            store
                .publish(payload, &token)
                .map(|value| NativeValue::Handle { value })
        };
        inputs.insert(
            "splat".into(),
            publish(NativeStoredPayload::Splat(source.clone()))?,
        );
        if case.projection != "auto" {
            let camera = sim_media::NativeCameraPayload::from_view(
                sim_media::NativeCameraPose::LookAt {
                    position: [0., 0., 3.],
                },
                [0.; 3],
                0.,
                40.,
                1.1,
                case.projection == "orthographic",
            )?;
            inputs.insert(
                "camera_info".into(),
                publish(NativeStoredPayload::Camera(Arc::new(camera)))?,
            );
        }
        if case.use_plate {
            inputs.insert(
                "bg_image".into(),
                publish(NativeStoredPayload::Tensor(plate.clone()))?,
            );
        }
        let invoke = |inputs, token| -> Result<_, Box<dyn Error>> {
            let context =
                image_test_context(name, token, attempt, &backend, &authority, &generation)?;
            let scratch = context.scratch.clone();
            let result = smol::block_on(implementation.execute(context, inputs));
            assert_eq!(scratch.in_use_bytes(), 0);
            Ok(result)
        };
        let initial = generation.resident_bytes();
        let cancelled = CancellationToken::default();
        assert!(cancelled.cancel());
        assert!(matches!(
            invoke(inputs.clone(), cancelled)?,
            Err(NativeNodeFailure {
                kind: NativeNodeFailureKind::Interrupted,
                ..
            })
        ));
        for (key, value) in [
            ("frames", json!(-241)),
            ("width", json!(63)),
            ("render_style", json!("other")),
            ("sharpen", json!(9.0)),
        ] {
            let mut invalid = inputs.clone();
            invalid.insert(key.into(), numeric_fixture_value(&value)?);
            assert!(invoke(invalid, token.clone())?.is_err());
        }
        assert_eq!(generation.resident_bytes(), initial);
        if index == 0 {
            let constrained =
                NativeHandleStoreGeneration::with_capacities(2, memory_limit as usize)?;
            let store = constrained.handle_store_for_attempt(attempt);
            let mut limited = inputs.clone();
            let value = store.publish(NativeStoredPayload::Splat(source.clone()), &token)?;
            limited.insert("splat".into(), NativeValue::Handle { value });
            let before = constrained.resident_bytes();
            let context = image_test_context(
                name,
                token.clone(),
                attempt,
                &backend,
                &authority,
                &constrained,
            )?;
            assert!(smol::block_on(implementation.execute(context, limited)).is_err());
            assert_eq!(constrained.resident_bytes(), before);
        }
        let NativeNodeOutcome::Values {
            outputs,
            ui,
            effects,
        } = invoke(inputs, token.clone())??
        else {
            return Err("missing render result".into());
        };
        assert!(ui.is_none() && effects.is_empty());
        let [
            NativeValue::Handle {
                value: image_handle,
            },
            NativeValue::Handle { value: mask_handle },
        ] = outputs.as_slice()
        else {
            return Err("missing render handles".into());
        };
        let image = store.resolve(image_handle, image_handle.handle_type(), &token)?;
        let mask = store.resolve(mask_handle, mask_handle.handle_type(), &token)?;
        let (NativeStoredPayload::Tensor(image), NativeStoredPayload::Tensor(mask)) =
            (image.as_ref(), mask.as_ref())
        else {
            return Err("expected render tensors".into());
        };
        assert_eq!(image.role(), NativeTensorRole::Image);
        assert_eq!(mask.role(), NativeTensorRole::Mask);
        let frames = case
            .inputs
            .get("frames")
            .and_then(Value::as_i64)
            .ok_or("frames")?
            .unsigned_abs()
            .max(1);
        assert_eq!(image.tensor().descriptor().shape(), &[frames, 64, 72, 3]);
        assert_eq!(mask.tensor().descriptor().shape(), &[frames, 64, 72]);
        let image = image.image().ok_or("missing image")?.as_f32_slice()?;
        let mask = tensor_to_f32_with_context_exact_native(&backend, mask.tensor(), &execution)?;
        let mut probes = case.probes.iter();
        let mut max_probe = 0_f32;
        let mut max_channel = 0_f32;
        let mut max_mask = 0_f32;
        for (pixel, (rgb, coverage)) in image.chunks_exact(3).zip(&mask).enumerate() {
            let target = expected
                .pixels_bhwc
                .get(offset * 3..offset * 3 + 3)
                .ok_or("missing RGB reference")?;
            for (value, reference) in rgb.iter().zip(target) {
                assert!((0.0..=1.0).contains(value));
                max_channel = max_channel.max((value - reference).abs());
            }
            assert!((0.0..=1.0).contains(coverage));
            max_mask = max_mask.max(
                (coverage
                    - (1.
                        - expected
                            .mask_bhw
                            .get(offset)
                            .ok_or("missing coverage reference")?))
                .abs(),
            );
            if (pixel / 72 % 64) % 13 == 8 && (pixel % 72) % 11 == 6 {
                for value in rgb.iter().chain([coverage]) {
                    max_probe =
                        max_probe.max((value - probes.next().ok_or("missing probe")?).abs());
                }
            }
            offset += 1;
        }
        assert!(probes.next().is_none());
        differences.push((max_channel, max_mask, max_probe));
    }
    assert_eq!(offset, expected.mask_bhw.len());
    assert!(
        differences
            .iter()
            .all(|(rgb, mask, probe)| *rgb < 0.003 && *mask < 0.003 && *probe < 0.001),
        "{differences:?}"
    );
    Ok(())
}

struct ThreeDInputFixture(NativeStoredPayload);

impl sim_nodes::NativeNode for ThreeDInputFixture {
    fn class_type(&self) -> &str {
        "ThreeDInputFixture"
    }
    fn implementation_version(&self) -> &str {
        "three-d-fixture-v1"
    }

    fn execute<'a>(
        &'a self,
        context: sim_nodes::NativeNodeContext,
        _inputs: BTreeMap<String, NativeValue>,
    ) -> std::pin::Pin<
        Box<
            dyn std::future::Future<Output = Result<NativeNodeOutcome, NativeNodeFailure>>
                + Send
                + 'a,
        >,
    > {
        Box::pin(async move {
            let value = context
                .handle_store()
                .publish(self.0.clone(), &context.cancellation)
                .map_err(|error| NativeNodeFailure {
                    kind: NativeNodeFailureKind::Failure,
                    code: "fixture".into(),
                    message: error.to_string(),
                    retryable: false,
                })?;
            Ok(NativeNodeOutcome::Values {
                outputs: vec![NativeValue::Handle { value }],
                ui: None,
                effects: Vec::new(),
            })
        })
    }
}

impl ThreeDInputFixture {
    fn register(
        self: &Arc<Self>,
        registry: &mut sim_runtime::NativeNodeRegistry,
    ) -> Result<(), sim_runtime::NativeImageRuntimeError> {
        use sim_nodes::NativeNode;
        let output_type = self
            .0
            .handle_type()
            .map_err(|error| sim_runtime::NativeImageRuntimeError::Registry(error.to_string()))?;
        let producer = NativeNodeDescriptor {
            schema_version: sim_nodes::LEGACY_NATIVE_NODE_CONTRACT_SCHEMA_VERSION,
            class_type: self.class_type().into(),
            implementation_version: self.implementation_version().into(),
            source_schema: None,
            inputs: Vec::new(),
            dynamic_inputs: Vec::new(),
            outputs: vec![sim_nodes::NativeOutputDescriptor {
                name: "value".into(),
                produced_type: NativeValueType::Handle(output_type),
                is_list: false,
            }],
            output_node: false,
            effect: sim_nodes::NativeEffectClass::Pure,
            cache: sim_nodes::NativeCachePolicy::InputIdentity,
        };
        registry
            .register_bound_batch_with_presentations([(
                producer,
                self.clone() as Arc<dyn NativeNode>,
                sim_nodes::NativeNodePresentation {
                    display_name: "3D input fixture".into(),
                    category: "test".into(),
                    description: String::new(),
                    output_names: vec!["value".into()],
                    search_aliases: Vec::new(),
                    is_deprecated: false,
                    is_experimental: false,
                },
            )])
            .map_err(|error| sim_runtime::NativeImageRuntimeError::Registry(error.to_string()))
    }
}

#[test]
fn task585_splat_graph_survives_cache_change_and_restart() -> Result<(), Box<dyn Error>> {
    use sim_runtime::{
        AssetNamespace, AssetRoots, OutputCommitter, authorize_native_output_committer,
    };
    let directory = tempfile::tempdir()?;
    let output_root = directory.path().join("output");
    let temporary = directory.path().join("temporary");
    std::fs::create_dir(&output_root)?;
    std::fs::create_dir(&temporary)?;
    let roots = AssetRoots::new(
        PROFILE_ID.0.to_string(),
        [
            (AssetNamespace::Output, output_root.clone()),
            (AssetNamespace::Temporary, temporary.clone()),
        ],
    )?;
    let authorization = authorize_native_output_committer(&roots.profile_id)?;
    let memory_limit = 64 * 1024 * 1024;
    let (backend, authority) = CpuWorkspaceAuthority::create_backend(memory_limit)?;
    let backend = Arc::new(backend);
    let token = CancellationToken::default();
    let execution = backend.execution_context(
        StreamId::DEFAULT,
        authority.authorize_workspace(memory_limit)?,
        &token,
    );
    let reference: RenderReference = serde_json::from_slice(include_bytes!(
        "../fixtures/nodes/three-d-splat-comfy-node-0172/splat-render.json"
    ))?;
    let source = reference.source.materialize(&backend, &execution)?;
    let file = sim_media::splat_to_file(
        &source,
        sim_media::NativeFile3DFormat::Ply,
        &backend,
        &execution,
    )?;
    let file = Arc::new(file);
    let fixture = Arc::new(ThreeDInputFixture(NativeStoredPayload::File3D(
        file.clone(),
    )));
    let mut registry = generated_native_node_registry_projection(None)?;
    let register = |registry: &mut sim_runtime::NativeNodeRegistry| fixture.register(registry);
    register(&mut registry)?;
    let compile = |angle: f64| -> Result<CompiledPlan, Box<dyn Error>> {
        let submission = serde_json::from_value(json!({"prompt":{
            "1":{"class_type":"ThreeDInputFixture","inputs":{}},
            "2":{"class_type":"File3DToSplat","inputs":{"model_3d":["1",0]}},
            "3":{"class_type":"TransformSplat","inputs":{"splat":["2",0],"translate_x":0.2,"translate_y":0,"translate_z":0,
                "rotate_x":0,"rotate_y":angle,"rotate_z":0,"scale_x":0.5,"scale_y":1,"scale_z":1}},
            "4":{"class_type":"MergeSplat","inputs":{"splats.splat0":["2",0],"splats.splat1":["3",0]}},
            "5":{"class_type":"GetSplatCount","inputs":{"splat":["4",0]}},
            "6":{"class_type":"SplatToFile3D","inputs":{"splat":["5",0],"format":"ply"}},
            "7":{"class_type":"File3DToSplat","inputs":{"model_3d":["6",0]}},
            "8":{"class_type":"PreviewAny","inputs":{"source":["5",1]}},
            "9":{"class_type":"CreateCameraInfo","inputs":{"mode":"orbit","mode.yaw":35,"mode.pitch":30,"mode.distance":3,
                "target_x":0,"target_y":0,"target_z":0,"fov":40,"zoom":1,"roll":0,"camera_type":"perspective"}},
            "10":{"class_type":"RenderSplat","inputs":{"splat":["7",0],"camera_info":["9",0],"width":96,"height":64,
                "frames":1,"splat_scale":1,"sharpen":2,"headlight_shading":0.5,"opacity_threshold":0,
                "render_style":"color","background":"#103050"}},
            "11":{"class_type":"SaveImage","inputs":{"images":["10",0],"filename_prefix":"render"}},
            "12":{"class_type":"CreateList","inputs":{"inputs.input0":["2",0],"inputs.input1":["3",0]}},
            "13":{"class_type":"SplatToMesh","inputs":{"splat":["12",0],"resolution":64,"kernel":3,"smooth":1,
                "level":0.4,"min_component":0,"min_opacity":0.02,"color_sharpen":2}},
            "14":{"class_type":"SaveGLB","inputs":{"mesh":["13",0],"filename_prefix":"3d/render"}},
            "15":{"class_type":"SaveGLB","inputs":{"mesh":["1",0],"filename_prefix":"3d/input"}}
        }}))?;
        Ok(sim_runtime::PromptCompiler::new(&registry).compile(submission)?)
    };
    let plan = compile(25.)?;
    let persisted: CompiledPlan = serde_json::from_slice(&serde_json::to_vec(&plan)?)?;
    persisted.validate_integrity()?;
    let executor = || {
        NativeImageExecutor::new_with_generated_registry_and_registration(
            PROFILE_ID,
            BTreeMap::new(),
            true,
            backend.clone(),
            register,
        )
    };
    let run = |executor: &NativeImageExecutor,
               plan: &CompiledPlan,
               attempt|
     -> Result<_, Box<dyn Error>> {
        let result = executor.execute_blocking(
            plan,
            AttemptId(Uuid::from_u128(attempt)),
            CancellationToken::default(),
            0,
            authority.authorize_workspace(memory_limit)?,
        )?;
        assert_eq!(
            result.report.state,
            AttemptState::Succeeded,
            "{:?}",
            result.report.error
        );
        assert_eq!(
            result.report.ui_outputs.get(&NodeId::from("8")),
            Some(&json!({"text":["8"]}))
        );
        assert_eq!(result.output_proposals.len(), 4);
        let proposals = result
            .output_proposals
            .iter()
            .map(|output| output.output().clone())
            .collect::<Vec<_>>();
        let mut committer = OutputCommitter::open(roots.clone())?;
        let before = committer.operations().len();
        let cancelled = CancellationToken::default();
        assert!(cancelled.cancel());
        assert!(
            committer
                .commit_proposal_batch_now(&proposals, &authorization, &cancelled)
                .is_err()
        );
        let receipts = committer.commit_proposal_batch_now(&proposals, &authorization, &token)?;
        assert_eq!(receipts.len(), proposals.len());
        drop(committer);
        let reopened = OutputCommitter::open(roots.clone())?;
        assert_eq!(reopened.operations().len(), before + 4);
        for (receipt, proposal) in receipts.iter().zip(&proposals) {
            let operation = receipt.operation();
            assert_eq!(reopened.operation(operation.operation_id), Some(operation));
            assert_eq!(operation.identity.namespace, AssetNamespace::Output);
            let path = &operation.identity.relative_path;
            let folder = if proposal.extension() == "png" {
                ""
            } else {
                "3d"
            };
            assert_eq!(path.parent(), Some(std::path::Path::new(folder)));
            assert_eq!(std::fs::read(output_root.join(path))?, proposal.content());
            assert!(!temporary.join(&operation.staging_relative_path).exists());
        }
        let outputs = |node: &str| {
            result
                .output_proposals
                .iter()
                .filter(|proposal| proposal.node_id() == &NodeId::from(node))
                .collect::<Vec<_>>()
        };
        let rendered = outputs("11");
        let [output] = rendered.as_slice() else {
            return Err("expected PNG".into());
        };
        let png = sim_media::decode_png(output.output().content(), PngLimits::default())?;
        assert_eq!((png.width, png.height), (96, 64));
        let files = outputs("15");
        let [passthrough] = files.as_slice() else {
            return Err("expected PLY".into());
        };
        assert_eq!(passthrough.output().extension(), "ply");
        assert_eq!(passthrough.output().content(), file.bytes());
        assert_eq!(
            passthrough.media_kind(),
            sim_nodes::NativeOutputMediaKind::ThreeD
        );
        let mut fingerprints = Vec::new();
        for proposal in outputs("14") {
            assert_eq!(proposal.output().filename_prefix(), "3d/render");
            assert_eq!(proposal.output().extension(), "glb");
            assert_eq!(proposal.media_type(), "model/gltf-binary");
            let (document, binary) = split_glb(proposal.output().content())?;
            assert_eq!(
                document.pointer("/extensionsUsed/0"),
                Some(&json!("KHR_materials_unlit"))
            );
            assert!(
                document
                    .pointer("/asset/extras/prompt")
                    .and_then(Value::as_str)
                    .is_some_and(|prompt| prompt.contains("SplatToMesh"))
            );
            fingerprints.push(Sha256::digest(binary));
        }
        let [first, second] = fingerprints.as_slice() else {
            return Err("expected mapped meshes".into());
        };
        assert_ne!(first, second);
        Ok((
            preview_digest(&png.pixels_bhwc),
            result.report.cache_hits,
            *first,
            *second,
        ))
    };
    let original = executor()?;
    let first = run(&original, &plan, 0x58580)?;
    let cached = run(&original, &persisted, 0x58581)?;
    assert_eq!(first.0, cached.0);
    assert_eq!(first.2, cached.2);
    assert_eq!(first.3, cached.3);
    assert!(cached.1 > first.1);
    let changed = run(&original, &compile(-60.)?, 0x58582)?;
    assert_ne!(changed.0, first.0);
    assert_eq!(changed.2, first.2);
    assert_ne!(changed.3, first.3);
    assert!(changed.1 < cached.1);
    let restored = run(&executor()?, &persisted, 0x58583)?;
    assert_eq!(first.0, restored.0);
    assert_eq!(first.2, restored.2);
    assert_eq!(first.3, restored.3);
    Ok(())
}

#[test]
fn task585_render_depth_slabs_compose_near_first_and_bound_workspace() -> Result<(), Box<dyn Error>>
{
    let limit = 64 * 1024 * 1024;
    let (backend, authority) = CpuWorkspaceAuthority::create_backend(limit)?;
    let (other, _) = CpuWorkspaceAuthority::create_backend(limit)?;
    let token = CancellationToken::default();
    let execution = backend.execution_context(
        StreamId::DEFAULT,
        authority.authorize_workspace(limit)?,
        &token,
    );
    let mut batch = SplatBatch {
        batch: 2,
        width: 2000,
        coefficients: 1,
        counts: Some(vec![2000, 0]),
        fields: [Vec::new(), Vec::new(), Vec::new(), Vec::new(), Vec::new()],
    };
    let [positions, scales, rotations, opacity, harmonics] = &mut batch.fields;
    for index in 0..2000 {
        let far = index < 1000;
        positions.extend([0., 0., if far { 1. } else { 0. }]);
        scales.extend([0.01, 0.01, 0.005]);
        rotations.extend([1., 0., 0., 0.]);
        opacity.push(0.8);
        harmonics.extend(if far { [-2., -2., 2.] } else { [2., -2., -2.] });
    }
    for field in &mut batch.fields {
        field.resize(field.len() * 2, 0.);
    }
    let splat = batch.materialize(&backend, &execution)?;
    let camera = sim_media::NativeCameraPayload::from_view(
        sim_media::NativeCameraPose::LookAt {
            position: [0., 0., 3.],
        },
        [0.; 3],
        0.,
        40.,
        1.,
        false,
    )?;
    let options = sim_media::SplatRenderOptions {
        width: 64,
        height: 64,
        frames: 1,
        scale: 1.,
        sharpen: 1.,
        headlight: 0.,
        opacity_threshold: 0.,
        style: sim_media::SplatRenderStyle::Color,
        background: [0., 1., 0.],
        plate: None,
        camera: Some(&camera),
    };
    assert!(sim_media::render_splats(&splat, &options, &other, &execution).is_err());
    let limited = backend.execution_context(
        StreamId::DEFAULT,
        authority.authorize_workspace(132_000)?,
        &token,
    );
    assert!(sim_media::render_splats(&splat, &options, &backend, &limited).is_err());
    assert_eq!(limited.scratch.in_use_bytes(), 0);
    let (image, mask) = sim_media::render_splats(&splat, &options, &backend, &execution)?;
    let colors = image.as_f32_slice()?;
    let center = 32 * 64 + 32;
    let target = colors
        .get(center * 3..center * 3 + 3)
        .ok_or("center pixel")?;
    assert!(target.first().is_some_and(|value| *value > 0.999));
    assert_eq!(target.get(1..), Some([0., 0.].as_slice()));
    assert!(
        colors
            .chunks_exact(3)
            .skip(64 * 64)
            .all(|rgb| rgb == [0., 1., 0.])
    );
    let mask = tensor_to_f32_with_context_exact_native(&backend, &mask, &execution)?;
    assert_eq!(mask.get(center), Some(&1.));
    assert!(mask.iter().skip(64 * 64).all(|alpha| *alpha == 0.));
    assert_eq!(execution.scratch.in_use_bytes(), 0);
    Ok(())
}

#[derive(Deserialize)]
struct MeshReference {
    source: SplatBatch,
    cases: Vec<MeshCase>,
}

#[derive(Deserialize)]
struct MeshCase {
    inputs: BTreeMap<String, Value>,
    batches: Vec<MeshBatchReference>,
}

#[derive(Deserialize)]
struct MeshBatchReference {
    vertices: Vec<[f32; 3]>,
    colors: Vec<[f32; 3]>,
    face_count: u64,
    faces: String,
}

#[test]
fn task585_mesh_matches_pinned_topology_colors_and_empty_batches() -> Result<(), Box<dyn Error>> {
    let name = "SplatToMesh";
    let registry = generated_native_node_registry_projection(None)?;
    let descriptor = registry.descriptor(name).ok_or("missing mesh descriptor")?;
    descriptor.validate_exact_schema_v2()?;
    assert_eq!(descriptor.inputs.len(), 8);
    for port in &descriptor.inputs {
        assert!(port.required && !port.lazy);
        assert_eq!(port.allows_literal, port.name != "splat");
    }
    let node = registry.node(name).ok_or("missing SplatToMesh")?;
    let reference: MeshReference = serde_json::from_slice(include_bytes!(
        "../fixtures/nodes/three-d-splat-comfy-node-0172/splat-mesh.json"
    ))?;
    assert_eq!(reference.cases.len(), 6);
    let limit = 64 * 1024 * 1024;
    let (backend, authority) = CpuWorkspaceAuthority::create_backend(limit)?;
    let backend = Arc::new(backend);
    let token = CancellationToken::default();
    let execution = backend.execution_context(
        StreamId::DEFAULT,
        authority.authorize_workspace(limit)?,
        &token,
    );
    let source = Arc::new(reference.source.materialize(&backend, &execution)?);
    let options = sim_media::SplatMeshOptions {
        resolution: 64,
        kernel: 3,
        smooth: 0,
        level: 0.4,
        min_component: 0,
        min_opacity: 0.02,
        color_sharpen: 2.,
    };
    let (other, _) = CpuWorkspaceAuthority::create_backend(limit)?;
    assert!(sim_media::splat_to_mesh(&source, options, &other, &execution).is_err());
    let small = backend.execution_context(
        StreamId::DEFAULT,
        authority.authorize_workspace(1024)?,
        &token,
    );
    assert!(sim_media::splat_to_mesh(&source, options, &backend, &small).is_err());
    assert_eq!(small.scratch.in_use_bytes(), 0);
    let mut differences = Vec::new();
    for (index, case) in reference.cases.iter().enumerate() {
        let attempt = AttemptId(Uuid::from_u128(0x58590 + index as u128));
        let generation = NativeHandleStoreGeneration::with_capacities(2, limit as usize)?;
        let store = generation.handle_store_for_attempt(attempt);
        let mut inputs = case
            .inputs
            .iter()
            .map(|(key, value)| Ok((key.clone(), numeric_fixture_value(value)?)))
            .collect::<Result<BTreeMap<_, _>, Box<dyn Error>>>()?;
        let value = store.publish(NativeStoredPayload::Splat(source.clone()), &token)?;
        inputs.insert("splat".into(), NativeValue::Handle { value });
        let invoke = |inputs, token| -> Result<_, Box<dyn Error>> {
            let context =
                image_test_context(name, token, attempt, &backend, &authority, &generation)?;
            let scratch = context.scratch.clone();
            let result = smol::block_on(node.execute(context, inputs));
            assert_eq!(scratch.in_use_bytes(), 0);
            Ok(result)
        };
        let before = generation.resident_bytes();
        let cancelled = CancellationToken::default();
        assert!(cancelled.cancel());
        assert!(matches!(
            invoke(inputs.clone(), cancelled)?,
            Err(NativeNodeFailure {
                kind: NativeNodeFailureKind::Interrupted,
                ..
            })
        ));
        for (key, value) in [
            ("resolution", json!(63)),
            ("kernel", json!(9)),
            ("level", json!(-0.01)),
            ("smooth", json!(61)),
            ("min_component", json!(100001)),
            ("min_opacity", json!(-1)),
            ("color_sharpen", json!(0.5)),
        ] {
            let mut invalid = inputs.clone();
            invalid.insert(key.into(), numeric_fixture_value(&value)?);
            assert!(invoke(invalid, token.clone())?.is_err());
        }
        assert_eq!(generation.resident_bytes(), before);
        let NativeNodeOutcome::Values {
            outputs,
            ui,
            effects,
        } = invoke(inputs.clone(), token.clone())??
        else {
            return Err("missing mesh".into());
        };
        assert!(ui.is_none() && effects.is_empty());
        let [NativeValue::Handle { value }] = outputs.as_slice() else {
            return Err("expected one mesh handle".into());
        };
        let resolved = store.resolve(value, value.handle_type(), &token)?;
        let NativeStoredPayload::Mesh(mesh) = resolved.as_ref() else {
            return Err("expected mesh storage".into());
        };
        assert!(mesh.unlit());
        assert_eq!(mesh.batches().len(), case.batches.len());
        if index == 0 {
            let repeated = sim_media::splat_to_mesh(&source, options, &backend, &execution)?;
            assert_eq!(
                mesh.semantic_digest_sha256(),
                repeated.semantic_digest_sha256()
            );
            let [full, _, empty] = mesh.batches() else {
                return Err("expected three batches".into());
            };
            assert!(
                sim_media::NativeMeshBatch::checked(
                    empty.vertices().clone(),
                    full.faces().clone(),
                    None,
                    None,
                    None,
                    None
                )
                .is_err()
            );
            let previous = generation.resident_bytes();
            assert!(invoke(inputs, token.clone())?.is_err());
            assert_eq!(generation.resident_bytes(), previous);
        }
        for (batch, (actual, expected)) in mesh.batches().iter().zip(&case.batches).enumerate() {
            assert!(
                actual.normals().is_none() && actual.uvs().is_none() && actual.texture().is_none()
            );
            let faces = actual.faces();
            assert_eq!(faces.descriptor().dtype(), DType::I64);
            assert_eq!(
                faces.descriptor().shape(),
                [expected.face_count, 3],
                "case {index} batch {batch}"
            );
            assert_eq!(
                format!("{:x}", Sha256::digest(faces.contiguous_bytes()?)),
                expected.faces,
                "case {index} batch {batch}"
            );
            let difference = |tensor: &sim_tensor::Tensor,
                              values: &[[f32; 3]]|
             -> Result<f32, Box<dyn Error>> {
                assert_eq!(tensor.descriptor().shape(), [values.len() as u64, 3]);
                let actual = tensor_to_f32_with_context_exact_native(&backend, tensor, &execution)?;
                Ok(actual
                    .iter()
                    .zip(values.as_flattened())
                    .map(|(a, b)| (a - b).abs())
                    .fold(0., f32::max))
            };
            differences.push((
                difference(actual.vertices(), &expected.vertices)?,
                difference(actual.colors().ok_or("missing colors")?, &expected.colors)?,
            ));
        }
    }
    assert!(
        differences
            .iter()
            .all(|(vertex, color)| *vertex < 2e-6 && *color < 0.002),
        "{differences:?}"
    );
    Ok(())
}

fn split_glb(bytes: &[u8]) -> Result<(Value, &[u8]), Box<dyn Error>> {
    let word = |offset: usize| -> Result<usize, Box<dyn Error>> {
        Ok(usize::try_from(u32::from_le_bytes(
            bytes
                .get(offset..offset + 4)
                .ok_or("truncated GLB")?
                .try_into()?,
        ))?)
    };
    assert_eq!(bytes.get(..4), Some(b"glTF".as_slice()));
    assert_eq!(word(4)?, 2);
    assert_eq!(word(8)?, bytes.len());
    let header = word(12)?;
    assert_eq!(header % 4, 0);
    assert_eq!(word(16)?, 0x4e4f534a);
    let document: Value =
        serde_json::from_slice(bytes.get(20..20 + header).ok_or("missing GLB header")?)?;
    let size = word(20 + header)?;
    assert_eq!(size % 4, 0);
    assert_eq!(word(24 + header)?, 0x004e4942);
    let binary = bytes.get(28 + header..).ok_or("missing GLB data")?;
    assert_eq!(binary.len(), size);
    assert_eq!(
        document.pointer("/buffers/0/byteLength"),
        Some(&json!(size))
    );
    Ok((document, binary))
}

#[derive(Deserialize)]
struct GlbReference {
    vertices: Vec<f32>,
    faces: Vec<i64>,
    colors: Vec<[f32; 4]>,
    uvs: Vec<f32>,
    pixels: Vec<f32>,
    cases: Vec<GlbCase>,
}

#[derive(Deserialize)]
struct GlbCase {
    channels: usize,
    uvs: bool,
    texture: bool,
    unlit: bool,
    extras: Option<Value>,
    glb: String,
}

#[derive(Debug)]
struct GlbOutputService {
    identity: sim_nodes::NativeNodeServiceIdentity,
    metadata: bool,
    cancel_after: Option<usize>,
    reject_after: Option<usize>,
    pending: std::sync::Mutex<
        Vec<(
            sim_nodes::NativePreparedEffectRequest,
            sim_nodes::NativeOutputEffectRequest,
        )>,
    >,
}

impl sim_nodes::NativePreparedEffectService for GlbOutputService {
    fn identity(&self) -> &sim_nodes::NativeNodeServiceIdentity {
        &self.identity
    }
    fn maximum_output_bytes(&self) -> u64 {
        1024 * 1024
    }
    fn metadata_enabled(&self) -> Result<bool, sim_nodes::NativeEffectServiceError> {
        Ok(self.metadata)
    }
    fn prepare_output(
        &self,
        request: sim_nodes::NativeOutputEffectRequest,
        cancellation: &CancellationToken,
    ) -> Result<sim_nodes::NativePreparedEffectRequest, sim_nodes::NativeEffectServiceError> {
        use sim_nodes::NativeEffectServiceError;
        let mut pending = self
            .pending
            .lock()
            .map_err(|_| NativeEffectServiceError::Rejected)?;
        if Some(pending.len()) == self.reject_after {
            return Err(NativeEffectServiceError::Rejected);
        }
        let ticket = sim_nodes::NativePreparedEffectRequest::checked(
            self.identity.service_id(),
            Uuid::from_u128(0x584ab0 + pending.len() as u128),
            NativePreparedEffectKind::Output,
            request.request_digest_sha256(),
        )
        .map_err(|_| NativeEffectServiceError::Rejected)?;
        pending.push((ticket.clone(), request));
        if Some(pending.len()) == self.cancel_after {
            assert!(cancellation.cancel());
        }
        Ok(ticket)
    }
    fn rollback_prepared(
        &self,
        request: &sim_nodes::NativePreparedEffectRequest,
    ) -> Result<(), sim_nodes::NativeEffectServiceError> {
        use sim_nodes::NativeEffectServiceError;
        let mut pending = self
            .pending
            .lock()
            .map_err(|_| NativeEffectServiceError::Rejected)?;
        let (ticket, _) = pending
            .pop()
            .ok_or(NativeEffectServiceError::InvalidTicket)?;
        assert_eq!(ticket.transaction_id(), request.transaction_id());
        Ok(())
    }
    fn rollback_all_prepared(&self) -> Result<(), sim_nodes::NativeEffectServiceError> {
        self.pending
            .lock()
            .map_err(|_| sim_nodes::NativeEffectServiceError::Rejected)?
            .clear();
        Ok(())
    }
}

#[test]
fn task584_save_glb_matches_source_and_rolls_back_incomplete_batches() -> Result<(), Box<dyn Error>>
{
    let registry = generated_native_node_registry_projection(None)?;
    let name = "SaveGLB";
    let descriptor = registry
        .descriptor(name)
        .ok_or("missing SaveGLB descriptor")?;
    descriptor.validate_exact_schema_v2()?;
    assert!(descriptor.output_node && descriptor.outputs.is_empty());
    assert_eq!(descriptor.cache, sim_nodes::NativeCachePolicy::Never);
    assert_eq!(
        descriptor.effect,
        sim_nodes::NativeEffectClass::WritesArtifact
    );
    assert_eq!(
        descriptor
            .inputs
            .iter()
            .filter(|port| port.hidden)
            .map(|port| port.name.as_str())
            .collect::<Vec<_>>(),
        ["prompt", "extra_pnginfo"]
    );
    assert_eq!(
        descriptor
            .inputs
            .first()
            .ok_or("mesh port")?
            .accepted_types
            .members()
            .len(),
        14
    );
    let implementation = registry.node(name).ok_or("missing SaveGLB")?;
    let reference: GlbReference = serde_json::from_slice(include_bytes!(
        "../fixtures/nodes/three-d-comfy-node-0115/save-glb.json"
    ))?;
    let limit = 64 * 1024 * 1024;
    let (backend, authority) = CpuWorkspaceAuthority::create_backend(limit)?;
    let backend = Arc::new(backend);
    let token = CancellationToken::default();
    let execution = backend.execution_context(
        StreamId::DEFAULT,
        authority.authorize_workspace(limit)?,
        &token,
    );
    let tensor = |shape: &[u64], values: &[f32]| {
        tensor_from_f32_with_context_exact_native(
            &backend,
            shape,
            values,
            DType::F32,
            backend.device(),
            &execution,
        )
    };
    let faces = |values: &[i64], dtype| -> Result<_, Box<dyn Error>> {
        let descriptor = sim_tensor::TensorDescriptor::contiguous(
            vec![(values.len() / 3) as u64, 3],
            dtype,
            backend.device(),
            StreamId::DEFAULT,
        )?;
        let mut bytes = Vec::new();
        for &value in values {
            if dtype == DType::I32 {
                bytes.extend_from_slice(&i32::try_from(value)?.to_ne_bytes());
            } else {
                bytes.extend_from_slice(&value.to_ne_bytes());
            }
        }
        let (tensor, event) = backend.upload_bytes(descriptor, &bytes, &execution)?;
        backend.wait_event(event, &execution)?;
        Ok(tensor)
    };
    let empty = sim_media::NativeMeshBatch::checked(
        tensor(&[0, 3], &[])?,
        faces(&[], DType::I64)?,
        None,
        None,
        None,
        None,
    )?;
    assert_eq!(reference.cases.len(), 5);
    for (index, case) in reference.cases.iter().enumerate() {
        let expected = case
            .glb
            .as_bytes()
            .chunks_exact(2)
            .map(|pair| Ok(u8::from_str_radix(std::str::from_utf8(pair)?, 16)?))
            .collect::<Result<Vec<_>, Box<dyn Error>>>()?;
        let colors = reference
            .colors
            .iter()
            .flat_map(|row| row.iter().take(case.channels).copied())
            .collect::<Vec<_>>();
        let batch = sim_media::NativeMeshBatch::checked(
            tensor(&[4, 3], &reference.vertices)?,
            faces(
                &reference.faces,
                if index % 2 == 0 {
                    DType::I32
                } else {
                    DType::I64
                },
            )?,
            None,
            case.uvs
                .then(|| tensor(&[4, 2], &reference.uvs))
                .transpose()?,
            (case.channels > 0)
                .then(|| tensor(&[4, case.channels as u64], &colors))
                .transpose()?,
            case.texture
                .then(|| tensor(&[2, 2, 3], &reference.pixels))
                .transpose()?,
        )?;
        let mesh = Arc::new(sim_media::NativeMeshPayload::checked(
            vec![batch.clone(), empty.clone(), batch],
            case.unlit,
        )?);
        let invoke = |prefix: &str,
                      reject_after: Option<usize>,
                      cancel_after: Option<usize>|
         -> Result<_, Box<dyn Error>> {
            let attempt = AttemptId(Uuid::new_v4());
            let node_id = NodeId::from(name);
            let token = CancellationToken::default();
            let generation = NativeHandleStoreGeneration::with_capacities(1, limit as usize)?;
            let store = generation.handle_store_for_attempt(attempt);
            let value = store.publish(NativeStoredPayload::Mesh(mesh.clone()), &token)?;
            let inputs = BTreeMap::from([
                ("mesh".into(), NativeValue::Handle { value }),
                (
                    "filename_prefix".into(),
                    numeric_fixture_value(&json!(prefix))?,
                ),
                (
                    "prompt".into(),
                    NativeValue::PreservedUnknown {
                        type_name: "PROMPT".into(),
                        value: json!({"test":"雪 🚲"}),
                    },
                ),
                (
                    "extra_pnginfo".into(),
                    NativeValue::PreservedUnknown {
                        type_name: "EXTRA_PNGINFO".into(),
                        value: json!({"workflow":{"nodes":[]}}),
                    },
                ),
            ]);
            let service = Arc::new(GlbOutputService {
                identity: sim_nodes::NativeNodeServiceIdentity::checked(
                    Uuid::new_v4(),
                    attempt,
                    node_id.clone(),
                )?,
                metadata: case.extras.is_some(),
                cancel_after,
                reject_after,
                pending: Default::default(),
            });
            let scratch = authority.authorize_workspace(limit)?;
            let compute = sim_nodes::NativeNodeComputeSession::checked(
                sim_nodes::NativeNodeServiceIdentity::checked(
                    Uuid::new_v4(),
                    attempt,
                    node_id.clone(),
                )?,
                backend.clone(),
                StreamId::DEFAULT,
                &scratch,
            )?;
            let context = sim_nodes::NativeNodeContext::new_with_services(
                PromptId(Uuid::new_v4()),
                attempt,
                node_id,
                token,
                scratch.clone(),
                store,
                sim_nodes::NativeNodeServices::checked(None, Some(service.clone()), Some(compute))?,
            )?;
            let result = smol::block_on(implementation.execute(context, inputs));
            assert_eq!(scratch.in_use_bytes(), 0);
            let pending = service.pending.lock().map_err(|_| "effects")?.clone();
            if result.is_err() {
                assert!(pending.is_empty());
            }
            Ok((result, pending))
        };
        let prefix = "3d/subfolder/ComfyUI";
        for invalid in [
            "../file",
            "3d/../../file",
            "/abs",
            "3d//file",
            "3d/",
            "3d\\file",
            "C:/file",
        ] {
            assert!(invoke(invalid, None, None)?.0.is_err());
        }
        assert!(invoke(prefix, Some(1), None)?.0.is_err());
        for ordinal in [1, 2] {
            assert!(matches!(
                invoke(prefix, None, Some(ordinal))?.0,
                Err(NativeNodeFailure {
                    kind: NativeNodeFailureKind::Interrupted,
                    ..
                })
            ));
        }
        let (result, pending) = invoke(prefix, None, None)?;
        let NativeNodeOutcome::Values {
            outputs,
            ui,
            effects,
        } = result?
        else {
            return Err("missing saved GLBs".into());
        };
        assert!(outputs.is_empty());
        assert_eq!(effects.len(), 2);
        assert_eq!(
            ui.as_ref()
                .and_then(|value| value.get("3d"))
                .and_then(Value::as_array)
                .map(Vec::len),
            Some(2)
        );
        assert_eq!(pending.len(), 2);
        for ((ticket, request), batch) in pending.iter().zip([0, 2]) {
            assert_eq!(
                ticket.request_digest_sha256(),
                request.request_digest_sha256()
            );
            assert_eq!(request.batch_index(), batch);
            assert_eq!(request.filename_prefix(), prefix);
            let bytes = request.content().as_ref();
            let (actual, binary) = split_glb(bytes)?;
            let geometry = sim_media::SceneGeometry::decode(
                bytes,
                sim_media::NativeFile3DFormat::Glb,
                &CancellationToken::default(),
            )?;
            assert_eq!(geometry.vertices().len(), 4);
            assert_eq!(geometry.edges().len(), 6);
            assert!(
                sim_media::SceneGeometry::decode(
                    bytes
                        .get(..bytes.len().saturating_sub(1))
                        .ok_or("empty GLB")?,
                    sim_media::NativeFile3DFormat::Glb,
                    &CancellationToken::default()
                )
                .is_err()
            );
            let (source, expected_binary) = split_glb(&expected)?;
            assert_eq!(actual, source);
            assert_eq!(binary, expected_binary);
            assert_eq!(
                Sha256::digest(bytes),
                Sha256::digest(&expected),
                "case {index}"
            );
            if case.texture {
                let offset = if case.uvs {
                    4 * 3 * 4 + 2 * 3 * 4 + 4 * 2 * 4 + 4 * case.channels * 4
                } else {
                    4 * 3 * 4 + 2 * 3 * 4
                };
                let texture = |data: &[u8]| -> Result<_, Box<dyn Error>> {
                    let png = sim_media::decode_png(
                        data.get(offset..).ok_or("missing texture")?,
                        PngLimits::default(),
                    )?;
                    Ok((png.width, png.height, png.pixels_bhwc))
                };
                assert_eq!(texture(binary)?, texture(expected_binary)?);
            }
        }
    }
    Ok(())
}

#[derive(Deserialize)]
struct VoxelCase {
    class_type: String,
    inputs: BTreeMap<String, Value>,
    shape: [u64; 4],
    values: Vec<f32>,
    batches: Option<Vec<VoxelBatch>>,
    error: Option<String>,
}

#[derive(Deserialize)]
struct VoxelBatch {
    vertices: Vec<[f32; 3]>,
    faces: Vec<[i64; 3]>,
}

const GRID_IDENTITY: [f32; 16] = [
    1., 0., 0., 0., 0., 1., 0., 0., 0., 0., 1., 0., 0., 0., 0., 1.,
];

#[test]
fn task584_voxel_mesh_matches_pinned_vertices_faces_and_failure_boundaries()
-> Result<(), Box<dyn Error>> {
    let registry = generated_native_node_registry_projection(None)?;
    let reference: Vec<VoxelCase> = serde_json::from_slice(include_bytes!(
        "../fixtures/nodes/three-d-comfy-node-0115/voxel-mesh.json"
    ))?;
    assert_eq!(reference.len(), 9);
    let limit = 64 * 1024 * 1024;
    let (backend, authority) = CpuWorkspaceAuthority::create_backend(limit)?;
    let backend = Arc::new(backend);
    let token = CancellationToken::default();
    let execution = backend.execution_context(
        StreamId::DEFAULT,
        authority.authorize_workspace(limit)?,
        &token,
    );
    for (ordinal, case) in reference.iter().enumerate() {
        let name = &case.class_type;
        let descriptor = registry
            .descriptor(name)
            .ok_or("missing voxel descriptor")?;
        descriptor.validate_exact_schema_v2()?;
        assert_eq!(
            registry
                .presentation(name)
                .ok_or("voxel presentation")?
                .is_deprecated,
            name == "VoxelToMeshBasic"
        );
        assert_eq!(descriptor.inputs.len(), case.inputs.len() + 1);
        assert!(descriptor.inputs.iter().all(|port| port.required
            && !port.lazy
            && port.cardinality == NativePortCardinality::Mapped
            && port.allows_literal == (port.name != "voxel")));
        let implementation = registry.node(name).ok_or("missing voxel implementation")?;
        let density = tensor_from_f32_with_context_exact_native(
            &backend,
            &case.shape,
            &case.values,
            DType::F32,
            backend.device(),
            &execution,
        )?;
        let voxel = Arc::new(sim_media::NativeVoxelPayload::checked(
            density,
            None,
            GRID_IDENTITY,
        )?);
        let attempt = AttemptId(Uuid::from_u128(0x584c0 + ordinal as u128));
        let generation = NativeHandleStoreGeneration::with_capacities(2, limit as usize)?;
        let store = generation.handle_store_for_attempt(attempt);
        let value = store.publish(NativeStoredPayload::Voxel(voxel.clone()), &token)?;
        let mut inputs = case
            .inputs
            .iter()
            .map(|(key, value)| Ok((key.clone(), numeric_fixture_value(value)?)))
            .collect::<Result<BTreeMap<_, _>, Box<dyn Error>>>()?;
        inputs.insert("voxel".into(), NativeValue::Handle { value });
        let invoke = |inputs, token| -> Result<_, Box<dyn Error>> {
            let context =
                image_test_context(name, token, attempt, &backend, &authority, &generation)?;
            let scratch = context.scratch.clone();
            let result = smol::block_on(implementation.execute(context, inputs));
            assert_eq!(scratch.in_use_bytes(), 0);
            Ok(result)
        };
        let initial = generation.resident_bytes();
        let cancelled = CancellationToken::default();
        assert!(cancelled.cancel());
        assert!(matches!(
            invoke(inputs.clone(), cancelled)?,
            Err(NativeNodeFailure {
                kind: NativeNodeFailureKind::Interrupted,
                ..
            })
        ));
        for (key, value) in [
            ("threshold", json!(1.1)),
            ("threshold", json!(-1.1)),
            ("algorithm", json!("other")),
        ] {
            let mut invalid = inputs.clone();
            invalid.insert(key.into(), numeric_fixture_value(&value)?);
            assert!(invoke(invalid, token.clone())?.is_err());
        }
        assert_eq!(generation.resident_bytes(), initial);
        let result = invoke(inputs.clone(), token.clone())?;
        if let Some(error) = &case.error {
            assert_eq!(error, "ZeroDivisionError");
            assert!(result.is_err_and(|error| error.message.contains("26 active cells")));
            assert_eq!(generation.resident_bytes(), initial);
            continue;
        }
        let NativeNodeOutcome::Values {
            outputs,
            ui,
            effects,
        } = result?
        else {
            return Err("no mesh result".into());
        };
        assert!(ui.is_none() && effects.is_empty());
        let [NativeValue::Handle { value }] = outputs.as_slice() else {
            return Err("expected one voxel mesh".into());
        };
        let resolved = store.resolve(value, value.handle_type(), &token)?;
        let NativeStoredPayload::Mesh(mesh) = resolved.as_ref() else {
            return Err("expected mesh storage".into());
        };
        let batches = case.batches.as_ref().ok_or("missing expected batches")?;
        assert_eq!(mesh.batches().len(), batches.len());
        assert!(!mesh.unlit());
        for (actual, expected) in mesh.batches().iter().zip(batches) {
            assert!(
                actual.colors().is_none()
                    && actual.uvs().is_none()
                    && actual.texture().is_none()
                    && actual.normals().is_none()
            );
            assert_eq!(
                actual.vertices().descriptor().shape(),
                [expected.vertices.len() as u64, 3]
            );
            assert_eq!(
                actual.faces().descriptor().shape(),
                [expected.faces.len() as u64, 3]
            );
            let vertices =
                tensor_to_f32_with_context_exact_native(&backend, actual.vertices(), &execution)?;
            let difference = vertices
                .iter()
                .zip(expected.vertices.as_flattened())
                .map(|(left, right)| (left - right).abs())
                .fold(0., f32::max);
            assert!(
                difference <= 2. * f32::EPSILON,
                "case {ordinal}: {difference}"
            );
            let expected_faces = expected
                .faces
                .as_flattened()
                .iter()
                .flat_map(|value| value.to_ne_bytes())
                .collect::<Vec<_>>();
            assert_eq!(
                actual.faces().contiguous_bytes()?,
                expected_faces,
                "case {ordinal}"
            );
        }
        let before = generation.resident_bytes();
        assert!(invoke(inputs, token.clone())?.is_err());
        assert_eq!(generation.resident_bytes(), before);
    }
    Ok(())
}

#[test]
fn task584_voxel_mesh_applies_cell_colors_world_axes_and_workspace_limits()
-> Result<(), Box<dyn Error>> {
    let limit = 4 * 1024 * 1024;
    let (backend, authority) = CpuWorkspaceAuthority::create_backend(limit)?;
    let (other, _) = CpuWorkspaceAuthority::create_backend(limit)?;
    let token = CancellationToken::default();
    let execution = backend.execution_context(
        StreamId::DEFAULT,
        authority.authorize_workspace(limit)?,
        &token,
    );
    let tensor = |shape: &[u64], values: &[f32]| {
        tensor_from_f32_with_context_exact_native(
            &backend,
            shape,
            values,
            DType::F32,
            backend.device(),
            &execution,
        )
    };
    let density = tensor(&[1, 1, 1, 2], &[0.6, 0.7])?;
    let colors = tensor(&[1, 1, 1, 2, 3], &[1., 0., 0., 0., 1., 0.])?;
    let world = [
        2., 0., 0., 5., 0., 0., -1., 1., 0., 3., 0., -2., 0., 0., 0., 1.,
    ];
    let voxel = sim_media::NativeVoxelPayload::checked(density, Some(colors), world)?;
    let build = |backend, execution| {
        sim_media::voxel_to_mesh(
            &voxel,
            sim_media::VoxelMeshAlgorithm::Basic,
            0.6,
            backend,
            execution,
        )
    };
    let tight = backend.execution_context(
        StreamId::DEFAULT,
        authority.authorize_workspace(128)?,
        &token,
    );
    assert!(build(&backend, &tight).is_err());
    assert_eq!(tight.scratch.in_use_bytes(), 0);
    assert!(build(&other, &execution).is_err());
    let mesh = build(&backend, &execution)?;
    assert_eq!(execution.scratch.in_use_bytes(), 0);
    let batch = mesh.batches().first().ok_or("missing mesh batch")?;
    let vertices = tensor_to_f32_with_context_exact_native(&backend, batch.vertices(), &execution)?;
    assert_eq!(
        vertices.get(..12),
        Some([7., 2., -5., 7., 2., -2., 7., 1., -2., 7., 1., -5.].as_slice())
    );
    let colors = tensor_to_f32_with_context_exact_native(
        &backend,
        batch.colors().ok_or("missing colors")?,
        &execution,
    )?;
    assert_eq!(colors, [0., 1., 0.].repeat(24));
    assert_eq!(
        mesh.semantic_digest_sha256(),
        build(&backend, &execution)?.semantic_digest_sha256()
    );
    Ok(())
}

#[test]
fn task584_voxel_mesh_maps_exported_batches_through_cache_changes_and_restart()
-> Result<(), Box<dyn Error>> {
    let reference: Vec<VoxelCase> = serde_json::from_slice(include_bytes!(
        "../fixtures/nodes/three-d-comfy-node-0115/voxel-mesh.json"
    ))?;
    let case = reference.first().ok_or("missing grid")?;
    let limit = 64 * 1024 * 1024;
    let (backend, authority) = CpuWorkspaceAuthority::create_backend(limit)?;
    let backend = Arc::new(backend);
    let token = CancellationToken::default();
    let execution = backend.execution_context(
        StreamId::DEFAULT,
        authority.authorize_workspace(limit)?,
        &token,
    );
    let density = tensor_from_f32_with_context_exact_native(
        &backend,
        &case.shape,
        &case.values,
        DType::F32,
        backend.device(),
        &execution,
    )?;
    let voxel = Arc::new(sim_media::NativeVoxelPayload::checked(
        density,
        None,
        GRID_IDENTITY,
    )?);
    let fixture = Arc::new(ThreeDInputFixture(NativeStoredPayload::Voxel(voxel)));
    let mut registry = generated_native_node_registry_projection(None)?;
    let register = |registry: &mut sim_runtime::NativeNodeRegistry| fixture.register(registry);
    register(&mut registry)?;
    let compile = |threshold: f64| -> Result<CompiledPlan, Box<dyn Error>> {
        let submission = serde_json::from_value(json!({"prompt":{
            "1":{"class_type":"ThreeDInputFixture","inputs":{}},
            "2":{"class_type":"CreateList","inputs":{"inputs.input0":["1",0],"inputs.input1":["1",0]}},
            "3":{"class_type":"VoxelToMesh","inputs":{"voxel":["2",0],"threshold":threshold,"algorithm":"surface net"}},
            "4":{"class_type":"SaveGLB","inputs":{"mesh":["3",0],"filename_prefix":"3d/voxel"}},
            "5":{"class_type":"VoxelToMeshBasic","inputs":{"voxel":["2",0],"threshold":threshold}},
            "6":{"class_type":"SaveGLB","inputs":{"mesh":["5",0],"filename_prefix":"3d/legacy"}}
        }}))?;
        Ok(sim_runtime::PromptCompiler::new(&registry).compile(submission)?)
    };
    let plan = compile(0.5)?;
    let saved: CompiledPlan = serde_json::from_slice(&serde_json::to_vec(&plan)?)?;
    saved.validate_integrity()?;
    let executor = || {
        NativeImageExecutor::new_with_generated_registry_and_registration(
            PROFILE_ID,
            BTreeMap::new(),
            false,
            backend.clone(),
            register,
        )
    };
    let run = |executor: &NativeImageExecutor, plan: &CompiledPlan| -> Result<_, Box<dyn Error>> {
        let result = executor.execute_blocking(
            plan,
            AttemptId(Uuid::new_v4()),
            token.clone(),
            0,
            authority.authorize_workspace(limit)?,
        )?;
        assert_eq!(
            result.report.state,
            AttemptState::Succeeded,
            "{:?}",
            result.report.error
        );
        let mut outputs = Vec::new();
        for node in ["4", "6"] {
            let mut digest = Vec::new();
            for proposal in result
                .output_proposals
                .iter()
                .filter(|proposal| proposal.node_id() == &NodeId::from(node))
            {
                let (document, bytes) = split_glb(proposal.output().content())?;
                assert!(document.pointer("/asset/extras").is_none());
                digest.push(Sha256::digest(bytes));
            }
            assert_eq!(digest.len(), 6);
            let (first, second) = digest.split_at(3);
            assert_eq!(first, second);
            outputs.push(digest);
        }
        Ok((outputs, result.report.cache_hits))
    };
    let initial = executor()?;
    let (first, cold) = run(&initial, &plan)?;
    let (cached, warm) = run(&initial, &saved)?;
    assert_eq!(first, cached);
    assert!(warm > cold);
    let (changed, reused) = run(&initial, &compile(0.35)?)?;
    assert!(reused < warm);
    for (expected, modified) in first.iter().zip(&changed) {
        assert_ne!(expected, modified);
    }
    assert_eq!(run(&executor()?, &saved)?.0, first);
    Ok(())
}

#[test]
fn task584_load_3d_seals_models_and_preserves_viewer_state() -> Result<(), Box<dyn Error>> {
    let cases: Vec<Value> = serde_json::from_slice(include_bytes!(
        "../fixtures/nodes/three-d-comfy-node-0115/load-3d.json"
    ))?;
    let registry = generated_native_node_registry_projection(None)?;
    let compile = |inputs: &Value,
                   model: bool,
                   camera: bool|
     -> Result<CompiledPlan, Box<dyn Error>> {
        let mut prompt = json!({
            "1":{"class_type":"Load3DAdvanced","inputs":inputs},
            "2":{"class_type":"PreviewAny","inputs":{"source":["1",1]}},
            "4":{"class_type":"PreviewAny","inputs":{"source":["1",3]}},
            "5":{"class_type":"PreviewAny","inputs":{"source":["1",4]}}
        });
        if camera {
            prompt["3"] = json!({"class_type":"PreviewAny","inputs":{"source":["1",2]}});
        }
        if model {
            prompt["6"] = json!({"class_type":"SaveGLB","inputs":{"mesh":["1",0],"filename_prefix":"models/copy"}});
        }
        Ok(sim_runtime::PromptCompiler::new(&registry)
            .compile(serde_json::from_value(json!({"prompt":prompt}))?)?)
    };
    let limit = 64 * 1024 * 1024;
    let (backend, authority) = CpuWorkspaceAuthority::create_backend(limit)?;
    let backend = Arc::new(backend);
    let original = b"v 0 0 0\nv 0 1 0\nv 0 0 1\nf 1 2 3\n";
    let modified = b"v 1 0 0\nv 0 1 0\nv 0 0 1\nf 1 2 3\n";
    let camera = cases
        .first()
        .and_then(|case| case.pointer("/inputs/viewport_state/camera_info"))
        .ok_or("missing camera")?;
    let scene = cases
        .first()
        .and_then(|case| case.pointer("/inputs/viewport_state"))
        .ok_or("missing viewport")?;
    let generation = NativeHandleStoreGeneration::new()?;
    let context = image_test_context(
        "Load3DAdvanced",
        CancellationToken::default(),
        AttemptId(Uuid::new_v4()),
        &backend,
        &authority,
        &generation,
    )?;
    for payload in [
        NativeStoredPayload::Camera(Arc::new(sim_media::NativeCameraPayload::from_viewer_info(
            camera,
        )?)),
        NativeStoredPayload::Scene(Arc::new(sim_media::NativeScenePayload::checked(
            sim_media::NativeSceneKind::Viewport,
            scene,
        )?)),
        NativeStoredPayload::Scene(Arc::new(sim_media::NativeScenePayload::checked(
            sim_media::NativeSceneKind::ModelInfo,
            scene.get("model_3d_info").ok_or("missing models")?,
        )?)),
    ] {
        let kind = payload.handle_type()?;
        let transport = sim_runtime::ProviderTransportValue::from_native_payload(
            &kind.type_id,
            sim_plugin_sdk::ValueFamily::Artifact,
            &payload,
        )?;
        let restored = transport.materialize_native_payload(&kind, "plugin.fixture", &context)?;
        assert_eq!(restored.digest_sha256(), payload.digest_sha256());
        assert_eq!(restored.handle_type()?, kind);
        let foreign = NativeHandleType::new(NativeHandleKind::ThreeD, "MESH")?;
        assert!(
            transport
                .materialize_native_payload(&foreign, "plugin.fixture", &context)
                .is_err()
        );
    }
    for case in &cases {
        let expected = case.get("outputs").ok_or("source outputs")?;
        let name = expected.get(0).and_then(Value::as_str);
        let assets = |bytes: &[u8]| {
            name.map(|name| BTreeMap::from([(name.to_owned(), bytes.to_vec())]))
                .unwrap_or_default()
        };
        let plan = compile(
            case.get("inputs").ok_or("source inputs")?,
            name.is_some(),
            !expected[2].is_null(),
        )?;
        let persisted: CompiledPlan = serde_json::from_slice(&serde_json::to_vec(&plan)?)?;
        persisted.validate_integrity()?;
        let executor = || {
            NativeImageExecutor::new_with_generated_registry(
                PROFILE_ID,
                assets(original),
                true,
                backend.clone(),
            )
        };
        let run = |executor: &NativeImageExecutor, bytes: &[u8]| -> Result<_, Box<dyn Error>> {
            let result = executor.execute_blocking(
                &persisted,
                AttemptId(Uuid::new_v4()),
                CancellationToken::default(),
                0,
                authority.authorize_workspace(limit)?,
            )?;
            assert_eq!(
                result.report.state,
                AttemptState::Succeeded,
                "{:?}",
                result.report.error
            );
            for (index, value) in expected
                .as_array()
                .ok_or("outputs")?
                .iter()
                .enumerate()
                .skip(1)
            {
                if value.is_null() {
                    continue;
                }
                let node = NodeId((index + 1).to_string());
                let preview = result
                    .report
                    .ui_outputs
                    .get(&node)
                    .and_then(|ui| ui.pointer("/text/0"))
                    .and_then(Value::as_str)
                    .ok_or("missing scene preview")?;
                assert_eq!(serde_json::from_str::<Value>(preview)?, *value);
            }
            if name.is_some() {
                let [file] = result.output_proposals.as_slice() else {
                    return Err("missing model output".into());
                };
                assert_eq!(file.output().content(), bytes);
                assert_eq!(file.output().extension(), "obj");
            } else {
                assert!(result.output_proposals.is_empty());
            }
            Ok(result.report.cache_hits)
        };
        let worker = executor()?;
        let first = run(&worker, original)?;
        let cached = run(&worker, original)?;
        assert!(cached > first);
        if name.is_some() {
            worker.replace_input_assets(assets(modified))?;
            assert!(run(&worker, modified)? < cached);
            worker.replace_input_assets(BTreeMap::new())?;
            assert!(
                worker
                    .execute_blocking(
                        &persisted,
                        AttemptId(Uuid::new_v4()),
                        CancellationToken::default(),
                        0,
                        authority.authorize_workspace(limit)?
                    )
                    .is_err()
            );
        }
        assert_eq!(run(&executor()?, original)?, first);
    }
    let inputs = cases
        .first()
        .and_then(|case| case.get("inputs"))
        .ok_or("missing inputs")?;
    for name in [
        "../model.obj",
        "3d/../../a.obj",
        "/3d/a.obj",
        "3d//a.obj",
        "3d/a.splat",
        "3d/a.obj [temp]",
        "3d/evil\\x.obj",
        "D:/3d/a.obj",
        "3d/a.obj\0",
    ] {
        let mut invalid = inputs.clone();
        invalid["model_file"] = json!(name);
        assert!(compile(&invalid, true, true).is_err(), "accepted {name}");
    }
    for (pointer, value) in [
        ("/viewport_state/camera_info/near", json!(2000)),
        ("/viewport_state/model_3d_info/0/quaternion/w", json!(0)),
        ("/viewport_state/image", json!("../unsafe.png")),
        ("/width", json!(4097)),
        ("/height", json!(0)),
    ] {
        let mut invalid = inputs.clone();
        *invalid.pointer_mut(pointer).ok_or("invalid fixture")? = value;
        assert!(compile(&invalid, true, true).is_err(), "accepted {pointer}");
    }
    Ok(())
}

#[test]
fn task584_load_3d_matches_captured_views_and_namespaces() -> Result<(), Box<dyn Error>> {
    use sim_runtime::{
        AssetNamespace, AssetRoots, AssetService, PermissionPolicy,
        authorize_native_api_asset_reader, authorize_native_input_reader,
    };
    let reference: Value = serde_json::from_slice(include_bytes!(
        "../fixtures/nodes/three-d-comfy-node-0115/viewport.json"
    ))?;
    let directory = tempfile::tempdir()?;
    let input = directory.path().join("input");
    let temporary = directory.path().join("temporary");
    for path in [
        input.join("threed"),
        temporary.join("threed"),
        input.join("3d"),
    ] {
        std::fs::create_dir_all(path)?;
    }
    let model = [0., 0., 0., 0.2, 0.3, 0.4]
        .into_iter()
        .flat_map(f32::to_le_bytes)
        .chain([255, 128, 64, 255, 255, 128, 128, 128])
        .collect::<Vec<_>>();
    std::fs::write(input.join("3d/samples.splat"), &model)?;
    let assets: BTreeMap<String, Vec<u8>> = serde_json::from_value(reference["assets"].clone())?;
    for (selector, bytes) in &assets {
        let (domain, name) = sim_media::scene_asset_selector(selector, false)?;
        let path = if domain == "temp" { &temporary } else { &input };
        std::fs::write(path.join(name), bytes)?;
    }
    let roots = AssetRoots::new(
        PROFILE_ID.0.to_string(),
        [
            (AssetNamespace::Input, input),
            (AssetNamespace::Temporary, temporary.clone()),
        ],
    )?;
    let policy = PermissionPolicy::native_runtime_services(&roots.profile_id)?;
    let authorization = authorize_native_api_asset_reader(&policy)?;
    let input_only = authorize_native_input_reader(&roots.profile_id)?;
    let service = Arc::new(std::sync::Mutex::new(AssetService::open(roots)?));
    let limit = 64 * 1024 * 1024;
    let (backend, authority) = CpuWorkspaceAuthority::create_backend(limit)?;
    let backend = Arc::new(backend);
    let registry = generated_native_node_registry_projection(None)?;
    let compile = |inputs: &Value, include_file: bool| -> Result<CompiledPlan, Box<dyn Error>> {
        let mut prompt = json!({"1":{"class_type":"Load3D","inputs":inputs}});
        for index in [0, 1, 2, 3, 4, 7] {
            prompt[format!("preview{index}")] =
                json!({"class_type":"PreviewAny","inputs":{"source":["1",index]}});
        }
        if include_file {
            prompt["2"] = json!({"class_type":"File3DToSplat","inputs":{"model_3d":["1",6]}});
            prompt["3"] = json!({"class_type":"GetSplatCount","inputs":{"splat":["2",0]}});
            prompt["4"] = json!({"class_type":"PreviewAny","inputs":{"source":["3",1]}});
            prompt["5"] = json!({"class_type":"SaveGLB","inputs":{"mesh":["1",6],"filename_prefix":"models/cloud"}});
        }
        Ok(sim_runtime::PromptCompiler::new(&registry)
            .compile(serde_json::from_value(json!({"prompt":prompt}))?)?)
    };
    let prepare = |plan: CompiledPlan, permission: &sim_runtime::AuthorizedCapabilities| {
        NativeImageWorkerPlan::from_asset_service(
            plan,
            &service,
            permission,
            &CancellationToken::default(),
            true,
            0,
        )
    };
    let execute =
        |worker: &NativeImageExecutor, plan: &CompiledPlan| -> Result<_, Box<dyn Error>> {
            Ok(worker.execute_blocking(
                plan,
                AttemptId(Uuid::new_v4()),
                CancellationToken::default(),
                0,
                authority.authorize_workspace(limit)?,
            )?)
        };
    for case in reference["cases"].as_array().ok_or("viewport cases")? {
        let expected = &case["outputs"];
        let model_present = !expected[6].is_null();
        let plan = compile(&case["inputs"], model_present)?;
        assert!(prepare(plan.clone(), &input_only).is_err());
        let packet = prepare(plan.clone(), &authorization)?;
        let persisted =
            NativeImageWorkerPlan::decode_from_worker_request(&packet.encode_for_worker()?)?;
        assert_eq!(
            persisted.input_assets.len(),
            if model_present { 4 } else { 3 }
        );
        let executor = || {
            NativeImageExecutor::new_with_generated_registry(
                PROFILE_ID,
                persisted.input_assets.clone(),
                true,
                backend.clone(),
            )
        };
        let worker = executor()?;
        let first = execute(&worker, &persisted.plan)?;
        assert_eq!(
            first.report.state,
            AttemptState::Succeeded,
            "{:?}",
            first.report.error
        );
        for index in [0, 1, 2, 3, 4, 7] {
            let output = first
                .report
                .ui_outputs
                .get(&NodeId(format!("preview{index}")))
                .and_then(|value| value.pointer("/text/0"))
                .and_then(Value::as_str)
                .ok_or("missing Load3D preview")?;
            let value = if index == 4 || index == 7 {
                serde_json::from_str(output)?
            } else {
                json!(output)
            };
            assert_eq!(value, expected[index], "viewport output {index}");
        }
        if model_present {
            assert_eq!(
                first.report.ui_outputs.get(&NodeId::from("4")),
                Some(&json!({"text":["1"]}))
            );
            let [proposal] = first.output_proposals.as_slice() else {
                return Err("missing model".into());
            };
            assert_eq!(proposal.output().content(), model);
            for frames in [1_i32, -3] {
                let render=sim_runtime::PromptCompiler::new(&registry).compile(serde_json::from_value(json!({"prompt":{
                    "1":{"class_type":"Load3D","inputs":case["inputs"]},
                    "2":{"class_type":"File3DToSplat","inputs":{"model_3d":["1",6]}},
                    "3":{"class_type":"RenderSplat","inputs":{"splat":["2",0],"camera_info":["1",4],"width":384,"height":256,"frames":frames,"splat_scale":1,"sharpen":2,"headlight_shading":0.4,"opacity_threshold":0,"render_style":"color","background":"#103050"}},
                    "4":{"class_type":"SaveImage","inputs":{"images":["3",0],"filename_prefix":"viewport"}}
                }}))?)?;
                let packet = prepare(render, &authorization)?;
                let pixel_bytes = packet.splat_render_pixel_workspace_bytes();
                assert!(pixel_bytes >= 384 * 256 * (72 + 16 * u64::from(frames.unsigned_abs())));
                let scratch = authority.authorize_workspace(pixel_bytes + 4 * 1024 * 1024)?;
                let rendered = worker.execute_blocking(
                    &packet.plan,
                    AttemptId(Uuid::new_v4()),
                    CancellationToken::default(),
                    0,
                    scratch.clone(),
                )?;
                assert_eq!(
                    rendered.report.state,
                    AttemptState::Succeeded,
                    "{:?}",
                    rendered.report.error
                );
                assert!(scratch.peak_bytes() >= pixel_bytes);
                assert_eq!(
                    rendered.output_proposals.len(),
                    frames.unsigned_abs() as usize
                );
                for proposal in &rendered.output_proposals {
                    let png =
                        sim_media::decode_png(proposal.output().content(), PngLimits::default())?;
                    assert_eq!((png.width, png.height), (384, 256));
                }
            }
        }
        let cached = execute(&worker, &plan)?;
        assert!(cached.report.cache_hits > first.report.cache_hits);
        let mut changed = persisted.input_assets.clone();
        changed.insert(
            "threed/view.png".into(),
            assets.get("threed/view.png [temp]").ok_or("view")?.clone(),
        );
        worker.replace_input_assets(changed)?;
        let updated = execute(&worker, &plan)?;
        assert_eq!(updated.report.state, AttemptState::Succeeded);
        assert!(updated.report.cache_hits < cached.report.cache_hits);
        assert_eq!(
            updated.report.ui_outputs.get(&NodeId::from("preview3")),
            first.report.ui_outputs.get(&NodeId::from("preview0"))
        );
        let restarted = execute(&executor()?, &plan)?;
        assert_eq!(restarted.report.state, AttemptState::Succeeded);
        for (node, value) in &first.report.ui_outputs {
            if node.0 == "5" {
                assert_ne!(restarted.report.ui_outputs.get(node), Some(value));
                let [file] = restarted.output_proposals.as_slice() else {
                    return Err("missing restarted model".into());
                };
                assert_eq!(file.output().content(), model);
            } else {
                assert_eq!(restarted.report.ui_outputs.get(node), Some(value));
            }
        }
    }
    let mut recording = reference.pointer("/cases/0/inputs").ok_or("scene")?.clone();
    recording["image"]["recording"] = json!("threed/clip.mp4 [temp]");
    let plan = compile(&recording, false)?;
    assert!(prepare(plan.clone(), &authorization).is_err());
    std::fs::write(temporary.join("threed/clip.mp4"), b"invalid video")?;
    let packet = prepare(plan.clone(), &authorization)?;
    let worker = NativeImageExecutor::new_with_generated_registry(
        PROFILE_ID,
        packet.input_assets,
        true,
        backend,
    )?;
    let failed = execute(&worker, &plan)?;
    assert_eq!(failed.report.state, AttemptState::Failed);
    assert!(
        failed
            .report
            .error
            .as_deref()
            .is_some_and(|message| message.contains("verified native video codec service")),
        "{:?}",
        failed.report.error
    );
    assert!(failed.output_proposals.is_empty());
    Ok(())
}

#[test]
fn task584_3d_previews_preserve_files_and_viewer_overrides() -> Result<(), Box<dyn Error>> {
    use sim_media::{NativeFile3DFormat, NativeFile3DPayload, NativeFile3DRole};
    use sim_runtime::AssetNamespace;
    let reference: Value = serde_json::from_slice(include_bytes!(
        "../fixtures/nodes/three-d-comfy-node-0115/3d-previews.json"
    ))?;
    let scenes: Value = serde_json::from_slice(include_bytes!(
        "../fixtures/nodes/three-d-comfy-node-0115/load-3d.json"
    ))?;
    let view = &scenes[0]["inputs"]["viewport_state"];
    let alternate = &scenes[2]["inputs"]["viewport_state"];
    let limit = 64 * 1024 * 1024;
    let (backend, authority) = CpuWorkspaceAuthority::create_backend(limit)?;
    let backend = Arc::new(backend);
    let mut proposals = BTreeSet::new();
    for case in reference["cases"]
        .as_array()
        .ok_or("missing preview cases")?
    {
        let (role, format, bytes) = match case["extension"].as_str() {
            Some("obj") => (
                NativeFile3DRole::Obj,
                NativeFile3DFormat::Obj,
                b"v 0 0 0\n".to_vec(),
            ),
            Some("splat") => (
                NativeFile3DRole::Splat,
                NativeFile3DFormat::Splat,
                vec![0; 32],
            ),
            Some("ply") => (
                NativeFile3DRole::Ply,
                NativeFile3DFormat::Ply,
                b"ply\nformat ascii 1.0\nend_header\n".to_vec(),
            ),
            _ => return Err("unexpected preview format".into()),
        };
        let file = Arc::new(NativeFile3DPayload::checked(role, format, bytes)?);
        let fixture = Arc::new(ThreeDInputFixture(NativeStoredPayload::File3D(
            file.clone(),
        )));
        let register = |registry: &mut sim_runtime::NativeNodeRegistry| fixture.register(registry);
        let mut registry = generated_native_node_registry_projection(None)?;
        register(&mut registry)?;
        let legacy = case["name"] == "Preview3D";
        let linked = case["override"] == true;
        let mut prompt = json!({"1":{"class_type":"ThreeDInputFixture","inputs":{}}});
        if linked {
            prompt["2"] = json!({"class_type":"Load3DAdvanced","inputs":{"model_file":"none","viewport_state":view,"width":384,"height":256}});
        }
        let inputs = match (legacy, linked) {
            (true, true) => {
                prompt["3"] = json!({"class_type":"EmptyImage","inputs":{"width":1,"height":1,"batch_size":1,"color":0xff7f00}});
                prompt["4"] = json!({"class_type":"EmptyImage","inputs":{"width":1,"height":1,"batch_size":1,"color":255}});
                prompt["5"] =
                    json!({"class_type":"ImageBatch","inputs":{"image1":["3",0],"image2":["4",0]}});
                json!({"model_file":"3d/nested/surface.OBJ","camera_info":["2",2],"bg_image":["5",0]})
            }
            (true, false) => json!({"model_file":["1",0]}),
            (false, _) => {
                let mut inputs = json!({"model_3d":["1",0],"viewport_state":if linked{alternate}else{view},"width":384,"height":256});
                if linked {
                    inputs["camera_info"] = json!(["2", 2]);
                    inputs["model_3d_info"] = json!(["2", 1]);
                }
                for index in 1..=4 {
                    prompt[format!("port{index}")] =
                        json!({"class_type":"PreviewAny","inputs":{"source":["preview",index]}});
                }
                inputs
            }
        };
        prompt["preview"] = json!({"class_type":case["name"],"inputs":inputs});
        let plan = sim_runtime::PromptCompiler::new(&registry)
            .compile(serde_json::from_value(json!({"prompt":prompt}))?)?;
        let persisted: CompiledPlan = serde_json::from_slice(&serde_json::to_vec(&plan)?)?;
        persisted.validate_integrity()?;
        let executor = || {
            NativeImageExecutor::new_with_generated_registry_and_registration(
                PROFILE_ID,
                BTreeMap::new(),
                true,
                backend.clone(),
                register,
            )
        };
        let worker = executor()?;
        for worker in [&worker, &worker, &executor()?] {
            let result = worker.execute_blocking(
                &persisted,
                AttemptId(Uuid::new_v4()),
                CancellationToken::default(),
                0,
                authority.authorize_workspace(limit)?,
            )?;
            assert_eq!(
                result.report.state,
                AttemptState::Succeeded,
                "{} {:?}",
                case["name"],
                result.report.error
            );
            let [proposal] = result.output_proposals.as_slice() else {
                return Err("expected one file".into());
            };
            let node = NodeId::from("preview");
            assert_eq!(proposal.node_id(), &node);
            let output = proposal.output();
            assert!(proposals.insert(output.proposal_id()));
            let name = format!(
                "{}_fixture.{}",
                output.filename_prefix(),
                output.extension()
            );
            let folder = match output.namespace() {
                AssetNamespace::Temporary => "temp",
                AssetNamespace::Output => "output",
                _ => return Err("invalid preview destination".into()),
            };
            let path = format!("{folder}/{name}");
            assert_eq!(case["files"], json!([path]));
            let mut ui = result
                .report
                .ui_outputs
                .get(&node)
                .ok_or("missing scene UI")?
                .clone();
            let background = legacy && linked;
            let slot = if background { 2 } else { 0 };
            assert_eq!(
                ui["result"][slot],
                json!({"scene_output_id":output.proposal_id()})
            );
            if background {
                let png = sim_media::decode_png(output.content(), PngLimits::default())?;
                assert_eq!((png.width, png.height), (1, 1));
                let rgb = png
                    .pixels_bhwc
                    .iter()
                    .map(|value| (value * 255.).round() as u8)
                    .collect::<Vec<_>>();
                assert_eq!(json!(rgb), reference["backgrounds"][&path]);
                ui["result"][slot] = json!(path);
            } else {
                assert_eq!(output.content(), file.bytes());
                ui["result"][slot] = json!(name);
            }
            assert_eq!(ui, case["ui"]);
            if !legacy {
                assert_eq!(
                    result
                        .report
                        .outputs
                        .get(&node)
                        .and_then(|values| values.first()),
                    result
                        .report
                        .outputs
                        .get(&NodeId::from("1"))
                        .and_then(|values| values.first())
                );
                for index in 1..=4 {
                    let text = result
                        .report
                        .ui_outputs
                        .get(&NodeId(format!("port{index}")))
                        .and_then(|ui| ui.pointer("/text/0"))
                        .and_then(Value::as_str)
                        .ok_or("missing preview port")?;
                    assert_eq!(serde_json::from_str::<Value>(text)?, case["outputs"][index]);
                }
            }
        }
    }
    assert_eq!(proposals.len(), 24);
    Ok(())
}
