use crate::{
    NativeCachePolicy, NativeEffectClass, NativeEffectServiceError, NativeInputDescriptor,
    NativeInputSchemaMetadata, NativeNode, NativeNodeBinding, NativeNodeBindingsFactory,
    NativeNodeContext, NativeNodeContractError, NativeNodeFailure, NativeNodeFailureKind,
    NativeNodeOutcome, NativeOutputEffectRequest, NativeOutputMediaKind, NativeOutputNamespace,
    NativeOutputShape, NativePortCardinality, NativePrimitive, NativeStoredPayload,
    NativeTypeUnion, NativeValue, NativeValueType,
    generated_image_transform_02::{
        bounded_number, check_cancellation, invalid_inputs, structured_fields,
    },
    generated_text_01::dump_ascii_json,
};
use futures::future::BoxFuture;
use serde_json::{Map, Value, json};
use sim_media::{NativeCameraPayload, NativeCameraPose};
use std::{collections::BTreeMap, sync::Arc};

pub const NODE_DESCRIPTOR_IDS: &[&str] = &[
    "CreateCameraInfo",
    "Load3D",
    "Load3DAdvanced",
    "Preview3D",
    "Preview3DAdvanced",
    "PreviewGaussianSplat",
    "PreviewPointCloud",
    "SaveGLB",
    "VoxelToMesh",
    "VoxelToMeshBasic",
];
pub const NATIVE_NODE_BINDINGS: NativeNodeBindingsFactory = native_node_bindings;

fn native_node_bindings() -> Result<Vec<NativeNodeBinding>, NativeNodeContractError> {
    Ok(vec![
        NativeNodeBinding::mapped_pure(
            CreateCameraInfo,
            "Create Camera Info",
            "3d",
            &["camera_info"],
            &[
                "camera position",
                "make camera info",
                "orbit camera",
                "look at camera",
            ],
        )?,
        model_reader(NativeNodeBinding::mapped_pure(
            Load3D,
            "Load 3D & Animation",
            "3d",
            &[
                "image",
                "mask",
                "mesh_path",
                "normal",
                "camera_info",
                "recording_video",
                "model_3d",
                "model_3d_info",
            ],
            &[],
        )?)?,
        model_reader(NativeNodeBinding::mapped_pure(
            Load3DAdvanced,
            "Load 3D (Advanced)",
            "3d",
            &[
                "model_3d",
                "model_3d_info",
                "camera_info",
                "width",
                "height",
            ],
            &[
                "load mesh",
                "load gltf",
                "load glb",
                "load obj",
                "load fbx",
                "load stl",
            ],
        )?)?,
        ScenePreview::Legacy.binding()?,
        ScenePreview::Mesh.binding()?,
        ScenePreview::Splat.binding()?,
        ScenePreview::PointCloud.binding()?,
        save_glb_binding()?,
        voxel_binding(false)?,
        voxel_binding(true)?,
    ])
}

fn model_reader(
    mut binding: NativeNodeBinding,
) -> Result<NativeNodeBinding, NativeNodeContractError> {
    let NativeNodeBinding::Executable { descriptor, .. } = &mut binding else {
        return Err(NativeNodeContractError::InvalidFeatureId);
    };
    descriptor.effect = NativeEffectClass::ReadsArtifact;
    Ok(binding)
}

struct CreateCameraInfo;

impl NativeNode for CreateCameraInfo {
    fn class_type(&self) -> &str {
        "CreateCameraInfo"
    }
    fn implementation_version(&self) -> &str {
        "source-260ebe04-v1"
    }

    fn execute<'a>(
        &'a self,
        context: NativeNodeContext,
        inputs: BTreeMap<String, NativeValue>,
    ) -> BoxFuture<'a, Result<NativeNodeOutcome, NativeNodeFailure>> {
        Box::pin(async move {
            check_cancellation(&context, self.class_type())?;
            if inputs.len() != 8 {
                return Err(invalid_inputs("Unexpected CreateCameraInfo inputs"));
            }
            let fields = structured_fields(inputs.get("mode"), "mode")?;
            let field = |name: &str, minimum, maximum| {
                bounded_number(fields.get(name), name, minimum, maximum)
            };
            let position = || {
                Ok::<_, NativeNodeFailure>([
                    field("position_x", -1000., 1000.)?,
                    field("position_y", -1000., 1000.)?,
                    field("position_z", -1000., 1000.)?,
                ])
            };
            let pose = match string_input(&fields, "mode")? {
                "orbit" if fields.len() == 4 => NativeCameraPose::Orbit {
                    yaw: field("yaw", -360., 360.)?,
                    pitch: field("pitch", -89., 89.)?,
                    distance: field("distance", 0.01, 1000.)?,
                },
                "look_at" if fields.len() == 4 => NativeCameraPose::LookAt {
                    position: position()?,
                },
                "quaternion" if fields.len() == 8 => NativeCameraPose::Quaternion {
                    position: position()?,
                    orientation_wxyz: [
                        field("quat_w", -1., 1.)?,
                        field("quat_x", -1., 1.)?,
                        field("quat_y", -1., 1.)?,
                        field("quat_z", -1., 1.)?,
                    ],
                },
                _ => return Err(invalid_inputs("Invalid camera mode or fields")),
            };
            let orthographic = match string_input(&inputs, "camera_type")? {
                "perspective" => false,
                "orthographic" => true,
                _ => return Err(invalid_inputs("Invalid camera projection")),
            };
            let number = |name: &str, minimum, maximum| {
                bounded_number(inputs.get(name), name, minimum, maximum)
            };
            let target = [
                number("target_x", -1000., 1000.)?,
                number("target_y", -1000., 1000.)?,
                number("target_z", -1000., 1000.)?,
            ];
            let camera = NativeCameraPayload::from_view(
                pose,
                target,
                number("roll", -180., 180.)?,
                number("fov", 1., 120.)?,
                number("zoom", 0.01, 100.)?,
                orthographic,
            )
            .map_err(|error| invalid_inputs(error.to_string()))?;
            check_cancellation(&context, self.class_type())?;
            let value = context
                .handle_store()
                .publish(
                    NativeStoredPayload::Camera(Arc::new(camera)),
                    &context.cancellation,
                )
                .map_err(|error| {
                    check_cancellation(&context, self.class_type())
                        .err()
                        .unwrap_or_else(|| invalid_inputs(error.to_string()))
                })?;
            Ok(NativeNodeOutcome::Values {
                outputs: vec![NativeValue::Handle { value }],
                ui: None,
                effects: Vec::new(),
            })
        })
    }
}

fn string_input<'a>(
    inputs: &'a BTreeMap<String, NativeValue>,
    name: &str,
) -> Result<&'a str, NativeNodeFailure> {
    match inputs.get(name) {
        Some(NativeValue::Primitive {
            value: NativePrimitive::String(value),
        }) => Ok(value),
        _ => Err(invalid_inputs(format!("Expected a string for {name}"))),
    }
}

struct SaveGlb;

fn save_glb_binding() -> Result<NativeNodeBinding, NativeNodeContractError> {
    let mut binding = NativeNodeBinding::mapped_pure(
        SaveGlb,
        "Save 3D Model",
        "3d",
        &[],
        &["export 3d model", "save mesh"],
    )?;
    let NativeNodeBinding::Executable { descriptor, .. } = &mut binding else {
        return Err(NativeNodeContractError::InvalidFeatureId);
    };
    let schema = descriptor.source_schema.as_mut().ok_or_else(|| {
        NativeNodeContractError::InvalidSourceSchema("Missing SaveGLB schema".into())
    })?;
    for (name, source_type) in [("prompt", "PROMPT"), ("extra_pnginfo", "EXTRA_PNGINFO")] {
        schema
            .inputs
            .push(NativeInputSchemaMetadata::compatibility(name, source_type));
        descriptor.inputs.push(NativeInputDescriptor {
            name: name.into(),
            accepted_types: NativeTypeUnion::new([NativeValueType::NamedPreservedUnknown(
                source_type.into(),
            )])?,
            required: false,
            hidden: true,
            lazy: false,
            cardinality: NativePortCardinality::Scalar,
            allows_literal: true,
        });
    }
    descriptor.output_node = true;
    descriptor.effect = NativeEffectClass::WritesArtifact;
    descriptor.cache = NativeCachePolicy::Never;
    Ok(binding)
}

fn glb_metadata(
    inputs: &BTreeMap<String, NativeValue>,
    context: &NativeNodeContext,
) -> Result<Map<String, Value>, NativeNodeFailure> {
    let mut extras = Map::new();
    let serialize = |value: &Value| {
        dump_ascii_json(value, 0, &context.cancellation, "SaveGLB").map(Value::String)
    };
    for (name, source_type) in [("prompt", "PROMPT"), ("extra_pnginfo", "EXTRA_PNGINFO")] {
        match inputs.get(name) {
            None
            | Some(NativeValue::Primitive {
                value: NativePrimitive::Null,
            }) => {}
            Some(NativeValue::PreservedUnknown { type_name, value })
                if type_name == source_type =>
            {
                if value.is_null() {
                    continue;
                }
                if name == "prompt" {
                    extras.insert("prompt".into(), serialize(value)?);
                } else {
                    for (key, entry) in value
                        .as_object()
                        .ok_or_else(|| invalid_inputs("Expected extra_pnginfo object"))?
                    {
                        extras.insert(key.clone(), serialize(entry)?);
                    }
                }
            }
            _ => return Err(invalid_inputs(format!("Invalid {name} metadata"))),
        }
    }
    Ok(extras)
}

impl NativeNode for SaveGlb {
    fn class_type(&self) -> &str {
        "SaveGLB"
    }
    fn implementation_version(&self) -> &str {
        "source-73a7f2cf-v1"
    }
    fn execute<'a>(
        &'a self,
        context: NativeNodeContext,
        inputs: BTreeMap<String, NativeValue>,
    ) -> BoxFuture<'a, Result<NativeNodeOutcome, NativeNodeFailure>> {
        Box::pin(async move {
            check_cancellation(&context, self.class_type())?;
            let fail = |message: String| {
                check_cancellation(&context, self.class_type())
                    .err()
                    .unwrap_or_else(|| invalid_inputs(message))
            };
            let effect_error = |error: NativeEffectServiceError| NativeNodeFailure {
                code: "save_glb_output".into(),
                message: error.to_string(),
                retryable: false,
                kind: if matches!(error, NativeEffectServiceError::Cancelled) {
                    NativeNodeFailureKind::Interrupted
                } else {
                    NativeNodeFailureKind::Failure
                },
            };
            let prefix = string_input(&inputs, "filename_prefix")?;
            if !crate::execution::is_safe_output_filename_prefix(prefix)
                || inputs.keys().any(|name| {
                    !matches!(
                        name.as_str(),
                        "mesh" | "filename_prefix" | "prompt" | "extra_pnginfo"
                    )
                })
            {
                return Err(invalid_inputs("Invalid SaveGLB inputs or output prefix"));
            }
            let Some(NativeValue::Handle { value }) = inputs.get("mesh") else {
                return Err(invalid_inputs("Expected a mesh or 3D file"));
            };
            let resolved = context
                .handle_store()
                .resolve(value, value.handle_type(), &context.cancellation)
                .map_err(|error| fail(error.to_string()))?;
            let service = context.prepared_effects().map_err(effect_error)?;
            let mut effects = Vec::new();
            let prepare = (|| {
                let mut results = Vec::new();
                let mut stage = |index: usize,
                                 extension: &str,
                                 content: Arc<[u8]>|
                 -> Result<(), NativeNodeFailure> {
                    check_cancellation(&context, self.class_type())?;
                    let index = u32::try_from(index)
                        .map_err(|_| invalid_inputs("Too many mesh batches"))?;
                    let request = model_request(
                        NativeOutputNamespace::Output,
                        prefix,
                        extension,
                        index,
                        content,
                        service.maximum_output_bytes(),
                    )
                    .map_err(effect_error)?;
                    let effect = service
                        .prepare_output(request, &context.cancellation)
                        .map_err(effect_error)?;
                    results.push(json!({"transaction_id":effect.transaction_id(),"batch_index":index,"type":"output"}));
                    effects.push(effect);
                    Ok(())
                };
                match resolved.as_ref() {
                    NativeStoredPayload::File3D(file) => {
                        if file.bytes().len() as u64 > service.maximum_output_bytes() {
                            return Err(invalid_inputs("3D file exceeds output limit"));
                        }
                        stage(0, file.format().extension(), Arc::from(file.bytes()))?;
                    }
                    NativeStoredPayload::Mesh(mesh) => {
                        let compute = context
                            .compute_session()
                            .map_err(|error| fail(error.to_string()))?;
                        let execution = compute
                            .execution_context(&context)
                            .map_err(|error| fail(error.to_string()))?;
                        let extras = if service.metadata_enabled().map_err(effect_error)? {
                            glb_metadata(&inputs, &context)?
                        } else {
                            Map::new()
                        };
                        for (index, batch) in mesh.batches().iter().enumerate() {
                            check_cancellation(&context, self.class_type())?;
                            if batch.faces().descriptor().shape().first() == Some(&0) {
                                continue;
                            }
                            let bytes = sim_media::encode_mesh_glb(
                                batch,
                                mesh.unlit(),
                                &extras,
                                service.maximum_output_bytes(),
                                compute.backend(),
                                &execution,
                                |document| {
                                    dump_ascii_json(
                                        document,
                                        0,
                                        &context.cancellation,
                                        self.class_type(),
                                    )
                                    .map_err(|error| error.message)
                                },
                            )
                            .map_err(|error| fail(error.to_string()))?;
                            stage(index, "glb", Arc::from(bytes))?;
                        }
                    }
                    _ => return Err(invalid_inputs("Expected a mesh or 3D file")),
                }
                check_cancellation(&context, self.class_type())?;
                let outcome = NativeNodeOutcome::Values {
                    outputs: Vec::new(),
                    ui: Some(json!({"3d":results})),
                    effects: effects.clone(),
                };
                outcome
                    .validate()
                    .map_err(|error| fail(error.to_string()))?;
                Ok(outcome)
            })();
            if prepare.is_err() {
                let mut rollback_error = None;
                for effect in effects.iter().rev() {
                    if let Err(error) = service.rollback_prepared(effect) {
                        rollback_error = Some(error);
                    }
                }
                if let Some(error) = rollback_error {
                    return Err(effect_error(error));
                }
            }
            prepare
        })
    }
}

struct VoxelToMesh {
    deprecated: bool,
}

fn voxel_binding(deprecated: bool) -> Result<NativeNodeBinding, NativeNodeContractError> {
    let mut binding = NativeNodeBinding::mapped_pure(
        VoxelToMesh { deprecated },
        if deprecated {
            "Voxel to Mesh (Basic) (DEPRECATED)"
        } else {
            "Voxel to Mesh"
        },
        "3d",
        &["MESH"],
        &[],
    )?;
    if let NativeNodeBinding::Executable { presentation, .. } = &mut binding {
        presentation.is_deprecated = deprecated;
    }
    Ok(binding)
}

impl NativeNode for VoxelToMesh {
    fn class_type(&self) -> &str {
        if self.deprecated {
            "VoxelToMeshBasic"
        } else {
            "VoxelToMesh"
        }
    }
    fn implementation_version(&self) -> &str {
        "source-2294d13e-v1"
    }
    fn execute<'a>(
        &'a self,
        context: NativeNodeContext,
        inputs: BTreeMap<String, NativeValue>,
    ) -> BoxFuture<'a, Result<NativeNodeOutcome, NativeNodeFailure>> {
        Box::pin(async move {
            check_cancellation(&context, self.class_type())?;
            if inputs.len() != if self.deprecated { 2 } else { 3 } {
                return Err(invalid_inputs("Unexpected voxel inputs"));
            }
            let algorithm = if self.deprecated {
                "basic"
            } else {
                string_input(&inputs, "algorithm")?
            };
            let algorithm = match algorithm {
                "basic" => sim_media::VoxelMeshAlgorithm::Basic,
                "surface net" => sim_media::VoxelMeshAlgorithm::SurfaceNet,
                _ => return Err(invalid_inputs("Unknown voxel meshing algorithm")),
            };
            let threshold = bounded_number(inputs.get("threshold"), "threshold", -1., 1.)?;
            let fail = |message: String| {
                check_cancellation(&context, self.class_type())
                    .err()
                    .unwrap_or_else(|| invalid_inputs(message))
            };
            let handle = crate::generated_image_transform_02::required_exact_handle(
                inputs.get("voxel"),
                "voxel",
                crate::NativeHandleKind::ThreeD,
                "VOXEL",
            )?;
            let source = context
                .handle_store()
                .resolve(handle, handle.handle_type(), &context.cancellation)
                .map_err(|error| fail(error.to_string()))?;
            let NativeStoredPayload::Voxel(voxel) = source.as_ref() else {
                return Err(invalid_inputs("Expected voxel storage"));
            };
            let compute = context
                .compute_session()
                .map_err(|error| fail(error.to_string()))?;
            let execution = compute
                .execution_context(&context)
                .map_err(|error| fail(error.to_string()))?;
            let mesh = sim_media::voxel_to_mesh(
                voxel,
                algorithm,
                threshold as f32,
                compute.backend(),
                &execution,
            )
            .map_err(|error| fail(error.to_string()))?;
            check_cancellation(&context, self.class_type())?;
            let value = context
                .handle_store()
                .publish(
                    NativeStoredPayload::Mesh(Arc::new(mesh)),
                    &context.cancellation,
                )
                .map_err(|error| fail(error.to_string()))?;
            Ok(NativeNodeOutcome::Values {
                outputs: vec![NativeValue::Handle { value }],
                effects: Vec::new(),
                ui: None,
            })
        })
    }
}

struct Load3DAdvanced;

fn model_selector(
    value: &NativeValue,
    advanced: bool,
) -> Result<(&str, Option<sim_media::NativeFile3DFormat>), NativeNodeFailure> {
    let NativeValue::PreservedUnknown {
        type_name,
        value: Value::String(name),
    } = value
    else {
        return Err(invalid_inputs("Expected a 3D model filename"));
    };
    if type_name != "COMBO" {
        return Err(invalid_inputs("Expected a model selector"));
    }
    let format = sim_media::scene_model_format(name, advanced)
        .map_err(|error| invalid_inputs(error.to_string()))?;
    Ok((name, format))
}

pub fn selected_model_asset(
    value: &NativeValue,
    advanced: bool,
) -> Result<Option<crate::NativeAssetNameResolutionRequest>, NativeNodeFailure> {
    let (name, format) = model_selector(value, advanced)?;
    format
        .map(|_| {
            crate::NativeAssetNameResolutionRequest::checked(
                "input",
                vec![name.to_owned()],
                "FILE_3D",
            )
            .map_err(|error| invalid_inputs(error.to_string()))
        })
        .transpose()
}

fn viewport(
    context: &NativeNodeContext,
    value: Option<&NativeValue>,
) -> Result<Value, NativeNodeFailure> {
    let scene = match value {
        Some(NativeValue::PreservedUnknown { type_name, value }) if type_name == "LOAD_3D" => {
            Arc::new(
                sim_media::NativeScenePayload::checked(sim_media::NativeSceneKind::Viewport, value)
                    .map_err(|error| invalid_inputs(error.to_string()))?,
            )
        }
        Some(NativeValue::Handle { value }) if value.handle_type().type_id == "LOAD_3D" => {
            let resolved = context
                .handle_store()
                .resolve(value, value.handle_type(), &context.cancellation)
                .map_err(|error| invalid_inputs(error.to_string()))?;
            let NativeStoredPayload::Scene(scene) = resolved.as_ref() else {
                return Err(invalid_inputs("Expected 3D viewport state"));
            };
            scene.clone()
        }
        _ => return Err(invalid_inputs("Missing 3D viewport state")),
    };
    scene
        .value()
        .map_err(|error| invalid_inputs(error.to_string()))
}

fn scene_models(viewport: &Value) -> Result<NativeStoredPayload, NativeNodeFailure> {
    let models = sim_media::NativeScenePayload::checked(
        sim_media::NativeSceneKind::ModelInfo,
        viewport.get("model_3d_info").unwrap_or(&json!([])),
    )
    .map_err(|error| invalid_inputs(error.to_string()))?;
    Ok(NativeStoredPayload::Scene(Arc::new(models)))
}

fn scene_camera(viewport: &Value) -> Result<Option<NativeStoredPayload>, NativeNodeFailure> {
    viewport
        .get("camera_info")
        .filter(|info| !info.is_null())
        .map(|info| {
            NativeCameraPayload::from_viewer_info(info)
                .map(|camera| NativeStoredPayload::Camera(Arc::new(camera)))
                .map_err(|error| invalid_inputs(error.to_string()))
        })
        .transpose()
}

fn scene_dimensions(
    inputs: &BTreeMap<String, NativeValue>,
) -> Result<[NativeValue; 2], NativeNodeFailure> {
    let dimension = |name: &str| {
        crate::generated_image_transform_02::bounded_unsigned(inputs.get(name), name, 1, 4096).map(
            |value| NativeValue::Primitive {
                value: NativePrimitive::UnsignedInteger(value),
            },
        )
    };
    Ok([dimension("width")?, dimension("height")?])
}

fn scene_failure(context: &NativeNodeContext, message: impl ToString) -> NativeNodeFailure {
    check_cancellation(context, "3D scene")
        .err()
        .unwrap_or_else(|| invalid_inputs(message.to_string()))
}

fn selected_model(
    context: &NativeNodeContext,
    inputs: &BTreeMap<String, NativeValue>,
    advanced: bool,
) -> Result<Option<(sim_media::NativeFile3DFormat, crate::NativeResolvedAsset)>, NativeNodeFailure>
{
    let value = inputs
        .get("model_file")
        .ok_or_else(|| invalid_inputs("Missing model_file"))?;
    let (name, format) = model_selector(value, advanced)?;
    format
        .map(|format| {
            context
                .read_asset("input", name, "FILE_3D", 256 * 1024 * 1024)
                .map(|asset| (format, asset))
                .map_err(|error| scene_failure(context, error))
        })
        .transpose()
}

fn model_payload(
    model: Option<(sim_media::NativeFile3DFormat, crate::NativeResolvedAsset)>,
) -> Result<Option<NativeStoredPayload>, NativeNodeFailure> {
    model
        .map(|(format, asset)| {
            let payload = sim_media::NativeFile3DPayload::checked(
                sim_media::NativeFile3DRole::Any,
                format,
                asset.bytes().to_vec(),
            )
            .map_err(|error| invalid_inputs(error.to_string()))?;
            Ok(NativeStoredPayload::File3D(Arc::new(payload)))
        })
        .transpose()
}

fn publish_scene(
    context: &NativeNodeContext,
    payloads: Vec<Option<NativeStoredPayload>>,
) -> Result<Vec<NativeValue>, NativeNodeFailure> {
    let present = payloads.iter().map(Option::is_some).collect::<Vec<_>>();
    let mut handles = context
        .publish_many(payloads.into_iter().flatten(), |error| {
            scene_failure(context, error)
        })?
        .into_iter();
    present
        .into_iter()
        .map(|present| {
            if present {
                handles
                    .next()
                    .ok_or_else(|| invalid_inputs("Missing scene output"))
            } else {
                Ok(NativeValue::Primitive {
                    value: NativePrimitive::Null,
                })
            }
        })
        .collect()
}

impl NativeNode for Load3DAdvanced {
    fn class_type(&self) -> &str {
        "Load3DAdvanced"
    }
    fn implementation_version(&self) -> &str {
        "source-b4d29c32-v1"
    }
    fn cache_dependencies(
        &self,
        context: &NativeNodeContext,
        inputs: &BTreeMap<String, NativeValue>,
    ) -> Result<crate::NativeCacheDependencies, NativeNodeFailure> {
        check_cancellation(context, self.class_type())?;
        let mut dependencies = crate::NativeCacheDependencies::default();
        if let Some((_, asset)) = selected_model(context, inputs, true)? {
            dependencies
                .artifact_digests
                .insert("model_file".into(), asset.sha256().to_owned());
        }
        Ok(dependencies)
    }
    fn execute<'a>(
        &'a self,
        context: NativeNodeContext,
        inputs: BTreeMap<String, NativeValue>,
    ) -> BoxFuture<'a, Result<NativeNodeOutcome, NativeNodeFailure>> {
        Box::pin(async move {
            check_cancellation(&context, self.class_type())?;
            if inputs.len() != 4 {
                return Err(invalid_inputs("Unexpected Load3DAdvanced inputs"));
            }
            let dimensions = scene_dimensions(&inputs)?;
            let viewport = viewport(&context, inputs.get("viewport_state"))?;
            let file = model_payload(selected_model(&context, &inputs, true)?)?;
            let mut outputs = publish_scene(
                &context,
                vec![
                    file,
                    Some(scene_models(&viewport)?),
                    scene_camera(&viewport)?,
                ],
            )?;
            outputs.extend(dimensions);
            Ok(NativeNodeOutcome::Values {
                outputs,
                ui: None,
                effects: Vec::new(),
            })
        })
    }
}

struct Load3D;

fn capture_selectors(
    scene: &Value,
) -> Result<BTreeMap<&'static str, crate::NativeAssetNameResolutionRequest>, NativeNodeFailure> {
    let mut requests = BTreeMap::new();
    for (key, source_type) in [
        ("image", "IMAGE"),
        ("mask", "MASK"),
        ("normal", "IMAGE"),
        ("recording", "VIDEO"),
    ] {
        let selector = scene
            .get(key)
            .and_then(Value::as_str)
            .ok_or_else(|| invalid_inputs(format!("Missing Load3D {key} selector")))?;
        if key == "recording" && selector.is_empty() {
            continue;
        }
        let (category, name) = sim_media::scene_asset_selector(selector, key == "recording")
            .map_err(|error| invalid_inputs(error.to_string()))?;
        let request = crate::NativeAssetNameResolutionRequest::checked(
            category,
            vec![name.to_owned()],
            source_type,
        )
        .map_err(|error| invalid_inputs(error.to_string()))?;
        requests.insert(key, request);
    }
    Ok(requests)
}

pub fn selected_capture_assets(
    value: &NativeValue,
) -> Result<Vec<crate::NativeAssetNameResolutionRequest>, NativeNodeFailure> {
    let NativeValue::PreservedUnknown { type_name, value } = value else {
        return Err(invalid_inputs("Expected captured viewport data"));
    };
    if type_name != "LOAD_3D" {
        return Err(invalid_inputs("Expected a LOAD_3D selector"));
    }
    sim_media::NativeScenePayload::checked(sim_media::NativeSceneKind::Viewport, value)
        .map_err(|error| invalid_inputs(error.to_string()))?;
    Ok(capture_selectors(value)?.into_values().collect())
}

fn capture_assets(
    context: &NativeNodeContext,
    scene: &Value,
) -> Result<BTreeMap<&'static str, crate::NativeResolvedAsset>, NativeNodeFailure> {
    capture_selectors(scene)?
        .into_iter()
        .map(|(key, request)| {
            let [name] = request.names() else {
                return Err(invalid_inputs("Expected one file per capture"));
            };
            let asset = context
                .read_asset(
                    request.folder_category(),
                    name,
                    request.source_type_id(),
                    256 * 1024 * 1024,
                )
                .map_err(|error| scene_failure(context, error))?;
            Ok((key, asset))
        })
        .collect()
}

fn capture_image(
    context: &NativeNodeContext,
    assets: &BTreeMap<&str, crate::NativeResolvedAsset>,
    key: &str,
) -> Result<NativeStoredPayload, NativeNodeFailure> {
    use sim_tensor::{ImageTensor, NativeTensorPayload, NativeTensorRole};
    check_cancellation(context, "Load3D")?;
    let file = assets
        .get(key)
        .ok_or_else(|| invalid_inputs(format!("Missing captured {key}")))?;
    let decoded = sim_media::decode_png(file.bytes(), sim_media::PngLimits::default())
        .map_err(|error| scene_failure(context, error))?;
    let compute = context
        .compute_session()
        .map_err(|error| scene_failure(context, error))?;
    let execution = compute
        .execution_context(context)
        .map_err(|error| scene_failure(context, error))?;
    let (role, height, width, channels, pixels) = if key == "mask" {
        (
            NativeTensorRole::Mask,
            decoded.mask_height,
            decoded.mask_width,
            1,
            decoded.mask_bhw,
        )
    } else {
        (
            NativeTensorRole::Image,
            decoded.height,
            decoded.width,
            3,
            decoded.pixels_bhwc,
        )
    };
    let image = ImageTensor::from_f32(
        compute.backend(),
        &execution,
        1,
        height.into(),
        width.into(),
        channels,
        &pixels,
    )
    .map_err(|error| scene_failure(context, error))?;
    let payload = NativeTensorPayload::from_image(role, image)
        .map_err(|error| scene_failure(context, error))?;
    Ok(NativeStoredPayload::Tensor(Arc::new(payload)))
}

async fn capture_video(
    context: &NativeNodeContext,
    asset: Option<&crate::NativeResolvedAsset>,
) -> Result<Option<NativeStoredPayload>, NativeNodeFailure> {
    let Some(asset) = asset else {
        return Ok(None);
    };
    let service = context.video_decode_service()?;
    let window = sim_media::NativeVideoDecodeWindow::checked(0., 0.)
        .map_err(|error| scene_failure(context, error))?;
    let request = sim_media::NativeVideoDecodeRequest::checked(asset.bytes().clone(), window)
        .map_err(|error| scene_failure(context, error))?;
    let compute = context
        .compute_session()
        .map_err(|error| scene_failure(context, error))?;
    let execution = compute
        .execution_context(context)
        .map_err(|error| scene_failure(context, error))?;
    let decoded = service.decode(request, &execution).await?;
    check_cancellation(context, "Load3D")?;
    Ok(Some(NativeStoredPayload::Video(Arc::new(
        decoded.into_video(),
    ))))
}

impl NativeNode for Load3D {
    fn class_type(&self) -> &str {
        "Load3D"
    }
    fn implementation_version(&self) -> &str {
        "source-b4d29c32-v1"
    }
    fn cache_dependencies(
        &self,
        context: &NativeNodeContext,
        inputs: &BTreeMap<String, NativeValue>,
    ) -> Result<crate::NativeCacheDependencies, NativeNodeFailure> {
        check_cancellation(context, self.class_type())?;
        let mut dependencies = crate::NativeCacheDependencies::default();
        if let Some((_, asset)) = selected_model(context, inputs, false)? {
            dependencies
                .artifact_digests
                .insert("model_file".into(), asset.sha256().to_owned());
        }
        let scene = viewport(context, inputs.get("image"))?;
        for (key, asset) in capture_assets(context, &scene)? {
            dependencies
                .artifact_digests
                .insert(key.into(), asset.sha256().to_owned());
        }
        Ok(dependencies)
    }
    fn execute<'a>(
        &'a self,
        context: NativeNodeContext,
        inputs: BTreeMap<String, NativeValue>,
    ) -> BoxFuture<'a, Result<NativeNodeOutcome, NativeNodeFailure>> {
        Box::pin(async move {
            check_cancellation(&context, self.class_type())?;
            if inputs.len() != 4 {
                return Err(invalid_inputs("Unexpected Load3D inputs"));
            }
            scene_dimensions(&inputs)?;
            let scene = viewport(&context, inputs.get("image"))?;
            let file = model_payload(selected_model(&context, &inputs, false)?)?;
            let mesh_path = if file.is_some() {
                model_selector(
                    inputs
                        .get("model_file")
                        .ok_or_else(|| invalid_inputs("Missing model_file"))?,
                    false,
                )?
                .0
                .to_owned()
            } else {
                String::new()
            };
            let assets = capture_assets(&context, &scene)?;
            let video = capture_video(&context, assets.get("recording")).await?;
            let mut outputs = publish_scene(
                &context,
                vec![
                    Some(capture_image(&context, &assets, "image")?),
                    Some(capture_image(&context, &assets, "mask")?),
                    Some(capture_image(&context, &assets, "normal")?),
                    scene_camera(&scene)?,
                    video,
                    file,
                    Some(scene_models(&scene)?),
                ],
            )?;
            outputs.insert(
                2,
                NativeValue::Primitive {
                    value: NativePrimitive::String(mesh_path),
                },
            );
            Ok(NativeNodeOutcome::Values {
                outputs,
                ui: None,
                effects: Vec::new(),
            })
        })
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum ScenePreview {
    Legacy,
    Mesh,
    Splat,
    PointCloud,
}

impl ScenePreview {
    fn prefix(self) -> &'static str {
        match self {
            Self::Legacy => "preview3d",
            Self::Mesh => "preview3d_advanced",
            Self::Splat => "preview_splat",
            Self::PointCloud => "preview_pointcloud",
        }
    }

    fn binding(self) -> Result<NativeNodeBinding, NativeNodeContractError> {
        let (name, aliases): (&str, &[&str]) = match self {
            Self::Legacy => ("Preview 3D & Animation", &["view mesh", "3d viewer"]),
            Self::Mesh => (
                "Preview 3D (Advanced)",
                &[
                    "preview 3d",
                    "3d viewer",
                    "view mesh",
                    "frame 3d",
                    "3d camera output",
                ],
            ),
            Self::Splat => (
                "Preview Splat",
                &[
                    "view splat",
                    "view gaussian",
                    "view gaussian splat",
                    "preview gaussian",
                    "preview gaussian splat",
                    "view 3dgs",
                    "preview 3dgs",
                    "preview ply",
                    "preview spz",
                    "preview splat",
                    "preview ksplat",
                ],
            ),
            Self::PointCloud => (
                "Preview Point Cloud",
                &[
                    "view point cloud",
                    "view pointcloud",
                    "preview point cloud",
                    "preview pointcloud",
                    "preview ply",
                ],
            ),
        };
        let outputs: &[&str] = if self == Self::Legacy {
            &[]
        } else {
            &[
                "model_3d",
                "model_3d_info",
                "camera_info",
                "width",
                "height",
            ]
        };
        let mut binding = NativeNodeBinding::mapped_pure(self, name, "3d", outputs, aliases)?;
        let NativeNodeBinding::Executable { descriptor, .. } = &mut binding else {
            return Err(NativeNodeContractError::InvalidFeatureId);
        };
        descriptor.output_node = true;
        descriptor.effect = NativeEffectClass::WritesArtifact;
        descriptor.cache = NativeCachePolicy::Never;
        Ok(binding)
    }
}

fn preview_handle(
    context: &NativeNodeContext,
    value: &NativeValue,
) -> Result<crate::NativeResolvedPayload, NativeNodeFailure> {
    let NativeValue::Handle { value } = value else {
        return Err(invalid_inputs("Expected a 3D preview handle"));
    };
    context
        .handle_store()
        .resolve(value, value.handle_type(), &context.cancellation)
        .map_err(|error| scene_failure(context, error))
}

fn preview_effect_error(error: NativeEffectServiceError) -> NativeNodeFailure {
    NativeNodeFailure {
        code: "scene_preview_output".into(),
        message: error.to_string(),
        retryable: false,
        kind: if error == NativeEffectServiceError::Cancelled {
            NativeNodeFailureKind::Interrupted
        } else {
            NativeNodeFailureKind::Failure
        },
    }
}

fn model_request(
    namespace: NativeOutputNamespace,
    prefix: &str,
    extension: &str,
    index: u32,
    content: Arc<[u8]>,
    maximum: u64,
) -> Result<NativeOutputEffectRequest, NativeEffectServiceError> {
    let media_type = match extension {
        "glb" => "model/gltf-binary",
        "gltf" => "model/gltf+json",
        _ => "application/octet-stream",
    };
    NativeOutputEffectRequest::checked_media(
        namespace,
        prefix,
        extension,
        media_type,
        NativeOutputMediaKind::ThreeD,
        index,
        NativeOutputShape::File,
        content,
        maximum,
    )
}

impl NativeNode for ScenePreview {
    fn class_type(&self) -> &str {
        match self {
            Self::Legacy => "Preview3D",
            Self::Mesh => "Preview3DAdvanced",
            Self::Splat => "PreviewGaussianSplat",
            Self::PointCloud => "PreviewPointCloud",
        }
    }
    fn implementation_version(&self) -> &str {
        "source-b4d29c32-v1"
    }
    fn execute<'a>(
        &'a self,
        context: NativeNodeContext,
        inputs: BTreeMap<String, NativeValue>,
    ) -> BoxFuture<'a, Result<NativeNodeOutcome, NativeNodeFailure>> {
        Box::pin(async move {
            check_cancellation(&context, self.class_type())?;
            let legacy = *self == Self::Legacy;
            let optional = |name: &str| {
                inputs.get(name).filter(|value| {
                    !matches!(
                        value,
                        NativeValue::Primitive {
                            value: NativePrimitive::Null
                        }
                    )
                })
            };
            let scene = if legacy {
                Value::Null
            } else {
                viewport(&context, inputs.get("viewport_state"))?
            };
            let model = inputs
                .get(if legacy { "model_file" } else { "model_3d" })
                .ok_or_else(|| invalid_inputs("Missing 3D preview model"))?;
            let camera = optional("camera_info");
            let camera_info = if let Some(value) = camera {
                let resolved = preview_handle(&context, value)?;
                let NativeStoredPayload::Camera(camera) = resolved.as_ref() else {
                    return Err(invalid_inputs("Expected a preview camera"));
                };
                camera
                    .viewer_info()
                    .ok_or_else(|| invalid_inputs("Expected a viewer projection"))?
            } else {
                scene.get("camera_info").cloned().unwrap_or(Value::Null)
            };
            let models = optional("model_3d_info");
            let model_info = if let Some(value) = models {
                let resolved = preview_handle(&context, value)?;
                let NativeStoredPayload::Scene(info) = resolved.as_ref() else {
                    return Err(invalid_inputs("Expected 3D model transforms"));
                };
                if info.source_type_id() != "LOAD3D_MODEL_INFO" {
                    return Err(invalid_inputs("Expected model transforms"));
                }
                info.value()
                    .map_err(|error| scene_failure(&context, error))?
            } else {
                scene
                    .get("model_3d_info")
                    .cloned()
                    .unwrap_or_else(|| json!([]))
            };
            let service = context.prepared_effects().map_err(preview_effect_error)?;
            let mut effects = Vec::new();
            let result = (|| {
                let file = match model {
                    NativeValue::Primitive {
                        value: NativePrimitive::String(path),
                    } if legacy => {
                        if !path.is_empty()
                            && !crate::execution::is_safe_output_filename_prefix(path)
                        {
                            return Err(invalid_inputs("Invalid 3D preview locator"));
                        }
                        json!(path)
                    }
                    _ => {
                        let resolved = preview_handle(&context, model)?;
                        let NativeStoredPayload::File3D(file) = resolved.as_ref() else {
                            return Err(invalid_inputs("Expected 3D file storage"));
                        };
                        let maximum = service.maximum_output_bytes();
                        if file.bytes().len() as u64 > maximum {
                            return Err(invalid_inputs("3D preview exceeds the output limit"));
                        }
                        let namespace = if legacy {
                            NativeOutputNamespace::Output
                        } else {
                            NativeOutputNamespace::Temporary
                        };
                        let request = model_request(
                            namespace,
                            self.prefix(),
                            file.format().extension(),
                            0,
                            Arc::from(file.bytes()),
                            maximum,
                        )
                        .map_err(preview_effect_error)?;
                        let effect = service
                            .prepare_output(request, &context.cancellation)
                            .map_err(preview_effect_error)?;
                        let locator = json!({"scene_output_id":effect.transaction_id()});
                        effects.push(effect);
                        locator
                    }
                };
                let mut outputs = Vec::new();
                let last = if legacy {
                    if let Some(background) = optional("bg_image") {
                        let resolved = preview_handle(&context, background)?;
                        let NativeStoredPayload::Tensor(tensor) = resolved.as_ref() else {
                            return Err(invalid_inputs("Expected background image"));
                        };
                        let image = tensor
                            .image()
                            .ok_or_else(|| invalid_inputs("Expected background image storage"))?;
                        let preview = context
                            .prepare_image_preview_frames(image, "bg", 1)
                            .map_err(|error| scene_failure(&context, error))?;
                        let (prepared, _) = preview.into_parts();
                        let background = prepared
                            .first()
                            .ok_or_else(|| invalid_inputs("Missing background frame"))?
                            .transaction_id();
                        effects.extend(prepared);
                        json!({"scene_output_id":background})
                    } else {
                        Value::Null
                    }
                } else {
                    let dimensions = scene_dimensions(&inputs)?;
                    let mut payloads = Vec::new();
                    if models.is_none() {
                        payloads.push(Some(scene_models(&scene)?));
                    }
                    if camera.is_none() {
                        payloads.push(scene_camera(&scene)?);
                    }
                    let mut published = publish_scene(&context, payloads)?.into_iter();
                    let mut next = |original: Option<&NativeValue>| {
                        original
                            .cloned()
                            .or_else(|| published.next())
                            .ok_or_else(|| invalid_inputs("Missing preview output"))
                    };
                    outputs.extend([model.clone(), next(models)?, next(camera)?]);
                    outputs.extend(dimensions);
                    model_info
                };
                check_cancellation(&context, self.class_type())?;
                let outcome = NativeNodeOutcome::Values {
                    outputs,
                    ui: Some(json!({"result":[file,camera_info,last]})),
                    effects: effects.clone(),
                };
                outcome
                    .validate()
                    .map_err(|error| scene_failure(&context, error))?;
                Ok(outcome)
            })();
            if result.is_err() {
                let mut failure = None;
                for effect in effects.iter().rev() {
                    if let Err(error) = service.rollback_prepared(effect) {
                        failure = Some(error);
                    }
                }
                if let Some(error) = failure {
                    return Err(preview_effect_error(error));
                }
            }
            result
        })
    }
}
