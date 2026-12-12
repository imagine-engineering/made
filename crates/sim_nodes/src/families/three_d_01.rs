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
        save_glb_binding()?,
        voxel_binding(false)?,
        voxel_binding(true)?,
    ])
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
                    let media_type = match extension {
                        "glb" => "model/gltf-binary",
                        "gltf" => "model/gltf+json",
                        _ => "application/octet-stream",
                    };
                    let index = u32::try_from(index)
                        .map_err(|_| invalid_inputs("Too many mesh batches"))?;
                    let request = NativeOutputEffectRequest::checked_media(
                        NativeOutputNamespace::Output,
                        prefix,
                        extension,
                        media_type,
                        NativeOutputMediaKind::ThreeD,
                        index,
                        NativeOutputShape::File,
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
