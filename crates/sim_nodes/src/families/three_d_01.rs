use crate::{
    NativeNode, NativeNodeBinding, NativeNodeBindingsFactory, NativeNodeContext,
    NativeNodeContractError, NativeNodeFailure, NativeNodeOutcome, NativePrimitive,
    NativeStoredPayload, NativeValue,
    generated_image_transform_02::{
        bounded_number, check_cancellation, invalid_inputs, structured_fields,
    },
};
use futures::future::BoxFuture;
use sim_media::{NativeCameraPayload, NativeCameraPose};
use std::{collections::BTreeMap, sync::Arc};

pub const NODE_DESCRIPTOR_IDS: &[&str] = &["CreateCameraInfo"];
pub const NATIVE_NODE_BINDINGS: NativeNodeBindingsFactory = native_node_bindings;

fn native_node_bindings() -> Result<Vec<NativeNodeBinding>, NativeNodeContractError> {
    Ok(vec![NativeNodeBinding::mapped_pure(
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
    )?])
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
