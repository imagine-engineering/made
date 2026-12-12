use crate::{
    NativeHandleKind, NativeNode, NativeNodeBinding, NativeNodeBindingsFactory, NativeNodeContext,
    NativeNodeContractError, NativeNodeFailure, NativeNodeFailureKind, NativeNodeOutcome,
    NativeStoredPayload, NativeValue,
    generated_image_01::{image_binding, input_image},
    generated_image_transform_02::{
        check_cancellation, invalid_inputs, publish_image, required_exact_handle, resolve_tensor,
    },
};
use futures::future::BoxFuture;
use sim_tensor::NativeTensorRole;
use std::collections::BTreeMap;

pub const NODE_DESCRIPTOR_IDS: &[&str] = &["DrawBBoxes"];
pub const NATIVE_NODE_BINDINGS: NativeNodeBindingsFactory = native_node_bindings;

fn native_node_bindings() -> Result<Vec<NativeNodeBinding>, NativeNodeContractError> {
    Ok(vec![image_binding(
        DrawBoxes,
        "Draw BBoxes",
        "image/detection",
        &["out_image"],
        &[
            "bbox",
            "bounding box",
            "object detection",
            "rt_detr",
            "visualize detections",
            "coco",
        ],
    )?])
}

struct DrawBoxes;

impl NativeNode for DrawBoxes {
    fn class_type(&self) -> &str {
        "DrawBBoxes"
    }

    fn implementation_version(&self) -> &str {
        "source-d7aa0fcf-v1"
    }

    fn execute<'a>(
        &'a self,
        context: NativeNodeContext,
        inputs: BTreeMap<String, NativeValue>,
    ) -> BoxFuture<'a, Result<NativeNodeOutcome, NativeNodeFailure>> {
        Box::pin(async move {
            let name = self.class_type();
            check_cancellation(&context, name)?;
            if inputs
                .keys()
                .any(|key| !matches!(key.as_str(), "bboxes" | "image"))
            {
                return Err(invalid_inputs("Unexpected DrawBBoxes input"));
            }
            let handle = required_exact_handle(
                inputs.get("bboxes"),
                "bboxes",
                NativeHandleKind::StructuredCompute,
                "BOUNDING_BOX",
            )?;
            let payload = resolve_tensor(&context, handle, name)?;
            let NativeStoredPayload::BoundingBox(boxes) = payload.as_ref() else {
                return Err(invalid_inputs("Expected bounding box frames"));
            };
            let image = inputs
                .contains_key("image")
                .then(|| input_image(&context, &inputs, name))
                .transpose()?;
            let compute = context
                .compute_session()
                .map_err(|error| invalid_inputs(error.to_string()))?;
            let execution = compute
                .execution_context(&context)
                .map_err(|error| invalid_inputs(error.to_string()))?;
            let result =
                sim_media::render_detections(boxes, image.as_ref(), compute.backend(), &execution)
                    .map_err(|error| {
                        check_cancellation(&context, name).err().unwrap_or_else(|| {
                            NativeNodeFailure {
                                kind: NativeNodeFailureKind::Failure,
                                code: "detection_drawing_failed".into(),
                                message: error.to_string(),
                                retryable: false,
                            }
                        })
                    })?;
            publish_image(&context, result, NativeTensorRole::Image, name)
        })
    }
}
