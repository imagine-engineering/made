use crate::{
    NativeHandleKind, NativeNode, NativeNodeBinding, NativeNodeBindingsFactory, NativeNodeContext,
    NativeNodeContractError, NativeNodeFailure, NativeNodeOutcome, NativePrimitive,
    NativeStoredPayload, NativeValue,
    generated_image_transform_02::{check_cancellation, invalid_inputs, required_exact_handle},
};
use futures::future::BoxFuture;
use sim_media::{NativeFile3DFormat, splat_from_file, splat_to_file};
use std::{collections::BTreeMap, sync::Arc};

pub const NODE_DESCRIPTOR_IDS: &[&str] = &["File3DToSplat", "GetSplatCount", "SplatToFile3D"];
pub const NATIVE_NODE_BINDINGS: NativeNodeBindingsFactory = native_node_bindings;

fn native_node_bindings() -> Result<Vec<NativeNodeBinding>, NativeNodeContractError> {
    Ok(vec![
        NativeNodeBinding::mapped_pure(
            SplatNode::Count,
            "Get Splat Count",
            "3d/splat",
            &["splat", "count"],
            &[
                "splat count",
                "gaussian count",
                "number of splats",
                "splat info",
            ],
        )?,
        NativeNodeBinding::mapped_pure(
            SplatNode::Decode,
            "Get Splat",
            "3d/splat",
            &["splat"],
            &[
                "load splat",
                "ply to splat",
                "import splat",
                "file to splat",
            ],
        )?,
        NativeNodeBinding::mapped_pure(
            SplatNode::Encode,
            "Create 3D File (from Splat)",
            "3d/splat",
            &["model_3d"],
            &["gaussian to ply", "splat to file", "export gaussian"],
        )?,
    ])
}

enum SplatNode {
    Count,
    Decode,
    Encode,
}

impl NativeNode for SplatNode {
    fn class_type(&self) -> &str {
        match self {
            Self::Count => "GetSplatCount",
            Self::Decode => "File3DToSplat",
            Self::Encode => "SplatToFile3D",
        }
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
            let fail = |message: String| {
                check_cancellation(&context, self.class_type())
                    .err()
                    .unwrap_or_else(|| invalid_inputs(message))
            };
            let publish = |payload| {
                check_cancellation(&context, self.class_type())?;
                let value = context
                    .handle_store()
                    .publish(payload, &context.cancellation)
                    .map_err(|error| fail(error.to_string()))?;
                Ok(NativeNodeOutcome::Values {
                    outputs: vec![NativeValue::Handle { value }],
                    ui: None,
                    effects: Vec::new(),
                })
            };
            if inputs.len() != if matches!(self, Self::Encode) { 2 } else { 1 } {
                return Err(invalid_inputs(format!(
                    "Unexpected inputs to {}",
                    self.class_type()
                )));
            }
            let compute = || {
                let compute = context
                    .compute_session()
                    .map_err(|error| fail(error.to_string()))?;
                let execution = compute
                    .execution_context(&context)
                    .map_err(|error| fail(error.to_string()))?;
                Ok::<_, NativeNodeFailure>((compute.backend(), execution))
            };
            if matches!(self, Self::Decode) {
                let Some(NativeValue::Handle { value }) = inputs.get("model_3d") else {
                    return Err(invalid_inputs("Expected a 3D file"));
                };
                let resolved = context
                    .handle_store()
                    .resolve(value, value.handle_type(), &context.cancellation)
                    .map_err(|error| fail(error.to_string()))?;
                let NativeStoredPayload::File3D(file) = resolved.as_ref() else {
                    return Err(invalid_inputs("Expected 3D file storage"));
                };
                let (backend, execution) = compute()?;
                let payload = splat_from_file(file, backend, &execution)
                    .map_err(|error| fail(error.to_string()))?;
                return publish(NativeStoredPayload::Splat(Arc::new(payload)));
            }
            let handle = required_exact_handle(
                inputs.get("splat"),
                "splat",
                NativeHandleKind::ThreeD,
                "SPLAT",
            )?;
            let resolved = context
                .handle_store()
                .resolve(handle, handle.handle_type(), &context.cancellation)
                .map_err(|error| fail(error.to_string()))?;
            let NativeStoredPayload::Splat(splat) = resolved.as_ref() else {
                return Err(invalid_inputs("Expected SPLAT storage"));
            };
            if matches!(self, Self::Encode) {
                let Some(NativeValue::Primitive {
                    value: NativePrimitive::String(format),
                }) = inputs.get("format")
                else {
                    return Err(invalid_inputs("Expected a splat file format"));
                };
                let format = match format.as_str() {
                    "ply" => NativeFile3DFormat::Ply,
                    "ksplat" => NativeFile3DFormat::Ksplat,
                    "spz" => NativeFile3DFormat::Spz,
                    _ => return Err(invalid_inputs("Unsupported splat file format")),
                };
                let (backend, execution) = compute()?;
                let file = splat_to_file(splat, format, backend, &execution)
                    .map_err(|error| fail(error.to_string()))?;
                return publish(NativeStoredPayload::File3D(Arc::new(file)));
            }
            let count = splat.splat_count();
            let mut formatted = count.to_string();
            let digits = formatted.len();
            for offset in (3..digits).step_by(3) {
                formatted.insert(digits - offset, ',');
            }
            context.send_progress_text(format!("{formatted} splats"))?;
            Ok(NativeNodeOutcome::Values {
                outputs: vec![
                    NativeValue::Handle {
                        value: handle.clone(),
                    },
                    NativeValue::Primitive {
                        value: NativePrimitive::UnsignedInteger(count),
                    },
                ],
                ui: None,
                effects: Vec::new(),
            })
        })
    }
}
