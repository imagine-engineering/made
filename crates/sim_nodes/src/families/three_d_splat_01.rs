use crate::{
    NativeHandleKind, NativeNode, NativeNodeBinding, NativeNodeBindingsFactory, NativeNodeContext,
    NativeNodeContractError, NativeNodeFailure, NativeNodeOutcome, NativePrimitive,
    NativeStoredPayload, NativeValue,
    generated_image_transform_02::{check_cancellation, invalid_inputs, required_exact_handle},
};
use futures::future::BoxFuture;
use std::collections::BTreeMap;

pub const NODE_DESCRIPTOR_IDS: &[&str] = &["GetSplatCount"];
pub const NATIVE_NODE_BINDINGS: NativeNodeBindingsFactory = native_node_bindings;

fn native_node_bindings() -> Result<Vec<NativeNodeBinding>, NativeNodeContractError> {
    Ok(vec![NativeNodeBinding::mapped_pure(
        GetSplatCount,
        "Get Splat Count",
        "3d/splat",
        &["splat", "count"],
        &[
            "splat count",
            "gaussian count",
            "number of splats",
            "splat info",
        ],
    )?])
}

struct GetSplatCount;

impl NativeNode for GetSplatCount {
    fn class_type(&self) -> &str {
        "GetSplatCount"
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
            if inputs.len() != 1 {
                return Err(invalid_inputs("GetSplatCount requires one splat input"));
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
                .map_err(|error| {
                    check_cancellation(&context, self.class_type())
                        .err()
                        .unwrap_or_else(|| invalid_inputs(error.to_string()))
                })?;
            let NativeStoredPayload::Splat(splat) = resolved.as_ref() else {
                return Err(invalid_inputs("Expected SPLAT storage"));
            };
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
