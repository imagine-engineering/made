use crate::{
    NATIVE_NODE_CONTRACT_SCHEMA_VERSION, NativeCachePolicy, NativeEffectClass, NativeHandleKind,
    NativeInputDescriptor, NativeNode, NativeNodeBinding, NativeNodeBindingsFactory,
    NativeNodeContext, NativeNodeContractError, NativeNodeDescriptor, NativeNodeFailure,
    NativeNodeOutcome, NativeNodePresentation, NativeOutputDescriptor, NativePortCardinality,
    NativePrimitive, NativeStoredPayload, NativeValue, built_in_source_schema,
    generated_image_transform_02::{
        bounded_unsigned, check_cancellation, invalid_inputs, publish_image, required_exact_handle,
        resolve_tensor,
    },
    native_value_type_for_output_schema, native_value_types_for_input_schema,
};
use futures::future::BoxFuture;
use sim_tensor::{ImageTensor, NativeTensorRole};
use std::{collections::BTreeMap, sync::Arc};

pub const NODE_DESCRIPTOR_IDS: &[&str] = &["EmptyImage", "GetImageSize"];
pub const NATIVE_NODE_BINDINGS: NativeNodeBindingsFactory = native_node_bindings;

fn native_node_bindings() -> Result<Vec<NativeNodeBinding>, NativeNodeContractError> {
    Ok(vec![
        image_binding(ImageNode::Empty, "Empty Image", "image", &["IMAGE"], &[])?,
        image_binding(
            ImageNode::Size,
            "Get Image Size",
            "image",
            &["width", "height", "batch_size"],
            &["dimensions", "resolution", "image info"],
        )?,
    ])
}

pub(crate) fn image_binding(
    node: impl NativeNode + 'static,
    display_name: &str,
    category: &str,
    output_names: &[&str],
    aliases: &[&str],
) -> Result<NativeNodeBinding, NativeNodeContractError> {
    let catalog = built_in_source_schema(node.class_type())
        .map_err(|error| NativeNodeContractError::InvalidSourceSchema(error.to_string()))?;
    let input_names = catalog
        .inputs
        .iter()
        .map(|input| input.schema.name.clone())
        .collect::<Vec<_>>();
    let output_names = output_names
        .iter()
        .map(|name| (*name).to_owned())
        .collect::<Vec<_>>();
    let schema = catalog
        .bind_execution_ports(&input_names, &[], &output_names)
        .map_err(|error| NativeNodeContractError::InvalidSourceSchema(error.to_string()))?;
    let inputs = schema
        .inputs
        .iter()
        .zip(&catalog.inputs)
        .map(|(input, source)| {
            Ok(NativeInputDescriptor {
                name: input.name.clone(),
                accepted_types: native_value_types_for_input_schema(input).map_err(|error| {
                    NativeNodeContractError::InvalidSourceSchema(error.to_string())
                })?,
                required: source.requirement == crate::NativeInputRequirement::Required,
                hidden: false,
                lazy: false,
                cardinality: NativePortCardinality::Mapped,
                allows_literal: !input.force_input && input.name != "image",
            })
        })
        .collect::<Result<Vec<_>, NativeNodeContractError>>()?;
    let outputs = schema
        .outputs
        .iter()
        .map(|output| {
            Ok(NativeOutputDescriptor {
                name: output.name.clone(),
                produced_type: native_value_type_for_output_schema(output).map_err(|error| {
                    NativeNodeContractError::InvalidSourceSchema(error.to_string())
                })?,
                is_list: false,
            })
        })
        .collect::<Result<Vec<_>, NativeNodeContractError>>()?;
    Ok(NativeNodeBinding::Executable {
        feature_id: catalog
            .node
            .feature_id
            .ok_or(NativeNodeContractError::InvalidFeatureId)?,
        descriptor: NativeNodeDescriptor {
            schema_version: NATIVE_NODE_CONTRACT_SCHEMA_VERSION,
            class_type: node.class_type().to_owned(),
            implementation_version: node.implementation_version().to_owned(),
            source_schema: Some(schema),
            inputs,
            dynamic_inputs: Vec::new(),
            outputs,
            output_node: false,
            effect: NativeEffectClass::Pure,
            cache: NativeCachePolicy::InputIdentity,
        },
        presentation: NativeNodePresentation {
            display_name: display_name.to_owned(),
            category: category.to_owned(),
            description: catalog.presentation.description.unwrap_or_default(),
            output_names,
            search_aliases: aliases.iter().map(|alias| (*alias).to_owned()).collect(),
            is_deprecated: false,
            is_experimental: false,
        },
        node: Arc::new(node),
    })
}

pub(crate) fn input_image(
    context: &NativeNodeContext,
    inputs: &BTreeMap<String, NativeValue>,
    class_type: &str,
) -> Result<ImageTensor, NativeNodeFailure> {
    let handle = required_exact_handle(
        inputs.get("image"),
        "image",
        NativeHandleKind::Image,
        "IMAGE",
    )?;
    let resolved = resolve_tensor(context, handle, class_type)?;
    match resolved.as_ref() {
        NativeStoredPayload::Tensor(payload) if payload.role() == NativeTensorRole::Image => {
            payload
                .image()
                .cloned()
                .ok_or_else(|| invalid_inputs("Missing IMAGE tensor"))
        }
        _ => Err(invalid_inputs("Expected an IMAGE tensor")),
    }
}

enum ImageNode {
    Empty,
    Size,
}

impl NativeNode for ImageNode {
    fn class_type(&self) -> &str {
        match self {
            Self::Empty => "EmptyImage",
            Self::Size => "GetImageSize",
        }
    }

    fn implementation_version(&self) -> &str {
        match self {
            Self::Empty => "source-b8dfdde1-v1",
            Self::Size => "source-a57638bf-v1",
        }
    }

    fn execute<'a>(
        &'a self,
        context: NativeNodeContext,
        inputs: BTreeMap<String, NativeValue>,
    ) -> BoxFuture<'a, Result<NativeNodeOutcome, NativeNodeFailure>> {
        Box::pin(async move {
            check_cancellation(&context, self.class_type())?;
            match self {
                Self::Empty if inputs.len() == 4 => empty_image(&context, &inputs),
                Self::Size if inputs.len() == 1 => {
                    let image = input_image(&context, &inputs, self.class_type())?;
                    let (batch, height, width, _) = image
                        .dimensions()
                        .map_err(|error| invalid_inputs(error.to_string()))?;
                    context.send_progress_text(format!(
                        "width: {width}, height: {height}\n batch size: {batch}"
                    ))?;
                    Ok(NativeNodeOutcome::Values {
                        outputs: [width, height, batch]
                            .into_iter()
                            .map(|value| NativeValue::Primitive {
                                value: NativePrimitive::UnsignedInteger(value),
                            })
                            .collect(),
                        ui: None,
                        effects: Vec::new(),
                    })
                }
                _ => Err(invalid_inputs(format!(
                    "Unexpected inputs to {}",
                    self.class_type()
                ))),
            }
        })
    }
}

fn empty_image(
    context: &NativeNodeContext,
    inputs: &BTreeMap<String, NativeValue>,
) -> Result<NativeNodeOutcome, NativeNodeFailure> {
    let width = bounded_unsigned(inputs.get("width"), "width", 1, 16384)?;
    let height = bounded_unsigned(inputs.get("height"), "height", 1, 16384)?;
    let batch = bounded_unsigned(inputs.get("batch_size"), "batch_size", 1, 4096)?;
    let color = bounded_unsigned(inputs.get("color"), "color", 0, 0xffffff)?;
    let rgb = [16, 8, 0].map(|shift| ((color >> shift) & 255_u64) as f32 / 255.);
    let count = usize::try_from(width * height * batch * 3)
        .map_err(|_| invalid_inputs("Image exceeds address space"))?;
    let compute = context
        .compute_session()
        .map_err(|error| invalid_inputs(error.to_string()))?;
    let execution = compute
        .execution_context(context)
        .map_err(|error| invalid_inputs(error.to_string()))?;
    let failure = |error: sim_tensor::TensorError| {
        check_cancellation(context, "EmptyImage")
            .err()
            .unwrap_or_else(|| NativeNodeFailure {
                kind: crate::NativeNodeFailureKind::Failure,
                code: "image_allocation_failed".into(),
                message: error.to_string(),
                retryable: false,
            })
    };
    let mut values = compute
        .backend()
        .workspace_vec(&execution, count)
        .map_err(failure)?;
    for pixel in 0..count / 3 {
        if pixel.is_multiple_of(4096) {
            execution.check().map_err(failure)?;
        }
        for channel in rgb {
            values.try_push(channel).map_err(failure)?;
        }
    }
    let image = ImageTensor::from_f32(
        compute.backend(),
        &execution,
        batch,
        height,
        width,
        3,
        &values,
    )
    .map_err(failure)?;
    publish_image(context, image, NativeTensorRole::Image, "EmptyImage")
}
