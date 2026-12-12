use crate::{
    NATIVE_NODE_CONTRACT_SCHEMA_VERSION, NativeCachePolicy, NativeDynamicInputDescriptor,
    NativeEffectClass, NativeHandleKind, NativeHandleStoreError, NativeHandleType,
    NativeInputDescriptor, NativeInputRequirement, NativeNode, NativeNodeBinding,
    NativeNodeBindingsFactory, NativeNodeContext, NativeNodeContractError, NativeNodeDescriptor,
    NativeNodeFailure, NativeNodeFailureKind, NativeNodeOutcome, NativeNodePresentation,
    NativeOutputDescriptor, NativePortCardinality, NativePrimitive, NativeStoredPayload,
    NativeTextFormatError, NativeTextFormatter, NativeValue, built_in_source_schema,
    native_value_type_for_output_schema, native_value_types_for_input_schema,
    text_format::{python_unicode_15_decimal_digit, quoted},
};
use futures::future::BoxFuture;
use serde_json::{Value, json};
use sim_tensor::NativeTensorRole;
use std::{collections::BTreeMap, fmt::Write, sync::Arc};

pub const NODE_DESCRIPTOR_IDS: &[&str] = &[
    "ColorToRGBInt",
    "ComfyMathExpression",
    "ComfyNumberConvert",
    "CreateBoundingBoxes",
    "CreateList",
    "CurveEditor",
    "CustomCombo",
    "ImageHistogram",
    "PreviewAny",
    "ResolutionSelector",
];
pub const NATIVE_NODE_BINDINGS: NativeNodeBindingsFactory = native_node_bindings;
const INVALID_COLOR_MESSAGE: &str = "Color must be in format #RRGGBB";

pub(crate) const ASPECT_RATIOS: &[(&str, f64, f64)] = &[
    ("1:1 (Square)", 1., 1.),
    ("2:3 (Portrait Photo)", 2., 3.),
    ("3:2 (Photo)", 3., 2.),
    ("3:4 (Portrait Standard)", 3., 4.),
    ("4:3 (Standard)", 4., 3.),
    ("9:16 (Portrait Widescreen)", 9., 16.),
    ("16:9 (Widescreen)", 16., 9.),
    ("21:9 (Ultrawide)", 21., 9.),
];

#[derive(Clone, Copy, Debug)]
enum Utility {
    ColorPicker,
    MathExpression,
    NumberConvert,
    CreateBoundingBoxes,
    CreateList,
    CurveEditor,
    CustomCombo,
    ImageHistogram,
    PreviewAny,
    ResolutionSelector,
}

fn native_node_bindings() -> Result<Vec<NativeNodeBinding>, NativeNodeContractError> {
    [
        Utility::ColorPicker,
        Utility::MathExpression,
        Utility::NumberConvert,
        Utility::CreateBoundingBoxes,
        Utility::CreateList,
        Utility::CurveEditor,
        Utility::CustomCombo,
        Utility::ImageHistogram,
        Utility::PreviewAny,
        Utility::ResolutionSelector,
    ]
    .into_iter()
    .map(native_binding)
    .collect()
}

fn native_binding(node: Utility) -> Result<NativeNodeBinding, NativeNodeContractError> {
    let catalog = built_in_source_schema(node.class_type())
        .map_err(|error| NativeNodeContractError::InvalidSourceSchema(error.to_string()))?;
    let (input_names, output_names, aliases): (&[&str], &[&str], &[&str]) = match node {
        Utility::ColorPicker => (&["color"], &["rgb_int", "hex"], &[]),
        Utility::MathExpression => (
            &["expression"],
            &["FLOAT", "INT", "BOOL"],
            &[
                "expression",
                "formula",
                "calculate",
                "calculator",
                "eval",
                "math",
            ],
        ),
        Utility::NumberConvert => (
            &["value"],
            &["FLOAT", "INT"],
            &[
                "int to float",
                "float to int",
                "number convert",
                "int2float",
                "float2int",
                "cast",
                "parse number",
                "string to number",
                "bool to int",
            ],
        ),
        Utility::CreateBoundingBoxes => (
            &["background", "width", "height", "editor_state"],
            &["preview", "bboxes", "elements"],
            &[],
        ),
        Utility::CreateList => (
            &[],
            &["list"],
            &["Image Iterator", "Text Iterator", "Iterator"],
        ),
        Utility::CurveEditor => (&["curve", "histogram"], &["curve"], &[]),
        Utility::CustomCombo => (&["choice"], &["STRING", "INDEX"], &[]),
        Utility::ImageHistogram => (
            &["image"],
            &["rgb", "luminance", "red", "green", "blue"],
            &[],
        ),
        Utility::PreviewAny => (
            &["source"],
            &["STRING"],
            &[
                "show output",
                "inspect",
                "debug",
                "print value",
                "show text",
            ],
        ),
        Utility::ResolutionSelector => (
            &["aspect_ratio", "megapixels", "multiple"],
            &["width", "height"],
            &[],
        ),
    };
    let input_names = input_names
        .iter()
        .map(|name| (*name).to_owned())
        .collect::<Vec<_>>();
    let output_names = output_names
        .iter()
        .map(|name| (*name).to_owned())
        .collect::<Vec<_>>();
    let mut source_schema = catalog
        .bind_execution_ports(&input_names, &catalog.dynamic_inputs, &output_names)
        .map_err(|error| NativeNodeContractError::InvalidSourceSchema(error.to_string()))?;
    let mut inputs = source_schema
        .inputs
        .iter()
        .zip(&catalog.inputs)
        .map(|(input, source)| {
            Ok(NativeInputDescriptor {
                name: input.name.clone(),
                accepted_types: native_value_types_for_input_schema(input).map_err(|error| {
                    NativeNodeContractError::InvalidSourceSchema(error.to_string())
                })?,
                required: source.requirement == NativeInputRequirement::Required,
                hidden: false,
                lazy: false,
                // These widgets store one structured value as a JSON array. The
                // array is not a sequence of independent node invocations.
                cardinality: if matches!(input.name.as_str(), "curve" | "editor_state") {
                    NativePortCardinality::Scalar
                } else {
                    NativePortCardinality::Mapped
                },
                allows_literal: !matches!(node, Utility::ImageHistogram)
                    && !matches!(input.name.as_str(), "histogram" | "background"),
            })
        })
        .collect::<Result<Vec<_>, NativeNodeContractError>>()?;
    if matches!(node, Utility::CustomCombo) {
        // The frontend sends the selected index as a hidden widget. The backend
        // accepts it via keyword arguments outside the declared choice schema.
        let index = crate::NativeInputSchemaMetadata::compatibility("index", "INT");
        inputs.push(NativeInputDescriptor {
            name: index.name.clone(),
            accepted_types: native_value_types_for_input_schema(&index)
                .map_err(|error| NativeNodeContractError::InvalidSourceSchema(error.to_string()))?,
            required: false,
            hidden: true,
            lazy: false,
            cardinality: NativePortCardinality::Mapped,
            allows_literal: true,
        });
        source_schema.inputs.push(index);
    }
    let dynamic_inputs = source_schema
        .dynamic_inputs
        .iter()
        .map(|dynamic| {
            Ok(NativeDynamicInputDescriptor {
                name_template: dynamic.identity.clone(),
                start_index: dynamic.start_index,
                minimum_count: dynamic.minimum_count,
                maximum_count: dynamic.maximum_count,
                input: NativeInputDescriptor {
                    name: dynamic.input.name.clone(),
                    accepted_types: native_value_types_for_input_schema(&dynamic.input).map_err(
                        |error| NativeNodeContractError::InvalidSourceSchema(error.to_string()),
                    )?,
                    required: true,
                    hidden: false,
                    lazy: false,
                    cardinality: if matches!(node, Utility::MathExpression) {
                        NativePortCardinality::Mapped
                    } else {
                        NativePortCardinality::List
                    },
                    allows_literal: matches!(node, Utility::MathExpression),
                },
            })
        })
        .collect::<Result<Vec<_>, NativeNodeContractError>>()?;
    let outputs = source_schema
        .outputs
        .iter()
        .map(|output| {
            Ok(NativeOutputDescriptor {
                name: output.name.clone(),
                produced_type: native_value_type_for_output_schema(output).map_err(|error| {
                    NativeNodeContractError::InvalidSourceSchema(error.to_string())
                })?,
                is_list: matches!(node, Utility::CreateList),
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
            source_schema: Some(source_schema),
            inputs,
            dynamic_inputs,
            outputs,
            output_node: matches!(node, Utility::PreviewAny),
            effect: NativeEffectClass::Pure,
            cache: NativeCachePolicy::InputIdentity,
        },
        presentation: NativeNodePresentation {
            display_name: match node {
                Utility::PreviewAny => "Preview as Text".to_owned(),
                _ => catalog
                    .presentation
                    .display_name
                    .unwrap_or_else(|| node.class_type().to_owned()),
            },
            category: "utilities".to_owned(),
            description: match node {
                Utility::ColorPicker => {
                    "Return a color RGB integer value and hexadecimal representation.".to_owned()
                }
                _ => catalog.presentation.description.unwrap_or_default(),
            },
            output_names,
            search_aliases: aliases.iter().map(|alias| (*alias).to_owned()).collect(),
            is_deprecated: false,
            is_experimental: catalog.presentation.is_experimental,
        },
        node: Arc::new(node),
    })
}

impl NativeNode for Utility {
    fn class_type(&self) -> &str {
        match self {
            Self::ColorPicker => "ColorToRGBInt",
            Self::MathExpression => "ComfyMathExpression",
            Self::NumberConvert => "ComfyNumberConvert",
            Self::CreateBoundingBoxes => "CreateBoundingBoxes",
            Self::CreateList => "CreateList",
            Self::CurveEditor => "CurveEditor",
            Self::CustomCombo => "CustomCombo",
            Self::ImageHistogram => "ImageHistogram",
            Self::PreviewAny => "PreviewAny",
            Self::ResolutionSelector => "ResolutionSelector",
        }
    }

    fn implementation_version(&self) -> &str {
        match self {
            Self::ColorPicker => "source-61e37fc0-v1",
            Self::MathExpression => "source-b117db3e-v1",
            Self::NumberConvert => "source-3249f74c-v1",
            Self::CreateBoundingBoxes => "source-9352fd01-v1",
            Self::CreateList => "source-d27a5381-v1",
            Self::CurveEditor | Self::ImageHistogram => "source-1732f560-v1",
            Self::CustomCombo => "source-2cb1ce14-v1",
            Self::PreviewAny => "source-06539abd-v3",
            Self::ResolutionSelector => "source-2c6ca2d3-v1",
        }
    }

    fn execute<'a>(
        &'a self,
        context: NativeNodeContext,
        inputs: BTreeMap<String, NativeValue>,
    ) -> BoxFuture<'a, Result<NativeNodeOutcome, NativeNodeFailure>> {
        Box::pin(async move {
            let check_cancellation = || {
                context
                    .cancellation
                    .check()
                    .map_err(|_| interrupted(self.class_type()))
            };
            check_cancellation()?;
            let outcome = self.evaluate(&context, inputs)?;
            // The preview publisher checks cancellation while it can still revoke both handles.
            if !matches!(self, Self::CreateBoundingBoxes) {
                check_cancellation()?;
            }
            Ok(outcome)
        })
    }
}

impl Utility {
    fn evaluate(
        &self,
        context: &NativeNodeContext,
        mut inputs: BTreeMap<String, NativeValue>,
    ) -> Result<NativeNodeOutcome, NativeNodeFailure> {
        let mut take = |name: &str| match inputs.remove(name) {
            Some(NativeValue::Primitive { value }) => Ok(value),
            _ => Err(invalid(format!("Expected a primitive input for {name}"))),
        };
        let outputs = match self {
            Self::CreateBoundingBoxes => return crate::bounding_boxes::execute(context, inputs),
            Self::CreateList => return create_list(context, inputs),
            Self::MathExpression => return crate::math_expression::execute(context, inputs),
            Self::ImageHistogram => return image_histogram(context, inputs),
            Self::PreviewAny => return preview_any(context, inputs),
            Self::CurveEditor => return curve_editor(inputs),
            Self::CustomCombo => {
                let choice = match inputs.remove("choice") {
                    Some(NativeValue::PreservedUnknown {
                        type_name,
                        value: Value::String(choice),
                    }) if type_name == "COMBO" => choice,
                    Some(NativeValue::Primitive {
                        value: NativePrimitive::String(choice),
                    }) => choice,
                    _ => return Err(invalid("Expected a CustomCombo choice")),
                };
                let index = match inputs.remove("index") {
                    None => NativePrimitive::Integer(0),
                    Some(NativeValue::Primitive {
                        value:
                            index @ (NativePrimitive::Integer(_) | NativePrimitive::UnsignedInteger(_)),
                    }) => index,
                    _ => return Err(invalid("Expected an integer CustomCombo index")),
                };
                return Ok(NativeNodeOutcome::Values {
                    outputs: vec![
                        NativeValue::Primitive {
                            value: NativePrimitive::String(choice),
                        },
                        NativeValue::Primitive { value: index },
                    ],
                    ui: None,
                    effects: Vec::new(),
                });
            }
            Self::ColorPicker => {
                let NativePrimitive::String(color) = take("color")? else {
                    return Err(invalid(INVALID_COLOR_MESSAGE));
                };
                let rgb = parse_color(&color).ok_or_else(|| invalid(INVALID_COLOR_MESSAGE))?;
                [
                    NativePrimitive::Integer(rgb),
                    NativePrimitive::String(color),
                ]
            }
            Self::NumberConvert => convert_number(take("value")?)?,
            Self::ResolutionSelector => resolution(
                take("aspect_ratio")?,
                take("megapixels")?,
                take("multiple")?,
            )?,
        };
        if !inputs.is_empty() {
            return Err(invalid("Unexpected utility inputs"));
        }
        Ok(NativeNodeOutcome::Values {
            outputs: outputs
                .into_iter()
                .map(|value| NativeValue::Primitive { value })
                .collect(),
            ui: None,
            effects: Vec::new(),
        })
    }
}

fn create_list(
    context: &NativeNodeContext,
    mut inputs: BTreeMap<String, NativeValue>,
) -> Result<NativeNodeOutcome, NativeNodeFailure> {
    let mut values = Vec::new();
    for index in 0..10 {
        let name = format!("inputs.input{index}");
        let Some(input) = inputs.remove(&name) else {
            if index == 0 {
                return Err(invalid("Missing inputs.input0"));
            }
            continue;
        };
        let NativeValue::List { values: items } = input else {
            return Err(invalid(format!("Expected a list for {name}")));
        };
        if items.len() > crate::execution::MAX_LIST_VALUES - values.len() {
            return Err(invalid("CreateList exceeds the list length limit"));
        }
        for item in items {
            context
                .cancellation
                .check()
                .map_err(|_| interrupted("CreateList"))?;
            item.validate()
                .map_err(|error| invalid(error.to_string()))?;
            values.push(item);
        }
    }
    if !inputs.is_empty() {
        return Err(invalid("Unexpected CreateList inputs"));
    }
    Ok(NativeNodeOutcome::Values {
        outputs: vec![NativeValue::List { values }],
        ui: None,
        effects: Vec::new(),
    })
}

fn preview_any(
    context: &NativeNodeContext,
    inputs: BTreeMap<String, NativeValue>,
) -> Result<NativeNodeOutcome, NativeNodeFailure> {
    let source = inputs
        .get("source")
        .filter(|_| inputs.len() == 1)
        .ok_or_else(|| invalid("PreviewAny expects one source"))?;
    source
        .validate()
        .map_err(|error| invalid(error.to_string()))?;
    let format_error = |error: NativeTextFormatError| match error {
        NativeTextFormatError::Cancelled => interrupted("PreviewAny"),
        error => invalid(error.to_string()),
    };
    let text = match source {
        NativeValue::Primitive { .. } => {
            NativeTextFormatter::format("{source!s}", &inputs, &context.cancellation)
                .map_err(format_error)?
        }
        NativeValue::PreservedUnknown {
            value: Value::String(text),
            ..
        } => text.clone(),
        NativeValue::PreservedUnknown { value, .. } => {
            let json =
                crate::generated_text_01::dump_json(value, 4, &context.cancellation, "PreviewAny")?;
            // Python's json.dumps escapes non-ASCII code points as UTF-16 units.
            let mut text = String::with_capacity(json.len());
            for unit in json.encode_utf16() {
                if unit < 0x7f {
                    text.push(unit as u8 as char);
                } else {
                    write!(text, "\\u{unit:04x}").map_err(|error| invalid(error.to_string()))?;
                }
            }
            text
        }
        NativeValue::List { .. } => return Err(invalid("PreviewAny expects a mapped scalar")),
        NativeValue::Handle { value: handle } => {
            let resolved = context
                .handle_store()
                .resolve(handle, handle.handle_type(), &context.cancellation)
                .map_err(|error| match error {
                    NativeHandleStoreError::Cancelled => interrupted("PreviewAny"),
                    _ => invalid(error.to_string()),
                })?;
            match resolved.as_ref() {
                NativeStoredPayload::Tensor(tensor) => {
                    crate::text_format::preview_float_tensor(tensor.tensor(), &context.cancellation)
                        .map_err(format_error)?
                }
                NativeStoredPayload::Camera(camera) => {
                    let info = camera
                        .viewer_info()
                        .ok_or_else(|| invalid("Expected viewer camera information"))?;
                    crate::generated_text_01::dump_json(
                        &info,
                        4,
                        &context.cancellation,
                        "PreviewAny",
                    )?
                }
                _ => {
                    return Err(invalid(
                        "PreviewAny requires a tensor or a serializable value",
                    ));
                }
            }
        }
    };
    let ui = json!({"text": [&text]});
    let output = NativeValue::Primitive {
        value: NativePrimitive::String(text),
    };
    output
        .validate()
        .map_err(|error| invalid(error.to_string()))?;
    Ok(NativeNodeOutcome::Values {
        outputs: vec![output],
        ui: Some(ui),
        effects: Vec::new(),
    })
}

fn curve_editor(
    mut inputs: BTreeMap<String, NativeValue>,
) -> Result<NativeNodeOutcome, NativeNodeFailure> {
    let curve = inputs
        .remove("curve")
        .ok_or_else(|| invalid("Missing curve"))?;
    let parsed = crate::generated_image_shader_01::parse_curve(&curve)?;
    let ui = match inputs.remove("histogram") {
        None => None,
        Some(NativeValue::PreservedUnknown {
            type_name,
            value: Value::Array(counts),
        }) if type_name == "HISTOGRAM" => Some(json!({"histogram": counts})),
        _ => return Err(invalid("Expected a HISTOGRAM array")),
    };
    if !inputs.is_empty() {
        return Err(invalid("Unexpected Curve Editor inputs"));
    }
    let interpolation = if parsed.linear {
        "linear"
    } else {
        "monotone_cubic"
    };
    Ok(NativeNodeOutcome::Values {
        outputs: vec![NativeValue::PreservedUnknown {
            type_name: "CURVE".to_owned(),
            value: json!({"points": parsed.points, "interpolation": interpolation}),
        }],
        ui,
        effects: Vec::new(),
    })
}

fn image_histogram(
    context: &NativeNodeContext,
    inputs: BTreeMap<String, NativeValue>,
) -> Result<NativeNodeOutcome, NativeNodeFailure> {
    let Some(NativeValue::Handle { value: handle }) = inputs.get("image") else {
        return Err(invalid("Image Histogram requires an IMAGE"));
    };
    if inputs.len() != 1 {
        return Err(invalid("Unexpected Image Histogram inputs"));
    }
    let expected = NativeHandleType::new(NativeHandleKind::Image, "IMAGE")
        .map_err(|error| invalid(error.to_string()))?;
    let resolved = context
        .handle_store()
        .resolve(handle, &expected, &context.cancellation)
        .map_err(|error| match error {
            NativeHandleStoreError::Cancelled => interrupted("ImageHistogram"),
            _ => NativeNodeFailure {
                code: "invalid_image_handle".to_owned(),
                ..invalid(error.to_string())
            },
        })?;
    let NativeStoredPayload::Tensor(tensor) = resolved.as_ref() else {
        return Err(invalid("Expected an IMAGE tensor"));
    };
    let image = tensor
        .image()
        .filter(|_| tensor.role() == NativeTensorRole::Image)
        .ok_or_else(|| invalid("Image Histogram requires an IMAGE tensor"))?;
    let (batch, height, width, channels) = image
        .dimensions()
        .map_err(|error| invalid(error.to_string()))?;
    if batch == 0 || channels < 3 {
        return Err(invalid("Image Histogram requires at least one RGB frame"));
    }
    let frame_length = height
        .checked_mul(width)
        .and_then(|pixels| pixels.checked_mul(channels))
        .and_then(|length| usize::try_from(length).ok())
        .ok_or_else(|| invalid("Image dimensions overflow"))?;
    // The source samples only the first frame and ignores any alpha channel.
    let frame = image
        .as_f32_slice()
        .map_err(|error| invalid(error.to_string()))?
        .get(..frame_length)
        .ok_or_else(|| invalid("Missing image frame"))?;
    let mut red = [0u64; 256];
    let mut green = [0u64; 256];
    let mut blue = [0u64; 256];
    let mut luminance = [0u64; 256];
    let bin = |value: f32| usize::from((value * 255.0) as u8);
    let channels = usize::try_from(channels).map_err(|_| invalid("Channel count overflow"))?;
    for (index, pixel) in frame.chunks_exact(channels).enumerate() {
        if index % 4096 == 0 {
            context
                .cancellation
                .check()
                .map_err(|_| interrupted("ImageHistogram"))?;
        }
        let [red_value, green_value, blue_value, ..] = pixel else {
            return Err(invalid("Incomplete RGB pixel"));
        };
        red[bin(*red_value)] += 1;
        green[bin(*green_value)] += 1;
        blue[bin(*blue_value)] += 1;
        luminance[bin(0.2126 * red_value + 0.7152 * green_value + 0.0722 * blue_value)] += 1;
    }
    let composite = std::array::from_fn(|index| (red[index] + green[index] + blue[index]) / 3);
    let outputs = [composite, luminance, red, green, blue]
        .into_iter()
        .map(|counts| NativeValue::PreservedUnknown {
            type_name: "HISTOGRAM".to_owned(),
            value: Value::Array(counts.into_iter().map(Value::from).collect()),
        })
        .collect();
    Ok(NativeNodeOutcome::Values {
        outputs,
        ui: None,
        effects: Vec::new(),
    })
}

pub(crate) fn interrupted(name: &str) -> NativeNodeFailure {
    NativeNodeFailure {
        code: "execution_interrupted".to_owned(),
        message: format!("{name} execution was interrupted"),
        kind: NativeNodeFailureKind::Interrupted,
        retryable: false,
    }
}

fn resolution(
    ratio: NativePrimitive,
    megapixels: NativePrimitive,
    multiple: NativePrimitive,
) -> Result<[NativePrimitive; 2], NativeNodeFailure> {
    let NativePrimitive::String(ratio) = ratio else {
        return Err(invalid("Expected an aspect ratio"));
    };
    let &(_, width, height) = ASPECT_RATIOS
        .iter()
        .find(|(name, _, _)| *name == ratio)
        .ok_or_else(|| invalid("Unknown aspect ratio"))?;
    let NativePrimitive::Number(megapixels @ 0.1..=16.0) = megapixels else {
        return Err(invalid("Megapixels must be between 0.1 and 16"));
    };
    let multiple = match multiple {
        NativePrimitive::Integer(value @ 8..=128) => value,
        NativePrimitive::UnsignedInteger(value @ 8..=128) => value as i64,
        _ => return Err(invalid("Multiple must be between 8 and 128")),
    };
    let scale = (megapixels * 1024.0 * 1024.0 / (width * height)).sqrt();
    Ok([width, height].map(|factor| {
        NativePrimitive::Integer(
            (factor * scale / multiple as f64).round_ties_even() as i64 * multiple,
        )
    }))
}

pub(crate) fn convert_number(
    input: NativePrimitive,
) -> Result<[NativePrimitive; 2], NativeNodeFailure> {
    let (number, integer) = match input {
        NativePrimitive::Boolean(value) => {
            (f64::from(value), NativePrimitive::Integer(i64::from(value)))
        }
        NativePrimitive::Integer(value) => (value as f64, input),
        NativePrimitive::UnsignedInteger(value) => (value as f64, input),
        NativePrimitive::Number(value) => (value, truncated_integer(value)?),
        NativePrimitive::String(value) => parse_number(&value)?,
        NativePrimitive::Null => return Err(invalid("Unsupported input type: NoneType")),
    };
    Ok([NativePrimitive::Number(number), integer])
}

fn parse_number(value: &str) -> Result<(f64, NativePrimitive), NativeNodeFailure> {
    let text = value.trim_matches(|character: char| {
        character.is_whitespace() || ('\u{1c}'..='\u{1f}').contains(&character)
    });
    if text.is_empty() {
        return Err(invalid("Cannot convert empty string to number."));
    }
    let malformed = || {
        let failure = invalid(format!(
            "Cannot convert string to number: {}",
            quoted(value, false)
        ));
        // Quoting can expand even a valid, bounded workflow string past the error wire limit.
        if failure.validate().is_err() {
            invalid("Cannot convert string to number.")
        } else {
            failure
        }
    };
    let mut normalized = String::with_capacity(text.len());
    let mut previous_digit = false;
    let mut separator = false;
    for character in text.chars() {
        if character == '_' && previous_digit {
            separator = true;
            previous_digit = false;
            continue;
        }
        let character = if character.is_ascii() {
            character
        } else {
            char::from(b'0' + python_unicode_15_decimal_digit(character).ok_or_else(malformed)?)
        };
        previous_digit = character.is_ascii_digit();
        if separator && !previous_digit {
            return Err(malformed());
        }
        separator = false;
        normalized.push(character);
    }
    if separator {
        return Err(malformed());
    }
    let number = normalized.parse::<f64>().map_err(|_| malformed())?;
    // A float round trip would lose low bits for integer strings above 2^53.
    let integer = if let Ok(integer) = normalized.parse::<i64>() {
        NativePrimitive::Integer(integer)
    } else if let Ok(integer) = normalized.parse::<u64>() {
        NativePrimitive::UnsignedInteger(integer)
    } else if number.is_finite() && !normalized.contains(['.', 'e', 'E']) {
        return Err(invalid("Integer exceeds the native integer range"));
    } else {
        truncated_integer(number)?
    };
    Ok((number, integer))
}

fn truncated_integer(number: f64) -> Result<NativePrimitive, NativeNodeFailure> {
    if !number.is_finite() {
        let label = if number.is_nan() {
            "nan"
        } else if number.is_sign_negative() {
            "-inf"
        } else {
            "inf"
        };
        return Err(invalid(format!(
            "Cannot convert non-finite value to number: {label}"
        )));
    }
    // Both positive maxima round up to the next power of two in f64.
    if !(i64::MIN as f64..u64::MAX as f64).contains(&number) {
        return Err(invalid("Integer exceeds the native integer range"));
    }
    if number >= i64::MAX as f64 {
        Ok(NativePrimitive::UnsignedInteger(number as u64))
    } else {
        Ok(NativePrimitive::Integer(number as i64))
    }
}

pub(crate) fn invalid(message: impl Into<String>) -> NativeNodeFailure {
    NativeNodeFailure {
        code: "invalid_node_inputs".to_owned(),
        message: message.into(),
        kind: NativeNodeFailureKind::Failure,
        retryable: false,
    }
}

pub(crate) fn parse_color(color: &str) -> Option<i64> {
    let characters = color.strip_prefix('#')?;
    if characters.chars().take(7).count() != 6 {
        return None;
    }
    let mut encoded = [0u8; 6];
    for (byte, character) in encoded.iter_mut().zip(characters.chars()) {
        *byte = if character.is_ascii() {
            character as u8
        } else if let Some(digit) = python_unicode_15_decimal_digit(character) {
            b'0' + digit
        } else if character.is_whitespace() {
            b' '
        } else {
            return None;
        };
    }

    parse_hex_integer(&encoded)?;
    let [Some(red), Some(green), Some(blue)] = [
        parse_hex_integer(&encoded[..2]),
        parse_hex_integer(&encoded[2..4]),
        parse_hex_integer(&encoded[4..]),
    ] else {
        // The source uses white when an admitted six-character integer fails channel parsing.
        return Some(0xff_ff_ff);
    };
    Some(red * 65_536 + green * 256 + blue)
}

fn parse_hex_integer(encoded: &[u8]) -> Option<i64> {
    let trimmed = std::str::from_utf8(encoded)
        .ok()?
        .trim_matches(|character: char| character.is_ascii_whitespace() || character == '\u{b}');
    let (sign, digits) = match trimmed.as_bytes() {
        [b'-', rest @ ..] => (-1, rest),
        [b'+', rest @ ..] => (1, rest),
        digits => (1, digits),
    };
    let digits = match digits {
        [b'0', b'x' | b'X', rest @ ..] => rest.strip_prefix(b"_").unwrap_or(rest),
        digits => digits,
    };
    let mut previous_was_digit = false;
    let mut value = 0i64;
    for byte in digits {
        let digit = match byte {
            b'0'..=b'9' => byte - b'0',
            b'a'..=b'f' => byte - b'a' + 10,
            b'A'..=b'F' => byte - b'A' + 10,
            b'_' if previous_was_digit => {
                previous_was_digit = false;
                continue;
            }
            _ => return None,
        };
        previous_was_digit = true;
        value = value * 16 + i64::from(digit);
    }
    previous_was_digit.then_some(sign * value)
}
