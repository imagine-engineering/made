use crate::{
    NATIVE_NODE_CONTRACT_SCHEMA_VERSION, NativeCachePolicy, NativeEffectClass,
    NativeInputDescriptor, NativeNode, NativeNodeBinding, NativeNodeBindingsFactory,
    NativeNodeContext, NativeNodeContractError, NativeNodeDescriptor, NativeNodeFailure,
    NativeNodeFailureKind, NativeNodeOutcome, NativeNodePresentation, NativeOutputDescriptor,
    NativePortCardinality, NativePrimitive, NativePrimitiveType, NativeTypeUnion, NativeValue,
    NativeValueType, built_in_source_schema, text_format::python_unicode_15_decimal_digit,
};
use futures::future::BoxFuture;
use std::{collections::BTreeMap, sync::Arc};

const CLASS_TYPE: &str = "ColorToRGBInt";
const IMPLEMENTATION_VERSION: &str = "source-61e37fc0-v1";
const INVALID_COLOR_MESSAGE: &str = "Color must be in format #RRGGBB";
const OUTPUT_NAMES: [&str; 2] = ["rgb_int", "hex"];

pub const NODE_DESCRIPTOR_IDS: &[&str] = &["ColorToRGBInt"];
pub const NATIVE_NODE_BINDINGS: NativeNodeBindingsFactory = native_node_bindings;

fn native_node_bindings() -> Result<Vec<NativeNodeBinding>, NativeNodeContractError> {
    let output_names = OUTPUT_NAMES.map(str::to_owned);
    let source_schema = built_in_source_schema(CLASS_TYPE)
        .map_err(|error| NativeNodeContractError::InvalidSourceSchema(error.to_string()))?
        .bind_execution_ports(&["color".to_owned()], &[], &output_names)
        .map_err(|error| NativeNodeContractError::InvalidSourceSchema(error.to_string()))?;
    let string = NativeValueType::Primitive(NativePrimitiveType::String);
    let integer = NativeValueType::Primitive(NativePrimitiveType::Integer);
    Ok(vec![NativeNodeBinding::Executable {
        feature_id: "COMFY-NODE-0077".to_owned(),
        descriptor: NativeNodeDescriptor {
            schema_version: NATIVE_NODE_CONTRACT_SCHEMA_VERSION,
            class_type: CLASS_TYPE.to_owned(),
            implementation_version: IMPLEMENTATION_VERSION.to_owned(),
            source_schema: Some(source_schema),
            inputs: vec![NativeInputDescriptor {
                name: "color".to_owned(),
                accepted_types: NativeTypeUnion::new([string.clone()])?,
                required: true,
                hidden: false,
                lazy: false,
                cardinality: NativePortCardinality::Scalar,
                allows_literal: true,
            }],
            dynamic_inputs: Vec::new(),
            outputs: [integer, string]
                .into_iter()
                .zip(output_names.iter())
                .map(|(produced_type, name)| NativeOutputDescriptor {
                    name: name.clone(),
                    produced_type,
                    is_list: false,
                })
                .collect(),
            output_node: false,
            effect: NativeEffectClass::Pure,
            cache: NativeCachePolicy::InputIdentity,
        },
        presentation: NativeNodePresentation {
            display_name: "Color Picker".to_owned(),
            category: "utilities".to_owned(),
            description: "Return a color RGB integer value and hexadecimal representation."
                .to_owned(),
            output_names: Vec::from(output_names),
            search_aliases: Vec::new(),
            is_deprecated: false,
            is_experimental: false,
        },
        node: Arc::new(ColorPicker),
    }])
}

#[derive(Debug)]
struct ColorPicker;

impl NativeNode for ColorPicker {
    fn class_type(&self) -> &str {
        CLASS_TYPE
    }

    fn implementation_version(&self) -> &str {
        IMPLEMENTATION_VERSION
    }

    fn execute<'a>(
        &'a self,
        context: NativeNodeContext,
        mut inputs: BTreeMap<String, NativeValue>,
    ) -> BoxFuture<'a, Result<NativeNodeOutcome, NativeNodeFailure>> {
        Box::pin(async move {
            check_cancellation(&context)?;
            let Some(NativeValue::Primitive {
                value: NativePrimitive::String(color),
            }) = inputs.remove("color")
            else {
                return Err(invalid_inputs());
            };
            if !inputs.is_empty() {
                return Err(invalid_inputs());
            }
            let rgb = parse_color(&color).ok_or_else(invalid_inputs)?;
            check_cancellation(&context)?;
            Ok(NativeNodeOutcome::Values {
                outputs: vec![
                    NativeValue::Primitive {
                        value: NativePrimitive::Integer(rgb),
                    },
                    NativeValue::Primitive {
                        value: NativePrimitive::String(color),
                    },
                ],
                ui: None,
                effects: Vec::new(),
            })
        })
    }
}

fn parse_color(color: &str) -> Option<i64> {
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

fn invalid_inputs() -> NativeNodeFailure {
    NativeNodeFailure {
        code: "invalid_node_inputs".to_owned(),
        message: INVALID_COLOR_MESSAGE.to_owned(),
        kind: NativeNodeFailureKind::Failure,
        retryable: false,
    }
}

fn check_cancellation(context: &NativeNodeContext) -> Result<(), NativeNodeFailure> {
    context.cancellation.check().map_err(|_| NativeNodeFailure {
        code: "execution_interrupted".to_owned(),
        message: "Color Picker execution was interrupted".to_owned(),
        kind: NativeNodeFailureKind::Interrupted,
        retryable: false,
    })
}
