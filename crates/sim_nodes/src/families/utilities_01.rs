use crate::{
    NATIVE_NODE_CONTRACT_SCHEMA_VERSION, NativeCachePolicy, NativeEffectClass,
    NativeInputDescriptor, NativeNode, NativeNodeBinding, NativeNodeBindingsFactory,
    NativeNodeContext, NativeNodeContractError, NativeNodeDescriptor, NativeNodeFailure,
    NativeNodeFailureKind, NativeNodeOutcome, NativeNodePresentation, NativeOutputDescriptor,
    NativePortCardinality, NativePrimitive, NativeValue, built_in_source_schema,
    native_value_type_for_output_schema, native_value_types_for_input_schema,
    text_format::{python_unicode_15_decimal_digit, quoted},
};
use futures::future::BoxFuture;
use std::{collections::BTreeMap, sync::Arc};

pub const NODE_DESCRIPTOR_IDS: &[&str] =
    &["ColorToRGBInt", "ComfyNumberConvert", "ResolutionSelector"];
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
    NumberConvert,
    ResolutionSelector,
}

fn native_node_bindings() -> Result<Vec<NativeNodeBinding>, NativeNodeContractError> {
    [
        Utility::ColorPicker,
        Utility::NumberConvert,
        Utility::ResolutionSelector,
    ]
    .into_iter()
    .map(native_binding)
    .collect()
}

fn native_binding(node: Utility) -> Result<NativeNodeBinding, NativeNodeContractError> {
    let catalog = built_in_source_schema(node.class_type())
        .map_err(|error| NativeNodeContractError::InvalidSourceSchema(error.to_string()))?;
    let (input_names, output_names, aliases): (&[&str], _, &[&str]) = match node {
        Utility::ColorPicker => (&["color"], ["rgb_int", "hex"], &[]),
        Utility::NumberConvert => (
            &["value"],
            ["FLOAT", "INT"],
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
        Utility::ResolutionSelector => (
            &["aspect_ratio", "megapixels", "multiple"],
            ["width", "height"],
            &[],
        ),
    };
    let input_names = input_names
        .iter()
        .map(|name| (*name).to_owned())
        .collect::<Vec<_>>();
    let output_names = output_names.map(str::to_owned);
    let source_schema = catalog
        .bind_execution_ports(&input_names, &[], &output_names)
        .map_err(|error| NativeNodeContractError::InvalidSourceSchema(error.to_string()))?;
    let inputs = source_schema
        .inputs
        .iter()
        .map(|input| {
            Ok(NativeInputDescriptor {
                name: input.name.clone(),
                accepted_types: native_value_types_for_input_schema(input).map_err(|error| {
                    NativeNodeContractError::InvalidSourceSchema(error.to_string())
                })?,
                required: true,
                hidden: false,
                lazy: false,
                cardinality: NativePortCardinality::Scalar,
                allows_literal: true,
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
            source_schema: Some(source_schema),
            inputs,
            dynamic_inputs: Vec::new(),
            outputs,
            output_node: false,
            effect: NativeEffectClass::Pure,
            cache: NativeCachePolicy::InputIdentity,
        },
        presentation: NativeNodePresentation {
            display_name: catalog
                .presentation
                .display_name
                .unwrap_or_else(|| node.class_type().to_owned()),
            category: "utilities".to_owned(),
            description: match node {
                Utility::ColorPicker => {
                    "Return a color RGB integer value and hexadecimal representation.".to_owned()
                }
                _ => catalog.presentation.description.unwrap_or_default(),
            },
            output_names: Vec::from(output_names),
            search_aliases: aliases.iter().map(|alias| (*alias).to_owned()).collect(),
            is_deprecated: false,
            is_experimental: false,
        },
        node: Arc::new(node),
    })
}

impl NativeNode for Utility {
    fn class_type(&self) -> &str {
        match self {
            Self::ColorPicker => "ColorToRGBInt",
            Self::NumberConvert => "ComfyNumberConvert",
            Self::ResolutionSelector => "ResolutionSelector",
        }
    }

    fn implementation_version(&self) -> &str {
        match self {
            Self::ColorPicker => "source-61e37fc0-v1",
            Self::NumberConvert => "source-3249f74c-v1",
            Self::ResolutionSelector => "source-2c6ca2d3-v1",
        }
    }

    fn execute<'a>(
        &'a self,
        context: NativeNodeContext,
        mut inputs: BTreeMap<String, NativeValue>,
    ) -> BoxFuture<'a, Result<NativeNodeOutcome, NativeNodeFailure>> {
        Box::pin(async move {
            let check_cancellation = || {
                context.cancellation.check().map_err(|_| NativeNodeFailure {
                    code: "execution_interrupted".to_owned(),
                    message: format!("{} execution was interrupted", self.class_type()),
                    kind: NativeNodeFailureKind::Interrupted,
                    retryable: false,
                })
            };
            check_cancellation()?;
            let mut take = |name: &str| match inputs.remove(name) {
                Some(NativeValue::Primitive { value }) => Ok(value),
                _ => Err(invalid(format!("Expected a primitive input for {name}"))),
            };
            let outputs = match self {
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
            check_cancellation()?;
            Ok(NativeNodeOutcome::Values {
                outputs: outputs
                    .into_iter()
                    .map(|value| NativeValue::Primitive { value })
                    .collect(),
                ui: None,
                effects: Vec::new(),
            })
        })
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

fn convert_number(input: NativePrimitive) -> Result<[NativePrimitive; 2], NativeNodeFailure> {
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

fn invalid(message: impl Into<String>) -> NativeNodeFailure {
    NativeNodeFailure {
        code: "invalid_node_inputs".to_owned(),
        message: message.into(),
        kind: NativeNodeFailureKind::Failure,
        retryable: false,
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
