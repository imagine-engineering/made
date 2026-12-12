use crate::{
    NativeHandleKind, NativeHandleType, NativeNodeContext, NativeNodeFailure, NativeNodeOutcome,
    NativePrimitive, NativeStoredPayload, NativeValue,
    generated_utilities_01::{interrupted, invalid, parse_color},
};
use serde_json::{Value, json};
use sim_media::{BoundingBoxPreviewRegion, NativeBoundingBox, NativeBoundingBoxPayload};
use sim_tensor::{NativeTensorPayload, NativeTensorRole};
use std::{collections::BTreeMap, sync::Arc};

type Result<T> = std::result::Result<T, NativeNodeFailure>;

fn region(
    value: &Value,
    width: f64,
    height: f64,
) -> Result<(NativeBoundingBox, BoundingBoxPreviewRegion, Value)> {
    let fraction = |key: &str, dimension: f64| match value.get(key) {
        Some(number) => number
            .as_f64()
            .map(|coordinate| coordinate / dimension)
            .ok_or_else(|| invalid(format!("Expected a numeric box {key}"))),
        None => Ok(0.0),
    };
    let x = fraction("x", width)?;
    let y = fraction("y", height)?;
    let extent_x = fraction("width", width)?;
    let extent_y = fraction("height", height)?;
    let (left, right) = (x.min(x + extent_x), x.max(x + extent_x));
    let (top, bottom) = (y.min(y + extent_y), y.max(y + extent_y));
    let pixels = NativeBoundingBox::checked(
        (left * width).round_ties_even(),
        (top * height).round_ties_even(),
        (extent_x.abs() * width).round_ties_even(),
        (extent_y.abs() * height).round_ties_even(),
        None,
        None,
    )
    .map_err(|error| invalid(error.to_string()))?;
    let metadata = value.get("metadata");
    let field = |name: &str| metadata.and_then(|object| object.get(name));
    let is_text = field("type").and_then(Value::as_str) == Some("text");
    let description = field("desc").and_then(Value::as_str).unwrap_or_default();
    let text = field("text").and_then(Value::as_str).unwrap_or_default();
    let mut body = description.to_owned();
    let grid = |value: f64| (value * 1000.0).round_ties_even().clamp(0., 1000.) as u16;
    let mut element = json!({
        "type": if is_text { "text" } else { "obj" },
        "bbox": [grid(top), grid(left), grid(bottom), grid(right)],
        "desc": description,
    });
    if is_text {
        element["text"] = json!(text);
        if !text.is_empty() {
            body = if description.is_empty() {
                format!("\"{text}\"")
            } else {
                format!("\"{text}\" — {description}")
            };
        }
    }
    let colors: Box<dyn Iterator<Item = &Value> + '_> = match field("palette") {
        Some(Value::Array(colors)) => Box::new(colors.iter()),
        Some(Value::Object(colors)) => Box::new(colors.values()),
        _ => Box::new(std::iter::empty()),
    };
    let colors: Vec<_> = colors
        .filter_map(Value::as_str)
        .filter(|color| !color.is_empty())
        .take(5)
        .collect();
    if !colors.is_empty() {
        element["color_palette"] = Value::Array(
            colors
                .iter()
                .map(|color| Value::String(color.to_uppercase()))
                .collect(),
        );
    }
    let palette = colors
        .into_iter()
        .map(|color| {
            let rgb =
                parse_color(&format!("#{}", color.trim_start_matches('#'))).unwrap_or(0xffffff);
            [(rgb >> 16) as u8, (rgb >> 8) as u8, rgb as u8]
        })
        .collect();
    Ok((
        pixels,
        BoundingBoxPreviewRegion {
            bounds: [left, top, right, bottom],
            palette,
            body,
        },
        element,
    ))
}

pub(crate) fn execute(
    context: &NativeNodeContext,
    mut inputs: BTreeMap<String, NativeValue>,
) -> Result<NativeNodeOutcome> {
    let mut dimension = |name: &str| match inputs.remove(name) {
        Some(NativeValue::Primitive {
            value: NativePrimitive::Integer(value @ 64..=16384),
        }) => Ok(value as u64),
        Some(NativeValue::Primitive {
            value: NativePrimitive::UnsignedInteger(value @ 64..=16384),
        }) => Ok(value),
        _ => Err(invalid(format!(
            "Expected a canvas {name} from 64 to 16384"
        ))),
    };
    let width = dimension("width")?;
    let height = dimension("height")?;
    let state = match inputs.remove("editor_state") {
        Some(NativeValue::PreservedUnknown {
            type_name,
            value: Value::Array(state),
        }) if type_name == "BOUNDING_BOXES" => state,
        _ => return Err(invalid("Expected BOUNDING_BOXES editor state")),
    };
    let failure = |message: String| {
        if context.cancellation.check().is_err() {
            interrupted("CreateBoundingBoxes")
        } else {
            invalid(message)
        }
    };
    let background = match inputs.remove("background") {
        Some(NativeValue::Handle { value }) => {
            let expected = NativeHandleType::new(NativeHandleKind::Image, "IMAGE")
                .map_err(|error| invalid(error.to_string()))?;
            Some(
                context
                    .handle_store()
                    .resolve(&value, &expected, &context.cancellation)
                    .map_err(|error| failure(error.to_string()))?,
            )
        }
        None => None,
        _ => return Err(invalid("Expected an IMAGE background")),
    };
    let background = match background.as_deref() {
        None => None,
        Some(NativeStoredPayload::Tensor(tensor)) if tensor.role() == NativeTensorRole::Image => {
            Some(
                tensor
                    .image()
                    .ok_or_else(|| invalid("Missing IMAGE tensor"))?,
            )
        }
        _ => return Err(invalid("Expected an IMAGE tensor")),
    };
    if !inputs.is_empty() {
        return Err(invalid("Unexpected CreateBoundingBoxes inputs"));
    }
    let mut pixels = Vec::new();
    let mut regions = Vec::new();
    let mut elements = Vec::new();
    for value in state.iter().filter(|value| value.is_object()) {
        context
            .cancellation
            .check()
            .map_err(|_| interrupted("CreateBoundingBoxes"))?;
        if regions.len() >= sim_media::MAX_TEXT_RUNS {
            return Err(invalid("Too many bounding boxes for the preview"));
        }
        let (pixel, preview, element) = region(value, width as f64, height as f64)?;
        pixels.push(pixel);
        regions.push(preview);
        elements.push(element);
    }
    let frames = if pixels.is_empty() {
        Vec::new()
    } else {
        vec![pixels]
    };
    let boxes =
        NativeBoundingBoxPayload::checked(frames).map_err(|error| invalid(error.to_string()))?;
    let elements = NativeValue::PreservedUnknown {
        type_name: "ARRAY".into(),
        value: Value::Array(elements),
    };
    elements
        .validate()
        .map_err(|error| invalid(error.to_string()))?;
    let compute = context
        .compute_session()
        .map_err(|error| failure(error.to_string()))?;
    let execution = compute
        .execution_context(context)
        .map_err(|error| failure(error.to_string()))?;
    let preview = sim_media::render_bounding_box_preview(
        [width, height],
        background,
        &regions,
        compute.backend(),
        &execution,
    )
    .map_err(|error| failure(error.to_string()))?;
    let preview = NativeTensorPayload::from_image(NativeTensorRole::Image, preview)
        .map_err(|error| failure(error.to_string()))?;
    let mut outputs = Vec::new();
    let publish = || {
        for payload in [
            NativeStoredPayload::Tensor(Arc::new(preview)),
            NativeStoredPayload::BoundingBox(Arc::new(boxes)),
        ] {
            let value = context
                .handle_store()
                .publish(payload, &context.cancellation)
                .map_err(|error| failure(error.to_string()))?;
            outputs.push(NativeValue::Handle { value });
        }
        context
            .cancellation
            .check()
            .map_err(|_| interrupted("CreateBoundingBoxes"))
    };
    if let Err(error) = publish() {
        let cleanup = sim_types::CancellationToken::default();
        for output in outputs.iter().rev() {
            if let NativeValue::Handle { value } = output {
                context
                    .handle_store()
                    .revoke(value, &cleanup)
                    .map_err(|cleanup| {
                        invalid(format!(
                            "{}; preview cleanup failed: {cleanup}",
                            error.message
                        ))
                    })?;
            }
        }
        return Err(error);
    }
    outputs.push(elements);
    Ok(NativeNodeOutcome::Values {
        outputs,
        ui: Some(json!({"dims":[width,height]})),
        effects: Vec::new(),
    })
}
