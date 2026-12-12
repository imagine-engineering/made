use crate::{
    NativeHandleKind, NativeNode, NativeNodeBinding, NativeNodeBindingsFactory, NativeNodeContext,
    NativeNodeContractError, NativeNodeFailure, NativeNodeOutcome, NativePrimitive,
    NativeStoredPayload, NativeValue,
    generated_image_transform_02::{
        bounded_number, bounded_unsigned, check_cancellation, invalid_inputs, required_exact_handle,
    },
};
use futures::future::BoxFuture;
use sim_media::{
    NativeFile3DFormat, SplatMeshOptions, SplatRenderOptions, SplatRenderStyle, merge_splats,
    render_splats, splat_from_file, splat_to_file, splat_to_mesh, transform_splat,
};
use sim_tensor::{NativeTensorPayload, NativeTensorRole};
use std::{collections::BTreeMap, sync::Arc};

pub const NODE_DESCRIPTOR_IDS: &[&str] = &[
    "File3DToSplat",
    "GetSplatCount",
    "MergeSplat",
    "RenderSplat",
    "SplatToFile3D",
    "SplatToMesh",
    "TransformSplat",
];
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
            SplatNode::Merge,
            "Merge Splats",
            "3d/splat",
            &["splat"],
            &[
                "union splat",
                "densify gaussian",
                "combine splat",
                "merge gaussian",
            ],
        )?,
        NativeNodeBinding::mapped_pure(
            SplatNode::Encode,
            "Create 3D File (from Splat)",
            "3d/splat",
            &["model_3d"],
            &["gaussian to ply", "splat to file", "export gaussian"],
        )?,
        NativeNodeBinding::mapped_pure(
            SplatNode::Transform,
            "Transform Splat",
            "3d/splat",
            &["splat"],
            &[
                "move splat",
                "rotate splat",
                "scale splat",
                "gaussian transform",
            ],
        )?,
        NativeNodeBinding::mapped_pure(
            SplatNode::Mesh,
            "Extract Mesh from Splat",
            "3d/splat",
            &["mesh"],
            &[
                "splat to mesh",
                "gaussian surface nets",
                "splat surface",
                "mesh splat",
            ],
        )?,
        NativeNodeBinding::mapped_pure(
            SplatNode::Render,
            "Render Splat",
            "3d/splat",
            &["image", "mask"],
            &["splat to image", "render splat", "gaussian turntable"],
        )?,
    ])
}

enum SplatNode {
    Count,
    Decode,
    Merge,
    Encode,
    Transform,
    Render,
    Mesh,
}

impl NativeNode for SplatNode {
    fn class_type(&self) -> &str {
        match self {
            Self::Transform => "TransformSplat",
            Self::Render => "RenderSplat",
            Self::Mesh => "SplatToMesh",
            Self::Count => "GetSplatCount",
            Self::Merge => "MergeSplat",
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
            let compute = || {
                let compute = context
                    .compute_session()
                    .map_err(|error| fail(error.to_string()))?;
                let execution = compute
                    .execution_context(&context)
                    .map_err(|error| fail(error.to_string()))?;
                Ok::<_, NativeNodeFailure>((compute.backend(), execution))
            };
            if matches!(self, Self::Merge) {
                let mut sources = Vec::new();
                for index in 0..32 {
                    let name = format!("splats.splat{index}");
                    let Some(input) = inputs.get(&name) else {
                        if index < 2 {
                            return Err(invalid_inputs(format!("Missing {name}")));
                        }
                        continue;
                    };
                    let value = required_exact_handle(
                        Some(input),
                        &name,
                        NativeHandleKind::ThreeD,
                        "SPLAT",
                    )?;
                    let resolved = context
                        .handle_store()
                        .resolve(value, value.handle_type(), &context.cancellation)
                        .map_err(|error| fail(error.to_string()))?;
                    sources.push(resolved);
                }
                if inputs.len() != sources.len() {
                    return Err(invalid_inputs("Unexpected MergeSplat input"));
                }
                let splats = sources
                    .iter()
                    .map(|resolved| match resolved.as_ref() {
                        NativeStoredPayload::Splat(payload) => Ok(payload.as_ref()),
                        _ => Err(invalid_inputs("Expected SPLAT storage")),
                    })
                    .collect::<Result<Vec<_>, _>>()?;
                let (backend, execution) = compute()?;
                let merged = merge_splats(&splats, backend, &execution)
                    .map_err(|error| fail(error.to_string()))?;
                return publish(NativeStoredPayload::Splat(Arc::new(merged)));
            }
            let expected = match self {
                Self::Render => {
                    10 + usize::from(inputs.contains_key("camera_info"))
                        + usize::from(inputs.contains_key("bg_image"))
                }
                Self::Mesh => 8,
                Self::Transform => 10,
                Self::Encode => 2,
                _ => 1,
            };
            if inputs.len() != expected {
                return Err(invalid_inputs(format!(
                    "Unexpected inputs to {}",
                    self.class_type()
                )));
            }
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
            if matches!(self, Self::Render) {
                return render(&context, inputs, splat);
            }
            if matches!(self, Self::Mesh) {
                let integer = |name: &str, minimum, maximum| {
                    bounded_unsigned(inputs.get(name), name, minimum, maximum)
                        .map(|value| value as usize)
                };
                let number = |name: &str, minimum, maximum| {
                    bounded_number(inputs.get(name), name, minimum, maximum)
                };
                let options = SplatMeshOptions {
                    resolution: integer("resolution", 64, 768)?,
                    kernel: integer("kernel", 1, 8)?,
                    smooth: integer("smooth", 0, 60)?,
                    level: number("level", 0., 2.)?,
                    min_component: integer("min_component", 0, 100000)?,
                    min_opacity: number("min_opacity", 0., 1.)? as f32,
                    color_sharpen: number("color_sharpen", 1., 8.)? as f32,
                };
                let (backend, execution) = compute()?;
                let mesh = splat_to_mesh(splat, options, backend, &execution)
                    .map_err(|error| fail(error.to_string()))?;
                return publish(NativeStoredPayload::Mesh(Arc::new(mesh)));
            }
            if matches!(self, Self::Transform) {
                let parameters = |prefix: &str, minimum, maximum| {
                    let component = |axis| {
                        let name = format!("{prefix}_{axis}");
                        bounded_number(inputs.get(&name), &name, minimum, maximum)
                    };
                    Ok::<_, NativeNodeFailure>([component("x")?, component("y")?, component("z")?])
                };
                let (backend, execution) = compute()?;
                let payload = transform_splat(
                    splat,
                    parameters("translate", -100., 100.)?,
                    parameters("rotate", -360., 360.)?,
                    parameters("scale", 0.01, 100.)?,
                    backend,
                    &execution,
                )
                .map_err(|error| fail(error.to_string()))?;
                return publish(NativeStoredPayload::Splat(Arc::new(payload)));
            }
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

fn render(
    context: &NativeNodeContext,
    inputs: BTreeMap<String, NativeValue>,
    splat: &sim_media::NativeSplatPayload,
) -> Result<NativeNodeOutcome, NativeNodeFailure> {
    let fail = |message: String| {
        check_cancellation(context, "RenderSplat")
            .err()
            .unwrap_or_else(|| invalid_inputs(message))
    };
    let resolve = |name: &str, kind, source: &str| {
        let Some(input) = inputs.get(name) else {
            return Ok(None);
        };
        let handle = required_exact_handle(Some(input), name, kind, source)?;
        context
            .handle_store()
            .resolve(handle, handle.handle_type(), &context.cancellation)
            .map(Some)
            .map_err(|error| fail(error.to_string()))
    };
    let camera = resolve("camera_info", NativeHandleKind::ThreeD, "LOAD3D_CAMERA")?;
    let plate = resolve("bg_image", NativeHandleKind::Image, "IMAGE")?;
    let camera = match camera.as_deref() {
        Some(NativeStoredPayload::Camera(value)) => Some(value.as_ref()),
        Some(_) => return Err(invalid_inputs("Expected a viewer camera")),
        None => None,
    };
    let plate = match plate.as_deref() {
        Some(NativeStoredPayload::Tensor(value)) if value.role() == NativeTensorRole::Image => {
            Some(
                value
                    .image()
                    .ok_or_else(|| invalid_inputs("Missing background tensor"))?,
            )
        }
        Some(_) => return Err(invalid_inputs("Expected a background image")),
        None => None,
    };
    let string = |name: &str| match inputs.get(name) {
        Some(NativeValue::Primitive {
            value: NativePrimitive::String(value),
        }) => Ok(value.as_str()),
        _ => Err(invalid_inputs(format!("Missing {name}"))),
    };
    let style = match string("render_style")? {
        "color" => SplatRenderStyle::Color,
        "clay" => SplatRenderStyle::Clay,
        "normal" => SplatRenderStyle::Normal,
        "depth" => SplatRenderStyle::Depth,
        _ => return Err(invalid_inputs("Unknown splat render style")),
    };
    let hex = string("background")?.trim_start_matches('#');
    let background = if hex.len() != 6 {
        0
    } else {
        crate::generated_utilities_01::parse_color(&format!("#{hex}"))
            .ok_or_else(|| invalid_inputs("Invalid background color"))?
    };
    let frames = match inputs.get("frames") {
        Some(NativeValue::Primitive {
            value: NativePrimitive::Integer(value @ -240..=240),
        }) => *value as i32,
        Some(NativeValue::Primitive {
            value: NativePrimitive::UnsignedInteger(value @ 0..=240),
        }) => *value as i32,
        _ => return Err(invalid_inputs("Expected frame count between -240 and 240")),
    };
    let dimension =
        |name: &str| bounded_unsigned(inputs.get(name), name, 64, 2048).map(|value| value as usize);
    let number = |name: &str, minimum, maximum| {
        bounded_number(inputs.get(name), name, minimum, maximum).map(|value| value as f32)
    };
    let options = SplatRenderOptions {
        width: dimension("width")?,
        height: dimension("height")?,
        frames,
        scale: number("splat_scale", 0.1, 5.)?,
        sharpen: number("sharpen", 1., 8.)?,
        headlight: number("headlight_shading", 0., 3.)?,
        opacity_threshold: number("opacity_threshold", 0., 1.)?,
        style,
        background: [16, 8, 0].map(|shift| ((background >> shift) & 255) as f32 / 255.),
        plate,
        camera,
    };
    let compute = context
        .compute_session()
        .map_err(|error| fail(error.to_string()))?;
    let execution = compute
        .execution_context(context)
        .map_err(|error| fail(error.to_string()))?;
    let (image, mask) = render_splats(splat, &options, compute.backend(), &execution)
        .map_err(|error| fail(error.to_string()))?;
    let image = NativeTensorPayload::from_image(NativeTensorRole::Image, image)
        .map_err(|error| fail(error.to_string()))?;
    let mask = NativeTensorPayload::from_tensor(NativeTensorRole::Mask, mask)
        .map_err(|error| fail(error.to_string()))?;
    let outputs = context.publish_pair(
        NativeStoredPayload::Tensor(Arc::new(image)),
        NativeStoredPayload::Tensor(Arc::new(mask)),
        fail,
    )?;
    Ok(NativeNodeOutcome::Values {
        outputs,
        ui: None,
        effects: Vec::new(),
    })
}
