use crate::{
    NativeNode, NativeNodeBinding, NativeNodeBindingsFactory, NativeNodeContext,
    NativeNodeContractError, NativeNodeFailure, NativeNodeOutcome, NativeValue,
    generated_image_01::input_image,
    generated_image_transform_02::{
        bounded_number, bounded_unsigned, check_cancellation, invalid_inputs, publish_image,
        resize_failure, resize_mode,
    },
};
use futures::future::BoxFuture;
use sim_tensor::{NativeTensorRole, ResizeCrop};
use std::collections::BTreeMap;

pub const NODE_DESCRIPTOR_IDS: &[&str] = &[
    "ImageScaleBy",
    "ImageScaleToMaxDimension",
    "ImageScaleToTotalPixels",
];
pub const NATIVE_NODE_BINDINGS: NativeNodeBindingsFactory = native_node_bindings;

fn native_node_bindings() -> Result<Vec<NativeNodeBinding>, NativeNodeContractError> {
    [
        (Scale::By, "Upscale Image By"),
        (Scale::Maximum, "Scale Image to Max Dimension"),
        (Scale::Pixels, "Scale Image to Total Pixels"),
    ]
    .into_iter()
    .map(|(node, name)| {
        NativeNodeBinding::mapped_pure(node, name, "image/upscaling", &["IMAGE"], &[])
    })
    .collect()
}

enum Scale {
    By,
    Maximum,
    Pixels,
}

impl Scale {
    fn dimensions(
        &self,
        width: u64,
        height: u64,
        inputs: &BTreeMap<String, NativeValue>,
    ) -> Result<(u64, u64), NativeNodeFailure> {
        let (width, height) = (width as f64, height as f64);
        let (width, height) = match self {
            Self::By => {
                let scale = bounded_number(inputs.get("scale_by"), "scale_by", 0.01, 8.)?;
                (
                    (width * scale).round_ties_even(),
                    (height * scale).round_ties_even(),
                )
            }
            Self::Maximum => {
                let largest =
                    bounded_unsigned(inputs.get("largest_size"), "largest_size", 0, 16384)? as f64;
                let edge = width.max(height);
                (
                    (width / edge * largest).round_ties_even(),
                    (height / edge * largest).round_ties_even(),
                )
            }
            Self::Pixels => {
                let pixels = bounded_number(inputs.get("megapixels"), "megapixels", 0.01, 16.)?
                    * 1024.
                    * 1024.;
                let step =
                    bounded_unsigned(inputs.get("resolution_steps"), "resolution_steps", 1, 256)?
                        as f64;
                let scale = (pixels / (width * height)).sqrt();
                let round = |edge: f64| (edge * scale / step).round_ties_even() * step;
                (round(width), round(height))
            }
        };
        // Only ImageScale treats zero as a request to infer the other edge.
        if !(width >= 1. && height >= 1. && width.is_finite() && height.is_finite()) {
            return Err(invalid_inputs("Scaling produced an empty image"));
        }
        Ok((width as u64, height as u64))
    }
}

impl NativeNode for Scale {
    fn class_type(&self) -> &str {
        match self {
            Self::By => "ImageScaleBy",
            Self::Maximum => "ImageScaleToMaxDimension",
            Self::Pixels => "ImageScaleToTotalPixels",
        }
    }
    fn implementation_version(&self) -> &str {
        match self {
            Self::By => "source-b8dfdde1-v1",
            Self::Maximum => "source-a57638bf-v1",
            Self::Pixels => "source-96ec39e8-v1",
        }
    }
    fn execute<'a>(
        &'a self,
        context: NativeNodeContext,
        inputs: BTreeMap<String, NativeValue>,
    ) -> BoxFuture<'a, Result<NativeNodeOutcome, NativeNodeFailure>> {
        Box::pin(async move {
            let name = self.class_type();
            check_cancellation(&context, name)?;
            if inputs.len() != if matches!(self, Self::Pixels) { 4 } else { 3 } {
                return Err(invalid_inputs(format!("Unexpected inputs to {name}")));
            }
            let mode = resize_mode(inputs.get("upscale_method"))?;
            let image = input_image(&context, &inputs, name)?;
            let (_, height, width, _) = image
                .dimensions()
                .map_err(|error| resize_failure(name, error))?;
            let (width, height) = self.dimensions(width, height, &inputs)?;
            let compute = context
                .compute_session()
                .map_err(|error| resize_failure(name, error))?;
            let execution = compute
                .execution_context(&context)
                .map_err(|error| resize_failure(name, error))?;
            let resized = image
                .resize(
                    width,
                    height,
                    mode,
                    ResizeCrop::Disabled,
                    compute.backend(),
                    &execution,
                )
                .map_err(|error| resize_failure(name, error))?;
            publish_image(&context, resized, NativeTensorRole::Image, name)
        })
    }
}
