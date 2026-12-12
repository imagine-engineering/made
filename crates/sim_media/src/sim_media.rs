use image::{DynamicImage, ImageFormat};
use std::io::Cursor;

mod bounding_boxes;
pub mod gaussian_splat;
mod gaussian_splat_compute;
pub mod image_quantization;
pub mod metadata;
pub mod native_node_payload;
pub mod png;
mod scene_geometry;
pub mod text_rendering;
mod three_d;
pub mod video;

pub use bounding_boxes::*;
pub use gaussian_splat::*;
pub use gaussian_splat_compute::*;
pub use image_quantization::*;
pub use metadata::*;
pub use native_node_payload::*;
pub use png::*;
pub use scene_geometry::*;
pub use text_rendering::*;
pub use three_d::*;
pub use video::*;

pub fn encode_png(image: &DynamicImage) -> Result<Vec<u8>, image::ImageError> {
    let mut bytes = Vec::new();
    image.write_to(&mut Cursor::new(&mut bytes), ImageFormat::Png)?;
    Ok(bytes)
}
