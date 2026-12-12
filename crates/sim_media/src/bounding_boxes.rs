use crate::{
    MAX_TEXT_RUNS, NativeMediaTextRenderer, TextRenderingError, TextRun, zero_padded_numeric_tag,
};
use sim_tensor::{CpuBackend, ExecutionContext, ImageTensor, ResizeCrop, ResizeMode};

pub struct BoundingBoxPreviewRegion {
    pub bounds: [f64; 4],
    pub palette: Vec<[u8; 3]>,
    pub body: String,
}

fn readable_color([red, green, blue]: [u8; 3]) -> ([u8; 4], [u8; 4]) {
    let luminance = 0.299 * f64::from(red) + 0.587 * f64::from(green) + 0.114 * f64::from(blue);
    let tag = if luminance > 140.0 {
        [0, 0, 0, 255]
    } else {
        [255; 4]
    };
    let lift = (130.0 - luminance).max(0.0) / (255.0 - luminance).max(1.0);
    let [red, green, blue] = [red, green, blue].map(|channel| {
        let channel = f64::from(channel);
        (channel + (255.0 - channel) * lift).round_ties_even() as u8
    });
    (tag, [red, green, blue, 255])
}

fn rectangle(overlay: &mut [u8], width: usize, bounds: [usize; 4], color: [u8; 4]) {
    let [left, top, right, bottom] = bounds;
    if left >= width || top > bottom {
        return;
    }
    let stride = width * 4;
    for row in overlay
        .chunks_exact_mut(stride)
        .skip(top)
        .take(bottom - top + 1)
    {
        if let Some(span) = row.get_mut(left * 4..(right + 1).min(width) * 4) {
            for pixel in span.chunks_exact_mut(4) {
                pixel.copy_from_slice(&color);
            }
        }
    }
}

pub fn render_bounding_box_preview(
    canvas: [u64; 2],
    background: Option<&ImageTensor>,
    regions: &[BoundingBoxPreviewRegion],
    backend: &CpuBackend,
    context: &ExecutionContext<'_>,
) -> Result<ImageTensor, TextRenderingError> {
    context.check()?;
    if regions.len() > MAX_TEXT_RUNS {
        return Err(TextRenderingError::TooManyRuns);
    }
    let [original_width, original_height] = if let Some(image) = background {
        let (batch, height, width, _) = image.dimensions()?;
        if batch == 0 {
            return Err(TextRenderingError::InvalidBackground);
        }
        [width, height]
    } else {
        canvas
    };
    if original_width == 0 || original_height == 0 {
        return Err(TextRenderingError::InvalidDimensions);
    }
    let scale = (1024.0 / original_width.max(original_height) as f64).min(1.0);
    let [width, height] = [original_width, original_height]
        .map(|dimension| ((dimension as f64 * scale).round_ties_even() as usize).clamp(1, 1024));
    let bytes = width * height * 4;
    let mut base = backend.workspace_vec(context, bytes)?;
    if let Some(image) = background {
        let (_, _, _, channels) = image.dimensions()?;
        let resized;
        let image = if scale < 1.0 {
            // The source converts to RGB before resizing, so alpha never affects
            // Lanczos weights and only the first batch entry contributes.
            let count = original_width
                .checked_mul(original_height)
                .and_then(|count| usize::try_from(count).ok())
                .ok_or(TextRenderingError::InvalidDimensions)?;
            let mut rgb = backend.workspace_vec(
                context,
                count
                    .checked_mul(3)
                    .ok_or(TextRenderingError::InvalidDimensions)?,
            )?;
            for (index, pixel) in image
                .as_f32_slice()?
                .chunks_exact(channels as usize)
                .take(count)
                .enumerate()
            {
                if index.is_multiple_of(4096) {
                    context.check()?;
                }
                for channel in pixel.iter().cycle().take(3) {
                    rgb.try_push(f32::from((*channel * 255.0) as u8) / 255.0)?;
                }
            }
            let first = ImageTensor::from_f32(
                backend,
                context,
                1,
                original_height,
                original_width,
                3,
                &rgb,
            )?;
            resized = first.resize(
                width as u64,
                height as u64,
                ResizeMode::Lanczos,
                ResizeCrop::Disabled,
                backend,
                context,
            )?;
            &resized
        } else {
            image
        };
        let (_, _, _, channels) = image.dimensions()?;
        for pixel in image
            .as_f32_slice()?
            .chunks_exact(channels as usize)
            .take(width * height)
        {
            for channel in pixel.iter().cycle().take(3) {
                base.try_push((*channel * 255.0) as u8 / 4)?;
            }
            base.try_push(255)?;
        }
    } else {
        for _ in 0..width * height {
            for byte in [32, 32, 32, 255] {
                base.try_push(byte)?;
            }
        }
    }
    let mut overlay = backend.workspace_vec(context, bytes)?;
    for _ in 0..bytes {
        overlay.try_push(0_u8)?;
    }
    let renderer = NativeMediaTextRenderer::new()?;
    let size = ((height as f64 / 64.0).round_ties_even() as usize).max(10);
    let tag_size = (size - 2).max(9) as u32;
    let mut runs = 0_usize;
    for (index, region) in regions.iter().enumerate() {
        context.check()?;
        let [left, top, right, bottom] = region.bounds;
        let coordinate = |value: f64, dimension: usize| {
            ((value * dimension as f64).round_ties_even() as usize).min(dimension)
        };
        let (left, right) = (coordinate(left, width), coordinate(right, width));
        let (top, bottom) = (coordinate(top, height), coordinate(bottom, height));
        let (left, right) = (left.min(right), left.max(right));
        let (top, bottom) = (top.min(bottom), top.max(bottom));
        let color = region.palette.first().copied().unwrap_or([140; 3]);
        let [red, green, blue] = color;
        let fill = [red, green, blue, 255];
        let mut draw = |bounds, color| rectangle(&mut overlay, width, bounds, color);
        draw([left, top, right, top + 1], fill);
        draw([left, bottom.saturating_sub(1), right, bottom], fill);
        draw([left, top, left + 1, bottom], fill);
        draw([right.saturating_sub(1), top, right, bottom], fill);
        if right - left > 2 && !region.palette.is_empty() {
            let segment = (right - left) as f64 / region.palette.len().min(5) as f64;
            let boundary =
                |position: usize| left + (position as f64 * segment).round_ties_even() as usize;
            for (position, &[red, green, blue]) in region.palette.iter().take(5).enumerate() {
                draw(
                    [
                        boundary(position),
                        top,
                        boundary(position + 1),
                        top + (size / 2).max(5),
                    ],
                    [red, green, blue, 255],
                );
            }
        }
        let tag = zero_padded_numeric_tag(index as u64 + 1);
        let advance = renderer
            .measure(&tag, tag_size, context.cancellation)?
            .advance;
        draw(
            [left, top, left + advance as usize + 6, top + size + 2],
            fill,
        );
        let (tag_fill, body_fill) = readable_color(color);
        let mut text = |run| {
            runs += 1;
            if runs > MAX_TEXT_RUNS {
                return Err(TextRenderingError::TooManyRuns);
            }
            renderer.rasterize_run(
                &run,
                width as u64,
                height as u64,
                &mut overlay,
                backend,
                context,
            )
        };
        text(TextRun {
            text: tag,
            x: left as i32 + 3,
            y: top as i32 + 1,
            font_size: tag_size,
            color: tag_fill,
        })?;
        if !region.body.is_empty() && right - left > 8 {
            let mut y = top + size + 5;
            for line in renderer.wrap(
                &region.body,
                size as u32,
                (right - left - 8) as f32,
                context.cancellation,
            )? {
                if y > bottom {
                    break;
                }
                text(TextRun {
                    text: line,
                    x: left as i32 + 4,
                    y: y as i32,
                    font_size: size as u32,
                    color: body_fill,
                })?;
                y += size + 2;
            }
        }
    }
    Ok(ImageTensor::alpha_composite_rgba8(
        &base,
        &overlay,
        width as u64,
        height as u64,
        backend,
        context,
    )?)
}
