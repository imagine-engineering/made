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

const COCO_CLASSES: &[&str] = &[
    "person",
    "bicycle",
    "car",
    "motorcycle",
    "airplane",
    "bus",
    "train",
    "truck",
    "boat",
    "traffic light",
    "fire hydrant",
    "stop sign",
    "parking meter",
    "bench",
    "bird",
    "cat",
    "dog",
    "horse",
    "sheep",
    "cow",
    "elephant",
    "bear",
    "zebra",
    "giraffe",
    "backpack",
    "umbrella",
    "handbag",
    "tie",
    "suitcase",
    "frisbee",
    "skis",
    "snowboard",
    "sports ball",
    "kite",
    "baseball bat",
    "baseball glove",
    "skateboard",
    "surfboard",
    "tennis racket",
    "bottle",
    "wine glass",
    "cup",
    "fork",
    "knife",
    "spoon",
    "bowl",
    "banana",
    "apple",
    "sandwich",
    "orange",
    "broccoli",
    "carrot",
    "hot dog",
    "pizza",
    "donut",
    "cake",
    "chair",
    "couch",
    "potted plant",
    "bed",
    "dining table",
    "toilet",
    "tv",
    "laptop",
    "mouse",
    "remote",
    "keyboard",
    "cell phone",
    "microwave",
    "oven",
    "toaster",
    "sink",
    "refrigerator",
    "book",
    "clock",
    "vase",
    "scissors",
    "teddy bear",
    "hair drier",
    "toothbrush",
];

fn detection_outline(
    pixels: &mut [u8],
    width: usize,
    height: usize,
    bounds: [i64; 4],
    color: [u8; 4],
) {
    let [left, top, right, bottom] = bounds;
    let mut paint = |x: i64, y: i64, end_x: i64, end_y: i64| {
        if end_x >= 0 && end_y >= 0 && x < width as i64 && y < height as i64 {
            rectangle(
                pixels,
                width,
                [
                    x.max(0) as usize,
                    y.max(0) as usize,
                    end_x.min(width as i64 - 1) as usize,
                    end_y.min(height as i64 - 1) as usize,
                ],
                color,
            );
        }
    };
    // Pillow paints the horizontal spans first, then uses half-open vertical
    // lines. The direction reverses for boxes shorter than twice the stroke.
    paint(left, top, right, top + 2);
    paint(left, bottom - 2, right, bottom);
    let (start, end) = match (top + 3, bottom - 2) {
        (a, b) if a == b => return,
        (a, b) if a < b => (a, b - 1),
        (a, b) => (b + 1, a),
    };
    paint(left, start, left + 2, end);
    paint(right - 2, start, right, end);
}

fn detection_label(
    pixels: &mut [u8],
    width: usize,
    run: TextRun,
    backend: &CpuBackend,
    context: &ExecutionContext<'_>,
) -> Result<(), TextRenderingError> {
    let renderer = NativeMediaTextRenderer::new()?;
    let metrics = renderer.measure(&run.text, run.font_size, context.cancellation)?;
    let mask_width = metrics.advance.ceil() as usize + run.font_size as usize;
    let mask_height = 2 * run.font_size as usize;
    let mut mask = backend.workspace_vec(context, mask_width * mask_height * 4)?;
    for _ in 0..mask.capacity() {
        mask.try_push(0_u8)?;
    }
    let (left, top) = (i64::from(run.x), i64::from(run.y));
    let color = run.color;
    renderer.rasterize_run(
        &TextRun { x: 0, y: 0, ..run },
        mask_width as u64,
        mask_height as u64,
        &mut mask,
        backend,
        context,
    )?;
    for (index, source) in mask.chunks_exact(4).enumerate() {
        let x = left + (index % mask_width) as i64;
        let y = top + (index / mask_width) as i64;
        if x < 0 || x >= width as i64 || y < 0 || y >= (pixels.len() / 4 / width) as i64 {
            continue;
        }
        let offset = (y as usize * width + x as usize) * 4;
        let destination = pixels
            .get_mut(offset..offset + 4)
            .ok_or(TextRenderingError::InvalidDimensions)?;
        let alpha = u32::from(source[3]);
        // Pillow discards hidden RGB when ink first covers a transparent pixel.
        if alpha > 0 && destination.last() == Some(&0) {
            destination.copy_from_slice(&[color[0], color[1], color[2], alpha as u8]);
            continue;
        }
        for (channel, ink) in destination.iter_mut().zip(color) {
            *channel =
                ((u32::from(*channel) * (255 - alpha) + u32::from(ink) * alpha + 127) / 255) as u8;
        }
    }
    Ok(())
}

pub fn render_detections(
    boxes: &crate::NativeBoundingBoxPayload,
    image: Option<&ImageTensor>,
    backend: &CpuBackend,
    context: &ExecutionContext<'_>,
) -> Result<ImageTensor, TextRenderingError> {
    context.check()?;
    let frames = boxes.frames();
    let (batch, height, width, channels) = if let Some(image) = image {
        image.dimensions()?
    } else {
        // The source fits detections to a batch of one before inferring a canvas.
        let frame = frames.first().map_or(&[][..], AsRef::as_ref);
        let width = frame
            .iter()
            .map(|item| (item.x() + item.width()) as u64)
            .max()
            .unwrap_or(640);
        let height = frame
            .iter()
            .map(|item| (item.y() + item.height()) as u64)
            .max()
            .unwrap_or(640);
        (1, height, width, 3)
    };
    let count = width
        .checked_mul(height)
        .filter(|count| *count > 0 && *count <= crate::MAX_TEXT_RENDER_PIXELS)
        .ok_or(TextRenderingError::InvalidDimensions)?;
    let samples = count
        .checked_mul(batch)
        .and_then(|count| count.checked_mul(channels))
        .and_then(|count| usize::try_from(count).ok())
        .filter(|count| *count > 0)
        .ok_or(TextRenderingError::InvalidDimensions)?;
    let mut result = backend.workspace_vec(context, samples)?;
    let source = image
        .map(|image| image.numpy_image_bytes(backend, context))
        .transpose()?;
    let mut canvas = backend.workspace_vec(context, count as usize * 4)?;
    for index in 0..count {
        if index.is_multiple_of(4096) {
            context.check()?;
        }
        canvas.try_push(0_u8)?;
        canvas.try_push(0)?;
        canvas.try_push(0)?;
        canvas.try_push(255)?;
    }
    let colors = [
        [255, 0, 0],
        [0, 200, 0],
        [0, 0, 255],
        [255, 165, 0],
        [128, 0, 128],
        [0, 255, 255],
        [255, 20, 147],
        [100, 149, 237],
    ];
    for index in 0..batch as usize {
        let frame = frames
            .get(if frames.len() == 1 { 0 } else { index })
            .map_or(&[][..], AsRef::as_ref);
        if frame.len() > MAX_TEXT_RUNS {
            return Err(TextRenderingError::TooManyRuns);
        }
        if channels == 1 && !frame.is_empty() {
            return Err(TextRenderingError::InvalidBackground);
        }
        if let Some(source) = source.as_ref() {
            let size = count as usize * channels as usize;
            let data = source
                .get(index * size..(index + 1) * size)
                .ok_or(TextRenderingError::InvalidBackground)?;
            for (position, (pixel, source)) in canvas
                .chunks_exact_mut(4)
                .zip(data.chunks_exact(channels as usize))
                .enumerate()
            {
                if position.is_multiple_of(4096) {
                    context.check()?;
                }
                pixel
                    .get_mut(..source.len())
                    .ok_or(TextRenderingError::InvalidBackground)?
                    .copy_from_slice(source);
            }
        }
        let mut ordered = backend.workspace_vec(context, frame.len())?;
        for (ordinal, item) in frame.iter().enumerate() {
            ordered.try_push((item.score().unwrap_or(1.) as f32, ordinal, item))?;
        }
        ordered.sort_unstable_by(|(score, index, _), (other, second, _)| {
            score.total_cmp(other).then(index.cmp(second))
        });
        for &(score, _, item) in ordered.iter() {
            context.check()?;
            let label = item.label().and_then(|label| {
                COCO_CLASSES
                    .iter()
                    .position(|name| *name == label)
                    .map(|position| (label, position))
            });
            let [red, green, blue] =
                colors[label.map_or(0, |(_, position)| position % colors.len())];
            let color = [red, green, blue, 255];
            let bounds = [
                item.x(),
                item.y(),
                item.x() + item.width(),
                item.y() + item.height(),
            ]
            .map(|value| i64::from(value as f32 as i32));
            detection_outline(&mut canvas, width as usize, height as usize, bounds, color);
            if let Some((label, _)) = label {
                detection_label(
                    &mut canvas,
                    width as usize,
                    TextRun {
                        text: format!("{label} {score:.2}"),
                        // Pillow's glyph coordinates have an upward Y axis. Half
                        // pixels round right on X and upward on the image.
                        x: (f64::from(item.x() as f32) + 2.5).floor() as i32,
                        y: (f64::from(item.y() as f32) + 1.5).ceil() as i32,
                        font_size: 10,
                        color,
                    },
                    backend,
                    context,
                )?;
            }
        }
        for (position, pixel) in canvas.chunks_exact(4).enumerate() {
            if position.is_multiple_of(4096) {
                context.check()?;
            }
            for channel in pixel.iter().take(channels as usize) {
                result.try_push(f32::from(*channel) / 255.)?;
            }
        }
    }
    Ok(ImageTensor::from_f32(
        backend, context, batch, height, width, channels, &result,
    )?)
}
