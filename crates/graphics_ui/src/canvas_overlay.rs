use std::{collections::VecDeque, sync::Arc};

use anyhow::{Context as _, Result, bail, ensure};
use gpui::{FillRule, Pixels, Point, RenderImage, Rgba, Window, swap_rgba_pa_to_bgra};
use graphics_core::formats::gdd::GddCanvasShapeRadiusGuides;
use graphite_editor::consts::COLOR_OVERLAY_BLUE;
use graphite_editor::messages::{
    portfolio::document::{
        DocumentMessageHandler,
        overlays::{
            OverlaysMessage, OverlaysMessageContext, OverlaysMessageHandler,
            utility_types::{OverlayContext, OverlaysVisibilitySettings},
        },
        utility_types::document_metadata::LayerNodeIdentifier,
    },
    prelude::{
        FrontendMessage, InputPreprocessorMessageHandler, Message, MessageHandler, ViewportMessage,
        ViewportMessageHandler,
    },
    tool::common_functionality::{
        measure,
        snapping::{SnapData, SnapManager},
        transformation_cage::BoundingBoxManager,
    },
};
use graphite_graph_craft::document::value::DVec2;
use graphite_std::renderer::Rect;
use graphite_std::vector_types::kurbo::{
    Affine, BezPath, Cap, Ellipse, Join, Shape, Stroke, StrokeOpts, stroke,
};
use vello_encoding::{DrawTag, Encoding, Patch, PathSegmentType, PathTag, Style, math::f16_to_f32};

use image::{Frame, RgbaImage};

use crate::canvas::filled_path_builder;

pub(crate) struct OverlayBudget {
    pub paths: usize,
    pub segments: usize,
}

const SNAP_BUDGET: OverlayBudget = OverlayBudget {
    paths: 2048,
    segments: 65_536,
};

const MEASUREMENT_BUDGET: OverlayBudget = OverlayBudget {
    paths: 8192,
    segments: 262_144,
};

const FILL_BUDGET: OverlayBudget = OverlayBudget {
    paths: 1,
    segments: 65_536,
};

const ARTBOARD_CAGE_BUDGET: OverlayBudget = OverlayBudget {
    paths: 128,
    segments: 4096,
};

pub(crate) fn source_overlay_context(
    viewport_size: DVec2,
    scale: f64,
    visibility_settings: OverlaysVisibilitySettings,
) -> Result<OverlayContext> {
    ensure!(
        scale.is_finite()
            && scale > 0.
            && viewport_size.is_finite()
            && viewport_size.min_element() > 0.
    );
    let mut viewport = ViewportMessageHandler::default();
    let mut responses = VecDeque::new();
    viewport.process_message(
        ViewportMessage::Update {
            x: 0.,
            y: 0.,
            width: viewport_size.x,
            height: viewport_size.y,
            scale,
        },
        &mut responses,
        (),
    );
    responses.clear();
    OverlaysMessageHandler::default().process_message(
        OverlaysMessage::Draw,
        &mut responses,
        OverlaysMessageContext {
            viewport: &viewport,
            visibility_settings,
        },
    );
    responses
        .into_iter()
        .find_map(|message| match message {
            Message::Frontend(FrontendMessage::RenderOverlays { context }) => Some(context),
            _ => None,
        })
        .context("Missing Graphite overlay context")
}

#[derive(PartialEq)]
struct OverlayPath {
    path: BezPath,
    color: Rgba,
    fill_rule: FillRule,
}

#[derive(PartialEq)]
pub(crate) struct CanvasOverlay(Vec<OverlayPath>);

impl CanvasOverlay {
    pub fn append(&mut self, overlay: Self) {
        self.0.extend(overlay.0);
    }

    pub fn for_shape_radius(guides: GddCanvasShapeRadiusGuides, scale: f64) -> Result<Self> {
        const MAX_CIRCLE_GUIDE_SEGMENTS: usize = 16_384;
        let GddCanvasShapeRadiusGuides { center, radii } = guides;
        let radii = radii.into_iter().flatten();
        ensure!(
            center.is_finite() && scale.is_finite() && scale > 0.,
            "Invalid Graphite shape radius guide"
        );
        ensure!(
            radii
                .clone()
                .all(|axes| axes.is_finite() && axes.min_element() >= 0.)
                && radii.clone().map(DVec2::max_element).sum::<f64>() * std::f64::consts::TAU
                    <= MAX_CIRCLE_GUIDE_SEGMENTS as f64,
            "Graphite shape radius guide exceeds the overlay budget",
        );
        // The pinned native OverlayContext leaves dashed ellipses empty.
        let aligned = (center * scale).round() / scale;
        ensure!(
            aligned.is_finite(),
            "Invalid Graphite shape radius guide origin"
        );
        let color = Rgba::try_from(COLOR_OVERLAY_BLUE)
            .context("Invalid Graphite shape radius guide color")?;
        let style = Stroke::new(1.)
            .with_caps(Cap::Butt)
            .with_dashes(0.5, [4., 4.]);
        let mut paths = Vec::new();
        let mut segments = 0;
        for axes in radii.filter(|axes| axes.min_element() > 0.) {
            let ellipse = Ellipse::new((aligned.x, aligned.y), (axes.x, axes.y), 0.);
            let path = stroke(ellipse.to_path(0.05), &style, &StrokeOpts::default(), 0.05);
            segments += path.elements().len();
            ensure!(
                segments <= MAX_CIRCLE_GUIDE_SEGMENTS,
                "Graphite shape radius guide exceeds the overlay budget"
            );
            paths.push(OverlayPath {
                path,
                color,
                fill_rule: FillRule::NonZero,
            });
        }
        Ok(Self(paths))
    }

    pub fn for_artboard_cage(
        document: &DocumentMessageHandler,
        selected: LayerNodeIdentifier,
        viewport_size: DVec2,
        scale: f64,
        visibility: OverlaysVisibilitySettings,
    ) -> Result<Option<Self>> {
        let metadata = document.metadata();
        let Some(bounds) = metadata.bounding_box_document(selected) else {
            return Ok(None);
        };
        let transform = metadata.document_to_viewport;
        ensure!(
            transform.inverse().is_finite() && bounds.iter().all(|corner| corner.is_finite()),
            "Invalid Graphite Artboard cage geometry",
        );
        let mut cage = BoundingBoxManager {
            bounds,
            transform,
            ..Default::default()
        };
        let mut context = source_overlay_context(viewport_size, scale, visibility)?;
        cage.render_overlays(&mut context, true);
        let scene = context.take_scene();
        let cage = Self::decode(scene.encoding(), scale, &ARTBOARD_CAGE_BUDGET)?;
        Ok((!cage.is_empty()).then_some(cage))
    }

    pub fn for_artboard_measurement(
        document: &DocumentMessageHandler,
        selected: LayerNodeIdentifier,
        position: DVec2,
        viewport_size: DVec2,
        scale: f64,
        visibility: OverlaysVisibilitySettings,
    ) -> Result<Option<Self>> {
        let metadata = document.metadata();
        let Some(selected_bounds) = metadata.bounding_box_document(selected) else {
            return Ok(None);
        };
        let mut context = source_overlay_context(viewport_size, scale, visibility)?;
        let mut input = InputPreprocessorMessageHandler::default();
        input.mouse.position = position;
        let mut first_layer = None;
        let hovered = document
            .click_xray(&input, &context.viewport)
            .find(|layer| {
                first_layer.get_or_insert(*layer);
                document
                    .network_interface
                    .is_artboard(&layer.to_node(), &[])
            })
            .or(first_layer);
        let Some(hovered_bounds) = hovered.and_then(|layer| metadata.bounding_box_document(layer))
        else {
            return Ok(None);
        };
        if selected_bounds == hovered_bounds {
            return Ok(None);
        }
        let transform = metadata.document_to_viewport;
        let limit = MEASUREMENT_BUDGET.segments as f64 / 8.;
        // Vello expands the source dash pattern before the encoded path budget can be applied.
        ensure!(
            transform.inverse().is_finite()
                && [selected_bounds, hovered_bounds]
                    .into_iter()
                    .all(|[minimum, maximum]| {
                        [
                            minimum,
                            maximum,
                            DVec2::new(minimum.x, maximum.y),
                            DVec2::new(maximum.x, minimum.y),
                        ]
                        .into_iter()
                        .all(|corner| {
                            let corner = transform.transform_point2(corner) * scale;
                            corner.is_finite() && corner.abs().max_element() <= limit
                        })
                    }),
            "Graphite Quick Measurement exceeds its viewport geometry budget",
        );
        measure::overlay(
            Rect::from_box(selected_bounds),
            Rect::from_box(hovered_bounds),
            transform,
            transform,
            &mut context,
        );
        let scene = context.take_scene();
        let measurement = Self::decode(scene.encoding(), scale, &MEASUREMENT_BUDGET)?;
        Ok((!measurement.is_empty()).then_some(measurement))
    }

    pub fn for_gesture(
        manager: &mut SnapManager,
        document: &DocumentMessageHandler,
        viewport_size: DVec2,
        scale: f64,
    ) -> Result<Option<Self>> {
        if manager.indicator_pos().is_none() {
            return Ok(None);
        }
        // The Canvas gates painting so an active snap can reappear without pointer movement.
        let visibility = OverlaysVisibilitySettings {
            all: true,
            ..document.overlays_visibility_settings
        };
        let mut context = source_overlay_context(viewport_size, scale, visibility)?;
        let viewport = context.viewport;
        let input = InputPreprocessorMessageHandler::default();
        manager.draw_overlays(SnapData::new(document, &input, &viewport), &mut context);
        let scene = context.take_scene();
        let guides = Self::decode(scene.encoding(), scale, &SNAP_BUDGET)?;
        Ok((!guides.0.is_empty()).then_some(guides))
    }

    pub fn decode(encoding: &Encoding, scale: f64, budget: &OverlayBudget) -> Result<Self> {
        ensure!(
            encoding.draw_tags.iter().all(|tag| *tag == DrawTag::COLOR)
                && encoding.draw_data.len() == encoding.draw_tags.len(),
            "Unsupported Graphite snap path paint",
        );
        let shapes = decode_overlay_shapes(encoding, scale, budget)?;
        Ok(Self(
            shapes
                .into_iter()
                .zip(&encoding.draw_data)
                .map(|((path, fill_rule), color)| OverlayPath {
                    path,
                    fill_rule,
                    color: solid_color(*color),
                })
                .collect(),
        ))
    }

    pub fn is_empty(&self) -> bool {
        self.0.is_empty()
    }

    pub fn rasterize(&self, target: &mut tiny_skia::Pixmap) -> Result<()> {
        let mut paint = tiny_skia::Paint::default();
        for guide in &self.0 {
            let path = overlay_raster_path(&guide.path)?;
            let color = guide.color;
            paint.set_color(
                tiny_skia::Color::from_rgba(color.r, color.g, color.b, color.a)
                    .context("Invalid Graphite overlay color")?,
            );
            let rule = match guide.fill_rule {
                FillRule::NonZero => tiny_skia::FillRule::Winding,
                FillRule::EvenOdd => tiny_skia::FillRule::EvenOdd,
            };
            target.fill_path(&path, &paint, rule, tiny_skia::Transform::identity(), None);
        }
        Ok(())
    }

    pub fn paint(&self, origin: Point<Pixels>, window: &mut Window) {
        for guide in &self.0 {
            if let Some(path) = filled_path_builder(&guide.path, origin, guide.fill_rule) {
                match path.build() {
                    Ok(path) => window.paint_path(path, guide.color),
                    Err(error) => log::debug!("Unable to paint Graphite snap guide: {error:#}"),
                }
            }
        }
    }
}

fn overlay_raster_path(outline: &BezPath) -> Result<tiny_skia::Path> {
    use graphite_std::vector_types::kurbo::PathEl;

    let mut path = tiny_skia::PathBuilder::new();
    for element in outline.elements() {
        match *element {
            PathEl::MoveTo(point) => path.move_to(point.x as f32, point.y as f32),
            PathEl::LineTo(point) => path.line_to(point.x as f32, point.y as f32),
            PathEl::QuadTo(first, point) => {
                path.quad_to(
                    first.x as f32,
                    first.y as f32,
                    point.x as f32,
                    point.y as f32,
                );
            }
            PathEl::CurveTo(first, second, point) => {
                path.cubic_to(
                    first.x as f32,
                    first.y as f32,
                    second.x as f32,
                    second.y as f32,
                    point.x as f32,
                    point.y as f32,
                );
            }
            PathEl::ClosePath => path.close(),
        }
    }
    path.finish().context("Invalid Graphite overlay path")
}

fn decode_overlay_shapes(
    encoding: &Encoding,
    scale: f64,
    budget: &OverlayBudget,
) -> Result<Vec<(BezPath, FillRule)>> {
    ensure!(
        encoding.path_tags.len() <= budget.segments + 3 * budget.paths
            && encoding.path_data.len() <= budget.segments * 8
            && encoding.draw_tags.len() <= budget.paths,
        "Graphite overlay geometry exceeds its viewport budget",
    );
    let mut coordinates = encoding.path_data.iter().copied();
    let mut transforms = encoding.transforms.iter();
    let mut styles = encoding.styles.iter();
    let mut transform = None;
    let mut style = None;
    let mut subpath_open = false;
    let mut path = BezPath::new();
    let mut shapes = Vec::new();
    for tag in encoding.path_tags.iter().copied() {
        match tag {
            PathTag::TRANSFORM => {
                ensure!(path.is_empty(), "Transform inside a Graphite snap path");
                transform = Some(transforms.next().context("Missing snap path transform")?);
            }
            PathTag::STYLE => {
                ensure!(path.is_empty(), "Style inside a Graphite snap path");
                style = Some(*styles.next().context("Missing snap path style")?);
            }
            PathTag::PATH => {
                ensure!(
                    !subpath_open && !path.is_empty(),
                    "Incomplete Graphite snap path"
                );
                let transform = transform.context("Missing snap path transform")?.to_kurbo();
                let style = style.context("Missing snap path style")?;
                let (outline, fill_rule) = paint_shape(std::mem::take(&mut path), style)?;
                let path = (Affine::scale(scale.recip()) * transform) * outline;
                ensure!(path.is_finite(), "Nonfinite Graphite snap path");
                shapes.push((path, fill_rule));
            }
            tag if tag.is_path_segment() && tag.is_f32() => {
                if !subpath_open {
                    path.move_to(read_point(&mut coordinates)?);
                    subpath_open = true;
                }
                let segment = tag.path_segment_type();
                let style = style.context("Missing snap segment style")?;
                let stroke_marker = is_stroke(style) && tag.is_subpath_end();
                let first = read_point(&mut coordinates)?;
                // Vello ends stroked subpaths with a synthetic tangent segment for its GPU stroker.
                match (segment, stroke_marker) {
                    (PathSegmentType::LINE_TO, true) => path.close_path(),
                    (PathSegmentType::QUAD_TO, true) => {
                        read_point(&mut coordinates)?;
                    }
                    (PathSegmentType::LINE_TO, false) => path.line_to(first),
                    (PathSegmentType::QUAD_TO, false) => {
                        path.quad_to(first, read_point(&mut coordinates)?);
                    }
                    (PathSegmentType::CUBIC_TO, false) => {
                        path.curve_to(
                            first,
                            read_point(&mut coordinates)?,
                            read_point(&mut coordinates)?,
                        );
                    }
                    _ => bail!("Unsupported Graphite snap path segment"),
                }
                if tag.is_subpath_end() {
                    if !stroke_marker {
                        path.close_path();
                    }
                    subpath_open = false;
                }
            }
            _ => bail!("Unsupported Graphite snap path tag"),
        }
    }
    ensure!(
        path.is_empty()
            && coordinates.next().is_none()
            && shapes.len() == encoding.draw_tags.len()
            && transforms.next().is_none()
            && styles.next().is_none(),
        "Trailing Graphite snap geometry"
    );
    Ok(shapes)
}

#[derive(PartialEq)]
pub(crate) struct CanvasFillOverlay {
    path: BezPath,
    fill_rule: FillRule,
    pattern: [u8; 64],
    scale: f64,
}

impl CanvasFillOverlay {
    pub fn decode(context: OverlayContext) -> Result<Option<Self>> {
        let scale = context.viewport.scale();
        let scene = context.take_scene();
        let encoding = scene.encoding();
        if encoding.draw_tags.is_empty() {
            return Ok(None);
        }
        let [
            Patch::Image {
                image,
                draw_data_offset: 0,
            },
        ] = encoding.resources.patches.as_slice()
        else {
            bail!("Expected one Graphite Fill preview tile");
        };
        ensure!(
            encoding.draw_tags == [DrawTag::IMAGE]
                && encoding.draw_data.len() == 3
                && image.width == 4
                && image.height == 4,
            "Unsupported Graphite Fill preview tile",
        );
        let pattern: [u8; 64] = image
            .data
            .as_ref()
            .try_into()
            .context("Invalid Graphite Fill preview data")?;
        let (path, fill_rule) = decode_overlay_shapes(encoding, 1., &FILL_BUDGET)?
            .into_iter()
            .next()
            .context("Missing Graphite Fill preview path")?;
        Ok(Some(Self {
            path,
            fill_rule,
            pattern,
            scale,
        }))
    }

    pub fn rasterize(
        &self,
        width: u32,
        height: u32,
        pixel_budget: u32,
    ) -> Result<Arc<RenderImage>> {
        ensure!(
            u64::from(width) * u64::from(height) <= u64::from(pixel_budget),
            "Graphite Fill preview exceeds its viewport pixel budget",
        );
        let mut tile = tiny_skia::Pixmap::new(4, 4).context("Missing Graphite Fill tile buffer")?;
        for (target, &[red, green, blue, alpha]) in tile
            .pixels_mut()
            .iter_mut()
            .zip(self.pattern.as_chunks::<4>().0)
        {
            *target = tiny_skia::ColorU8::from_rgba(red, green, blue, alpha).premultiply();
        }
        let path = overlay_raster_path(&self.path)?;
        let mut target =
            tiny_skia::Pixmap::new(width, height).context("Invalid Graphite Fill preview size")?;
        let paint = tiny_skia::Paint {
            shader: tiny_skia::Pattern::new(
                tile.as_ref(),
                tiny_skia::SpreadMode::Repeat,
                tiny_skia::FilterQuality::Bilinear,
                1.,
                tiny_skia::Transform::from_scale(self.scale as f32, self.scale as f32),
            ),
            ..Default::default()
        };
        let rule = match self.fill_rule {
            FillRule::NonZero => tiny_skia::FillRule::Winding,
            FillRule::EvenOdd => tiny_skia::FillRule::EvenOdd,
        };
        target.fill_path(&path, &paint, rule, tiny_skia::Transform::identity(), None);
        let mut bytes = target.take();
        for pixel in bytes.as_chunks_mut::<4>().0 {
            swap_rgba_pa_to_bgra(pixel);
        }
        let image = RgbaImage::from_raw(width, height, bytes)
            .context("Invalid Graphite Fill preview layout")?;
        Ok(Arc::new(RenderImage::new(vec![Frame::new(image)])))
    }
}

fn read_point(coordinates: &mut impl Iterator<Item = u32>) -> Result<(f64, f64)> {
    let mut next = || {
        coordinates
            .next()
            .map(f32::from_bits)
            .context("Missing snap path coordinate")
    };
    let (x, y) = (next()?, next()?);
    ensure!(
        x.is_finite() && y.is_finite(),
        "Nonfinite snap path coordinate"
    );
    Ok((f64::from(x), f64::from(y)))
}

fn is_stroke(style: Style) -> bool {
    style.flags_and_miter_limit & Style::FLAGS_STYLE_BIT != 0
}

fn paint_shape(path: BezPath, style: Style) -> Result<(BezPath, FillRule)> {
    let flags = style.flags_and_miter_limit;
    if !is_stroke(style) {
        let rule = if flags & Style::FLAGS_FILL_BIT == 0 {
            FillRule::NonZero
        } else {
            FillRule::EvenOdd
        };
        return Ok((path, rule));
    }
    let join = match flags & Style::FLAGS_JOIN_MASK {
        Style::FLAGS_JOIN_BITS_BEVEL => Join::Bevel,
        Style::FLAGS_JOIN_BITS_MITER => Join::Miter,
        Style::FLAGS_JOIN_BITS_ROUND => Join::Round,
        _ => bail!("Unsupported Graphite snap path join"),
    };
    let cap = |bits| match bits {
        Style::FLAGS_CAP_BITS_BUTT => Ok(Cap::Butt),
        Style::FLAGS_CAP_BITS_SQUARE => Ok(Cap::Square),
        Style::FLAGS_CAP_BITS_ROUND => Ok(Cap::Round),
        _ => bail!("Unsupported Graphite snap path cap"),
    };
    let width = f64::from(style.line_width);
    let miter_limit = f64::from(f16_to_f32(flags as u16));
    ensure!(
        width.is_finite() && width > 0. && miter_limit.is_finite(),
        "Invalid Graphite snap path stroke"
    );
    let style = Stroke {
        width,
        join,
        miter_limit,
        start_cap: cap((flags & Style::FLAGS_START_CAP_MASK) >> 2)?,
        end_cap: cap(flags & Style::FLAGS_END_CAP_MASK)?,
        ..Stroke::default()
    };
    // Vello strokes in path space before applying the display transform.
    Ok((
        stroke(path, &style, &StrokeOpts::default(), 0.05),
        FillRule::NonZero,
    ))
}

fn solid_color(encoded: u32) -> Rgba {
    let [red, green, blue, alpha] = encoded.to_le_bytes();
    let component = |value: u8| {
        if alpha == 0 {
            0.
        } else {
            f32::from(value) / f32::from(alpha)
        }
    };
    Rgba {
        r: component(red),
        g: component(green),
        b: component(blue),
        a: f32::from(alpha) / 255.,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn at_gra_tool_005_1_rasterizes_the_source_fill_preview_tile() {
        use graphite_graph_craft::document::value::DAffine2;
        use graphite_std::vector_types::kurbo::{Rect, Shape};

        let context =
            source_overlay_context(DVec2::splat(16.), 1., OverlaysVisibilitySettings::default())
                .expect("source overlay context");
        let mut source = context.clone();
        source.fill_path_pattern(
            &Rect::new(1., 1., 14., 14.).to_path(0.1),
            DAffine2::IDENTITY,
            "#9b350fff",
        );
        let preview = CanvasFillOverlay::decode(context)
            .expect("admit the native source image brush")
            .expect("source pattern");
        assert!(preview.rasterize(16, 16, 255).is_err());
        let image = preview
            .rasterize(16, 16, 256)
            .expect("bounded native pattern");
        let bytes = image.as_bytes(0).expect("pattern image");
        let pixel = |x: usize, y: usize| {
            let start = (y * 16 + x) * 4;
            bytes.get(start..start + 4).expect("pixel")
        };
        assert_eq!(pixel(15, 15), &[0; 4]);
        assert_eq!(pixel(4, 4), &[0x0f, 0x35, 0x9b, 0xff]);
        assert_eq!(pixel(4, 4), pixel(8, 8));
        assert_eq!(pixel(5, 4), &[0; 4]);
    }

    use graphite_editor::{
        consts::{COLOR_OVERLAY_BLUE, COLOR_OVERLAY_WHITE},
        messages::{
            portfolio::document::utility_types::misc::{
                ArtboardSnapSource, ArtboardSnapTarget, SnapSource, SnapTarget,
            },
            tool::common_functionality::snapping::SnappedPoint,
        },
    };
    use graphite_std::{
        renderer::{Quad, Rect},
        vector_types::kurbo::Shape,
    };

    #[test]
    fn at_gra_view_008_1_source_alignment_guides_use_physical_pixel_centers() {
        let viewport = DVec2::new(240., 160.);
        let document = DocumentMessageHandler::default();
        let mut manager = SnapManager::default();
        let first = DVec2::new(20.25, 40.25);
        let last = DVec2::new(150.25, 40.25);
        manager.update_indicator(SnappedPoint {
            snapped_point_document: first,
            alignment_target_horizontal: Some(last),
            ..Default::default()
        });
        let blue = Rgba::try_from(COLOR_OVERLAY_BLUE).expect("source overlay blue");
        for scale in [1., 1.5, 2.] {
            let guides = CanvasOverlay::for_gesture(&mut manager, &document, viewport, scale)
                .expect("admitted source paths")
                .expect("active alignment guides");
            assert_eq!(guides.0.len(), 5);
            let line = &guides.0[0];
            assert_eq!(line.color, blue);
            let bounds = line.path.bounding_box();
            let expected_y = ((first.y * scale).round() - 0.5) / scale;
            assert!(
                (bounds.center().y - expected_y).abs() < 0.001,
                "scale {scale}: {bounds:?}"
            );
            assert!((bounds.height() - 1.).abs() < 0.001);
            assert!(bounds.width() >= 129.5);
        }
    }

    #[test]
    fn at_gra_view_008_1_source_labels_outlines_and_distribution_are_painted() {
        let viewport = DVec2::new(480., 260.);
        let mut document = DocumentMessageHandler::default();
        let mut manager = SnapManager::default();
        let point = DVec2::new(60., 110.);
        let bounds = [DVec2::new(20., 80.), DVec2::new(60., 110.)];
        manager.update_indicator(SnappedPoint {
            snapped_point_document: point,
            source: SnapSource::Artboard(ArtboardSnapSource::CornerPoint),
            target: SnapTarget::Artboard(ArtboardSnapTarget::CornerPoint),
            target_bounds: Some(Quad::from_box(bounds)),
            ..Default::default()
        });
        let blue = Rgba::try_from(COLOR_OVERLAY_BLUE).expect("source overlay blue");
        let white = Rgba::try_from(COLOR_OVERLAY_WHITE).expect("source overlay white");
        let guides = CanvasOverlay::for_gesture(&mut manager, &document, viewport, 2.)
            .expect("admitted source paths")
            .expect("active labeled guide");
        assert!(
            guides
                .0
                .iter()
                .any(|guide| guide.color.a > 0.74 && guide.color.a < 0.76)
        );
        assert!(guides.0.iter().any(|guide| guide.color == white));
        assert!(guides.0.iter().any(|guide| {
            let geometry = guide.path.bounding_box();
            guide.color == blue && geometry.width() > 40. && geometry.height() > 30.
        }));
        for guide in &guides.0 {
            filled_path_builder(
                &guide.path,
                gpui::point(gpui::px(10.), gpui::px(15.)),
                guide.fill_rule,
            )
            .expect("finite native path")
            .build()
            .expect("tessellated source guide");
        }
        manager.update_indicator(SnappedPoint {
            snapped_point_document: point,
            distribution_boxes_horizontal: [
                Rect::from_box(bounds),
                Rect::from_box(bounds.map(|point| point + DVec2::new(65., 0.))),
            ]
            .into(),
            distribution_equal_distance_horizontal: Some(25.),
            ..Default::default()
        });
        let guides = CanvasOverlay::for_gesture(&mut manager, &document, viewport, 1.5)
            .expect("admitted source paths")
            .expect("active distribution guides");
        assert!(guides.0.len() >= 3);
        assert!(guides.0.iter().all(|guide| guide.color == blue));
        document.overlays_visibility_settings.all = false;
        let hidden = CanvasOverlay::for_gesture(&mut manager, &document, viewport, 1.5)
            .expect("admitted source paths with overlays hidden")
            .expect("retained distribution guides");
        assert!(hidden == guides);
        manager.clear_indicator();
        assert!(
            CanvasOverlay::for_gesture(&mut manager, &document, viewport, 1.5)
                .expect("cleared snap")
                .is_none()
        );
    }

    #[test]
    fn at_gra_view_008_1_rejects_over_budget_or_incomplete_snap_paths() {
        let mut encoding = Encoding::default();
        encoding.path_tags.push(PathTag::TRANSFORM);
        assert!(CanvasOverlay::decode(&encoding, 1., &SNAP_BUDGET).is_err());
        encoding.path_tags.resize(
            SNAP_BUDGET.segments + SNAP_BUDGET.paths * 3 + 1,
            PathTag::STYLE,
        );
        assert!(CanvasOverlay::decode(&encoding, 1., &SNAP_BUDGET).is_err());
    }
}
