use std::{collections::VecDeque, time::Duration};

use gpui::{
    Bounds, Modifiers, PathBuilder, PathStyle, Pixels, Point, Rgba, ScrollWheelEvent, Window,
    point, px,
};
use graphics_core::formats::gdd::{GddArtboardCanvasOverlay, GddArtboardGeometry};
use graphite_editor::{
    consts::{
        COLOR_OVERLAY_BLUE, COLOR_OVERLAY_GRAY, VIEWPORT_ROTATE_SNAP_INTERVAL,
        VIEWPORT_SCROLL_RATE, VIEWPORT_ZOOM_LEVELS, VIEWPORT_ZOOM_MIN_FRACTION_COVER,
        VIEWPORT_ZOOM_MOUSE_RATE, VIEWPORT_ZOOM_WHEEL_RATE, VIEWPORT_ZOOM_WHEEL_RATE_CHANGE,
    },
    messages::{
        input_mapper::utility_types::{keyboard::Key, pointer::ScrollDelta},
        portfolio::document::{
            DocumentMessageHandler,
            overlays::utility_types::OverlaysVisibilitySettings,
            utility_types::{
                document_metadata::LayerNodeIdentifier,
                misc::{
                    PTZ, SNAP_FUNCTIONS_FOR_BOUNDING_BOXES, SNAP_FUNCTIONS_FOR_PATHS, SnappingState,
                },
            },
        },
        prelude::{
            FallibleVec2Operations, InputPreprocessorMessageHandler, Message, MessageHandler,
            NavigationMessageHandler, ViewportMessage, ViewportMessageHandler,
        },
        tool::common_functionality::auto_panning::AutoPanning,
        tool::common_functionality::resize::Resize,
        tool::common_functionality::snapping::{
            BBoxSnapValues, SnapCandidatePoint, SnapData, SnapManager, get_bbox_points,
        },
        tool::common_functionality::transformation_cage::{
            BoundingBoxManager, SelectedEdges, SizeSnapData, snap_drag,
        },
    },
};
use graphite_graph_craft::document::value::{DAffine2, DVec2};
use graphite_std::{
    ATTR_TRANSFORM,
    renderer::Quad,
    text::{FALLBACK_FONT_RESOURCE, TextAlign, TextContext, TypesettingConfig},
    vector_types::kurbo::{Affine, BezPath, ParamCurve, PathEl},
};

pub(crate) type CanvasSnapFlag = for<'state> fn(&'state mut SnappingState) -> &'state mut bool;
type CanvasSnapOption = (&'static str, CanvasSnapFlag, &'static str);

pub(crate) const CANVAS_SNAP_ENABLED: CanvasSnapFlag = |state| &mut state.snapping_enabled;

pub(crate) type CanvasOverlayFlag = fn(&mut OverlaysVisibilitySettings) -> &mut bool;

pub(crate) const CANVAS_OVERLAYS_ALL: CanvasOverlayFlag = |settings| &mut settings.all;

pub(crate) const CANVAS_OVERLAY_OPTIONS: [(&str, CanvasOverlayFlag); 4] = [
    ("All Overlays", CANVAS_OVERLAYS_ALL),
    ("Artboard Name", |settings| &mut settings.artboard_name),
    ("Quick Measurement", |settings| {
        &mut settings.quick_measurement
    }),
    ("Transform Cage", |settings| &mut settings.transform_cage),
];

pub(crate) fn canvas_snap_groups() -> [(&'static str, &'static [CanvasSnapOption]); 3] {
    const OTHER: [CanvasSnapOption; 3] = [
        (
            "Artboards",
            |state| &mut state.artboards,
            "Snap to Artboard edges and bounds.",
        ),
        (
            "Grid",
            |state| &mut state.grid_snapping,
            "Snap to lines and intersections in the document grid.",
        ),
        (
            "Perpendicular from Endpoint",
            |state| &mut state.path.perpendicular_from_endpoint,
            "Snap from a path endpoint along its perpendicular.",
        ),
    ];
    [
        ("Bounding Boxes", &SNAP_FUNCTIONS_FOR_BOUNDING_BOXES),
        ("Paths", &SNAP_FUNCTIONS_FOR_PATHS),
        ("Other Targets", &OTHER),
    ]
}

pub(crate) struct ArtboardOverlay {
    name_paths: Vec<BezPath>,
    outline: [DVec2; 4],
}

fn label_paths(label: &str, font_size: f64, transform: DAffine2) -> Vec<BezPath> {
    let typesetting = TypesettingConfig {
        font_size,
        line_height_ratio: 1.2,
        align: TextAlign::AlignLeft,
        ..Default::default()
    };
    let (size, text) = TextContext::with_thread_local(|context| {
        (
            context.bounding_box(label, &FALLBACK_FONT_RESOURCE, typesetting, false),
            context.to_path(label, &FALLBACK_FONT_RESOURCE, typesetting, false),
        )
    });
    let label_transform = transform * DAffine2::from_translation(-DVec2::Y * size.y);
    let mut name_paths = Vec::new();
    for index in 0..text.len() {
        let Some(element) = text.element(index) else {
            continue;
        };
        let glyph_transform: DAffine2 = text.attribute_cloned_or_default(ATTR_TRANSFORM, index);
        let transform = Affine::new((label_transform * glyph_transform).to_cols_array());
        let mut path = BezPath::new();
        let mut previous_end = None;
        for (_, segment, start, end) in element.segment_iter() {
            let segment = transform * segment;
            if previous_end != Some(start) {
                path.move_to(segment.start());
            }
            path.push(segment.as_path_el());
            previous_end = Some(end);
        }
        if !path.is_empty() {
            name_paths.push(path);
        }
    }
    name_paths
}

impl ArtboardOverlay {
    pub fn prepare(overlay: GddArtboardCanvasOverlay) -> Self {
        let name_paths = label_paths(&overlay.name, 12., overlay.name_transform);
        Self {
            name_paths,
            outline: overlay.outline,
        }
    }

    pub fn paint(
        &self,
        origin: Point<Pixels>,
        show_name: bool,
        outline_offset: Option<DVec2>,
        window: &mut Window,
    ) {
        if show_name && let Ok(color) = Rgba::try_from(COLOR_OVERLAY_GRAY) {
            for path in &self.name_paths {
                if let Some(builder) = filled_path_builder(path, origin, gpui::FillRule::NonZero) {
                    paint_overlay_path(builder, color, window);
                }
            }
        }
        if let Some(offset) = outline_offset {
            paint_artboard_outline(self.outline.map(|corner| corner + offset), origin, window);
        }
    }
}

pub(crate) fn paint_artboard_outline(
    corners: [DVec2; 4],
    origin: Point<Pixels>,
    window: &mut Window,
) {
    if let Ok(color) = Rgba::try_from(COLOR_OVERLAY_BLUE)
        && let [Some(first), Some(second), Some(third), Some(fourth)] =
            corners.map(|corner| pane_point(corner, origin))
    {
        let mut outline = PathBuilder::stroke(px(1.));
        outline.move_to(first);
        outline.line_to(second);
        outline.line_to(third);
        outline.line_to(fourth);
        outline.close();
        paint_overlay_path(outline, color, window);
    }
}

pub(crate) struct ArtboardDraw {
    resize: Resize,
    start_pointer: DVec2,
    viewport: ViewportMessageHandler,
}

impl ArtboardDraw {
    pub fn new(position: DVec2, document: &DocumentMessageHandler, viewport_size: DVec2) -> Self {
        let viewport = artboard_viewport(viewport_size, &mut VecDeque::new());
        let input = artboard_pointer(position, Modifiers::default());
        let mut resize = Resize::default();
        resize.start(document, &input, &viewport);
        let start_pointer = document
            .metadata()
            .document_to_viewport
            .inverse()
            .transform_point2(position);
        Self {
            resize,
            start_pointer,
            viewport,
        }
    }

    pub fn placement(
        &mut self,
        position: DVec2,
        modifiers: Modifiers,
        document: &DocumentMessageHandler,
    ) -> Option<GddArtboardGeometry> {
        let to_document = document.metadata().document_to_viewport.inverse();
        if !position.is_finite()
            || to_document
                .transform_point2(position)
                .abs_diff_eq(self.start_pointer, 1e-9)
        {
            self.resize.snap_manager.clear_indicator();
            return None;
        }
        let input = artboard_pointer(position, modifiers);
        let [start, end] = self
            .resize
            .calculate_points_ignore_layer(
                document,
                &input,
                &self.viewport,
                Key::Alt,
                Key::Shift,
                true,
            )
            .map(|point| to_document.transform_point2(point));
        let location = start.min(end).round();
        let dimensions = (start.round() - end.round()).abs();
        (location.is_finite() && dimensions.is_finite() && dimensions != DVec2::ZERO).then_some(
            GddArtboardGeometry {
                location,
                dimensions,
            },
        )
    }

    pub fn snap_manager(&mut self) -> &mut SnapManager {
        &mut self.resize.snap_manager
    }

    #[cfg(test)]
    pub fn snap_point(&self) -> Option<DVec2> {
        self.resize.snap_manager.indicator_pos()
    }
}

pub(crate) struct ArtboardDragSnap {
    viewport: ViewportMessageHandler,
    ignored: [LayerNodeIdentifier; 1],
    bounds: Option<[DVec2; 2]>,
    candidates: Vec<SnapCandidatePoint>,
    manager: SnapManager,
}

impl ArtboardDragSnap {
    pub fn new(
        layer: LayerNodeIdentifier,
        bounds: Option<[DVec2; 2]>,
        document: &DocumentMessageHandler,
        viewport_size: DVec2,
    ) -> Self {
        let mut snapping = Self {
            viewport: artboard_viewport(viewport_size, &mut VecDeque::new()),
            ignored: [layer],
            bounds,
            candidates: Vec::new(),
            manager: SnapManager::default(),
        };
        snapping.refresh_candidates(document);
        snapping
    }

    pub fn refresh_candidates(&mut self, document: &DocumentMessageHandler) {
        self.manager.clear_indicator();
        self.candidates.clear();
        if let Some(bounds) = self.bounds {
            get_bbox_points(
                Quad::from_box(bounds),
                &mut self.candidates,
                BBoxSnapValues::ARTBOARD,
                document,
            );
        }
    }

    pub fn snap_manager(&mut self) -> &mut SnapManager {
        &mut self.manager
    }

    #[cfg(test)]
    pub fn snap_point(&self) -> Option<DVec2> {
        self.manager.indicator_pos()
    }
}

pub(crate) struct ArtboardMove {
    start: DVec2,
    geometry: GddArtboardGeometry,
}

pub(crate) struct ArtboardResize {
    edges: SelectedEdges,
    start: DVec2,
}

impl ArtboardResize {
    pub fn at_edge(bounds: [DVec2; 2], start: DVec2, document_to_pane: DAffine2) -> Option<Self> {
        let cage = BoundingBoxManager {
            bounds,
            transform: document_to_pane,
            ..Default::default()
        };
        let (top, bottom, left, right) = cage.check_selected_edges(start)?;
        Some(Self {
            edges: SelectedEdges::new(top, bottom, left, right, bounds),
            start: document_to_pane.inverse().transform_point2(start),
        })
    }

    pub fn placement(
        &self,
        position: DVec2,
        modifiers: Modifiers,
        document: &DocumentMessageHandler,
        snapping: &mut ArtboardDragSnap,
    ) -> Option<GddArtboardGeometry> {
        let transform = document.metadata().document_to_viewport;
        if !position.is_finite()
            || transform
                .inverse()
                .transform_point2(position)
                .abs_diff_eq(self.start, 1e-9)
        {
            snapping.manager.clear_indicator();
            return None;
        }
        let center = modifiers.alt.then(|| {
            let [first, last] = self.edges.bounds;
            transform.transform_point2((first + last) / 2.)
        });
        let input = artboard_pointer(position, modifiers);
        let (first, size) = self.edges.new_size(
            position,
            transform,
            center,
            modifiers.shift,
            Some(SizeSnapData {
                manager: &mut snapping.manager,
                points: &mut snapping.candidates,
                snap_data: SnapData::ignore(
                    document,
                    &input,
                    &snapping.viewport,
                    &snapping.ignored,
                ),
            }),
        );
        let last = first + size;
        let location = first.min(last).round();
        let dimensions = size.abs().round();
        (location.is_finite() && dimensions.is_finite()).then_some(GddArtboardGeometry {
            location,
            dimensions,
        })
    }
}

impl ArtboardMove {
    pub fn new(start: DVec2, geometry: GddArtboardGeometry, document_to_pane: DAffine2) -> Self {
        Self {
            start: document_to_pane.inverse().transform_point2(start),
            geometry,
        }
    }

    pub fn placement(
        &self,
        position: DVec2,
        modifiers: Modifiers,
        document: &DocumentMessageHandler,
        snapping: &mut ArtboardDragSnap,
    ) -> Option<(GddArtboardGeometry, DVec2)> {
        let transform = document.metadata().document_to_viewport;
        let start = transform.transform_point2(self.start);
        if !position.is_finite() || position.abs_diff_eq(start, 1e-9) {
            snapping.manager.clear_indicator();
            return None;
        }
        let input = artboard_pointer(position, modifiers);
        // The working graph keeps its initial geometry until release, so request the total offset.
        let offset = snap_drag(
            start,
            start,
            modifiers.shift,
            DVec2::ZERO,
            SnapData::ignore(document, &input, &snapping.viewport, &snapping.ignored),
            &mut snapping.manager,
            &snapping.candidates,
        );
        let delta = transform.inverse().transform_vector2(offset);
        let geometry = self.geometry.translated(delta)?;
        let offset = transform.transform_vector2(geometry.location - self.geometry.location);
        Some((geometry, offset))
    }
}

pub(crate) fn filled_path_builder(
    path: &BezPath,
    origin: Point<Pixels>,
    rule: gpui::FillRule,
) -> Option<PathBuilder> {
    let mut builder = PathBuilder::fill().with_style(PathStyle::Fill(
        gpui::FillOptions::default().with_fill_rule(rule),
    ));
    let convert = |position: graphite_std::vector_types::kurbo::Point| {
        pane_point(DVec2::new(position.x, position.y), origin)
    };
    for element in path.elements() {
        match *element {
            PathEl::MoveTo(position) => builder.move_to(convert(position)?),
            PathEl::LineTo(position) => builder.line_to(convert(position)?),
            PathEl::QuadTo(control, position) => {
                builder.curve_to(convert(position)?, convert(control)?)
            }
            PathEl::CurveTo(first, second, position) => {
                builder.cubic_bezier_to(convert(position)?, convert(first)?, convert(second)?)
            }
            PathEl::ClosePath => builder.close(),
        }
    }
    Some(builder)
}

fn pane_point(position: DVec2, origin: Point<Pixels>) -> Option<Point<Pixels>> {
    let [x, y] = position.as_vec2().to_array();
    (x.is_finite() && y.is_finite()).then(|| origin + point(px(x), px(y)))
}

fn paint_overlay_path(builder: PathBuilder, color: Rgba, window: &mut Window) {
    match builder.build() {
        Ok(path) => window.paint_path(path, color),
        Err(error) => log::debug!("Unable to paint Graphite Artboard overlay: {error:#}"),
    }
}

#[derive(Clone, Copy)]
pub(crate) struct DocumentNavigation {
    pub camera: PTZ,
    pub document_size: DVec2,
}

impl DocumentNavigation {
    pub fn document_to_pane(&self, viewport_size: DVec2) -> DAffine2 {
        NavigationMessageHandler::default()
            .calculate_offset_transform(viewport_size / 2., &self.camera)
    }

    pub fn pan(&self, viewport_size: DVec2, delta: Point<Pixels>) -> Option<PTZ> {
        self.pan_by(viewport_size, logical_vector(delta))
    }

    pub fn pan_by(&self, viewport_size: DVec2, delta: DVec2) -> Option<PTZ> {
        let mut camera = self.camera;
        camera.pan += self.document_delta(viewport_size, delta);
        camera.pan.is_finite().then_some(camera)
    }

    fn document_delta(&self, viewport_size: DVec2, pane_delta: DVec2) -> DVec2 {
        self.document_to_pane(viewport_size)
            .inverse()
            .transform_vector2(pane_delta)
    }

    fn zoom_at(&self, viewport_size: DVec2, anchor: DVec2, zoom: f64) -> Option<PTZ> {
        let mut camera = self.camera;
        let coverage = (self.document_size / viewport_size).max_element();
        if !zoom.is_finite() || !coverage.is_finite() || coverage <= 0. {
            return None;
        }
        camera.set_zoom(zoom.max(VIEWPORT_ZOOM_MIN_FRACTION_COVER / coverage));
        // Keep the anchor fixed even if PTZ clamps the requested zoom.
        let delta = (viewport_size / 2. - anchor) * (1. - self.camera.zoom() / camera.zoom());
        camera.pan += self.document_delta(viewport_size, delta);
        camera.pan.is_finite().then_some(camera)
    }

    pub fn step_zoom(&self, viewport_size: DVec2, anchor: DVec2, decrease: bool) -> Option<PTZ> {
        let current = self.camera.zoom();
        let zoom = if decrease {
            VIEWPORT_ZOOM_LEVELS
                .iter()
                .rev()
                .copied()
                .find(|level| *level < current)
        } else {
            VIEWPORT_ZOOM_LEVELS
                .iter()
                .copied()
                .find(|level| *level > current)
        }?;
        self.zoom_at(viewport_size, anchor, zoom)
    }

    pub fn drag_zoom(
        &self,
        viewport_size: DVec2,
        raw: &mut f64,
        delta: f64,
        snap: bool,
    ) -> Option<PTZ> {
        let center = viewport_size / 2.;
        let mut camera = self.zoom_at(
            viewport_size,
            center,
            *raw * (1. + delta * VIEWPORT_ZOOM_MOUSE_RATE),
        )?;
        *raw = camera.zoom();
        if snap
            && let Some(level) = VIEWPORT_ZOOM_LEVELS
                .iter()
                .copied()
                .min_by(|left, right| (*left - *raw).abs().total_cmp(&(*right - *raw).abs()))
        {
            camera = self.zoom_at(viewport_size, center, level)?;
        }
        Some(camera)
    }

    pub fn tilt(&self, viewport_size: DVec2, start: DVec2, end: DVec2, snap: bool) -> Option<PTZ> {
        let center = viewport_size / 2.;
        let from = self.document_delta(viewport_size, start - center);
        let to = self.document_delta(viewport_size, end - center);
        let mut tilt = self.camera.tilt() + from.try_angle_to(to)?;
        if snap {
            let step = VIEWPORT_ROTATE_SNAP_INTERVAL.to_radians();
            tilt = (tilt / step).round() * step;
        }
        let mut camera = self.camera;
        camera.set_tilt(tilt);
        tilt.is_finite().then_some(camera)
    }

    pub fn scroll(
        &self,
        viewport_size: DVec2,
        pane: Bounds<Pixels>,
        event: &ScrollWheelEvent,
        line_height: Pixels,
        preferences: Option<&settings::GraphiteSettingsContent>,
    ) -> Option<PTZ> {
        if !pane.contains(&event.position) {
            return None;
        }
        let delta = logical_vector(event.delta.pixel_delta(line_height));
        if !delta.is_finite() || delta == DVec2::ZERO {
            return None;
        }
        let mut camera = self.camera;
        let zoom_with_scroll = preferences
            .and_then(|settings| settings.zoom_with_scroll)
            .unwrap_or_default();
        let zoom = if zoom_with_scroll {
            !event.modifiers.control && !event.modifiers.shift
        } else {
            event.modifiers.control || (cfg!(target_os = "macos") && event.modifiers.platform)
        };
        let pane_delta = if zoom {
            // The original wheel input uses DOM delta signs, opposite to GPUI scroll offsets.
            let original = ScrollDelta::new(-delta.x, -delta.y, 0.);
            let scroll = original.scroll_delta();
            if !scroll.is_finite() || scroll == 0. {
                return None;
            }
            let rate = preferences
                .and_then(|settings| settings.viewport_zoom_wheel_rate)
                .unwrap_or(50)
                .clamp(1, 100);
            // Graphite's preferences dialog maps the displayed integer exponentially around 50.
            let scale = (VIEWPORT_ZOOM_WHEEL_RATE_CHANGE * (f64::from(rate) - 50.) / 50.).exp();
            let factor = 1. + scroll.abs() * (VIEWPORT_ZOOM_WHEEL_RATE * scale);
            let original_zoom = camera.zoom();
            let zoom = if scroll < 0. {
                original_zoom * factor
            } else {
                original_zoom / factor
            };
            let anchor = logical_vector(event.position - pane.origin);
            return self
                .zoom_at(viewport_size, anchor, zoom)
                .filter(|updated| *updated != self.camera);
        } else {
            let delta = if event.modifiers.shift
                && !event.modifiers.control
                && !cfg!(target_os = "macos")
            {
                DVec2::new(delta.y, 0.)
            } else {
                delta
            };
            delta * VIEWPORT_SCROLL_RATE
        };
        camera.pan += self.document_delta(viewport_size, pane_delta);
        (camera != self.camera && camera.pan.is_finite()).then_some(camera)
    }
}

pub(crate) const SCROLLBAR_WIDTH: f64 = 12.;

#[derive(Clone, Copy)]
pub(crate) struct CanvasScrollbar {
    pub vertical: bool,
    pub start: f64,
    pub length: f64,
    travel: f64,
    multiplier: f64,
}

impl CanvasScrollbar {
    pub fn pair(document: &DocumentMessageHandler, size: DVec2) -> Option<[Self; 2]> {
        use graphite_editor::consts::{ASYMPTOTIC_EFFECT, SCALE_EFFECT, SCROLLBAR_SPACING};
        if !size.is_finite() || size.min_element() <= SCROLLBAR_WIDTH * 3. {
            return None;
        }
        let center = size / 2.;
        let scale = 0.5 + ASYMPTOTIC_EFFECT + document.document_ptz.zoom() * SCALE_EFFECT;
        let [min, max] = document
            .network_interface
            .document_bounds_viewport_space(true)
            .unwrap_or([center; 2]);
        if !min.is_finite() || !max.is_finite() {
            return None;
        }
        let first = min.min(center) - size * scale;
        let last = max.max(center) + size * scale;
        let extent = (last - first) * (1. + SCROLLBAR_SPACING);
        let multiplier = extent - size;
        let position = DVec2::splat(0.5) - (first.lerp(last, 0.5) - center) / multiplier;
        let fraction = size / extent;
        if !position.is_finite()
            || !fraction.is_finite()
            || !multiplier.is_finite()
            || multiplier.min_element() <= 0.
        {
            return None;
        }
        let bar = |vertical, span: f64, fraction: f64, position: f64, multiplier| {
            let track = span - 2. * SCROLLBAR_WIDTH;
            let length = (track * fraction).max(1.);
            let travel = track - length;
            Self {
                vertical,
                start: SCROLLBAR_WIDTH + position.clamp(0., 1.) * travel,
                length,
                travel,
                multiplier,
            }
        };
        Some([
            bar(false, size.x, fraction.x, position.x, multiplier.x),
            bar(true, size.y, fraction.y, position.y, multiplier.y),
        ])
    }

    fn direction(&self) -> DVec2 {
        if self.vertical { DVec2::Y } else { DVec2::X }
    }

    pub fn arrow(&self, pointer: DVec2, size: DVec2) -> Option<DVec2> {
        let axis = self.direction();
        let across = DVec2::ONE - axis;
        let offset = (pointer - size).dot(across);
        let along = pointer.dot(axis);
        let span = size.dot(axis);
        if !(0. ..=SCROLLBAR_WIDTH).contains(&offset) || !(0. ..=span).contains(&along) {
            None
        } else if along < SCROLLBAR_WIDTH {
            Some(axis * size)
        } else if along >= span - SCROLLBAR_WIDTH {
            Some(-axis * size)
        } else {
            None
        }
    }

    pub fn page(&self, pointer: DVec2, size: DVec2) -> Option<DVec2> {
        let axis = self.direction();
        let along = pointer.dot(axis);
        if along < self.start {
            Some(axis * size)
        } else if along > self.start + self.length {
            Some(-axis * size)
        } else {
            None
        }
    }

    pub fn pan_delta(&self, delta: DVec2) -> DVec2 {
        let axis = self.direction();
        let position = self.start - SCROLLBAR_WIDTH;
        let movement = delta.dot(axis).clamp(-position, self.travel - position);
        -axis * movement / self.travel * self.multiplier
    }
}

const RULER_THICKNESS: f64 = 16.;

#[derive(Clone, Copy)]
struct RulerAxis {
    vertical: bool,
    origin: f64,
    spacing: f64,
    step: f64,
    cross: DVec2,
}

impl RulerAxis {
    fn project(&self, point: DVec2) -> f64 {
        if self.vertical {
            point.y - point.x * self.cross.y / self.cross.x
        } else {
            point.x - point.y * self.cross.x / self.cross.y
        }
    }

    fn position(&self, along: f64, depth: f64) -> DVec2 {
        if self.vertical {
            DVec2::new(depth, along)
        } else {
            DVec2::new(along, depth)
        }
    }

    fn axes(navigation: DocumentNavigation, size: DVec2) -> Option<[Self; 2]> {
        let camera = navigation.camera;
        let origin = navigation.document_to_pane(size).translation;
        let zoom = camera.zoom();
        let tilt = camera.tilt();
        if !origin.is_finite() || !zoom.is_finite() || zoom <= 0. || !tilt.is_finite() {
            return None;
        }
        let interval = 100. * 2_f64.powf(-zoom.log2().ceil());
        let interval = if interval < 1. {
            10_f64.powf(interval.log10().ceil())
        } else if interval < 12.5 {
            2. * (interval / 2.).round()
        } else {
            interval
        };

        // The pinned rulers switch their tracked document axis at every diagonal.
        let horizontal = DVec2::from_angle(tilt);
        let vertical = horizontal.perp();
        let quadrant = ((tilt.rem_euclid(std::f64::consts::TAU) + std::f64::consts::FRAC_PI_4)
            / std::f64::consts::FRAC_PI_2)
            .floor() as usize
            % 4;
        let (across, down, horizontal_step, vertical_step) = match quadrant {
            0 => (horizontal, vertical, interval, interval),
            1 => (-vertical, horizontal, -interval, interval),
            2 => (-horizontal, -vertical, -interval, -interval),
            _ => (vertical, -horizontal, interval, -interval),
        };
        let axis = |vertical: bool, mut cross: DVec2, step| {
            if camera.flip {
                cross.x = -cross.x;
            }
            let component = if vertical { cross.x } else { cross.y };
            let mut axis = Self {
                vertical,
                origin: 0.,
                spacing: interval * zoom / component.abs(),
                step,
                cross: cross * -component.signum(),
            };
            axis.origin = axis.project(origin);
            (axis.origin.is_finite() && axis.spacing.is_finite() && axis.spacing >= 1.)
                .then_some(axis)
        };
        Some([
            axis(false, down, horizontal_step)?,
            axis(true, across, vertical_step)?,
        ])
    }
}

pub(crate) struct CanvasRulers {
    axes: [RulerAxis; 2],
    selection: Option<[DVec2; 4]>,
    background: Rgba,
    foreground: Rgba,
    accent: Rgba,
}

impl CanvasRulers {
    pub fn new(
        navigation: DocumentNavigation,
        size: DVec2,
        selection: Option<[DVec2; 2]>,
        colors: [Rgba; 3],
    ) -> Option<Self> {
        let axes = RulerAxis::axes(navigation, size)?;
        let transform = navigation.document_to_pane(size);
        let selection = selection.map(|[min, max]| {
            [min, DVec2::new(max.x, min.y), max, DVec2::new(min.x, max.y)]
                .map(|point| transform.transform_point2(point))
        });
        let [background, foreground, accent] = colors;
        Some(Self {
            axes,
            selection,
            background,
            foreground,
            accent,
        })
    }

    pub fn paint(&self, pane: Bounds<Pixels>, window: &mut Window) {
        let pointer = window.mouse_position();
        let cursor = pane
            .contains(&pointer)
            .then(|| logical_vector(pointer - pane.origin));
        let thickness = px(RULER_THICKNESS as f32);
        let size = pane.size;
        if size.width <= thickness || size.height <= thickness {
            return;
        }
        window.with_content_mask(Some(gpui::ContentMask { bounds: pane }), |window| {
            for axis in self.axes {
                let length = f64::from(f32::from(if axis.vertical {
                    size.height
                } else {
                    size.width
                }));
                let bar = if axis.vertical {
                    gpui::size(thickness, size.height)
                } else {
                    gpui::size(size.width, thickness)
                };
                let bounds = Bounds::new(pane.origin, bar);
                window.paint_quad(gpui::fill(bounds, self.background));
                window.with_content_mask(Some(gpui::ContentMask { bounds }), |window| {
                    let component = if axis.vertical {
                        axis.cross.x
                    } else {
                        axis.cross.y
                    };
                    let micro = if component.abs().recip() > 1.3 { 1 } else { 2 };
                    let divisions = 5 * micro;
                    let first = axis.origin.rem_euclid(axis.spacing).floor() - axis.spacing;
                    let first_label = ((first - axis.origin) / axis.spacing).round();
                    let mut ticks = PathBuilder::stroke(px(1.));
                    let tick = |path: &mut PathBuilder, along: f64, depth: f64| {
                        let start = axis.position(along.round() + 0.5, RULER_THICKNESS);
                        if let Some(start_point) = pane_point(start, pane.origin)
                            && let Some(end_point) =
                                pane_point(start + axis.cross * depth, pane.origin)
                        {
                            path.move_to(start_point);
                            path.line_to(end_point);
                        }
                    };
                    let count = ((length + RULER_THICKNESS - first) / axis.spacing).ceil() as usize;
                    for major in 0..count {
                        let location = first + major as f64 * axis.spacing;
                        for index in 0..divisions {
                            let depth = if index == 0 {
                                RULER_THICKNESS
                            } else if index % micro == 0 {
                                6.
                            } else {
                                3.
                            };
                            tick(
                                &mut ticks,
                                location + axis.spacing * index as f64 / divisions as f64,
                                depth,
                            );
                        }
                        let value = (first_label + major as f64) * axis.step;
                        let forward = if axis.vertical {
                            -axis.cross.y
                        } else {
                            axis.cross.x
                        };
                        let tip = forward * RULER_THICKNESS * if forward < 0. { 0.5 } else { 1. };
                        let along = if axis.vertical {
                            location.round() + 1. - tip
                        } else {
                            location.round() + 2. + tip
                        };
                        axis.paint_label(value, along, pane.origin, self.foreground, window);
                    }
                    paint_overlay_path(ticks, self.foreground, window);
                    if let Some(pointer) = cursor {
                        let mut indicator = PathBuilder::stroke(px(1.));
                        tick(
                            &mut indicator,
                            axis.project(pointer),
                            RULER_THICKNESS / component.abs(),
                        );
                        paint_overlay_path(indicator, self.accent, window);
                    }
                });
                if let Some(corners) = self.selection {
                    let positions = corners.map(|p| axis.project(p).round());
                    let min = positions.into_iter().fold(f64::INFINITY, f64::min);
                    let max = positions.into_iter().fold(f64::NEG_INFINITY, f64::max);
                    if min <= length && max >= 0. {
                        let start = axis.position(min.max(0.), RULER_THICKNESS);
                        let end = axis.position(max.min(length), RULER_THICKNESS) + DVec2::ONE;
                        if let Some(start) = pane_point(start, pane.origin)
                            && let Some(end) = pane_point(end, pane.origin)
                        {
                            window.paint_quad(gpui::fill(
                                Bounds::from_corners(start, end),
                                self.accent,
                            ));
                        }
                        for position in [min, max] {
                            if (-2. ..=length + 2.).contains(&position)
                                && let Some(origin) = pane_point(
                                    axis.position(position, RULER_THICKNESS) - DVec2::splat(2.),
                                    pane.origin,
                                )
                            {
                                window.paint_quad(gpui::fill(
                                    Bounds::new(origin, gpui::size(px(5.), px(5.))),
                                    self.accent,
                                ));
                            }
                        }
                    }
                }
            }
            window.paint_quad(gpui::fill(
                Bounds::new(pane.origin, gpui::size(thickness, thickness)),
                self.background,
            ));
        });
    }
}

impl RulerAxis {
    fn paint_label(
        &self,
        value: f64,
        mut along: f64,
        origin: Point<Pixels>,
        color: Rgba,
        window: &mut Window,
    ) {
        // Shaping once keeps pointer motion independent of font lookup and layout.
        static GLYPHS: std::sync::LazyLock<Vec<(char, Vec<BezPath>)>> =
            std::sync::LazyLock::new(|| {
                "0123456789.-"
                    .chars()
                    .map(|digit| {
                        (
                            digit,
                            label_paths(&digit.to_string(), 10., DAffine2::IDENTITY),
                        )
                    })
                    .collect()
            });
        if !value.is_finite() {
            return;
        }
        let value = if value.abs() < 1e-9 { 0. } else { value };
        let label = if self.step.abs() < 1. {
            let digits = (-self.step.abs().log10()).round() as usize;
            format!("{value:.digits$}")
                .trim_end_matches('0')
                .trim_end_matches('.')
                .to_owned()
        } else {
            value.to_string()
        };
        let rotation = if self.vertical {
            Affine::rotate(-std::f64::consts::FRAC_PI_2)
        } else {
            Affine::IDENTITY
        };
        for digit in label.chars() {
            let Some((_, paths)) = GLYPHS.iter().find(|(character, _)| *character == digit) else {
                continue;
            };
            let position = self.position(along, 9.);
            let transform = Affine::translate((position.x, position.y)) * rotation;
            for glyph in paths {
                if let Some(builder) =
                    filled_path_builder(&(transform * glyph), origin, gpui::FillRule::NonZero)
                {
                    paint_overlay_path(builder, color, window);
                }
            }
            let width = if digit == '.' { 3. } else { 6. };
            along += if self.vertical { -width } else { width };
        }
    }
}

pub(crate) fn artboard_outline(
    geometry: GddArtboardGeometry,
    document_to_pane: DAffine2,
) -> [DVec2; 4] {
    let first = geometry.location;
    let last = first + geometry.dimensions.max(DVec2::ONE);
    [
        first,
        DVec2::new(last.x, first.y),
        last,
        DVec2::new(first.x, last.y),
    ]
    .map(|corner| document_to_pane.transform_point2(corner))
}

pub(crate) fn artboard_auto_pan_delta(
    viewport_size: DVec2,
    cursor: Point<Pixels>,
    frame_duration: Duration,
) -> Option<DVec2> {
    let mut responses = VecDeque::new();
    let viewport = artboard_viewport(viewport_size, &mut responses);
    let mut input = artboard_pointer(logical_vector(cursor), Modifiers::default());
    input.frame_time.advance_timestamp(frame_duration);
    let mut auto_pan = AutoPanning::default();
    auto_pan.setup_by_mouse_position(&input, &viewport, &[], &mut responses);
    auto_pan
        .shift_viewport(&input, &viewport, &mut responses)
        .filter(|delta| delta.is_finite() && *delta != DVec2::ZERO)
}

pub(crate) fn set_artboard_snap_camera(
    document: &mut DocumentMessageHandler,
    navigation: DocumentNavigation,
    viewport_size: DVec2,
) {
    let transform = navigation.document_to_pane(viewport_size);
    let metadata = document.metadata();
    if metadata.document_to_viewport != transform {
        // Graphite caches renderer footprints in viewport space.
        let change = transform * metadata.document_to_viewport.inverse();
        let mut footprints = metadata.upstream_footprints.clone();
        for footprint in footprints.values_mut() {
            footprint.transform = change * footprint.transform;
        }
        let local_transforms = metadata.local_transforms.clone();
        document
            .network_interface
            .update_transforms(footprints, local_transforms);
        document
            .network_interface
            .set_document_to_viewport_transform(transform);
    }
    document.document_ptz = navigation.camera;
}

fn artboard_pointer(position: DVec2, modifiers: Modifiers) -> InputPreprocessorMessageHandler {
    let mut input = InputPreprocessorMessageHandler::default();
    input.mouse.position = position;
    if modifiers.alt {
        input.keyboard.set(Key::Alt as usize);
    }
    if modifiers.shift {
        input.keyboard.set(Key::Shift as usize);
    }
    input
}

fn artboard_viewport(
    viewport_size: DVec2,
    responses: &mut VecDeque<Message>,
) -> ViewportMessageHandler {
    let mut viewport = ViewportMessageHandler::default();
    viewport.process_message(
        ViewportMessage::Update {
            x: 0.,
            y: 0.,
            width: viewport_size.x,
            height: viewport_size.y,
            scale: 1.,
        },
        responses,
        (),
    );
    viewport
}

pub(crate) fn logical_vector(point: Point<Pixels>) -> DVec2 {
    DVec2::new(f64::from(f32::from(point.x)), f64::from(f32::from(point.y)))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn at_gra_tool_008_1_draw_respects_source_grid_snapping() {
        use graphite_editor::messages::portfolio::document::utility_types::misc::GridType;

        let mut document = DocumentMessageHandler::default();
        document.snapping_state.grid_snapping = true;
        document.snapping_state.grid.grid_type = GridType::Rectangular {
            spacing: DVec2::splat(20.),
        };
        let size = DVec2::splat(200.);
        let navigation = DocumentNavigation {
            camera: PTZ::default(),
            document_size: DVec2::ZERO,
        };
        set_artboard_snap_camera(&mut document, navigation, size);
        let start = DVec2::splat(121.);
        let end = DVec2::splat(161.);
        for (enabled, location) in [(true, 20.), (false, 21.)] {
            document.snapping_state.snapping_enabled = enabled;
            let mut draw = ArtboardDraw::new(start, &document, size);
            assert_eq!(
                draw.placement(end, Modifiers::default(), &document),
                Some(GddArtboardGeometry {
                    location: DVec2::splat(location),
                    dimensions: DVec2::splat(40.)
                }),
            );
            assert_eq!(draw.snap_point(), enabled.then_some(DVec2::splat(60.)));
        }
    }
    use graphite_std::vector_types::kurbo::Shape;

    #[test]
    fn artboard_resize_applies_source_edge_flip_aspect_and_center_rules() {
        let bounds = [DVec2::ZERO, DVec2::splat(40.)];
        let transform = DAffine2::from_scale(DVec2::splat(2.));
        let mut document = DocumentMessageHandler::default();
        document
            .network_interface
            .set_document_to_viewport_transform(transform);
        let mut snapping = ArtboardDragSnap::new(
            LayerNodeIdentifier::ROOT_PARENT,
            None,
            &document,
            DVec2::splat(200.),
        );
        let at = |x, y| transform.transform_point2(DVec2::new(x, y));
        assert!(ArtboardResize::at_edge(bounds, at(20., 20.), transform).is_none());
        let corner = at(40., 40.);
        let resize = ArtboardResize::at_edge(bounds, corner, transform).expect("source corner");
        let ordinary = Modifiers::default();
        assert_eq!(
            resize.placement(corner, ordinary, &document, &mut snapping),
            None
        );
        let centered_square = Modifiers {
            alt: true,
            shift: true,
            ..ordinary
        };
        assert_eq!(
            resize.placement(at(50., 43.), centered_square, &document, &mut snapping),
            Some(GddArtboardGeometry {
                location: DVec2::splat(-10.),
                dimensions: DVec2::splat(60.),
            }),
        );
        let resize =
            ArtboardResize::at_edge(bounds, at(40., 20.), transform).expect("source right edge");
        assert_eq!(
            resize.placement(at(-8., 20.), ordinary, &document, &mut snapping),
            Some(GddArtboardGeometry {
                location: DVec2::new(-8., 0.),
                dimensions: DVec2::new(8., 40.),
            }),
        );
    }

    #[test]
    fn at_gra_view_004_1_rulers_follow_viewport_axes_and_intervals() {
        let size = DVec2::new(640., 480.);
        let mut navigation = DocumentNavigation {
            camera: PTZ::default(),
            document_size: size,
        };
        let axes = |view| RulerAxis::axes(view, size).expect("finite camera");
        for (zoom, interval) in [
            (0.5, 200.),
            (1., 100.),
            (3., 25.),
            (8., 12.5),
            (16., 6.),
            (32., 4.),
            (64., 2.),
            (128., 1.),
        ] {
            navigation.camera.set_zoom(zoom);
            let [across, down] = axes(navigation);
            for axis in [across, down] {
                assert_eq!(axis.step, interval);
                assert_eq!(axis.spacing, interval * zoom);
            }
        }
        navigation.camera.set_zoom(2.);
        navigation.camera.pan = DVec2::new(41., -77.);
        for angle in [0_f64, 30., 45., 90., 120., 180., 220., 270., 345., -45.] {
            navigation.camera.set_tilt(angle.to_radians());
            let transform = navigation.document_to_pane(size);
            let [horizontal, vertical] = axes(navigation);
            let origin = transform.transform_point2(DVec2::ZERO);
            for axis in [horizontal, vertical] {
                assert!((axis.project(origin) - axis.origin).abs() < 1e-7);
                let at = |delta| axis.project(transform.transform_point2(delta)) - axis.origin;
                let (x, y) = (at(DVec2::X * axis.step), at(DVec2::Y * axis.step));
                assert!((x + y - axis.spacing).abs() < 1e-7);
                assert!(x.abs().min(y.abs()) < 1e-7);
            }
        }
        navigation.camera.pan = DVec2::splat(f64::NAN);
        assert!(RulerAxis::axes(navigation, size).is_none());
    }

    #[test]
    fn at_gra_view_014_1_prepares_the_source_artboard_label_path() {
        let outline = [
            DVec2::new(25., 90.),
            DVec2::new(125., 90.),
            DVec2::new(125., 140.),
            DVec2::new(25., 140.),
        ];
        let overlay = ArtboardOverlay::prepare(GddArtboardCanvasOverlay {
            name: "Artboard Å\nNorth".to_owned(),
            outline,
            name_transform: DAffine2::from_translation(DVec2::new(25., 86.)),
        });
        assert_eq!(overlay.outline, outline);
        assert!(!overlay.name_paths.is_empty());
        for path in &overlay.name_paths {
            let path_bounds = path.bounding_box();
            assert!(path_bounds.min_x() >= 24.);
            assert!(path_bounds.max_y() <= 87.);
            assert!(path_bounds.height() > 0.);
            assert!(
                filled_path_builder(path, point(px(12.), px(18.)), gpui::FillRule::NonZero)
                    .expect("finite source glyph coordinates")
                    .build()
                    .is_ok()
            );
        }
    }
}
