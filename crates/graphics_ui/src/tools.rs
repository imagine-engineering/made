use std::{sync::Arc, time::Instant};

use editor::Editor;
use gpui::{App, AppContext as _, Entity, RenderImage, SharedString, Task, Window};
use graphics_core::evaluate::BasicBrushStyle;
use graphics_core::formats::gdd::{
    GDD_CANVAS_PATH_LASSO_LIMIT, GddCanvasArtworkTransform, GddCanvasCircleRadiusGesture,
    GddCanvasDrawingGesture, GddCanvasDrawingTool, GddCanvasFillEdit, GddCanvasGridResizeGesture,
    GddCanvasPathAnchor, GddCanvasPathDragGesture, GddCanvasPathHandle, GddCanvasPathHandleEdit,
    GddCanvasPathHandleMarker, GddCanvasPathPointer, GddCanvasPathSegmentGesture,
    GddCanvasPathSegmentMode, GddCanvasPathTransformGesture, GddCanvasShapeEndpointGesture,
    GddCanvasShapeGizmoGesture, StorageNodeId,
};
use graphite_core_types::Color;
use graphite_editor::{
    consts::{BRUSH_FLOW_DEFAULT, BRUSH_HARDNESS_DEFAULT, BRUSH_SIZE_DEFAULT},
    messages::{
        portfolio::document::utility_types::misc::{AlignAggregate, AlignAxis, FlipAxis},
        preferences::SelectionMode,
        tool::{
            common_functionality::shape_editor::SelectionShape,
            tool_messages::{path_tool::PathOverlayMode, select_tool::extend_lasso},
        },
    },
};
use graphite_graph_craft::document::value::DVec2;
use graphite_std::{
    brush::{Channel, Stroke},
    transform::ReferencePoint,
    vector::{SegmentId, misc::ManipulatorPointId},
    vector_types::kurbo::Rect,
};
use settings::SettingsStore;

use crate::canvas_overlay::CanvasOverlay;

pub(crate) struct CanvasFillPress {
    pub edit: GddCanvasFillEdit,
    pub pane: gpui::Bounds<gpui::Pixels>,
}

pub(crate) enum CanvasArtworkMenuTransform {
    Flip(FlipAxis),
    Align {
        axis: AlignAxis,
        aggregate: AlignAggregate,
    },
}

#[derive(Clone)]
pub(crate) struct CanvasArtworkMenuTarget {
    pub instance: Arc<()>,
    pub revision: Arc<()>,
    pub selection: Arc<[StorageNodeId]>,
}

pub(crate) struct CanvasArtworkNudgeForm {
    pub target: CanvasArtworkMenuTarget,
    pub x: Entity<Editor>,
    pub y: Entity<Editor>,
    pub error: Option<SharedString>,
}

pub(crate) struct CanvasArtworkTransformForm {
    pub operation: GddCanvasArtworkTransform,
    pub revision: Arc<()>,
    pub selection: Vec<StorageNodeId>,
    pub input: Entity<Editor>,
    pub error: Option<SharedString>,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) enum CanvasPathEditingMode {
    #[default]
    Point,
    Segment,
    Both,
}

#[derive(Clone, Copy)]
pub(crate) enum CanvasPathEditingChoice {
    Point,
    Segment,
}

impl CanvasPathEditingMode {
    pub fn points(self) -> bool {
        self != Self::Segment
    }

    pub fn segments(self) -> bool {
        self != Self::Point
    }

    pub fn source_segment_mode(self) -> GddCanvasPathSegmentMode {
        if self.segments() {
            GddCanvasPathSegmentMode::Segment {
                points_enabled: self.points(),
            }
        } else {
            GddCanvasPathSegmentMode::Point
        }
    }

    pub fn click(self, choice: CanvasPathEditingChoice, shift: bool) -> Self {
        use CanvasPathEditingChoice::{Point, Segment};

        if !shift {
            return match choice {
                Point => Self::Point,
                Segment => Self::Segment,
            };
        }
        match (self, choice) {
            (Self::Both, Point) => Self::Segment,
            (Self::Both, Segment) => Self::Point,
            (Self::Point, Segment) | (Self::Segment, Point) => Self::Both,
            _ => self,
        }
    }
}

#[derive(Clone, Copy)]
pub(crate) enum CanvasPathSelectionTarget {
    Point(ManipulatorPointId),
    Segment(SegmentId),
}

pub(crate) struct CanvasPathTool {
    pub drawing_tool: Option<GddCanvasDrawingTool>,
    pub layer_path: Vec<StorageNodeId>,
    pub selected: Vec<ManipulatorPointId>,
    pub selected_segments: Vec<SegmentId>,
    pub selection_mode_error: Option<SharedString>,
    pub pivot: ReferencePoint,
    pub handle_overlay: PathOverlayMode,
    pub selection_press: Option<CanvasPathSelectionPress>,
    pub last_path_point_click: Option<CanvasPathPointClick>,
    pub pending_region: Option<CanvasPathSelectionPress>,
    pub position_form: Option<CanvasPathPositionForm>,
    pub drag: Option<CanvasPathAnchorDrag>,
}

impl CanvasPathTool {
    pub fn select(&mut self, target: CanvasPathSelectionTarget, extend: bool) {
        match target {
            CanvasPathSelectionTarget::Point(point) => {
                if !extend {
                    self.selected_segments.clear();
                }
                apply_path_selection(&mut self.selected, point, extend);
            }
            CanvasPathSelectionTarget::Segment(segment) => {
                if !extend {
                    if self.selected_segments.contains(&segment) {
                        return;
                    }
                    self.selected.clear();
                }
                apply_path_selection(&mut self.selected_segments, segment, extend);
            }
        }
    }

    pub fn idle_selected_point(&self) -> Option<ManipulatorPointId> {
        if self.drag.is_some() || self.selection_press.is_some() {
            return None;
        }
        self.selected_point()
    }

    pub fn selected_point(&self) -> Option<ManipulatorPointId> {
        let [point] = self.selected.as_slice() else {
            return None;
        };
        Some(*point)
    }
}

fn apply_path_selection<T: PartialEq>(selection: &mut Vec<T>, target: T, extend: bool) {
    if !extend {
        selection.clear();
    } else if let Some(index) = selection.iter().position(|selected| *selected == target) {
        selection.remove(index);
        return;
    }
    selection.push(target);
}

pub(crate) struct CanvasPathPositionForm {
    pub point: ManipulatorPointId,
    pub revision: Arc<()>,
    pub x: Entity<Editor>,
    pub y: Entity<Editor>,
    pub error: Option<SharedString>,
}

impl CanvasPathPositionForm {
    pub fn new(
        point: ManipulatorPointId,
        revision: Arc<()>,
        position: DVec2,
        window: &mut Window,
        cx: &mut App,
    ) -> Self {
        let mut input = |value: f64| {
            cx.new(|cx| {
                let mut editor = Editor::single_line(window, cx);
                editor.set_text(value.to_string(), window, cx);
                editor
            })
        };
        Self {
            point,
            revision,
            x: input(position.x),
            y: input(position.y),
            error: None,
        }
    }
}

pub(crate) struct CanvasPathPointClick {
    pub point: ManipulatorPointId,
    pub selected: Vec<ManipulatorPointId>,
    pub pane: gpui::Bounds<gpui::Pixels>,
    pub revision: Arc<()>,
    pub pressed_at: Instant,
}

pub(crate) enum CanvasPathSelectionGesture {
    FlipCorner {
        selected: Vec<ManipulatorPointId>,
        edit: Box<GddCanvasPathHandleEdit>,
    },
    Pick(CanvasPathSelectionTarget),
    Contour {
        points: Vec<ManipulatorPointId>,
        segments: Vec<SegmentId>,
    },
    Box(DVec2),
    Lasso(Vec<DVec2>),
}

impl CanvasPathSelectionGesture {
    pub fn is_click(&self) -> bool {
        matches!(
            self,
            Self::Pick(_) | Self::Contour { .. } | Self::FlipCorner { .. }
        )
    }
}

#[derive(Clone, Copy)]
pub(crate) struct CanvasSelectionMode(SelectionMode);

impl CanvasSelectionMode {
    pub fn new(cx: &App) -> Self {
        use settings::GraphiteSelectionMode;
        let mode = graphite_settings(cx)
            .and_then(|settings| settings.selection_mode)
            .unwrap_or_default();
        Self(match mode {
            GraphiteSelectionMode::Touched => SelectionMode::Touched,
            GraphiteSelectionMode::Enclosed => SelectionMode::Enclosed,
            GraphiteSelectionMode::Directional => SelectionMode::Directional,
        })
    }

    pub fn update(&mut self, start: DVec2, position: DVec2) {
        // Both pinned tools latch the first direction past the threshold, even if the drag reverses.
        if self.0 == SelectionMode::Directional
            && start.distance_squared(position)
                > graphite_editor::consts::DRAG_DIRECTION_MODE_DETERMINATION_THRESHOLD.powi(2)
        {
            self.0 = if position.x < start.x {
                SelectionMode::Touched
            } else {
                SelectionMode::Enclosed
            };
        }
    }

    pub fn resolved(self) -> SelectionMode {
        match self.0 {
            SelectionMode::Directional => SelectionMode::Touched,
            mode => mode,
        }
    }
}

pub(crate) struct CanvasPathSelectionPress {
    pub mode: CanvasSelectionMode,
    pub gesture: CanvasPathSelectionGesture,
    pub pane: gpui::Bounds<gpui::Pixels>,
    pub start: DVec2,
    pub cancelled: bool,
}

impl CanvasPathSelectionPress {
    pub fn update(&mut self, position: DVec2) {
        if self.cancelled || !position.is_finite() {
            self.cancelled = true;
            return;
        }
        self.mode.update(self.start, position);
        match &mut self.gesture {
            CanvasPathSelectionGesture::Pick(_)
            | CanvasPathSelectionGesture::Contour { .. }
            | CanvasPathSelectionGesture::FlipCorner { .. } => {
                self.cancelled =
                    position.distance(self.start) > graphite_editor::consts::DRAG_THRESHOLD;
            }
            CanvasPathSelectionGesture::Box(end) => *end = position,
            CanvasPathSelectionGesture::Lasso(polygon) => {
                extend_lasso(polygon, position);
                self.cancelled = polygon.len() > GDD_CANVAS_PATH_LASSO_LIMIT;
            }
        }
    }

    pub fn region(&self) -> Option<SelectionShape<'_>> {
        if self.cancelled {
            return None;
        }
        match &self.gesture {
            CanvasPathSelectionGesture::Box(end) if self.start.distance(*end) >= 1e-8 => Some(
                SelectionShape::Box(Rect::new(self.start.x, self.start.y, end.x, end.y).abs()),
            ),
            CanvasPathSelectionGesture::Lasso(polygon)
                if polygon
                    .last()
                    .is_some_and(|point| self.start.distance(*point) >= 1e-8) =>
            {
                Some(SelectionShape::Lasso(polygon))
            }
            _ => None,
        }
    }
}

pub(crate) enum CanvasPathTarget {
    Anchor(Arc<GddCanvasPathAnchor>),
    AnchorGroup {
        point: graphite_std::vector::PointId,
        gesture: Box<GddCanvasPathDragGesture>,
        extend_selection: bool,
        added_to_selection: bool,
    },
    DirectHandle(Arc<GddCanvasPathHandle>),
    Transform(Box<GddCanvasPathTransformGesture>),
    Drawing(Box<GddCanvasDrawingGesture>),
    CircleRadius(Box<GddCanvasCircleRadiusGesture>),
    ShapeGizmo(Box<GddCanvasShapeGizmoGesture>),
    GridResize(Box<GddCanvasGridResizeGesture>),
    ShapeEndpoint(Box<GddCanvasShapeEndpointGesture>),
    Handle {
        gesture: Box<GddCanvasPathDragGesture>,
        group_point: Option<ManipulatorPointId>,
        prior_shift_selection: Option<Vec<ManipulatorPointId>>,
    },
    MoveSegments {
        gesture: Box<GddCanvasPathDragGesture>,
        target: CanvasPathSelectionTarget,
        previous: Vec<SegmentId>,
        previous_points: Vec<ManipulatorPointId>,
        moved: bool,
    },
    MoldSegment {
        gesture: Box<GddCanvasPathSegmentGesture>,
        moved: bool,
    },
}

impl CanvasPathTarget {
    pub fn point(&self) -> Option<ManipulatorPointId> {
        match self {
            Self::Anchor(anchor) => Some(ManipulatorPointId::Anchor(anchor.point())),
            Self::AnchorGroup { point, .. } => Some(ManipulatorPointId::Anchor(*point)),
            Self::DirectHandle(handle) => Some(handle.point()),
            Self::Handle {
                gesture,
                group_point,
                ..
            } => group_point.or_else(|| gesture.selected_handle()),
            Self::MoveSegments {
                target: CanvasPathSelectionTarget::Point(point),
                ..
            } => Some(*point),
            Self::MoldSegment { .. }
            | Self::MoveSegments { .. }
            | Self::Transform(_)
            | Self::Drawing(_)
            | Self::CircleRadius(_)
            | Self::ShapeGizmo(_)
            | Self::GridResize(_)
            | Self::ShapeEndpoint(_) => None,
        }
    }

    pub fn is_transform(&self) -> bool {
        matches!(self, Self::Transform(_))
    }

    pub fn is_modal(&self) -> bool {
        matches!(self, Self::Transform(_))
            || matches!(self, Self::Drawing(gesture) if gesture.awaits_confirmation())
    }

    pub fn motion(&self, offset: DVec2, modifiers: gpui::Modifiers) -> CanvasPathMotion {
        CanvasPathMotion {
            offset,
            modifiers: match self {
                Self::AnchorGroup {
                    extend_selection: true,
                    ..
                } => gpui::Modifiers {
                    shift: modifiers.shift,
                    ..Default::default()
                },
                Self::MoveSegments {
                    gesture, target, ..
                } => {
                    let from_selected_handle = matches!(target, CanvasPathSelectionTarget::Point(point)
                        if gesture.selected_handle() == Some(*point));
                    gpui::Modifiers {
                        alt: modifiers.alt && from_selected_handle,
                        control: modifiers.control && from_selected_handle,
                        shift: modifiers.shift,
                        ..Default::default()
                    }
                }
                Self::Anchor(_) | Self::AnchorGroup { .. } => gpui::Modifiers::default(),
                Self::DirectHandle(_)
                | Self::Handle { .. }
                | Self::MoldSegment { .. }
                | Self::Transform(_)
                | Self::Drawing(_)
                | Self::CircleRadius(_)
                | Self::ShapeGizmo(_)
                | Self::GridResize(_)
                | Self::ShapeEndpoint(_) => gpui::Modifiers {
                    alt: modifiers.alt,
                    control: modifiers.control,
                    shift: modifiers.shift,
                    ..Default::default()
                },
            },
        }
    }
}

#[derive(Clone, Copy, PartialEq)]
pub(crate) struct CanvasPathMotion {
    pub offset: DVec2,
    pub modifiers: gpui::Modifiers,
}

impl CanvasPathMotion {
    pub fn pointer_at(self, start: DVec2) -> GddCanvasPathPointer {
        GddCanvasPathPointer {
            position: start + self.offset,
            alt: self.modifiers.alt,
            control: self.modifiers.control,
            shift: self.modifiers.shift,
        }
    }
}

pub(crate) struct CanvasPathPreview {
    pub motion: CanvasPathMotion,
    pub image: Arc<RenderImage>,
    pub anchors: Option<Arc<[(graphite_std::vector::PointId, DVec2)]>>,
    pub handles: Option<Arc<[GddCanvasPathHandleMarker]>>,
    pub segments: Option<Arc<CanvasOverlay>>,
}

pub(crate) struct CanvasPathAnchorDrag {
    pub identity: Arc<()>,
    pub target: CanvasPathTarget,
    pub point_click: Option<CanvasPathPointClick>,
    pub pane: gpui::Bounds<gpui::Pixels>,
    pub start: DVec2,
    pub motion: CanvasPathMotion,
    pub preview: Option<CanvasPathPreview>,
    pub preview_attempted: Option<CanvasPathMotion>,
    pub preview_task: Option<Task<()>>,
    pub preview_error: Option<SharedString>,
    pub gesture_failed: bool,
}

pub(crate) fn paint_canvas_path_anchors(
    anchors: &[(graphite_std::vector::PointId, DVec2)],
    selected: &[ManipulatorPointId],
    offset: DVec2,
    origin: gpui::Point<gpui::Pixels>,
    (outline, active): (gpui::Hsla, gpui::Hsla),
    window: &mut Window,
) {
    use gpui::{Bounds, fill, point, px, size};

    let marker_size = px(graphite_editor::consts::MANIPULATOR_GROUP_MARKER_SIZE as f32);
    for &(anchor, position) in anchors {
        let selected = selected.contains(&ManipulatorPointId::Anchor(anchor));
        let position = if selected {
            position + offset
        } else {
            position
        };
        let position = position.as_vec2();
        if !position.is_finite() {
            continue;
        }
        let center = origin + point(px(position.x), px(position.y));
        window.paint_quad(fill(
            Bounds::centered_at(center, size(marker_size, marker_size)),
            if selected { active } else { outline },
        ));
    }
}

pub(crate) fn paint_canvas_path_handles(
    handles: &[GddCanvasPathHandleMarker],
    selected: &[ManipulatorPointId],
    origin: gpui::Point<gpui::Pixels>,
    (outline, active): (gpui::Hsla, gpui::Hsla),
    window: &mut Window,
) {
    use gpui::{Bounds, PathBuilder, fill, point, px, size};

    if handles.is_empty() {
        return;
    }
    let pixel = |position: DVec2| origin + point(px(position.x as f32), px(position.y as f32));
    let mut guides = PathBuilder::stroke(px(1.));
    let diameter = px(graphite_editor::consts::MANIPULATOR_GROUP_MARKER_SIZE as f32);
    for handle in handles {
        let center = pixel(handle.position);
        guides.move_to(center);
        guides.line_to(pixel(handle.anchor));
        if let Some(anchor) = handle.other_anchor {
            guides.move_to(center);
            guides.line_to(pixel(anchor));
        }
    }
    match guides.build() {
        Ok(path) => window.paint_path(path, outline),
        Err(error) => log::debug!("Unable to draw Graphite Path handle guides: {error:#}"),
    }

    for handle in handles {
        window.paint_quad(
            fill(
                Bounds::centered_at(pixel(handle.position), size(diameter, diameter)),
                if selected.contains(&handle.point) {
                    active
                } else {
                    outline
                },
            )
            .corner_radii(diameter / 2.),
        );
    }
}

pub(crate) fn graphite_settings(cx: &App) -> Option<&settings::GraphiteSettingsContent> {
    cx.try_global::<SettingsStore>()
        .and_then(|store| store.merged_settings().graphite.as_ref())
}

pub(crate) fn brush_tool_enabled(cx: &App) -> bool {
    graphite_settings(cx)
        .and_then(|settings| settings.brush_tool)
        .unwrap_or_default()
}

pub(crate) fn default_brush_style() -> BasicBrushStyle {
    BasicBrushStyle {
        color: Color::BLACK,
        diameter: BRUSH_SIZE_DEFAULT,
        hardness: BRUSH_HARDNESS_DEFAULT,
        flow: BRUSH_FLOW_DEFAULT,
    }
}

#[derive(Clone, Copy)]
pub(crate) struct BrushOptions {
    pub(crate) style: BasicBrushStyle,
    pub(crate) scale_with_viewport: bool,
}

impl BrushOptions {
    pub(crate) fn stroke_style(self, zoom: f64) -> BasicBrushStyle {
        BasicBrushStyle {
            diameter: if self.scale_with_viewport {
                self.style.diameter / zoom
            } else {
                self.style.diameter
            },
            ..self.style
        }
    }
}

pub(crate) struct BrushOptionsForm {
    pub(crate) diameter: Entity<Editor>,
    pub(crate) hardness: Entity<Editor>,
    pub(crate) flow: Entity<Editor>,
    pub(crate) color: Entity<Editor>,
    pub(crate) scale_with_viewport: bool,
    pub(crate) error: Option<SharedString>,
    original_color: Color,
    original_flow: f64,
}

impl BrushOptionsForm {
    pub(crate) fn new(options: BrushOptions, window: &mut Window, cx: &mut App) -> Self {
        let mut edit = |text: String| {
            cx.new(|cx| {
                let mut editor = Editor::single_line(window, cx);
                editor.set_text(text, window, cx);
                editor
            })
        };
        let [red, green, blue, alpha] = options.style.color.to_gamma_srgb_channels();
        Self {
            diameter: edit(options.style.diameter.to_string()),
            hardness: edit(options.style.hardness.to_string()),
            flow: edit(options.style.flow.to_string()),
            color: edit(format!("{red}, {green}, {blue}, {alpha}")),
            scale_with_viewport: options.scale_with_viewport,
            error: None,
            original_color: options.style.color,
            original_flow: options.style.flow,
        }
    }

    pub(crate) fn options(&self, cx: &App) -> Result<BrushOptions, String> {
        let number = |input: &Entity<Editor>| {
            input
                .read(cx)
                .text(cx)
                .trim()
                .parse::<f64>()
                .ok()
                .filter(|value| value.is_finite())
        };
        let diameter = number(&self.diameter)
            .filter(|pixels| *pixels >= 1.)
            .ok_or("Enter a finite diameter of at least 1 px.")?;
        let hardness = number(&self.hardness)
            .filter(|value| (0. ..=100.).contains(value))
            .ok_or("Enter a hardness from 0 to 100%.")?;
        let flow = number(&self.flow)
            .filter(|value| {
                (1. ..=100.).contains(value) || (*value == 0. && self.original_flow == 0.)
            })
            .ok_or("Enter a flow from 1 to 100%.")?;
        let channels = crate::session::parse_color(&self.color.read(cx).text(cx), "Brush color")?;
        let color = if channels == self.original_color.to_gamma_srgb_channels() {
            self.original_color
        } else {
            let [red, green, blue, alpha] = channels;
            Color::from_gamma_srgb_channels(red, green, blue, alpha)
        };
        Ok(BrushOptions {
            style: BasicBrushStyle {
                color,
                diameter,
                hardness,
                flow,
            },
            scale_with_viewport: self.scale_with_viewport,
        })
    }
}

pub(crate) struct BrushSamples {
    pub(crate) stroke: Stroke,
    start: Instant,
    last_pane_point: DVec2,
    last_pressure: Option<f32>,
}

impl BrushSamples {
    pub(crate) fn new(
        pane_point: DVec2,
        stroke_point: DVec2,
        pressure: Option<f32>,
        now: Instant,
    ) -> Self {
        Self {
            stroke: Stroke {
                position: vec![stroke_point],
                pressure: pressure
                    .map_or(Channel::Uniform(1.), |value| Channel::Samples(vec![value])),
                time: Channel::Samples(vec![0.]),
                seed: graphite_core_types::uuid::generate_uuid(),
                ..Stroke::default()
            },
            start: now,
            last_pane_point: pane_point,
            last_pressure: pressure,
        }
    }

    pub(crate) fn push(
        &mut self,
        pane_point: DVec2,
        stroke_point: DVec2,
        pressure: Option<f32>,
        now: Instant,
    ) -> bool {
        // Keep the pinned pointer-distance and pressure-change sampling thresholds.
        let moved = pane_point.distance(self.last_pane_point) >= 1.;
        let pressure_changed = match (self.last_pressure, pressure) {
            (Some(previous), Some(current)) => (current - previous).abs() >= 0.01,
            (previous, current) => previous.is_some() != current.is_some(),
        };
        if pressure == Some(0.) || (!moved && !pressure_changed) {
            return false;
        }
        let pressure = pressure
            .filter(|value| value.is_finite())
            .map(|value| value.clamp(0., 1.));
        if let Channel::Uniform(value) = self.stroke.pressure
            && pressure.is_some()
        {
            self.stroke.pressure = Channel::Samples(vec![value; self.stroke.len()]);
        }
        if let Channel::Samples(values) = &mut self.stroke.pressure {
            values.push(pressure.unwrap_or(1.));
        }
        if let Channel::Samples(times) = &mut self.stroke.time {
            times.push(now.saturating_duration_since(self.start).as_secs_f64());
        }
        self.stroke.position.push(stroke_point);
        self.last_pane_point = pane_point;
        self.last_pressure = pressure;
        true
    }
}

const TRANSFER_CURVE_SAMPLE_COUNT: u32 = 128;

pub(crate) fn transfer_curve_plot(
    points: &[DVec2],
    observed_bounds: std::rc::Rc<std::cell::Cell<Option<gpui::Bounds<gpui::Pixels>>>>,
    capture: impl FnOnce(gpui::Bounds<gpui::Pixels>, &mut Window) + 'static,
    cx: &App,
) -> impl gpui::IntoElement {
    use gpui::{Bounds, PathBuilder, Styled as _, canvas, fill, point, px, size};
    use theme::ActiveTheme as _;

    let curve = graphite_core_types::transfer_curve::TransferCurve::new(points.to_vec());
    let evaluator = curve.evaluator();
    let colors = cx.theme().colors();
    let (background, identity, accent) =
        (colors.editor_background, colors.border, colors.text_accent);

    canvas(
        move |bounds, _, _| observed_bounds.set(Some(transfer_curve_inner_bounds(bounds))),
        move |bounds, (), window, _| {
            let plot = transfer_curve_inner_bounds(bounds);
            capture(plot, window);
            let to_pixel = |position: DVec2| {
                plot.origin
                    + point(
                        plot.size.width * position.x as f32,
                        plot.size.height * (1. - position.y as f32),
                    )
            };
            window.paint_quad(fill(bounds, background));
            let mut reference = PathBuilder::stroke(px(1.));
            reference.move_to(to_pixel(DVec2::ZERO));
            reference.line_to(to_pixel(DVec2::ONE));
            match reference.build() {
                Ok(path) => window.paint_path(path, identity),
                Err(error) => log::debug!("Unable to draw the Graphite curve reference: {error:#}"),
            }
            let curve_point = |x| to_pixel(DVec2::new(x, evaluator.evaluate(x).clamp(0., 1.)));
            let mut path = PathBuilder::stroke(px(2.));
            path.move_to(curve_point(0.));
            for sample in 1..=TRANSFER_CURVE_SAMPLE_COUNT {
                path.line_to(curve_point(
                    f64::from(sample) / f64::from(TRANSFER_CURVE_SAMPLE_COUNT),
                ));
            }
            match path.build() {
                Ok(path) => window.paint_path(path, accent),
                Err(error) => log::debug!("Unable to draw the Graphite transfer curve: {error:#}"),
            }
            for &control in curve.points() {
                if control.is_finite()
                    && control.cmpge(DVec2::ZERO).all()
                    && control.cmple(DVec2::ONE).all()
                {
                    window.paint_quad(fill(
                        Bounds::centered_at(to_pixel(control), size(px(5.), px(5.))),
                        accent,
                    ));
                }
            }
        },
    )
    .size_full()
}

fn transfer_curve_inner_bounds(bounds: gpui::Bounds<gpui::Pixels>) -> gpui::Bounds<gpui::Pixels> {
    use gpui::{Bounds, point, px, size};

    Bounds {
        origin: bounds.origin + point(px(5.), px(5.)),
        size: size(bounds.size.width - px(10.), bounds.size.height - px(10.)),
    }
}

pub(crate) fn remove_transfer_curve_point(
    points: &[DVec2],
    bounds: gpui::Bounds<gpui::Pixels>,
    position: gpui::Point<gpui::Pixels>,
) -> Option<Vec<DVec2>> {
    let (target, size) = transfer_curve_pointer(bounds, position)?;
    let index = nearest_transfer_curve_point(points, target, size)?;
    let mut curve = graphite_core_types::transfer_curve::TransferCurve::from(points.to_vec());
    remove_transfer_curve_point_at(&mut curve, index).then(|| curve.points().to_vec())
}

fn remove_transfer_curve_point_at(
    curve: &mut graphite_core_types::transfer_curve::TransferCurve,
    index: usize,
) -> bool {
    let points = curve.points();
    let Some(&point) = points.get(index) else {
        return false;
    };
    let corner = if points.iter().all(|other| other.x >= point.x) {
        Some(DVec2::ZERO)
    } else if points.iter().all(|other| other.x <= point.x) {
        Some(DVec2::ONE)
    } else {
        None
    };
    match corner {
        Some(corner) if corner != point => curve.move_point(index, corner),
        None if points.len() > 2 => curve.remove_point(index),
        _ => return false,
    }
    true
}

fn transfer_curve_insertion(
    curve: &graphite_core_types::transfer_curve::TransferCurve,
    target: DVec2,
    size: DVec2,
) -> Option<DVec2> {
    if curve.points().len() >= 1024 {
        return None;
    }
    let x = clear_transfer_curve_x(curve.points(), None, target.x)?;
    let samples = f64::from(TRANSFER_CURVE_SAMPLE_COUNT);
    let sample = target.x * samples;
    let lower = sample.floor();
    let upper = (lower + 1.).min(samples);
    let evaluator = curve.evaluator();
    let lower_y = evaluator.evaluate(lower / samples).clamp(0., 1.);
    let upper_y = evaluator.evaluate(upper / samples).clamp(0., 1.);
    let on_curve = lower_y + (upper_y - lower_y) * (sample - lower);
    let y = if (on_curve - target.y).abs() * size.y <= TRANSFER_CURVE_GRAB_RADIUS {
        on_curve
    } else {
        target.y
    };
    Some(DVec2::new(x, y))
}

const TRANSFER_CURVE_GRAB_RADIUS: f64 = 16.;
const TRANSFER_CURVE_MINIMUM_X_GAP: f64 = 1. / 1024.;

fn transfer_curve_pointer(
    bounds: gpui::Bounds<gpui::Pixels>,
    position: gpui::Point<gpui::Pixels>,
) -> Option<(DVec2, DVec2)> {
    let size = DVec2::new(
        f64::from(f32::from(bounds.size.width)),
        f64::from(f32::from(bounds.size.height)),
    );
    if size.min_element() <= 0. {
        return None;
    }
    let pointer = crate::canvas::logical_vector(position - bounds.origin);
    let normalized = (pointer / size).clamp(DVec2::ZERO, DVec2::ONE);
    Some((DVec2::new(normalized.x, 1. - normalized.y), size))
}

fn nearest_transfer_curve_point(
    points: &[DVec2],
    target: DVec2,
    plot_size: DVec2,
) -> Option<usize> {
    points
        .iter()
        .enumerate()
        .map(|(index, point)| (index, ((*point - target) * plot_size).length()))
        .filter(|(_, distance)| *distance < TRANSFER_CURVE_GRAB_RADIUS)
        .min_by(|(_, first), (_, second)| first.total_cmp(second))
        .map(|(index, _)| index)
}

fn clear_transfer_curve_x(points: &[DVec2], moving: Option<usize>, requested: f64) -> Option<f64> {
    let peers = || {
        points
            .iter()
            .enumerate()
            .filter_map(|(index, point)| (Some(index) != moving).then_some(point.x))
    };
    let clear = |candidate: f64| {
        (0. ..=1.).contains(&candidate)
            && peers().all(|x| (x - candidate).abs() >= TRANSFER_CURVE_MINIMUM_X_GAP - 1e-12)
    };
    if clear(requested) {
        Some(requested)
    } else {
        peers()
            .flat_map(|x| {
                [
                    x + TRANSFER_CURVE_MINIMUM_X_GAP,
                    x - TRANSFER_CURVE_MINIMUM_X_GAP,
                ]
            })
            .filter(|candidate| clear(*candidate))
            .min_by(|first, second| {
                (first - requested)
                    .abs()
                    .total_cmp(&(second - requested).abs())
                    .then_with(|| second.total_cmp(first))
            })
    }
}

pub(crate) struct TransferCurveDrag {
    curve: graphite_core_types::transfer_curve::TransferCurve,
    index: usize,
    original: Option<DVec2>,
}

impl TransferCurveDrag {
    pub(crate) fn start(
        points: &[DVec2],
        bounds: gpui::Bounds<gpui::Pixels>,
        position: gpui::Point<gpui::Pixels>,
    ) -> Option<Self> {
        let (target, size) = transfer_curve_pointer(bounds, position)?;
        let mut curve = graphite_core_types::transfer_curve::TransferCurve::from(points.to_vec());
        let (index, original) =
            if let Some(index) = nearest_transfer_curve_point(points, target, size) {
                (index, points.get(index).copied())
            } else {
                let insertion = transfer_curve_insertion(&curve, target, size)?;
                (curve.insert_point(insertion), None)
            };
        Some(Self {
            curve,
            index,
            original,
        })
    }

    pub(crate) fn update(
        &mut self,
        bounds: gpui::Bounds<gpui::Pixels>,
        position: gpui::Point<gpui::Pixels>,
    ) -> bool {
        let Some((target, _)) = transfer_curve_pointer(bounds, position) else {
            return false;
        };
        let Some(x) = clear_transfer_curve_x(self.curve.points(), Some(self.index), target.x)
        else {
            return false;
        };
        let point = DVec2::new(x, target.y);
        if self.curve.points().get(self.index) == Some(&point) {
            return false;
        }
        self.curve.move_point(self.index, point);
        true
    }

    pub(crate) fn points(&self) -> &[DVec2] {
        self.curve.points()
    }

    pub(crate) fn existing_point(&self) -> Option<(usize, DVec2)> {
        self.original.map(|point| (self.index, point))
    }

    pub(crate) fn finish(mut self, remove_clicked_point: bool) -> Option<Vec<DVec2>> {
        if remove_clicked_point && self.original.is_some() {
            return remove_transfer_curve_point_at(&mut self.curve, self.index)
                .then(|| self.points().to_vec());
        }
        (self.points().get(self.index) != self.original.as_ref()).then(|| self.points().to_vec())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::Duration;

    #[test]
    fn at_r16_1_brush_samples_follow_pinned_distance_pressure_and_time() {
        let begin = Instant::now();
        let position = DVec2::new(20., 30.);
        let to_stroke = |point| (point - position) * 2.;
        let mut samples = BrushSamples::new(position, to_stroke(position), None, begin);

        assert!(matches!(samples.stroke.pressure, Channel::Uniform(pressure) if pressure == 1.));
        let small_move = position + DVec2::new(0.75, 0.);
        assert!(!samples.push(
            small_move,
            to_stroke(small_move),
            None,
            begin + Duration::from_millis(10)
        ));
        let one_pixel = position + DVec2::X;
        assert!(samples.push(
            one_pixel,
            to_stroke(one_pixel),
            None,
            begin + Duration::from_millis(16)
        ));
        assert!(samples.push(
            one_pixel,
            to_stroke(one_pixel),
            Some(0.4),
            begin + Duration::from_millis(24)
        ));
        assert!(!samples.push(
            one_pixel,
            to_stroke(one_pixel),
            Some(0.405),
            begin + Duration::from_millis(31)
        ));
        assert!(samples.push(
            one_pixel,
            to_stroke(one_pixel),
            Some(0.415),
            begin + Duration::from_millis(40)
        ));
        let distant = position + DVec2::new(9., 5.);
        assert!(!samples.push(
            distant,
            to_stroke(distant),
            Some(0.),
            begin + Duration::from_millis(48)
        ));
        assert!(samples.push(
            distant,
            to_stroke(distant),
            Some(0.7),
            begin + Duration::from_millis(56)
        ));
        assert_eq!(
            samples.stroke.position,
            [
                DVec2::ZERO,
                to_stroke(one_pixel),
                to_stroke(one_pixel),
                to_stroke(one_pixel),
                to_stroke(distant)
            ]
        );
        assert!(
            matches!(&samples.stroke.pressure, Channel::Samples(values) if values == &[1., 1., 0.4, 0.415, 0.7])
        );
        assert!(
            matches!(&samples.stroke.time, Channel::Samples(times) if times == &[0., 0.016, 0.024, 0.040, 0.056])
        );
        assert_eq!(samples.stroke.tilt, Stroke::default().tilt);
        assert_eq!(samples.stroke.twist, Stroke::default().twist);
    }
}
