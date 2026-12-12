use crate::NativeOutputReader;
use crate::output_view::{NativeOutputKey, native_preview_status};
use gpui::{
    Bounds, FocusHandle, KeyDownEvent, MouseButton, MouseDownEvent, MouseMoveEvent, MouseUpEvent,
    PathBuilder, Pixels, Point, Role, Task, canvas, fill, point, rgb, size,
};
use sim_media::{NativeFile3DFormat, SceneGeometry};
use sim_runtime::{ExecutionOutput, OutputMediaKind};
use sim_types::CancellationToken;
use std::{path::Path, sync::Arc};
use ui::{Button, ButtonCommon, ButtonSize, prelude::*};

pub(super) fn format(output: &ExecutionOutput) -> Option<NativeFile3DFormat> {
    if output.media_kind != OutputMediaKind::ThreeD {
        return None;
    }
    let extension = Path::new(&output.name).extension()?.to_str()?;
    use NativeFile3DFormat::*;
    [Obj, Glb, Ply, Splat, Ksplat, Spz]
        .into_iter()
        .find(|kind| kind.extension().eq_ignore_ascii_case(extension))
}

struct Drawing {
    edges: Vec<[[f32; 3]; 2]>,
    points: Vec<([f32; 3], [u8; 3])>,
    count: usize,
    sampled: bool,
}

impl Drawing {
    fn prepare(scene: &SceneGeometry) -> Self {
        // Center in f64 so opposite finite f32 extremes do not overflow the projection.
        let mut low = [f64::INFINITY; 3];
        let mut high = [f64::NEG_INFINITY; 3];
        for vertex in scene.vertices() {
            for ((min, max), coordinate) in low.iter_mut().zip(&mut high).zip(vertex) {
                *min = min.min(f64::from(*coordinate));
                *max = max.max(f64::from(*coordinate));
            }
        }
        let extent = low
            .iter()
            .zip(high)
            .map(|(min, max)| max - min)
            .fold(0., f64::max)
            .max(f64::MIN_POSITIVE);
        let normalize = |vertex: &[f32; 3]| {
            std::array::from_fn(|axis| {
                ((f64::from(vertex[axis]) - (low[axis] + high[axis]) * 0.5) / extent) as f32
            })
        };
        let count = scene.vertices().len();
        let mut edges = Vec::new();
        let mut points = Vec::new();
        let sampled = if scene.edges().is_empty() {
            let step = count.div_ceil(16_384).max(1);
            for (index, position) in scene.vertices().iter().enumerate().step_by(step) {
                let color = scene
                    .colors()
                    .get(index)
                    .copied()
                    .unwrap_or([112, 176, 255]);
                points.push((normalize(position), color));
            }
            step > 1
        } else {
            let step = scene.edges().len().div_ceil(12_288);
            for edge in scene.edges().iter().step_by(step) {
                // SceneGeometry validates both endpoints before exposing immutable edges.
                edges.push(edge.map(|index| normalize(&scene.vertices()[index])));
            }
            step > 1
        };
        Self {
            edges,
            points,
            count,
            sampled,
        }
    }

    fn paint(&self, bounds: Bounds<Pixels>, orbit: Orbit, window: &mut Window) {
        let (yaw_sin, yaw_cos) = orbit.yaw.sin_cos();
        let (pitch_sin, pitch_cos) = orbit.pitch.sin_cos();
        let scale = bounds.size.width.min(bounds.size.height) * 0.7 * orbit.zoom;
        let project = |[x, y, z]: [f32; 3]| {
            let depth = z * yaw_cos - x * yaw_sin;
            (
                bounds.center()
                    + point(
                        scale * (x * yaw_cos + z * yaw_sin),
                        scale * (depth * pitch_sin - y * pitch_cos),
                    ),
                depth * pitch_cos + y * pitch_sin,
            )
        };
        for lines in self.edges.chunks(512) {
            let mut path = PathBuilder::stroke(px(1.4));
            for [start, end] in lines {
                path.move_to(project(*start).0);
                path.line_to(project(*end).0);
            }
            match path.build() {
                Ok(path) => window.paint_path(path, rgb(0x78baff)),
                Err(error) => log::warn!("Failed to paint 3D edges: {error:?}"),
            }
        }
        let mut points = self
            .points
            .iter()
            .map(|(vertex, color)| (project(*vertex), *color))
            .collect::<Vec<_>>();
        points.sort_unstable_by(|a, b| a.0.1.total_cmp(&b.0.1));
        let radius = px(if points.len() < 128 { 4. } else { 1.5 });
        for ((position, _), [r, g, b]) in points {
            let bounds = Bounds::new(
                position - point(radius, radius),
                size(radius * 2., radius * 2.),
            );
            window.paint_quad(
                fill(bounds, rgb(u32::from_be_bytes([0, r, g, b]))).corner_radii(radius),
            );
        }
    }
}

#[derive(Clone, Copy)]
struct Orbit {
    yaw: f32,
    pitch: f32,
    zoom: f32,
}

impl Default for Orbit {
    fn default() -> Self {
        Self {
            yaw: 0.65,
            pitch: 0.4,
            zoom: 1.,
        }
    }
}

pub(super) struct SceneView {
    key: NativeOutputKey,
    format: NativeFile3DFormat,
    focus: FocusHandle,
    cancellation: CancellationToken,
    _task: Task<()>,
    drawing: Option<Result<Arc<Drawing>, SharedString>>,
    orbit: Orbit,
    drag: Option<Point<Pixels>>,
}

impl Drop for SceneView {
    fn drop(&mut self) {
        self.cancellation.cancel();
    }
}

impl SceneView {
    pub(super) fn matches(&self, key: &NativeOutputKey, format: NativeFile3DFormat) -> bool {
        self.key == *key && self.format == format
    }

    pub(super) fn load(
        key: NativeOutputKey,
        format: NativeFile3DFormat,
        reader: Arc<dyn NativeOutputReader>,
        focus: FocusHandle,
        cx: &mut Context<Self>,
    ) -> Self {
        let cancellation = CancellationToken::default();
        let task = cx.background_spawn({
            let key = key.clone();
            let cancellation = cancellation.clone();
            async move {
                let bytes = key.read(reader.as_ref(), &cancellation)?;
                let scene = SceneGeometry::decode(&bytes, format, &cancellation)
                    .map_err(|error| SharedString::from(error.to_string()))?;
                Ok(Arc::new(Drawing::prepare(&scene)))
            }
        });
        let task = cx.spawn(async move |this, cx| {
            let result = task.await;
            if let Err(error) = this.update(cx, |this, cx| {
                this.drawing = Some(result);
                cx.notify();
            }) {
                log::debug!("Scene viewer closed while loading: {error}");
            }
        });
        Self {
            key,
            format,
            focus,
            cancellation,
            _task: task,
            drawing: None,
            orbit: Orbit::default(),
            drag: None,
        }
    }

    fn adjust(&mut self, key: &str, cx: &mut Context<Self>) -> bool {
        match key {
            "0" => self.orbit = Orbit::default(),
            "+" | "=" => self.orbit.zoom = (self.orbit.zoom * 2.).min(16.),
            "-" => self.orbit.zoom = (self.orbit.zoom / 2.).max(0.125),
            "left" => self.orbit.yaw -= 0.2,
            "right" => self.orbit.yaw += 0.2,
            "up" => self.orbit.pitch += 0.2,
            "down" => self.orbit.pitch -= 0.2,
            _ => return false,
        }
        cx.notify();
        true
    }
}

impl Render for SceneView {
    fn render(&mut self, _window: &mut Window, cx: &mut Context<Self>) -> impl IntoElement {
        let status = |message: SharedString| {
            div()
                .track_focus(&self.focus)
                .size_full()
                .child(native_preview_status(message))
                .into_any_element()
        };
        let drawing = match &self.drawing {
            None => return status("Loading 3D geometry…".into()),
            Some(Err(message)) => return status(message.clone()),
            Some(Ok(drawing)) => drawing.clone(),
        };
        let button =
            |id: &'static str, title: &'static str, label: &'static str, key: &'static str| {
                Button::new(id, title)
                    .aria_label(label)
                    .size(ButtonSize::Compact)
                    .on_click(cx.listener(move |this, _, window, cx| {
                        window.focus(&this.focus, cx);
                        this.adjust(key, cx);
                    }))
            };
        let orbit = self.orbit;
        let zoom = orbit.zoom * 100.;
        let kind = if drawing.edges.is_empty() {
            "points"
        } else {
            "wireframe"
        };
        let detail = if drawing.sampled { " · sampled" } else { "" };
        let description = format!(
            "{} · {} vertices · {kind}{detail}",
            self.format.extension().to_ascii_uppercase(),
            drawing.count
        );
        let label = format!(
            "{description}, {zoom:.0}% zoom, yaw {:.0}°, pitch {:.0}°. Drag or use arrow keys to rotate.",
            orbit.yaw.to_degrees(),
            orbit.pitch.to_degrees()
        );
        let toolbar = h_flex()
            .w_full()
            .flex_wrap()
            .gap_1()
            .px_2()
            .py_1()
            .child(button("scene-fit", "Reset", "Reset 3D view (0)", "0"))
            .child(button("scene-out", "−", "Zoom out (-)", "-"))
            .child(Label::new(format!("{zoom:.0}%")).size(LabelSize::Small))
            .child(button("scene-in", "+", "Zoom in (+)", "+"))
            .child(Label::new(description).size(LabelSize::Small))
            .child(
                Label::new("Drag or use arrow keys to rotate")
                    .size(LabelSize::Small)
                    .color(Color::Muted),
            );
        let viewport = div()
            .id("scene-geometry")
            .role(Role::Image)
            .aria_label(label)
            .debug_selector(move || format!("SIM-SCENE-{zoom:.0}-{:.0}", orbit.yaw.to_degrees()))
            .bg(rgb(0x161c26))
            .w_full()
            .flex_1()
            .min_h_0()
            .overflow_hidden()
            .on_mouse_down(
                MouseButton::Left,
                cx.listener(|this, event: &MouseDownEvent, window, cx| {
                    window.focus(&this.focus, cx);
                    this.drag = Some(event.position);
                }),
            )
            .on_mouse_move(cx.listener(|this, event: &MouseMoveEvent, _, cx| {
                if event.pressed_button == Some(MouseButton::Left)
                    && let Some(start) = this.drag
                {
                    let delta = event.position - start;
                    this.drag = Some(event.position);
                    this.orbit.yaw += f32::from(delta.x) * 0.01;
                    this.orbit.pitch += f32::from(delta.y) * 0.01;
                    cx.notify();
                }
            }))
            .on_mouse_up(
                MouseButton::Left,
                cx.listener(|this, _: &MouseUpEvent, _, _| this.drag = None),
            )
            .on_mouse_up_out(
                MouseButton::Left,
                cx.listener(|this, _: &MouseUpEvent, _, _| this.drag = None),
            )
            .child(
                canvas(
                    |_, _, _| (),
                    move |bounds, _, window, _| drawing.paint(bounds, orbit, window),
                )
                .size_full(),
            );
        v_flex()
            .id("sim-scene-viewer")
            .track_focus(&self.focus)
            .size_full()
            .on_key_down(cx.listener(|this, event: &KeyDownEvent, _, cx| {
                let modifiers = event.keystroke.modifiers;
                if !modifiers.alt
                    && !modifiers.control
                    && !modifiers.platform
                    && this.adjust(event.keystroke.key.as_str(), cx)
                {
                    cx.stop_propagation();
                }
            }))
            .child(toolbar)
            .child(viewport)
            .into_any_element()
    }
}
