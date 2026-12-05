use std::time::Instant;

use editor::Editor;
use gpui::{App, AppContext as _, Entity, SharedString, Window};
use graphics_core::evaluate::BasicBrushStyle;
use graphite_core_types::Color;
use graphite_editor::consts::{BRUSH_FLOW_DEFAULT, BRUSH_HARDNESS_DEFAULT, BRUSH_SIZE_DEFAULT};
use graphite_graph_craft::document::value::DVec2;
use graphite_std::brush::{Channel, Stroke};
use settings::SettingsStore;

pub(crate) fn brush_tool_enabled(cx: &App) -> bool {
    cx.try_global::<SettingsStore>()
        .and_then(|store| store.merged_settings().graphite.as_ref())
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
pub(crate) struct BrushDiameter {
    pub(crate) pixels: f64,
    pub(crate) scale_with_viewport: bool,
}

impl BrushDiameter {
    pub(crate) fn apply(self, style: BasicBrushStyle, zoom: f64) -> BasicBrushStyle {
        BasicBrushStyle {
            diameter: if self.scale_with_viewport {
                self.pixels / zoom
            } else {
                self.pixels
            },
            ..style
        }
    }
}

pub(crate) struct BrushDiameterForm {
    pub(crate) input: Entity<Editor>,
    pub(crate) scale_with_viewport: bool,
    pub(crate) error: Option<SharedString>,
}

impl BrushDiameterForm {
    pub(crate) fn new(diameter: BrushDiameter, window: &mut Window, cx: &mut App) -> Self {
        let input = cx.new(|cx| {
            let mut editor = Editor::single_line(window, cx);
            editor.set_text(diameter.pixels.to_string(), window, cx);
            editor
        });
        Self {
            input,
            scale_with_viewport: diameter.scale_with_viewport,
            error: None,
        }
    }

    pub(crate) fn diameter(&self, cx: &App) -> Option<BrushDiameter> {
        let pixels = self
            .input
            .read(cx)
            .text(cx)
            .trim()
            .parse::<f64>()
            .ok()
            .filter(|pixels| pixels.is_finite() && *pixels >= 1.)?;
        Some(BrushDiameter {
            pixels,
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
