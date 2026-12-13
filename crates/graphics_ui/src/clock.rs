use editor::Editor;
use gpui::{AppContext as _, Context, Entity, Render, Task, Window};
use graphics_core::formats::gdd::{
    GddArchiveError, GddGraphNode, GddNumericGraphEvaluator, InspectedGddV1,
};
use std::sync::Arc;
use ui::{Button, Color, Label, prelude::*};

use std::time::{Duration, Instant};

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) enum AnimationMode {
    #[default]
    Elapsed,
    Frames,
}

#[derive(Clone, Copy, Debug, Default)]
enum Playback {
    #[default]
    Stopped,
    Playing(Instant),
    Paused,
}

#[derive(Clone, Copy, Debug)]
pub(crate) struct AnimationClock {
    playback: Playback,
    elapsed: Duration,
    mode: AnimationMode,
    frame: f64,
    frames_per_second: f64,
}

impl Default for AnimationClock {
    fn default() -> Self {
        Self {
            playback: Playback::Stopped,
            elapsed: Duration::ZERO,
            mode: AnimationMode::Elapsed,
            frame: 0.,
            // The pinned CLI supplies 30 FPS. The editor leaves the private FPS field at zero.
            frames_per_second: 30.,
        }
    }
}

impl AnimationClock {
    pub(crate) fn frame(self) -> f64 {
        self.frame
    }

    pub(crate) fn frames_per_second(self) -> f64 {
        self.frames_per_second
    }

    pub(crate) fn mode(self) -> AnimationMode {
        self.mode
    }

    pub(crate) fn is_playing(self) -> bool {
        matches!(self.playback, Playback::Playing(_))
    }

    pub(crate) fn play(&mut self, now: Instant) {
        if !self.is_playing() {
            self.playback = Playback::Playing(now);
        }
    }

    pub(crate) fn pause(&mut self, now: Instant) {
        if let Playback::Playing(start) = self.playback {
            self.elapsed = self
                .elapsed
                .saturating_add(now.saturating_duration_since(start));
            self.playback = Playback::Paused;
        }
    }

    pub(crate) fn restart(&mut self, now: Instant) {
        self.elapsed = Duration::ZERO;
        self.frame = 0.;
        self.playback = if self.is_playing() {
            Playback::Playing(now)
        } else {
            Playback::Stopped
        };
    }

    pub(crate) fn seek(
        &mut self,
        mode: AnimationMode,
        frame: f64,
        frames_per_second: f64,
    ) -> Result<(), &'static str> {
        if !frames_per_second.is_finite() || frames_per_second <= 0. {
            return Err("Enter a positive, finite frame rate.");
        }
        if !frame.is_finite() || frame < 0. || frame >= (1_u64 << 53) as f64 {
            return Err("Enter a nonnegative frame index that can advance by one.");
        }
        let candidate = Self {
            mode,
            frame,
            frames_per_second,
            ..*self
        };
        candidate.frame_time()?;
        candidate.interval()?;
        *self = candidate;
        Ok(())
    }

    pub(crate) fn interval(self) -> Result<Duration, &'static str> {
        let interval = Duration::try_from_secs_f64(1. / self.frames_per_second)
            .map_err(|_| "The frame interval is too long.")?;
        if interval.is_zero() {
            return Err("The frame interval is below one nanosecond.");
        }
        if u64::try_from(interval.as_nanos()).is_err() {
            return Err("The frame interval is outside the scheduler range.");
        }
        Ok(interval)
    }

    pub(crate) fn advance(&mut self) -> Result<(), &'static str> {
        if self.is_playing() {
            self.seek(self.mode, self.frame + 1., self.frames_per_second)?;
        }
        Ok(())
    }

    fn frame_time(self) -> Result<Duration, &'static str> {
        // Preserve fractional seconds as the source exporter does. The editor truncates them.
        let time = Duration::try_from_secs_f64(self.frame / self.frames_per_second)
            .map_err(|_| "The frame is outside the supported animation duration.")?;
        if self.frame > 0. && time.is_zero() {
            return Err("The frame time is below one nanosecond.");
        }
        Ok(time)
    }

    pub(crate) fn time(self, now: Instant) -> Result<Duration, &'static str> {
        if self.mode == AnimationMode::Frames {
            return self.frame_time();
        }
        Ok(match self.playback {
            Playback::Playing(start) => self
                .elapsed
                .saturating_add(now.saturating_duration_since(start)),
            Playback::Stopped | Playback::Paused => self.elapsed,
        })
    }
}

pub(crate) struct AnimationPreview {
    archive: Arc<InspectedGddV1>,
    node: GddGraphNode,
    evaluator: Option<Arc<GddNumericGraphEvaluator>>,
    clock: AnimationClock,
    rate: Entity<Editor>,
    seek_frame: Entity<Editor>,
    task: Option<Task<()>>,
    sample: Option<String>,
    error: Option<String>,
}

#[derive(Clone, Copy)]
enum Control {
    TogglePlayback,
    Restart,
    SetFrame,
    Elapsed,
}

impl AnimationPreview {
    pub(crate) fn new(
        archive: Arc<InspectedGddV1>,
        node: GddGraphNode,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) -> Self {
        let clock = AnimationClock::default();
        let mut input = |value: f64| {
            cx.new(|cx| {
                let mut editor = Editor::single_line(window, cx);
                editor.set_text(value.to_string(), window, cx);
                editor
            })
        };
        Self {
            archive,
            node,
            evaluator: None,
            clock,
            rate: input(clock.frames_per_second()),
            seek_frame: input(clock.frame()),
            task: None,
            sample: None,
            error: None,
        }
    }

    fn apply(&mut self, control: Control, cx: &mut Context<Self>) {
        let now = cx.background_executor().now();
        let mut clock = self.clock;
        let result = (|| {
            if matches!(control, Control::TogglePlayback) && clock.is_playing() {
                clock.pause(now);
                return Ok(());
            }
            let rate = self
                .rate
                .read(cx)
                .text(cx)
                .trim()
                .parse()
                .map_err(|_| "Enter a numeric frame rate.")?;
            let mut frame = clock.frame();
            let mut mode = clock.mode();
            match control {
                Control::TogglePlayback => clock.play(now),
                Control::Restart => {
                    clock.restart(now);
                    frame = 0.;
                }
                Control::SetFrame => {
                    frame = self
                        .seek_frame
                        .read(cx)
                        .text(cx)
                        .trim()
                        .parse()
                        .map_err(|_| "Enter a numeric frame index.")?;
                    mode = AnimationMode::Frames;
                }
                Control::Elapsed => mode = AnimationMode::Elapsed,
            }
            clock.seek(mode, frame, rate)
        })();
        self.task = None;
        self.error = None;
        self.sample = None;
        if let Err(message) = result {
            self.fail(message.to_owned(), cx);
            return;
        }
        self.clock = clock;
        self.evaluate(cx);
    }

    fn fail(&mut self, message: String, cx: &mut Context<Self>) {
        self.clock.pause(cx.background_executor().now());
        self.error = Some(message);
        self.sample = None;
        cx.notify();
    }

    fn evaluate(&mut self, cx: &mut Context<Self>) {
        let executor = cx.background_executor().clone();
        let now = executor.now();
        let time = match self.clock.time(now) {
            Ok(time) => time,
            Err(message) => return self.fail(message.to_owned(), cx),
        };
        let interval = match self.clock.interval() {
            Ok(interval) if now.checked_add(interval).is_some() => interval,
            _ => {
                return self.fail(
                    "The frame interval is outside the scheduler range.".into(),
                    cx,
                );
            }
        };
        let cached = self.evaluator.clone();
        let archive = self.archive.clone();
        let node = self.node.clone();
        let evaluation = cx.background_spawn(async move {
            futures::executor::block_on(async {
                let evaluator = match cached {
                    Some(evaluator) => evaluator,
                    None => Arc::new(archive.prepare_graph_numeric_output(&node).await?),
                };
                let value = evaluator.evaluate_at(time).await?;
                Ok::<_, GddArchiveError>((evaluator, value))
            })
        });
        self.task = Some(cx.spawn(async move |this, cx| {
            let result = evaluation.await;
            let playing = this.update(cx, |this, cx| {
                match result {
                    Ok((evaluator, value)) => {
                        this.evaluator = Some(evaluator);
                        this.sample = Some(format!(
                            "Frame {}  ·  {:.6} s  ·  {}",
                            this.clock.frame(),
                            time.as_secs_f64(),
                            value
                        ));
                        cx.notify();
                    }
                    Err(error) => this.fail(error.to_string(), cx),
                }
                this.clock.is_playing()
            });
            match playing {
                Ok(true) => {}
                Ok(false) => return,
                Err(error) => {
                    log::debug!("Animation preview closed: {error:#}");
                    return;
                }
            }
            // Only schedule the next sample once the current graph has completed.
            let delay = interval.saturating_sub(executor.now().saturating_duration_since(now));
            executor.timer(delay.max(Duration::from_millis(1))).await;
            if let Err(error) = this.update(cx, |this, cx| {
                if let Err(message) = this.clock.advance() {
                    this.fail(message.to_owned(), cx);
                    return;
                }
                this.evaluate(cx);
            }) {
                log::debug!("Animation preview closed: {error:#}");
            }
        }));
        cx.notify();
    }
}

impl Render for AnimationPreview {
    fn render(&mut self, _window: &mut Window, cx: &mut Context<Self>) -> impl IntoElement {
        let play = if self.clock.is_playing() {
            "Pause"
        } else {
            "Play"
        };
        let button = |id: &'static str, label: &'static str, control| {
            div().debug_selector(move || id.into()).child(
                Button::new(id, label)
                    .on_click(cx.listener(move |this, _, _, cx| this.apply(control, cx))),
            )
        };
        let mode = match self.clock.mode() {
            AnimationMode::Elapsed => "Elapsed time",
            AnimationMode::Frames => "Frame time",
        };
        v_flex()
            .gap_1()
            .child(Label::new(format!(
                "{mode} · {} FPS",
                self.clock.frames_per_second()
            )))
            .child(
                h_flex()
                    .flex_wrap()
                    .gap_1()
                    .child(button("GRAPHITE-CLOCK-PLAY", play, Control::TogglePlayback))
                    .child(button(
                        "GRAPHITE-CLOCK-RESTART",
                        "Restart",
                        Control::Restart,
                    ))
                    .child(button(
                        "GRAPHITE-CLOCK-ELAPSED",
                        "Use Elapsed",
                        Control::Elapsed,
                    )),
            )
            .child(Label::new("Frames per second"))
            .child(
                div()
                    .id("graphite-animation-rate")
                    .aria_label("Frames per second")
                    .child(self.rate.clone()),
            )
            .child(Label::new("Frame index"))
            .child(
                div()
                    .id("graphite-animation-seek")
                    .aria_label("Frame index")
                    .child(self.seek_frame.clone()),
            )
            .child(button(
                "GRAPHITE-CLOCK-SEEK",
                "Set Frame",
                Control::SetFrame,
            ))
            .when_some(self.sample.clone(), |panel, sample| {
                panel.child(Label::new(sample))
            })
            .when_some(self.error.clone(), |panel, error| {
                panel.child(Label::new(error).color(Color::Error))
            })
    }
}

#[cfg(test)]
impl AnimationPreview {
    pub(crate) fn test_inputs(&self) -> (Entity<Editor>, Entity<Editor>) {
        (self.rate.clone(), self.seek_frame.clone())
    }

    pub(crate) fn test_result(&self) -> Result<Option<String>, String> {
        if let Some(error) = &self.error {
            return Err(error.clone());
        }
        Ok(self.sample.clone())
    }
}
