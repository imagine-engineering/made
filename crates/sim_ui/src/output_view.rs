use crate::execution_surfaces::short_attempt_label;
use crate::three_d_content;
use crate::{
    ExecutionOutputReferenceAction, ExecutionUiModel, ExecutionUiModelError,
    NativeImageImportBinding, NativeOutputReader, native_asset_services,
};
use anyhow::{Context as _, anyhow, ensure};
use gpui::{
    AnyElement, App, AppContext as _, Context, Entity, FocusHandle, Image, ImageFormat,
    ImageSource, IntoElement, KeyDownEvent, ObjectFit, Pixels, Render, RenderOnce, Role,
    SharedString, Size, StyledImage, Subscription, Task, Window, WindowBounds, WindowOptions, img,
    size,
};
use sim_media::{PngDisplayChannel, PngLimits, decode_png, prepare_png_for_display};
use sim_runtime::{
    AttemptId, AttemptPresentation, AttemptState, ExecutionDataSource, ExecutionFailure,
    ExecutionOutput, ExecutionOutputAvailability, ExecutionPreview, ExecutionSnapshot,
    ExecutionSnapshotStatus, OperationEligibility, OutputMediaKind,
};
use sim_types::CancellationToken;
use std::{
    collections::HashSet,
    path::{Path, PathBuf},
    sync::Arc,
};
use ui::{Button, ButtonCommon, ButtonSize, Disableable, prelude::*};
use uuid::Uuid;

#[derive(Clone, Debug, Eq, PartialEq)]
pub enum OutputViewAction {
    SelectAttempt(AttemptId),
    CancelAttempt(AttemptId),
    InterruptAttempt(AttemptId),
    SelectOutput(Uuid),
    ToggleErrorDetails(AttemptId),
    CopyError(AttemptId),
    NavigateToError(AttemptId),
    CopyReference { output_id: Uuid, reference: String },
    ViewReference { output_id: Uuid, reference: String },
    DownloadReference { output_id: Uuid, reference: String },
    RecoverOutput(Uuid),
    RemoveOutput(Uuid),
}

pub type OutputViewActionHandler = Arc<dyn Fn(OutputViewAction, &mut Window, &mut App) + 'static>;

#[derive(IntoElement)]
pub struct OutputView {
    snapshot: ExecutionSnapshot,
    selected_attempt_id: Option<AttemptId>,
    selected_output_id: Option<Uuid>,
    expanded_error_attempts: HashSet<AttemptId>,
    reference_actions_available: bool,
    output_operations_available: bool,
    runtime_controls_available: bool,
    show_progress: bool,
    selected_view_focus_handle: Option<FocusHandle>,
    on_action: OutputViewActionHandler,
}

impl OutputView {
    pub fn new(
        snapshot: ExecutionSnapshot,
        selected_attempt_id: Option<AttemptId>,
        selected_output_id: Option<Uuid>,
        on_action: OutputViewActionHandler,
    ) -> Self {
        Self {
            snapshot,
            selected_attempt_id,
            selected_output_id,
            expanded_error_attempts: HashSet::new(),
            reference_actions_available: false,
            output_operations_available: false,
            runtime_controls_available: false,
            show_progress: true,
            selected_view_focus_handle: None,
            on_action,
        }
    }

    pub fn with_capabilities(
        mut self,
        reference_actions_available: bool,
        output_operations_available: bool,
    ) -> Self {
        self.reference_actions_available = reference_actions_available;
        self.output_operations_available = output_operations_available;
        self
    }

    pub fn with_expanded_error_attempts(
        mut self,
        expanded_error_attempts: impl IntoIterator<Item = AttemptId>,
    ) -> Self {
        self.expanded_error_attempts = expanded_error_attempts.into_iter().collect();
        self
    }

    pub fn with_show_progress(mut self, show_progress: bool) -> Self {
        self.show_progress = show_progress;
        self
    }

    pub fn with_runtime_controls_available(mut self, available: bool) -> Self {
        self.runtime_controls_available = available;
        self
    }

    pub fn with_selected_view_focus_handle(mut self, focus_handle: FocusHandle) -> Self {
        self.selected_view_focus_handle = Some(focus_handle);
        self
    }
}

impl RenderOnce for OutputView {
    fn render(self, window: &mut Window, cx: &mut App) -> impl IntoElement {
        let attempt_index = self.selected_attempt_id.and_then(|attempt_id| {
            self.snapshot.attempts.iter().position(|attempt| {
                attempt.attempt_id == attempt_id && attempt.profile_id == self.snapshot.profile_id
            })
        });
        let profile_label = self
            .snapshot
            .profile_id
            .0
            .to_string()
            .chars()
            .take(8)
            .collect::<String>();
        let runtime_controls_available =
            self.runtime_controls_available && snapshot_can_show_content(&self.snapshot.status);
        let active_attempts = self
            .snapshot
            .attempts
            .iter()
            .filter(|attempt| !attempt.state.is_terminal())
            .collect::<Vec<_>>();
        let active_attempts_element = (!active_attempts.is_empty()).then(|| {
            render_active_attempts(
                &active_attempts,
                self.selected_attempt_id,
                runtime_controls_available,
                self.on_action.clone(),
                cx,
            )
        });
        let attempt = self
            .snapshot
            .attempts
            .into_iter()
            .enumerate()
            .find_map(|(index, attempt)| (Some(index) == attempt_index).then_some(attempt));

        v_flex()
            .id("sim-execution-output")
            .size_full()
            .min_h_0()
            .bg(cx.theme().colors().panel_background)
            .child(
                h_flex()
                    .w_full()
                    .px_2()
                    .py_1()
                    .gap_2()
                    .border_b_1()
                    .border_color(cx.theme().colors().border)
                    .child(div().text_ui_sm(cx).child(format!(
                        "{} execution output · profile {profile_label}",
                        source_name(self.snapshot.source)
                    )))
                    .when_some(attempt.as_ref(), |this, attempt| {
                        this.child(
                            div()
                                .id("sim-output-summary")
                                .role(Role::Status)
                                .aria_label(format!(
                                    "Attempt {}, {}, {} outputs",
                                    attempt.attempt_id.0,
                                    projected_state_name(attempt),
                                    attempt.outputs.len()
                                ))
                                .text_ui_sm(cx)
                                .text_color(cx.theme().colors().text_muted)
                                .child(format!(
                                    "Attempt {} · {} · {} outputs",
                                    short_attempt_label(attempt.attempt_id),
                                    projected_state_name(attempt),
                                    attempt.outputs.len()
                                )),
                        )
                    }),
            )
            .child(snapshot_status(&self.snapshot.status, cx))
            .when_some(active_attempts_element, |this, active_attempts| {
                this.child(active_attempts)
            })
            .when(
                attempt.is_none() && snapshot_can_show_content(&self.snapshot.status),
                |this| {
                    this.child(
                        div()
                            .id("sim-output-no-attempt")
                            .role(Role::Status)
                            .aria_label("No execution attempt selected for output inspection")
                            .flex_1()
                            .flex()
                            .items_center()
                            .justify_center()
                            .text_ui_sm(cx)
                            .text_color(cx.theme().colors().text_muted)
                            .child(
                                "Select an attempt to inspect its progress, errors, and outputs",
                            ),
                    )
                },
            )
            .when_some(
                attempt.filter(|_| snapshot_can_show_content(&self.snapshot.status)),
                |this, attempt| {
                    this.child(render_attempt_output(
                        attempt,
                        self.selected_output_id,
                        &self.expanded_error_attempts,
                        self.reference_actions_available,
                        self.output_operations_available,
                        runtime_controls_available,
                        self.show_progress,
                        self.selected_view_focus_handle.as_ref(),
                        self.on_action,
                        matches!(self.snapshot.status, ExecutionSnapshotStatus::Ready),
                        self.snapshot.revision,
                        window,
                        cx,
                    ))
                },
            )
    }
}

fn render_attempt_output(
    mut attempt: AttemptPresentation,
    selected_output_id: Option<Uuid>,
    expanded_error_attempts: &HashSet<AttemptId>,
    reference_actions_available: bool,
    output_operations_available: bool,
    runtime_controls_available: bool,
    show_progress: bool,
    selected_view_focus_handle: Option<&FocusHandle>,
    on_action: OutputViewActionHandler,
    preview_pixels_available: bool,
    snapshot_revision: u64,
    window: &mut Window,
    cx: &mut App,
) -> AnyElement {
    let mut outputs = std::mem::take(&mut attempt.outputs);
    outputs.sort_by(|left, right| {
        left.node_id
            .0
            .cmp(&right.node_id.0)
            .then(left.output_index.cmp(&right.output_index))
            .then(left.output_id.cmp(&right.output_id))
    });

    v_flex()
        .id(format!("sim-attempt-output-{}", attempt.attempt_id.0))
        .flex_1()
        .min_h_0()
        .overflow_y_scroll()
        .when(show_progress, |this| {
            this.child(render_attempt_progress(&attempt, cx))
        })
        .when_some(attempt.preview.take(), |this, preview| {
            let preview_identity = preview_identity(preview.frame_index, preview.output_index);
            let accessibility_label = format!(
                "Preview for node {}, revision {}, {}{}, {} encoded bytes",
                preview.node_id.0,
                preview.revision,
                preview.media_type,
                preview_identity,
                preview.encoded_bytes.len(),
            );
            let title = format!(
                "Latest preview · {} · revision {}{}{}",
                preview.media_type,
                preview.revision,
                dimensions(preview.width, preview.height),
                preview_identity,
            );
            let details = format!(
                "{} encoded bytes · node {} · {} preview metadata · {} retained keyed previews",
                preview.encoded_bytes.len(),
                preview.node_id.0,
                media_kind_name(preview.media_kind),
                attempt.previews.len().max(1),
            );
            let preview_id = preview.preview_id;
            let native_preview = if preview_pixels_available {
                render_native_preview(
                    attempt.profile_id,
                    attempt.prompt_id,
                    attempt.attempt_id,
                    preview,
                    window,
                    cx,
                )
            } else {
                native_preview_status("Image preview is unavailable while execution state is stale")
            };
            this.child(
                v_flex()
                    .id(format!("sim-output-preview-{preview_id}"))
                    .role(Role::Status)
                    .aria_label(accessibility_label)
                    .w_full()
                    .px_2()
                    .py_1()
                    .gap_0p5()
                    .border_b_1()
                    .border_color(cx.theme().colors().border_variant)
                    .child(div().text_ui_sm(cx).child(title))
                    .child(
                        div()
                            .text_ui_sm(cx)
                            .text_color(cx.theme().colors().text_muted)
                            .child(details),
                    )
                    .child(native_preview),
            )
        })
        .when_some(attempt.interrupted_reason.as_ref(), |this, reason| {
            this.child(
                div()
                    .id(format!("sim-output-interrupted-{}", attempt.attempt_id.0))
                    .role(Role::Status)
                    .aria_label(format!("Execution interrupted: {reason}"))
                    .w_full()
                    .px_2()
                    .py_1()
                    .text_ui_sm(cx)
                    .text_color(cx.theme().colors().text_muted)
                    .child(format!("Interrupted · {reason}")),
            )
        })
        .when_some(attempt.failure.as_ref(), |this, failure| {
            this.child(render_failure(
                attempt.attempt_id,
                failure,
                expanded_error_attempts.contains(&attempt.attempt_id),
                on_action.clone(),
                cx,
            ))
        })
        .when(outputs.is_empty() && !attempt.state.is_terminal(), |this| {
            this.child(render_in_progress_skeleton(
                &attempt,
                runtime_controls_available,
                on_action.clone(),
                cx,
            ))
        })
        .when(outputs.is_empty() && attempt.state.is_terminal(), |this| {
            this.child(
                div()
                    .id(format!("sim-output-empty-{}", attempt.attempt_id.0))
                    .role(Role::Status)
                    .aria_label(format!(
                        "Attempt {} has no committed outputs",
                        attempt.attempt_id.0
                    ))
                    .w_full()
                    .p_2()
                    .text_ui_sm(cx)
                    .text_color(cx.theme().colors().text_muted)
                    .child("No committed outputs for this attempt"),
            )
        })
        .when_some(
            outputs
                .iter()
                .find(|output| Some(output.output_id) == selected_output_id),
            |this, output| {
                if output.media_kind != OutputMediaKind::Image {
                    return this;
                }
                let image = selected_native_image_state(
                    NativePreviewScope {
                        profile_id: attempt.profile_id,
                        prompt_id: attempt.prompt_id,
                        attempt_id: attempt.attempt_id,
                    },
                    snapshot_revision,
                    output,
                    preview_pixels_available,
                    None,
                    window,
                    cx,
                );
                this.child(div().id("sim-output-selected-native-image").w_full().child(
                    match image {
                        Ok(state) => render_native_image_state(state, None, cx),
                        Err(status) => status,
                    },
                ))
            },
        )
        .when(!outputs.is_empty(), |this| {
            this.child(
                v_flex()
                    .id(format!("sim-output-list-{}", attempt.attempt_id.0))
                    .role(Role::List)
                    .aria_label(format!(
                        "Ordered outputs for attempt {}",
                        attempt.attempt_id.0
                    ))
                    .w_full()
                    .children(outputs.iter().map(|output| {
                        let selected = selected_output_id == Some(output.output_id);
                        render_output_row(
                            output,
                            selected,
                            reference_actions_available
                                || preview_pixels_available
                                    && native_output_reference_available(
                                        attempt.profile_id,
                                        output,
                                        ExecutionOutputReferenceAction::View,
                                        cx,
                                    ),
                            reference_actions_available
                                || preview_pixels_available
                                    && native_output_reference_available(
                                        attempt.profile_id,
                                        output,
                                        ExecutionOutputReferenceAction::Download,
                                        cx,
                                    ),
                            output_operations_available,
                            selected.then_some(selected_view_focus_handle).flatten(),
                            on_action.clone(),
                            cx,
                        )
                    })),
            )
        })
        .into_any_element()
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub(super) struct NativePreviewScope {
    pub profile_id: sim_types::ProfileId,
    pub prompt_id: sim_types::PromptId,
    pub attempt_id: AttemptId,
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub(super) struct NativeOutputKey {
    output_id: Uuid,
    reference: String,
    byte_length: u64,
    sha256: Option<String>,
    snapshot_revision: u64,
    binding: NativeImageImportBinding,
}

impl NativeOutputKey {
    pub(super) fn read(
        &self,
        reader: &dyn NativeOutputReader,
        cancellation: &CancellationToken,
    ) -> Result<Vec<u8>, SharedString> {
        cancellation
            .check()
            .map_err(|error| SharedString::from(error.to_string()))?;
        if reader.binding() != self.binding || self.byte_length > reader.maximum_input_bytes() {
            return Err("Output service binding or byte limit changed".into());
        }
        let bytes = reader
            .read(&self.reference, self.sha256.as_deref(), cancellation)
            .map_err(|failure| {
                SharedString::from(format!("{}: {}", failure.code, failure.message))
            })?;
        if u64::try_from(bytes.len()).ok() != Some(self.byte_length) {
            return Err("Output byte length does not match its durable metadata".into());
        }
        Ok(bytes)
    }
}

#[derive(Clone)]
enum NativeImageSource {
    Preview(Arc<ExecutionPreview>),
    Output {
        key: NativeOutputKey,
        reader: Arc<dyn NativeOutputReader>,
        channel: Option<PngDisplayChannel>,
    },
}

impl NativeImageSource {
    fn matches(&self, other: &Self) -> bool {
        match (self, other) {
            (Self::Preview(left), Self::Preview(right)) => left == right,
            (
                Self::Output {
                    key: left,
                    reader: left_reader,
                    channel: left_channel,
                },
                Self::Output {
                    key: right,
                    reader: right_reader,
                    channel: right_channel,
                },
            ) => {
                left == right
                    && Arc::ptr_eq(left_reader, right_reader)
                    && left_channel == right_channel
            }
            _ => false,
        }
    }

    fn is_current(&self, scope: &NativePreviewScope, cx: &App) -> bool {
        match self {
            Self::Preview(_) => true,
            Self::Output { key, .. } => native_asset_services(cx)
                .and_then(|services| services.output_reader())
                .is_some_and(|reader| {
                    reader.binding() == key.binding
                        && key.binding.profile_id() == scope.profile_id.0.to_string()
                }),
        }
    }

    fn prepare(
        &self,
        cancellation: &CancellationToken,
    ) -> Result<PreparedNativeImage, SharedString> {
        match self {
            Self::Preview(preview) => prepare_native_preview(preview, cancellation),
            Self::Output {
                key,
                reader,
                channel,
            } => {
                let bytes = key.read(reader.as_ref(), cancellation)?;
                if let Some(channel) = channel {
                    let maximum_bytes = usize::try_from(reader.maximum_input_bytes())
                        .map_err(|error| SharedString::from(error.to_string()))?;
                    prepare_full_size_native_png(bytes, maximum_bytes, *channel, cancellation)
                } else {
                    prepare_native_png(bytes, None, None, cancellation)
                }
            }
        }
    }
}

fn native_output_reference_available(
    profile_id: sim_types::ProfileId,
    output: &ExecutionOutput,
    action: ExecutionOutputReferenceAction,
    cx: &App,
) -> bool {
    let png = output.media_kind == OutputMediaKind::Image && output.media_type == "image/png";
    if !png
        && ((action == ExecutionOutputReferenceAction::View
            && three_d_content::format(output).is_none())
            || !output
                .metadata
                .get("sha256")
                .and_then(serde_json::Value::as_str)
                .is_some_and(|digest| {
                    digest.len() == 64 && digest.bytes().all(|byte| byte.is_ascii_hexdigit())
                }))
    {
        return false;
    }
    let ExecutionOutputAvailability::Ready {
        reference,
        byte_length,
    } = &output.availability
    else {
        return false;
    };
    (reference.starts_with("zed-asset://output/") || reference.starts_with("zed-asset://temp/"))
        && declared_output_reference(output, action) == Some(reference.as_str())
        && native_asset_services(cx)
            .and_then(|services| services.output_reader())
            .is_some_and(|reader| {
                *byte_length <= reader.maximum_input_bytes()
                    && reader.binding().profile_id() == profile_id.0.to_string()
            })
}

fn declared_output_reference(
    output: &ExecutionOutput,
    action: ExecutionOutputReferenceAction,
) -> Option<&str> {
    match action {
        ExecutionOutputReferenceAction::View => output.view_reference.as_deref(),
        ExecutionOutputReferenceAction::Download => output.download_reference.as_deref(),
    }
}

pub(super) fn open_native_output(
    model: Entity<ExecutionUiModel>,
    attempt_id: AttemptId,
    output_id: Uuid,
    reference: String,
    cx: &mut App,
) -> Result<(), ExecutionUiModelError> {
    let target = NativeOutputTarget::new(model, attempt_id, output_id, reference, cx)?;
    let (_, _, output) = target.current_output(ExecutionOutputReferenceAction::View, cx)?;

    let title = format!("Sim Output · {}", output.name);
    let bounds = WindowBounds::centered(size(gpui::px(720.), gpui::px(520.)), cx);
    cx.open_window(
        WindowOptions {
            window_bounds: Some(bounds),
            ..Default::default()
        },
        move |window, cx| {
            window.set_window_title(&title);
            cx.new(|cx| {
                cx.observe(&target.model, |_: &mut NativeOutputWindow, _, cx| {
                    cx.notify();
                })
                .detach();
                cx.observe_global::<crate::GlobalNativeSubgraphCatalogRevision>(|_, cx| {
                    cx.notify();
                })
                .detach();
                let focus = cx.focus_handle();
                window.focus(&focus, cx);
                NativeOutputWindow {
                    target,
                    focus,
                    channel: PngDisplayChannel::Original,
                    zoom: None,
                    scroll: gpui::ScrollHandle::new(),
                    scene: None,
                }
            })
        },
    )
    .map_err(|error| ExecutionUiModelError::OutputReference {
        code: "native_image_window_failed".to_owned(),
        message: error.to_string(),
    })?;
    Ok(())
}

struct NativeOutputWindow {
    target: NativeOutputTarget,
    focus: FocusHandle,
    channel: PngDisplayChannel,
    zoom: Option<f32>,
    scroll: gpui::ScrollHandle,
    scene: Option<Entity<three_d_content::SceneView>>,
}

struct NativeOutputTarget {
    model: Entity<ExecutionUiModel>,
    profile_id: sim_types::ProfileId,
    attempt_id: AttemptId,
    output_id: Uuid,
    reference: String,
}

impl NativeOutputTarget {
    fn new(
        model: Entity<ExecutionUiModel>,
        attempt_id: AttemptId,
        output_id: Uuid,
        reference: String,
        cx: &App,
    ) -> Result<Self, ExecutionUiModelError> {
        let profile_id = model
            .read(cx)
            .active_profile_id()
            .ok_or(ExecutionUiModelError::NoActiveProfile)?;
        Ok(Self {
            model,
            profile_id,
            attempt_id,
            output_id,
            reference,
        })
    }

    fn current_output(
        &self,
        action: ExecutionOutputReferenceAction,
        cx: &App,
    ) -> Result<(NativePreviewScope, u64, ExecutionOutput), ExecutionUiModelError> {
        let snapshot = self.model.read(cx).active_snapshot()?;
        if snapshot.profile_id != self.profile_id
            || !matches!(snapshot.status, ExecutionSnapshotStatus::Ready)
        {
            return Err(ExecutionUiModelError::OutputReferenceHandlerUnavailable);
        }
        let attempt = snapshot
            .attempts
            .into_iter()
            .find(|attempt| attempt.attempt_id == self.attempt_id)
            .ok_or(ExecutionUiModelError::OutputAttemptNotFound(
                self.attempt_id,
            ))?;
        let output = attempt
            .outputs
            .into_iter()
            .find(|output| output.output_id == self.output_id)
            .ok_or(ExecutionUiModelError::OutputNotFound(self.output_id))?;
        if declared_output_reference(&output, action) != Some(self.reference.as_str()) {
            return Err(ExecutionUiModelError::OutputReference {
                code: "native_image_output_reference_changed".to_owned(),
                message: "The current output has a different reference for this action".to_owned(),
            });
        }
        if !native_output_reference_available(self.profile_id, &output, action, cx) {
            return Err(ExecutionUiModelError::OutputReferenceHandlerUnavailable);
        }
        Ok((
            NativePreviewScope {
                profile_id: self.profile_id,
                prompt_id: attempt.prompt_id,
                attempt_id: self.attempt_id,
            },
            snapshot.revision,
            output,
        ))
    }
}

struct NativeDownloadCancellation(CancellationToken);

impl Drop for NativeDownloadCancellation {
    fn drop(&mut self) {
        self.0.cancel();
    }
}

fn output_source(
    output: &ExecutionOutput,
    revision: u64,
    cx: &App,
) -> anyhow::Result<(NativeOutputKey, Arc<dyn NativeOutputReader>)> {
    let ExecutionOutputAvailability::Ready {
        reference,
        byte_length,
    } = &output.availability
    else {
        return Err(ExecutionUiModelError::OutputReferenceHandlerUnavailable.into());
    };
    let reader = native_asset_services(cx)
        .and_then(|services| services.output_reader())
        .ok_or(ExecutionUiModelError::OutputReferenceHandlerUnavailable)?;
    let sha256 = output
        .metadata
        .get("sha256")
        .map(|value| {
            value
                .as_str()
                .map(str::to_owned)
                .context("The saved output digest is invalid.")
        })
        .transpose()?;
    let key = NativeOutputKey {
        output_id: output.output_id,
        reference: reference.clone(),
        byte_length: *byte_length,
        sha256,
        snapshot_revision: revision,
        binding: reader.binding(),
    };
    Ok((key, reader))
}

pub(super) fn download_native_output(
    model: Entity<ExecutionUiModel>,
    attempt_id: AttemptId,
    output_id: Uuid,
    reference: String,
    directory: &Path,
    cx: &mut App,
) -> anyhow::Result<Task<anyhow::Result<Option<PathBuf>>>> {
    let target = NativeOutputTarget::new(model, attempt_id, output_id, reference, cx)?;
    let action = ExecutionOutputReferenceAction::Download;
    let (_, revision, output) = target.current_output(action, cx)?;
    let (key, reader) = output_source(&output, revision, cx)?;
    let initial_name = Path::new(&output.name)
        .file_name()
        .and_then(|name| name.to_str());
    let filesystem = workspace::AppState::try_global(cx)
        .context("The local file service is unavailable.")?
        .fs
        .clone();
    let destination = cx.prompt_for_new_path(directory, initial_name);
    let cancellation = NativeDownloadCancellation(CancellationToken::default());
    Ok(cx.spawn(async move |cx| {
        let cancellation = cancellation;
        let Some(path) = destination.await?? else {
            return Ok(None);
        };
        ensure!(
            path.is_absolute() && path.file_name().is_some(),
            "Choose an absolute file destination."
        );
        let verify_selection = |cx: &App| -> anyhow::Result<()> {
            let (_, _, current) = target.current_output(action, cx)?;
            ensure!(
                current == output,
                "The selected output changed during download."
            );
            let binding = native_asset_services(cx)
                .and_then(|services| services.output_reader())
                .map(|reader| reader.binding());
            ensure!(
                binding.as_ref() == Some(&key.binding),
                "The active asset service changed during download."
            );
            Ok(())
        };
        cx.update(|cx| verify_selection(cx))?;
        let bytes = cx
            .background_spawn({
                let key = key.clone();
                let cancellation = cancellation.0.clone();
                async move { key.read(reader.as_ref(), &cancellation) }
            })
            .await
            .map_err(|error| anyhow!("{error}"))?;
        cx.update(|cx| verify_selection(cx))?;
        filesystem
            .create_new_file_atomically(path.clone(), bytes.into())
            .await
            .with_context(|| format!("Could not save the output at {}", path.display()))?;
        Ok(Some(path))
    }))
}

impl NativeOutputWindow {
    fn set_zoom(
        &mut self,
        zoom: Option<f32>,
        viewport: Size<Pixels>,
        pixels: Size<Pixels>,
        cx: &mut Context<Self>,
    ) {
        let zoom = zoom.map(|value| value.clamp(0.01, 1024.0));
        if self.zoom == zoom {
            return;
        }
        let offset = self.scroll.offset();
        let centered_offset = |length: Pixels, visible: Pixels, offset: Pixels| {
            let Some(next) = zoom else {
                return Pixels::ZERO;
            };
            let center = visible / 2.;
            let focus = match self.zoom {
                Some(previous) if length * previous > visible => (center - offset) / previous,
                _ => length / 2.,
            };
            (center - focus * next).min(Pixels::ZERO)
        };
        self.scroll.set_offset(gpui::point(
            centered_offset(pixels.width, viewport.width, offset.x),
            centered_offset(pixels.height, viewport.height, offset.y),
        ));
        self.zoom = zoom;
        cx.notify();
    }

    fn content(&mut self, window: &mut Window, cx: &mut Context<Self>) -> AnyElement {
        let status_view = |content: AnyElement| {
            div()
                .track_focus(&self.focus)
                .size_full()
                .child(content)
                .into_any_element()
        };
        let (scope, revision, output) = match self
            .target
            .current_output(ExecutionOutputReferenceAction::View, cx)
        {
            Ok(current) => current,
            Err(error) => {
                self.scene = None;
                return status_view(native_preview_status(error.to_string()));
            }
        };
        if let Some(format) = three_d_content::format(&output) {
            let (key, reader) = match output_source(&output, revision, cx) {
                Ok(source) => source,
                Err(error) => {
                    self.scene = None;
                    return status_view(native_preview_status(error.to_string()));
                }
            };
            if let Some(scene) = &self.scene
                && scene.read(cx).matches(&key, format)
            {
                return scene.clone().into_any_element();
            }
            let scene = cx.new(|cx| {
                three_d_content::SceneView::load(key, format, reader, self.focus.clone(), cx)
            });
            self.scene = Some(scene.clone());
            return scene.into_any_element();
        }
        self.scene = None;
        let state = match selected_native_image_state(
            scope,
            revision,
            &output,
            true,
            Some(self.channel),
            window,
            cx,
        ) {
            Ok(state) => state,
            Err(status) => return status_view(status),
        };
        let Some(Ok(image)) = state.read(cx).result.as_ref() else {
            return status_view(render_native_image_state(state, None, cx));
        };
        let toolbar_height = px(36.);
        let viewport = window.viewport_size();
        let viewport = size(
            viewport.width.max(px(1.)),
            (viewport.height - toolbar_height).max(px(1.)),
        );
        let pixels = size(px(image.width as f32), px(image.height as f32));
        let fit = (viewport.width / pixels.width).min(viewport.height / pixels.height);
        let scale = self.zoom.unwrap_or(fit);
        let extent = self.zoom.map_or(viewport, |scale| {
            size(pixels.width * scale, pixels.height * scale)
        });
        let has_alpha = image.has_alpha;
        let zoom_button = |id, title, label, zoom, selected| {
            Button::new(id, title)
                .size(ButtonSize::Compact)
                .aria_label(label)
                .when_some(selected, |button, active| {
                    button
                        .toggle_state(active)
                        .selected_style(ButtonStyle::Tinted(ui::TintColor::Accent))
                })
                .on_click(
                    cx.listener(move |this, _, _, cx| this.set_zoom(zoom, viewport, pixels, cx)),
                )
        };
        let toolbar = h_flex()
            .id("sim-image-toolbar")
            .overflow_x_scroll()
            .flex_none()
            .h(toolbar_height)
            .px_2()
            .gap_1()
            .bg(cx.theme().colors().surface_background)
            .child(zoom_button(
                "fit",
                "Fit",
                "Fit to window (0)",
                None,
                Some(self.zoom.is_none()),
            ))
            .child(zoom_button(
                "actual",
                "100%",
                "Actual size (1)",
                Some(1.),
                Some(self.zoom == Some(1.)),
            ))
            .child(zoom_button(
                "out",
                "−",
                "Zoom out (-)",
                Some(scale / 2.),
                None,
            ))
            .child(
                div()
                    .id("sim-zoom-level")
                    .role(Role::Status)
                    .aria_label(format!("Zoom {:.0}%", scale * 100.))
                    .child(Label::new(format!("{:.0}%", scale * 100.)).size(LabelSize::Small)),
            )
            .child(zoom_button(
                "in",
                "+",
                "Zoom in (+)",
                Some(scale * 2.),
                None,
            ))
            .when(
                has_alpha || self.channel != PngDisplayChannel::Original,
                |toolbar| {
                    toolbar.children(
                        [
                            ("Original", PngDisplayChannel::Original),
                            ("RGB", PngDisplayChannel::Color),
                            ("Alpha", PngDisplayChannel::Alpha),
                        ]
                        .map(|(label, channel)| {
                            div()
                                .debug_selector(move || format!("SIM-CHANNEL-{label}"))
                                .child(
                                    Button::new(label, label)
                                        .size(ButtonSize::Compact)
                                        .toggle_state(self.channel == channel)
                                        .selected_style(ButtonStyle::Tinted(ui::TintColor::Accent))
                                        .on_click(cx.listener(move |this, _, _, cx| {
                                            this.channel = channel;
                                            cx.notify();
                                        })),
                                )
                        }),
                    )
                },
            )
            .child(div().flex_1())
            .child(
                Label::new(format!("{} × {}  PNG", image.width, image.height))
                    .size(LabelSize::Small),
            );
        v_flex()
            .size_full()
            .track_focus(&self.focus)
            .debug_selector(|| format!("SIM-IMAGE-{:?}", self.channel))
            .on_key_down(cx.listener(move |this, event: &KeyDownEvent, _, cx| {
                let modifiers = event.keystroke.modifiers;
                if modifiers.alt || modifiers.platform || modifiers.control || modifiers.function {
                    return;
                }
                let key = event.keystroke.key.as_str();
                let channel = match key {
                    "a" if has_alpha => Some(PngDisplayChannel::Alpha),
                    "r" if has_alpha => Some(PngDisplayChannel::Color),
                    "o" => Some(PngDisplayChannel::Original),
                    _ => None,
                };
                if let Some(channel) = channel {
                    this.channel = channel;
                    cx.notify();
                    cx.stop_propagation();
                    return;
                }
                let zoom = match key {
                    "0" => None,
                    "1" => Some(1.),
                    "=" | "+" => Some(scale * 2.),
                    "-" => Some(scale / 2.),
                    _ => return,
                };
                this.set_zoom(zoom, viewport, pixels, cx);
                cx.stop_propagation();
            }))
            .child(toolbar)
            .child(
                div()
                    .id("sim-image-viewport")
                    .debug_selector(|| "SIM-IMAGE-VIEWPORT".into())
                    .w(viewport.width)
                    .h(viewport.height)
                    .overflow_scroll()
                    .track_scroll(&self.scroll)
                    .child(
                        h_flex()
                            .justify_center()
                            .w(extent.width.max(viewport.width))
                            .h(extent.height.max(viewport.height))
                            .child(render_native_image_state(state, Some(extent), cx)),
                    ),
            )
            .into_any_element()
    }
}

impl Render for NativeOutputWindow {
    fn render(&mut self, window: &mut Window, cx: &mut Context<Self>) -> impl IntoElement {
        div()
            .id("sim-output-viewer")
            .key_context("SimOutputWindow")
            .on_action(|_: &workspace::CloseWindow, window, cx| {
                window.remove_window();
                cx.stop_propagation();
            })
            .size_full()
            .bg(cx.theme().colors().editor_background)
            .text_color(cx.theme().colors().text)
            .child(self.content(window, cx))
    }
}

fn selected_native_image_state(
    scope: NativePreviewScope,
    snapshot_revision: u64,
    output: &ExecutionOutput,
    ready_snapshot: bool,
    channel: Option<PngDisplayChannel>,
    window: &mut Window,
    cx: &mut App,
) -> Result<Entity<NativePreviewState>, AnyElement> {
    window.use_keyed_state(
        "sim-output-selected-native-image-binding-state",
        cx,
        |_, cx| {
            cx.observe_global::<crate::GlobalNativeSubgraphCatalogRevision>(
                |_: &mut Subscription, cx| cx.notify(),
            )
        },
    );
    if !ready_snapshot {
        return Err(native_preview_status(
            "Image output is unavailable while execution state is stale",
        ));
    }
    if output.media_kind != OutputMediaKind::Image || output.media_type != "image/png" {
        return Err(native_preview_status(
            "This output format is not supported by the native image viewer",
        ));
    }
    let ExecutionOutputAvailability::Ready {
        reference,
        byte_length,
    } = &output.availability
    else {
        return Err(native_preview_status(
            "The selected image output is not available for inspection",
        ));
    };
    if channel.is_none() && *byte_length > sim_types::MAX_ENCODED_PREVIEW_BYTES as u64 {
        return Err(native_preview_status(
            "Image output exceeds the preview's encoded byte limit",
        ));
    }
    let sha256 = match output.metadata.get("sha256") {
        Some(value) => match value.as_str() {
            Some(digest) => Some(digest.to_owned()),
            None => {
                return Err(native_preview_status(
                    "Image output has an invalid saved digest",
                ));
            }
        },
        None => None,
    };
    let Some(reader) = native_asset_services(cx).and_then(|services| services.output_reader())
    else {
        return Err(native_preview_status(
            "Native image output service is not available",
        ));
    };
    let binding = reader.binding();
    if binding.profile_id() != scope.profile_id.0.to_string() {
        return Err(native_preview_status(
            "Image output belongs to a different native profile",
        ));
    }
    let source = Arc::new(NativeImageSource::Output {
        key: NativeOutputKey {
            output_id: output.output_id,
            reference: reference.clone(),
            byte_length: *byte_length,
            sha256,
            snapshot_revision,
            binding,
        },
        reader,
        channel,
    });
    Ok(native_image_state(
        "sim-output-selected-native-image-state",
        scope,
        source,
        window,
        cx,
    ))
}

#[derive(Clone)]
pub(super) struct PreparedNativeImage {
    pub image: Arc<Image>,
    width: u32,
    height: u32,
    has_alpha: bool,
}

pub(super) struct NativePreviewState {
    scope: NativePreviewScope,
    source: Arc<NativeImageSource>,
    cancellation: CancellationToken,
    preparation: Option<Task<()>>,
    pub result: Option<Result<PreparedNativeImage, SharedString>>,
    _binding_subscription: Subscription,
}

impl NativePreviewState {
    fn clear(&mut self, cx: &mut App) {
        self.cancellation.cancel();
        drop(self.preparation.take());
        if let Some(Ok(image)) = self.result.take() {
            ImageSource::Image(image.image).remove_asset(cx);
        }
    }

    fn retry(&mut self, cx: &mut Context<Self>) {
        if !matches!(self.result, Some(Err(_))) {
            return;
        }
        if !self.source.is_current(&self.scope, cx) {
            self.clear(cx);
            self.result = Some(Err(
                "Native image output service is no longer available".into()
            ));
            cx.notify();
            return;
        }
        self.clear(cx);
        // A new source identity also rejects a completion queued by the cancelled preparation.
        self.source = Arc::new(self.source.as_ref().clone());
        self.cancellation = CancellationToken::default();
        self.start(cx);
        cx.notify();
    }

    fn start(&mut self, cx: &mut Context<Self>) {
        let source = self.source.clone();
        let scope = self.scope.clone();
        let cancellation = self.cancellation.clone();
        let preparation = cx.background_spawn({
            let source = source.clone();
            let cancellation = cancellation.clone();
            async move { source.prepare(&cancellation) }
        });
        self.preparation = Some(cx.spawn(async move |this, cx| {
            let result = preparation.await;
            if let Err(error) = this.update(cx, |this, cx| {
                if this.scope == scope && Arc::ptr_eq(&this.source, &source) {
                    this.result = Some(if cancellation.is_cancelled() {
                        Err("Image preparation was cancelled".into())
                    } else if !source.is_current(&scope, cx) {
                        Err("Native image output service is no longer available".into())
                    } else {
                        result
                    });
                    cx.notify();
                }
            }) {
                log::debug!("Native image preview view was released: {error}");
            }
        }));
    }
}

impl Drop for NativePreviewState {
    fn drop(&mut self) {
        self.cancellation.cancel();
    }
}

pub(super) fn native_preview_limits() -> PngLimits {
    PngLimits {
        max_input_bytes: sim_types::MAX_ENCODED_PREVIEW_BYTES,
        max_dimension: 1_024,
        max_pixels: 1_048_576,
        max_decoder_allocation_bytes: 16 * 1_024 * 1_024,
    }
}

pub(super) fn prepare_native_preview(
    preview: &ExecutionPreview,
    cancellation: &CancellationToken,
) -> Result<PreparedNativeImage, SharedString> {
    cancellation
        .check()
        .map_err(|error| SharedString::from(error.to_string()))?;
    if preview.media_kind != OutputMediaKind::Image || preview.media_type != "image/png" {
        return Err("This preview format is not supported by the native image viewer".into());
    }
    prepare_native_png(
        preview.encoded_bytes.clone(),
        preview.width,
        preview.height,
        cancellation,
    )
}

fn prepare_native_png(
    encoded_bytes: Vec<u8>,
    width: Option<u32>,
    height: Option<u32>,
    cancellation: &CancellationToken,
) -> Result<PreparedNativeImage, SharedString> {
    cancellation
        .check()
        .map_err(|error| SharedString::from(error.to_string()))?;
    let decoded = decode_png(&encoded_bytes, native_preview_limits()).map_err(|error| {
        SharedString::from(format!("Image preview could not be decoded: {error}"))
    })?;
    if width.is_some_and(|width| width != decoded.width)
        || height.is_some_and(|height| height != decoded.height)
    {
        return Err("Image preview dimensions do not match its encoded pixels".into());
    }
    cancellation
        .check()
        .map_err(|error| SharedString::from(error.to_string()))?;
    Ok(PreparedNativeImage {
        image: Arc::new(Image::from_bytes(ImageFormat::Png, encoded_bytes)),
        width: decoded.width,
        height: decoded.height,
        has_alpha: decoded.has_alpha,
    })
}

pub(super) fn prepare_full_size_native_png(
    encoded_bytes: Vec<u8>,
    maximum_bytes: usize,
    channel: PngDisplayChannel,
    cancellation: &CancellationToken,
) -> Result<PreparedNativeImage, SharedString> {
    let displayed = prepare_png_for_display(
        encoded_bytes,
        PngLimits {
            max_input_bytes: maximum_bytes,
            max_dimension: 4096,
            max_pixels: 4096 * 4096,
            max_decoder_allocation_bytes: 128 * 1024 * 1024,
        },
        channel,
        cancellation,
    )
    .map_err(|error| SharedString::from(format!("Image output could not be decoded: {error}")))?;
    Ok(PreparedNativeImage {
        image: Arc::new(Image::from_bytes(ImageFormat::Png, displayed.bytes)),
        width: displayed.width,
        height: displayed.height,
        has_alpha: displayed.has_alpha,
    })
}

pub(super) fn render_native_preview(
    profile_id: sim_types::ProfileId,
    prompt_id: sim_types::PromptId,
    attempt_id: AttemptId,
    preview: ExecutionPreview,
    window: &mut Window,
    cx: &mut App,
) -> AnyElement {
    if preview.encoded_bytes.len() > sim_types::MAX_ENCODED_PREVIEW_BYTES {
        return native_preview_status("Image preview exceeds the encoded byte limit");
    }
    let state = native_image_state(
        "sim-output-native-preview-state",
        NativePreviewScope {
            profile_id,
            prompt_id,
            attempt_id,
        },
        Arc::new(NativeImageSource::Preview(Arc::new(preview))),
        window,
        cx,
    );
    render_native_image_state(state, None, cx)
}

fn render_native_image_state(
    state: gpui::Entity<NativePreviewState>,
    viewer_size: Option<Size<Pixels>>,
    cx: &App,
) -> AnyElement {
    match state.read(cx).result.as_ref() {
        Some(Ok(image)) => img(image.image.clone())
            .id("sim-output-native-preview-image")
            .debug_selector(|| "SIM-NATIVE-PREVIEW-IMAGE".into())
            .role(Role::Image)
            .aria_label(match &*state.read(cx).source {
                NativeImageSource::Output {
                    channel: Some(PngDisplayChannel::Alpha),
                    ..
                } => "Alpha channel",
                NativeImageSource::Output {
                    channel: Some(PngDisplayChannel::Color),
                    ..
                } => "RGB channels",
                _ => "Native image preview",
            })
            .w_full()
            .when_some(viewer_size, |image, extent| {
                image
                    .w(extent.width)
                    .h(extent.height)
                    .aspect_ratio(extent.width / extent.height)
            })
            .when(viewer_size.is_none(), |image| {
                image.max_w(gpui::px(256.0)).h(gpui::px(256.0))
            })
            .flex_none()
            .overflow_hidden()
            .object_fit(ObjectFit::Contain)
            .with_loading(|| native_preview_status("Loading image preview"))
            .with_fallback(|| native_preview_status("Image preview could not be displayed"))
            .into_any_element(),
        Some(Err(error)) => {
            let rendered_scope = state.read(cx).scope.clone();
            let rendered_source = state.read(cx).source.clone();
            let state = state.downgrade();
            v_flex()
                .items_start()
                .child(native_preview_status(error.clone()))
                .child(
                    div()
                        .debug_selector(|| "SIM-NATIVE-IMAGE-RETRY".into())
                        .child(
                            Button::new("sim-native-image-retry", "Retry Image")
                                .size(ButtonSize::Compact)
                                .on_click(move |_, _, cx| {
                                    if let Err(error) = state.update(cx, |state, cx| {
                                        if state.scope == rendered_scope
                                            && Arc::ptr_eq(&state.source, &rendered_source)
                                        {
                                            state.retry(cx);
                                        }
                                    }) {
                                        log::debug!(
                                            "Native image retry view was released: {error}"
                                        );
                                    }
                                }),
                        ),
                )
                .into_any_element()
        }
        None => native_preview_status("Preparing image preview"),
    }
}

#[cfg(all(test, feature = "test-support"))]
pub(super) fn native_preview_state(
    scope: NativePreviewScope,
    source: Arc<ExecutionPreview>,
    window: &mut Window,
    cx: &mut App,
) -> gpui::Entity<NativePreviewState> {
    native_image_state(
        "sim-output-native-preview-state",
        scope,
        Arc::new(NativeImageSource::Preview(source)),
        window,
        cx,
    )
}

fn native_image_state(
    key: &'static str,
    scope: NativePreviewScope,
    source: Arc<NativeImageSource>,
    window: &mut Window,
    cx: &mut App,
) -> gpui::Entity<NativePreviewState> {
    let state = window.use_keyed_state(key, cx, |_, cx| {
        cx.on_release(|this: &mut NativePreviewState, cx| this.clear(cx))
            .detach();
        let binding_subscription = cx.observe_global::<crate::GlobalNativeSubgraphCatalogRevision>(
            |this: &mut NativePreviewState, cx| {
                if !this.source.is_current(&this.scope, cx) {
                    this.clear(cx);
                    this.result = Some(Err(
                        "Native image output service is no longer available".into()
                    ));
                    cx.notify();
                }
            },
        );
        let mut state = NativePreviewState {
            scope: scope.clone(),
            source: source.clone(),
            cancellation: CancellationToken::default(),
            preparation: None,
            result: None,
            _binding_subscription: binding_subscription,
        };
        state.start(cx);
        state
    });
    state.update(cx, |state, cx| {
        if state.scope != scope || !state.source.matches(&source) {
            state.clear(cx);
            state.scope = scope;
            state.source = source;
            state.cancellation = CancellationToken::default();
            state.start(cx);
        }
    });
    state
}

#[cfg(all(test, feature = "test-support"))]
impl NativePreviewState {
    pub(super) fn cancellation_for_test(&self) -> CancellationToken {
        self.cancellation.clone()
    }
}

pub(super) fn native_preview_status(message: impl Into<SharedString>) -> AnyElement {
    let message = message.into();
    div()
        .id("sim-output-native-preview-status")
        .debug_selector(|| "SIM-NATIVE-PREVIEW-STATUS".into())
        .role(Role::Status)
        .aria_label(message.clone())
        .child(message)
        .into_any_element()
}

fn render_active_attempts(
    attempts: &[&AttemptPresentation],
    selected_attempt_id: Option<AttemptId>,
    runtime_controls_available: bool,
    on_action: OutputViewActionHandler,
    cx: &mut App,
) -> AnyElement {
    v_flex()
        .id("sim-output-history-active-queue-item")
        .debug_selector(|| "SIM-SURFACE-OUTPUT-HISTORY-ACTIVE-QUEUE-ITEM".into())
        .role(Role::List)
        .aria_label(format!(
            "{} in-progress execution items outside output history",
            attempts.len()
        ))
        .w_full()
        .border_b_1()
        .border_color(cx.theme().colors().border)
        .children(attempts.iter().map(|attempt| {
            let attempt_id = attempt.attempt_id;
            let selected = selected_attempt_id == Some(attempt_id);
            let select_handler = on_action.clone();
            let cancel_handler = on_action.clone();
            let action = cancellation_action(attempt);
            let controls_available = runtime_controls_available && action.is_some();
            let action_label = "Cancel";

            h_flex()
                .id(format!(
                    "sim-output-history-active-queue-item-{}",
                    attempt_id.0
                ))
                .role(Role::ListItem)
                .aria_selected(selected)
                .aria_label(format!(
                    "Attempt {}, {}, in progress",
                    attempt_id.0,
                    projected_state_name(attempt)
                ))
                .w_full()
                .px_2()
                .py_1()
                .gap_2()
                .justify_between()
                .when(selected, |this| {
                    this.bg(cx.theme().colors().element_selected)
                })
                .child(
                    Button::new(
                        format!("sim-output-history-select-{}", attempt_id.0),
                        format!(
                            "Attempt {} · {}",
                            short_attempt_label(attempt_id),
                            projected_state_name(attempt)
                        ),
                    )
                    .size(ButtonSize::Compact)
                    .toggle_state(selected)
                    .aria_label(format!(
                        "Inspect in-progress execution attempt {}",
                        attempt_id.0
                    ))
                    .on_click(move |_, window, cx| {
                        select_handler(OutputViewAction::SelectAttempt(attempt_id), window, cx);
                    }),
                )
                .child(
                    Button::new(
                        format!("sim-output-history-cancel-{}", attempt_id.0),
                        action_label,
                    )
                    .size(ButtonSize::Compact)
                    .disabled(!controls_available)
                    .aria_label(if !runtime_controls_available {
                        format!(
                            "{action_label} unavailable: native runtime controller is not connected or snapshot is not ready"
                        )
                    } else if action.is_none() {
                        "Cancellation request is already pending".to_owned()
                    } else if attempt.state == AttemptState::Running {
                        format!(
                            "Cancel running execution attempt {} by sending an interrupt request",
                            attempt_id.0
                        )
                    } else {
                        format!("{action_label} execution attempt {}", attempt_id.0)
                    })
                    .on_click(move |_, window, cx| {
                        if let Some(action) = action.clone() {
                            cancel_handler(action, window, cx);
                        }
                    }),
                )
        }))
        .into_any_element()
}

fn render_in_progress_skeleton(
    attempt: &AttemptPresentation,
    runtime_controls_available: bool,
    on_action: OutputViewActionHandler,
    cx: &mut App,
) -> AnyElement {
    let attempt_id = attempt.attempt_id;
    let action = cancellation_action(attempt);
    let controls_available = runtime_controls_available && action.is_some();
    let action_label = "Cancel";

    v_flex()
        .id(format!(
            "sim-output-history-skeleton-{}",
            attempt_id.0
        ))
        .debug_selector(|| "SIM-OUTPUT-HISTORY-SKELETON".into())
        .role(Role::Status)
        .aria_label(format!(
            "Output skeleton for in-progress attempt {}, {}",
            attempt_id.0,
            projected_state_name(attempt)
        ))
        .w_full()
        .p_2()
        .gap_2()
        .child(
            h_flex()
                .w_full()
                .justify_between()
                .child(
                    div()
                        .text_ui_sm(cx)
                        .text_color(cx.theme().colors().text_muted)
                        .child("Generating native output…"),
                )
                .child(
                    Button::new(
                        format!("sim-output-skeleton-cancel-{}", attempt_id.0),
                        action_label,
                    )
                    .size(ButtonSize::Compact)
                    .disabled(!controls_available)
                    .aria_label(if !runtime_controls_available {
                        format!(
                            "{action_label} unavailable: native runtime controller is not connected or snapshot is not ready"
                        )
                    } else if action.is_none() {
                        "Cancellation request is already pending".to_owned()
                    } else if attempt.state == AttemptState::Running {
                        format!(
                            "Cancel running execution attempt {} by sending an interrupt request",
                            attempt_id.0
                        )
                    } else {
                        format!("{action_label} execution attempt {}", attempt_id.0)
                    })
                    .on_click(move |_, window, cx| {
                        if let Some(action) = action.clone() {
                            on_action(action, window, cx);
                        }
                    }),
                ),
        )
        .child(
            div()
                .id(format!("sim-output-skeleton-preview-{}", attempt_id.0))
                .h_24()
                .w_full()
                .rounded_sm()
                .bg(cx.theme().colors().element_background),
        )
        .child(
            div()
                .id(format!("sim-output-skeleton-caption-{}", attempt_id.0))
                .h_2()
                .w_1_2()
                .rounded_full()
                .bg(cx.theme().colors().element_background),
        )
        .into_any_element()
}

fn cancellation_action(attempt: &AttemptPresentation) -> Option<OutputViewAction> {
    match attempt.state {
        AttemptState::Queued => Some(OutputViewAction::CancelAttempt(attempt.attempt_id)),
        AttemptState::Running => Some(OutputViewAction::InterruptAttempt(attempt.attempt_id)),
        AttemptState::Cancelling
        | AttemptState::Succeeded
        | AttemptState::Failed
        | AttemptState::Cancelled
        | AttemptState::Interrupted => None,
    }
}

fn render_attempt_progress(attempt: &AttemptPresentation, cx: &mut App) -> AnyElement {
    let Some(progress) = attempt.progress.as_ref() else {
        return div().into_any_element();
    };
    let total = progress.total.max(1);
    let completed = progress.completed.min(total);
    let attempt_label = short_attempt_label(attempt.attempt_id);

    v_flex()
        .id(format!("sim-output-progress-{}", attempt.attempt_id.0))
        .role(Role::ProgressIndicator)
        .aria_label(progress.node_id.as_ref().map_or_else(
            || format!("Attempt {attempt_label} progress"),
            |node_id| format!("Attempt {attempt_label} progress for node {}", node_id.0),
        ))
        .aria_value(format!("{completed} of {total}"))
        .aria_numeric_value(completed as f64)
        .aria_min_numeric_value(0.0)
        .aria_max_numeric_value(total as f64)
        .w_full()
        .px_2()
        .py_1()
        .gap_0p5()
        .border_b_1()
        .border_color(cx.theme().colors().border_variant)
        .child(
            h_flex()
                .w_full()
                .justify_between()
                .child(div().text_ui_sm(cx).child("Progress"))
                .child(
                    div()
                        .text_ui_sm(cx)
                        .text_color(cx.theme().colors().text_muted)
                        .child(format!("{completed} / {total}")),
                ),
        )
        .child(
            div()
                .h_1()
                .w_full()
                .rounded_full()
                .bg(cx.theme().colors().element_background)
                .child(
                    div()
                        .h_full()
                        .rounded_full()
                        .bg(cx.theme().status().info)
                        .w(relative(completed as f32 / total as f32)),
                ),
        )
        .into_any_element()
}

fn render_output_row(
    output: &ExecutionOutput,
    selected: bool,
    view_available: bool,
    download_available: bool,
    output_operations_available: bool,
    selected_view_focus_handle: Option<&FocusHandle>,
    on_action: OutputViewActionHandler,
    cx: &mut App,
) -> AnyElement {
    let output_id = output.output_id;
    let output_label = output_label(output_id);
    let availability_label = availability_name(&output.availability);
    let recovery = output.recovery_eligibility();
    let removal = output.removal_eligibility();
    let recovery_allowed = output_operations_available && recovery.is_allowed();
    let removal_allowed = output_operations_available && removal.is_allowed();
    let recovery_reason = if output_operations_available {
        eligibility_reason(&recovery)
    } else {
        "no native profile artifact service is registered"
    };
    let removal_reason = if output_operations_available {
        eligibility_reason(&removal)
    } else {
        "no native profile artifact service is registered"
    };
    let reference_retained = !matches!(
        &output.availability,
        ExecutionOutputAvailability::Removed { .. }
    );
    let copy_reference = reference_retained
        .then(|| output_reference(output).map(str::to_owned))
        .flatten();
    let view_reference = reference_retained
        .then(|| output.view_reference.clone())
        .flatten();
    let download_reference = reference_retained
        .then(|| output.download_reference.clone())
        .flatten();
    let select_handler = on_action.clone();
    let view_handler = on_action.clone();
    let keyboard_view_handler = on_action.clone();
    let keyboard_view_reference = view_reference.clone();
    let download_handler = on_action.clone();
    let copy_handler = on_action.clone();
    let recover_handler = on_action.clone();
    let remove_handler = on_action;
    let output_aria_label = format!(
        "Output {}, node {}, port {}, {}, media type {}, {}, subfolder {}, storage type {}, {} metadata fields, view reference {}, download reference {}",
        output.name,
        output.node_id.0,
        output.output_index,
        media_kind_name(output.media_kind),
        output.media_type,
        availability_label,
        optional_label(output.subfolder.as_deref()),
        optional_label(output.storage_type.as_deref()),
        output.metadata.len(),
        optional_label(output.view_reference.as_deref()),
        optional_label(output.download_reference.as_deref())
    );

    v_flex()
        .id(format!("sim-output-row-{output_id}"))
        .role(Role::ListItem)
        .aria_selected(selected)
        .aria_label(output_aria_label)
        .w_full()
        .px_2()
        .py_1()
        .gap_1()
        .border_b_1()
        .border_color(cx.theme().colors().border_variant)
        .when(selected, |this| {
            this.bg(cx.theme().colors().element_selected)
        })
        .child(
            h_flex()
                .w_full()
                .justify_between()
                .gap_2()
                .child(
                    v_flex()
                        .min_w_0()
                        .child(
                            div()
                                .text_ui_sm(cx)
                                .child(format!("{} · {}", output.name, output_label)),
                        )
                        .child(
                            div()
                                .text_ui_sm(cx)
                                .text_color(cx.theme().colors().text_muted)
                                .child(format!(
                                    "Node {} · port {} · {} · {}",
                                    output.node_id.0,
                                    output.output_index,
                                    media_kind_name(output.media_kind),
                                    output.media_type
                                )),
                        ),
                )
                .child(
                    h_flex()
                        .gap_1()
                        .child(
                            div()
                                .debug_selector(|| "SIM-OUTPUT-INSPECT".into())
                                .child(
                                    Button::new(
                                        format!("sim-select-output-{output_id}"),
                                        "Inspect",
                                    )
                                    .size(ButtonSize::Compact)
                                    .aria_label(format!("Inspect output {}", output.name))
                                    .on_click(move |_, window, cx| {
                                        select_handler(
                                            OutputViewAction::SelectOutput(output_id),
                                            window,
                                            cx,
                                        );
                                    }),
                                ),
                        )
                        .child(
                            div()
                                .id(format!("sim-output-view-keyboard-{output_id}"))
                                .role(Role::Button)
                                .when_some(
                                    selected_view_focus_handle.cloned(),
                                    move |this, focus_handle| {
                                        this.tab_stop(true)
                                            .tab_index(0)
                                            .track_focus(&focus_handle)
                                            .on_key_down(
                                                move |event: &KeyDownEvent, window, cx| {
                                                    if matches!(
                                                        event.keystroke.key.as_str(),
                                                        "enter" | "space"
                                                    ) && view_available
                                                        && let Some(reference) =
                                                            keyboard_view_reference.clone()
                                                    {
                                                        cx.stop_propagation();
                                                        keyboard_view_handler(
                                                            OutputViewAction::ViewReference {
                                                                output_id,
                                                                reference,
                                                            },
                                                            window,
                                                            cx,
                                                        );
                                                    }
                                                },
                                            )
                                    },
                                )
                                .debug_selector(|| "SIM-OUTPUT-VIEW".into())
                                .child(
                                    Button::new(format!("sim-view-output-{output_id}"), "View")
                                        .size(ButtonSize::Compact)
                                        .disabled(
                                            view_reference.is_none() || !view_available,
                                        )
                                        .aria_label(view_reference.as_ref().map_or_else(
                                            || format!("View output {} unavailable: no view reference", output.name),
                                            |_| {
                                                if view_available {
                                                    format!("View output {} using its declared view reference", output.name)
                                                } else {
                                                    format!("View output {} unavailable: no native reference handler is registered", output.name)
                                                }
                                            },
                                        ))
                                        .on_click(move |_, window, cx| {
                                            if let Some(reference) = view_reference.clone() {
                                                view_handler(
                                                    OutputViewAction::ViewReference {
                                                        output_id,
                                                        reference,
                                                    },
                                                    window,
                                                    cx,
                                                );
                                            }
                                        }),
                                ),
                        )
                        .child(
                            Button::new(
                                format!("sim-download-output-{output_id}"),
                                "Download",
                            )
                            .size(ButtonSize::Compact)
                            .disabled(
                                download_reference.is_none() || !download_available,
                            )
                            .aria_label(download_reference.as_ref().map_or_else(
                                || {
                                    format!(
                                        "Download output {} unavailable: no download reference",
                                        output.name
                                    )
                                },
                                |_| {
                                    if download_available {
                                        format!(
                                            "Download output {} using its declared download reference",
                                            output.name
                                        )
                                    } else {
                                        format!(
                                            "Download output {} unavailable: no native reference handler is registered",
                                            output.name
                                        )
                                    }
                                },
                            ))
                            .on_click(move |_, window, cx| {
                                if let Some(reference) = download_reference.clone() {
                                    download_handler(
                                        OutputViewAction::DownloadReference {
                                            output_id,
                                            reference,
                                        },
                                        window,
                                        cx,
                                    );
                                }
                                }),
                        )
                        .child(
                            Button::new(format!("sim-copy-output-{output_id}"), "Copy")
                                .size(ButtonSize::Compact)
                                .disabled(copy_reference.is_none())
                                .aria_label(copy_reference.as_ref().map_or_else(
                                    || format!("Copy output {} reference unavailable", output.name),
                                    |_| format!("Copy reference for output {}", output.name),
                                ))
                                .on_click(move |_, window, cx| {
                                    if let Some(reference) = copy_reference.clone() {
                                        copy_handler(
                                            OutputViewAction::CopyReference {
                                                output_id,
                                                reference,
                                            },
                                            window,
                                            cx,
                                        );
                                    }
                                }),
                        )
                        .child(
                            Button::new(format!("sim-recover-output-{output_id}"), "Recover")
                                .size(ButtonSize::Compact)
                                .disabled(!recovery_allowed)
                                .aria_label(if recovery_allowed {
                                    format!("Recover output {}", output.name)
                                } else {
                                    format!(
                                        "Recover output {} unavailable: {recovery_reason}",
                                        output.name
                                    )
                                })
                                .on_click(move |_, window, cx| {
                                    recover_handler(
                                        OutputViewAction::RecoverOutput(output_id),
                                        window,
                                        cx,
                                    );
                                }),
                        )
                        .child(
                            Button::new(format!("sim-remove-output-{output_id}"), "Remove")
                                .size(ButtonSize::Compact)
                                .disabled(!removal_allowed)
                                .aria_label(if removal_allowed {
                                    format!("Remove output {}", output.name)
                                } else {
                                    format!(
                                        "Remove output {} unavailable: {removal_reason}",
                                        output.name
                                    )
                                })
                                .on_click(move |_, window, cx| {
                                    remove_handler(
                                        OutputViewAction::RemoveOutput(output_id),
                                        window,
                                        cx,
                                    );
                                }),
                        ),
                ),
        )
        .child(render_output_metadata(output, cx))
        .child(render_availability(output, cx))
        .into_any_element()
}

fn render_output_metadata(output: &ExecutionOutput, cx: &mut App) -> AnyElement {
    let subfolder = optional_label(output.subfolder.as_deref());
    let storage_type = optional_label(output.storage_type.as_deref());
    let view_reference = optional_label(output.view_reference.as_deref());
    let download_reference = optional_label(output.download_reference.as_deref());

    v_flex()
        .id(format!("sim-output-metadata-{}", output.output_id))
        .role(Role::List)
        .aria_label(format!(
            "Output metadata: subfolder {subfolder}, storage type {storage_type}, view reference {view_reference}, download reference {download_reference}, {} additional fields",
            output.metadata.len()
        ))
        .w_full()
        .gap_0p5()
        .child(
            div()
                .id(format!("sim-output-subfolder-{}", output.output_id))
                .role(Role::ListItem)
                .text_ui_sm(cx)
                .text_color(cx.theme().colors().text_muted)
                .child(format!("Subfolder · {subfolder}")),
        )
        .child(
            div()
                .id(format!("sim-output-storage-type-{}", output.output_id))
                .role(Role::ListItem)
                .text_ui_sm(cx)
                .text_color(cx.theme().colors().text_muted)
                .child(format!("Storage type · {storage_type}")),
        )
        .child(
            div()
                .id(format!("sim-output-view-reference-{}", output.output_id))
                .role(Role::ListItem)
                .text_ui_sm(cx)
                .text_color(cx.theme().colors().text_muted)
                .child(format!("View reference · {view_reference}")),
        )
        .child(
            div()
                .id(format!(
                    "sim-output-download-reference-{}",
                    output.output_id
                ))
                .role(Role::ListItem)
                .text_ui_sm(cx)
                .text_color(cx.theme().colors().text_muted)
                .child(format!("Download reference · {download_reference}")),
        )
        .children(output.metadata.iter().enumerate().map(|(index, (key, value))| {
            div()
                .id(format!("sim-output-metadata-{}-{index}", output.output_id))
                .role(Role::ListItem)
                .aria_label(format!("Output metadata {key}: {value}"))
                .text_ui_sm(cx)
                .text_color(cx.theme().colors().text_muted)
                .child(format!("{key} · {value}"))
        }))
        .into_any_element()
}

fn render_availability(output: &ExecutionOutput, cx: &mut App) -> AnyElement {
    let (role, label, message) = match &output.availability {
        ExecutionOutputAvailability::Ready {
            reference,
            byte_length,
        } => (
            Role::Status,
            format!(
                "Output {} is ready, {} bytes, reference {}",
                output.name, byte_length, reference
            ),
            format!("Ready · {byte_length} bytes · {reference}"),
        ),
        ExecutionOutputAvailability::Missing { reference, reason } => (
            Role::Alert,
            format!("Output {} is missing: {reason}", output.name),
            reference.as_ref().map_or_else(
                || format!("Missing · {reason}"),
                |reference| format!("Missing · {reason} · {reference}"),
            ),
        ),
        ExecutionOutputAvailability::Forbidden { reason } => (
            Role::Alert,
            format!("Output {} is forbidden: {reason}", output.name),
            format!("Forbidden · {reason}"),
        ),
        ExecutionOutputAvailability::Unsupported { media_type, reason } => (
            Role::Alert,
            format!(
                "Output {} has unsupported media type {media_type}: {reason}",
                output.name
            ),
            format!("Unsupported · {media_type} · {reason}"),
        ),
        ExecutionOutputAvailability::Corrupt { reference, reason } => (
            Role::Alert,
            format!("Output {} is corrupt: {reason}", output.name),
            reference.as_ref().map_or_else(
                || format!("Corrupt · {reason}"),
                |reference| format!("Corrupt · {reason} · {reference}"),
            ),
        ),
        ExecutionOutputAvailability::Expired {
            reference,
            expired_at,
            reason,
        } => (
            Role::Alert,
            format!(
                "Output {} expired at {}: {reason}",
                output.name,
                expired_at.to_rfc3339()
            ),
            reference.as_ref().map_or_else(
                || format!("Expired · {} · {reason}", expired_at.to_rfc3339()),
                |reference| {
                    format!(
                        "Expired · {} · {reason} · {reference}",
                        expired_at.to_rfc3339()
                    )
                },
            ),
        ),
        ExecutionOutputAvailability::ExternallyDeleted {
            reference,
            detected_at,
        } => (
            Role::Alert,
            format!(
                "Output {} was deleted outside Zed and detected at {}",
                output.name,
                detected_at.to_rfc3339()
            ),
            format!(
                "Externally deleted · {} · {reference}",
                detected_at.to_rfc3339()
            ),
        ),
        ExecutionOutputAvailability::Removed { reason } => (
            Role::Status,
            format!("Output {} was removed: {reason}", output.name),
            format!("Removed · {reason}"),
        ),
    };

    div()
        .id(format!("sim-output-availability-{}", output.output_id))
        .role(role)
        .aria_label(label)
        .w_full()
        .text_ui_sm(cx)
        .text_color(cx.theme().colors().text_muted)
        .child(message)
        .into_any_element()
}

fn render_failure(
    attempt_id: AttemptId,
    failure: &ExecutionFailure,
    expanded: bool,
    on_action: OutputViewActionHandler,
    cx: &mut App,
) -> AnyElement {
    let detail_summary = failure
        .details
        .iter()
        .map(|(key, value)| format!("{key}: {value}"))
        .collect::<Vec<_>>()
        .join("; ");
    let aria_details = if detail_summary.is_empty() {
        String::new()
    } else {
        format!(". Details: {detail_summary}")
    };
    let toggle_handler = on_action.clone();
    let copy_handler = on_action.clone();
    let navigate_handler = on_action;

    v_flex()
        .id(format!("sim-output-error-{}", attempt_id.0))
        .role(Role::Alert)
        .aria_label(format!(
            "Execution {:?} error {}: {}{}. Retryable: {}",
            failure.origin, failure.code, failure.message, aria_details, failure.retryable
        ))
        .w_full()
        .px_2()
        .py_1()
        .gap_0p5()
        .border_b_1()
        .border_color(cx.theme().status().error_border)
        .bg(cx.theme().status().error_background.opacity(0.16))
        .child(
            h_flex()
                .w_full()
                .justify_between()
                .gap_2()
                .child(div().min_w_0().text_ui_sm(cx).child(format!(
                    "{:?} · {} · {}",
                    failure.origin, failure.code, failure.message
                )))
                .child(
                    h_flex()
                        .gap_1()
                        .child(
                            Button::new(
                                format!("sim-output-error-details-{}", attempt_id.0),
                                if expanded { "Hide Details" } else { "Details" },
                            )
                            .size(ButtonSize::Compact)
                            .aria_expanded(expanded)
                            .aria_label(if expanded {
                                "Hide structured execution error details"
                            } else {
                                "Show structured execution error details"
                            })
                            .on_click(move |_, window, cx| {
                                toggle_handler(
                                    OutputViewAction::ToggleErrorDetails(attempt_id),
                                    window,
                                    cx,
                                );
                            }),
                        )
                        .child(
                            Button::new(format!("sim-output-copy-error-{}", attempt_id.0), "Copy")
                                .size(ButtonSize::Compact)
                                .aria_label("Copy structured execution error")
                                .on_click(move |_, window, cx| {
                                    copy_handler(
                                        OutputViewAction::CopyError(attempt_id),
                                        window,
                                        cx,
                                    );
                                }),
                        )
                        .child(
                            Button::new(
                                format!("sim-output-locate-error-{}", attempt_id.0),
                                "Locate",
                            )
                            .size(ButtonSize::Compact)
                            .disabled(failure.node_id.is_none())
                            .aria_label(if failure.node_id.is_some() {
                                "Select and reveal the graph node for this execution error"
                            } else {
                                "Locate execution error unavailable: no affected graph node"
                            })
                            .on_click(move |_, window, cx| {
                                navigate_handler(
                                    OutputViewAction::NavigateToError(attempt_id),
                                    window,
                                    cx,
                                );
                            }),
                        ),
                ),
        )
        .when(expanded, |this| {
            this.when_some(failure.node_id.as_ref(), |this, node_id| {
                this.child(
                    div()
                        .text_ui_sm(cx)
                        .text_color(cx.theme().colors().text_muted)
                        .child(format!("Node {}", node_id.0)),
                )
            })
            .children(failure.details.iter().map(|(key, value)| {
                div()
                    .text_ui_sm(cx)
                    .text_color(cx.theme().colors().text_muted)
                    .child(format!("{key}: {value}"))
            }))
        })
        .into_any_element()
}

fn snapshot_status(status: &ExecutionSnapshotStatus, cx: &mut App) -> AnyElement {
    match status {
        ExecutionSnapshotStatus::Loading => div()
            .id("sim-output-loading")
            .role(Role::Status)
            .aria_label("Loading native execution output metadata")
            .w_full()
            .p_2()
            .text_ui_sm(cx)
            .text_color(cx.theme().colors().text_muted)
            .child("Loading output metadata…")
            .into_any_element(),
        ExecutionSnapshotStatus::Ready => div().into_any_element(),
        ExecutionSnapshotStatus::Stale {
            source_revision,
            failure,
        } => {
            let revision = source_revision.map_or_else(
                || "unknown source revision".to_owned(),
                |revision| format!("source revision {revision}"),
            );
            div()
                .id("sim-output-stale")
                .role(Role::Alert)
                .aria_label(format!(
                    "Execution output metadata is stale at {revision}: {}: {}. The last known output metadata remains available for inspection",
                    failure.code, failure.message
                ))
                .w_full()
                .p_2()
                .bg(cx.theme().status().warning_background.opacity(0.2))
                .text_ui_sm(cx)
                .child(format!(
                    "Stale output data · {revision} · {}: {} · showing the last known outputs",
                    failure.code, failure.message
                ))
                .into_any_element()
        }
        ExecutionSnapshotStatus::Partial { failure } => div()
            .id("sim-output-partial")
            .role(Role::Alert)
            .aria_label(format!(
                "Execution output metadata is partially available: {}: {}",
                failure.code, failure.message
            ))
            .w_full()
            .p_2()
            .bg(cx.theme().status().warning_background.opacity(0.2))
            .text_ui_sm(cx)
            .child(format!(
                "Partial output data · {}: {}",
                failure.code, failure.message
            ))
            .into_any_element(),
        ExecutionSnapshotStatus::Unavailable { failure } => div()
            .id("sim-output-unavailable")
            .role(Role::Alert)
            .aria_label(format!(
                "Execution output metadata is unavailable: {}: {}",
                failure.code, failure.message
            ))
            .w_full()
            .p_2()
            .bg(cx.theme().status().error_background.opacity(0.2))
            .text_ui_sm(cx)
            .child(format!(
                "Output metadata unavailable · {}: {}",
                failure.code, failure.message
            ))
            .into_any_element(),
    }
}

fn snapshot_can_show_content(status: &ExecutionSnapshotStatus) -> bool {
    matches!(
        status,
        ExecutionSnapshotStatus::Ready
            | ExecutionSnapshotStatus::Stale { .. }
            | ExecutionSnapshotStatus::Partial { .. }
    )
}

fn availability_name(availability: &ExecutionOutputAvailability) -> &'static str {
    match availability {
        ExecutionOutputAvailability::Ready { .. } => "ready",
        ExecutionOutputAvailability::Missing { .. } => "missing",
        ExecutionOutputAvailability::Forbidden { .. } => "forbidden",
        ExecutionOutputAvailability::Unsupported { .. } => "unsupported",
        ExecutionOutputAvailability::Corrupt { .. } => "corrupt",
        ExecutionOutputAvailability::Expired { .. } => "expired",
        ExecutionOutputAvailability::ExternallyDeleted { .. } => "externally deleted",
        ExecutionOutputAvailability::Removed { .. } => "removed",
    }
}

fn output_reference(output: &ExecutionOutput) -> Option<&str> {
    output
        .download_reference
        .as_deref()
        .or(output.view_reference.as_deref())
        .or_else(|| match &output.availability {
            ExecutionOutputAvailability::Ready { reference, .. } => Some(reference),
            ExecutionOutputAvailability::Missing { reference, .. }
            | ExecutionOutputAvailability::Corrupt { reference, .. }
            | ExecutionOutputAvailability::Expired { reference, .. } => reference.as_deref(),
            ExecutionOutputAvailability::ExternallyDeleted { reference, .. } => Some(reference),
            ExecutionOutputAvailability::Forbidden { .. }
            | ExecutionOutputAvailability::Unsupported { .. }
            | ExecutionOutputAvailability::Removed { .. } => None,
        })
}

fn eligibility_reason(eligibility: &OperationEligibility) -> &str {
    match eligibility {
        OperationEligibility::Allowed => "available",
        OperationEligibility::Unavailable { reason } => reason,
    }
}

fn media_kind_name(media_kind: OutputMediaKind) -> &'static str {
    match media_kind {
        OutputMediaKind::Image => "image",
        OutputMediaKind::Animation => "animation",
        OutputMediaKind::Video => "video",
        OutputMediaKind::Audio => "audio",
        OutputMediaKind::ThreeD => "3D",
        OutputMediaKind::Text => "text",
        OutputMediaKind::Json => "JSON",
        OutputMediaKind::Binary => "binary",
        OutputMediaKind::Unknown => "unknown",
    }
}

fn source_name(source: ExecutionDataSource) -> &'static str {
    match source {
        ExecutionDataSource::Live => "Live",
        ExecutionDataSource::Persisted => "Persisted",
        ExecutionDataSource::Recovery => "Recovered",
    }
}

fn projected_state_name(attempt: &AttemptPresentation) -> String {
    match attempt.source_projection.as_ref() {
        None => format!("{:?}", attempt.state).to_lowercase(),
        Some(sim_runtime::AttemptSourceProjection::Provider { provider_id, state }) => {
            format!("provider {provider_id}: {}", provider_state_name(state))
        }
        Some(sim_runtime::AttemptSourceProjection::Unknown {
            source_id,
            raw_state,
        }) => source_id.as_ref().map_or_else(
            || format!("unknown source state: {raw_state}"),
            |source_id| format!("unknown source {source_id}: {raw_state}"),
        ),
    }
}

fn provider_state_name(state: &sim_runtime::ProviderAttemptState) -> &str {
    match state {
        sim_runtime::ProviderAttemptState::Queued => "queued",
        sim_runtime::ProviderAttemptState::Running => "running",
        sim_runtime::ProviderAttemptState::Cancelling => "cancelling",
        sim_runtime::ProviderAttemptState::Succeeded => "succeeded",
        sim_runtime::ProviderAttemptState::Failed => "failed",
        sim_runtime::ProviderAttemptState::Cancelled => "cancelled",
        sim_runtime::ProviderAttemptState::Interrupted => "interrupted",
        sim_runtime::ProviderAttemptState::Unknown { raw_state } => raw_state,
    }
}

fn output_label(output_id: Uuid) -> SharedString {
    output_id
        .to_string()
        .chars()
        .take(8)
        .collect::<String>()
        .into()
}

fn dimensions(width: Option<u32>, height: Option<u32>) -> String {
    match (width, height) {
        (Some(width), Some(height)) => format!(" · {width}×{height}"),
        _ => String::new(),
    }
}

fn preview_identity(frame_index: Option<u64>, output_index: Option<usize>) -> String {
    match (frame_index, output_index) {
        (Some(frame_index), Some(output_index)) => {
            format!(" · frame {frame_index} · output {output_index}")
        }
        (Some(frame_index), None) => format!(" · frame {frame_index}"),
        (None, Some(output_index)) => format!(" · output {output_index}"),
        (None, None) => String::new(),
    }
}

fn optional_label(value: Option<&str>) -> &str {
    value.unwrap_or("none")
}
