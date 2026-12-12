use crate::GraphWorkspaceItem;
use editor::Editor;
use gpui::{
    App, AppContext as _, Bounds, Context, DismissEvent, Entity, EventEmitter, FocusHandle,
    Focusable, KeyDownEvent, MouseButton, MouseDownEvent, MouseMoveEvent, MouseUpEvent, Pixels,
    Point, Render, Role, WeakEntity, Window, px, rgb,
};
use serde_json::{Value, json};
use sim_runtime::{ContentRevision, GraphCommand, GraphIdentifier, WorkflowAuthority};
use std::{cell::Cell, rc::Rc};
use ui::{Button, ButtonStyle, prelude::*};
use workspace::ModalView;

pub(crate) const STATE: &str = "editor_state";
const MAX_REGIONS: usize = sim_media::MAX_TEXT_RUNS;

#[derive(Clone, Copy, PartialEq)]
struct Rect {
    left: i64,
    top: i64,
    right: i64,
    bottom: i64,
}

impl Rect {
    fn read(value: &Value) -> Option<Self> {
        let coordinate = |key: &str| {
            value
                .get(key)?
                .as_f64()
                .filter(|value| value.abs() <= i32::MAX as f64)
                .map(|value| value.round_ties_even() as i64)
        };
        let x = coordinate("x")?;
        let y = coordinate("y")?;
        let end_x = x + coordinate("width")?;
        let end_y = y + coordinate("height")?;
        Some(Self {
            left: x.min(end_x),
            top: y.min(end_y),
            right: x.max(end_x),
            bottom: y.max(end_y),
        })
    }

    fn write(self, value: &mut Value) {
        value["x"] = json!(self.left);
        value["y"] = json!(self.top);
        value["width"] = json!(self.right - self.left);
        value["height"] = json!(self.bottom - self.top);
    }

    fn moved(self, dx: i64, dy: i64, [width, height]: [i64; 2]) -> Self {
        let dx = dx.max(-self.left).min(width - self.right);
        let dy = dy.max(-self.top).min(height - self.bottom);
        Self {
            left: self.left + dx,
            right: self.right + dx,
            top: self.top + dy,
            bottom: self.bottom + dy,
        }
    }

    fn resize(&self, x: i64, y: i64) -> Self {
        Self {
            left: self.left.min(x),
            top: self.top.min(y),
            right: self.left.max(x),
            bottom: self.top.max(y),
        }
    }
}

#[derive(Clone, Copy)]
enum Gesture {
    Move { start: [i64; 2], original: Rect },
    Resize { anchor: Rect, offset: [i64; 2] },
    Draw { start: [i64; 2] },
}

#[derive(Clone, Copy, PartialEq)]
enum Edit {
    Add,
    Delete,
    Previous,
    Next,
    ToggleType,
    Cancel,
    Apply,
}

struct Draft {
    node: GraphIdentifier,
    document: uuid::Uuid,
    navigation: Vec<GraphIdentifier>,
    revision: ContentRevision,
    dimensions: [i64; 2],
    regions: Vec<Value>,
}

impl Draft {
    fn capture(item: &GraphWorkspaceItem, identifier: &GraphIdentifier) -> anyhow::Result<Self> {
        anyhow::ensure!(
            matches!(
                item.model.save_coordinator.authority(),
                WorkflowAuthority::InSync | WorkflowAuthority::LocalDirty
            ),
            "Resolve the workflow's external changes before editing boxes."
        );
        let document = item
            .model
            .document()
            .ok_or_else(|| anyhow::anyhow!("Workflow is read only"))?;
        let graph = document.active_graph()?;
        let node = graph
            .nodes
            .get(identifier)
            .filter(|node| node.type_identifier == "CreateBoundingBoxes")
            .ok_or_else(|| anyhow::anyhow!("The box node is no longer available"))?;
        let widget = |name: &str| {
            node.widgets
                .iter()
                .find(|widget| widget.identifier == name)
                .map(|widget| &widget.value)
        };
        let dimension = |name: &str| {
            widget(name)
                .and_then(Value::as_i64)
                .filter(|value| (64..=16_384).contains(value))
                .ok_or_else(|| anyhow::anyhow!("Invalid box canvas {name}"))
        };
        let regions = widget(STATE)
            .and_then(Value::as_array)
            .ok_or_else(|| anyhow::anyhow!("Expected an array of boxes"))?;
        anyhow::ensure!(
            regions.len() <= MAX_REGIONS
                && regions.iter().all(|region| Rect::read(region).is_some()
                    && region.get("metadata").is_none_or(Value::is_object)),
            "Cannot edit this box format without losing data."
        );
        Ok(Self {
            node: identifier.clone(),
            document: document.document_identity,
            navigation: document.navigation.clone(),
            revision: ContentRevision::from_bytes(&document.to_workflow_bytes()?),
            dimensions: [dimension("width")?, dimension("height")?],
            regions: regions.clone(),
        })
    }

    fn apply(
        &self,
        item: &mut GraphWorkspaceItem,
        cx: &mut Context<GraphWorkspaceItem>,
    ) -> anyhow::Result<()> {
        let current = Self::capture(item, &self.node)?;
        anyhow::ensure!(
            self.document == current.document
                && self.navigation == current.navigation
                && self.revision == current.revision,
            "The workflow changed. Cancel and reopen the editor to review the new boxes."
        );
        if current.regions != self.regions {
            anyhow::ensure!(
                item.apply_graph_command(
                    GraphCommand::SetWidget {
                        node: self.node.clone(),
                        widget: STATE.into(),
                        value: Value::Array(self.regions.clone())
                    },
                    cx
                ),
                "Could not apply box changes"
            );
        }
        Ok(())
    }
}

pub(crate) fn open(
    item: &mut GraphWorkspaceItem,
    node: &GraphIdentifier,
    window: &mut Window,
    cx: &mut Context<GraphWorkspaceItem>,
) {
    let result = Draft::capture(item, node).and_then(|draft| {
        let workspace = item
            .workspace()
            .upgrade()
            .ok_or_else(|| anyhow::anyhow!("Box editor needs an open workspace"))?;
        let target = cx.weak_entity();
        workspace.update(cx, |workspace, cx| {
            workspace.toggle_modal(window, cx, move |window, cx| {
                BoundingBoxEditor::new(draft, target, window, cx)
            });
        });
        Ok(())
    });
    if let Err(error) = result {
        item.model.report_error(error);
        cx.notify();
    }
}

pub(crate) struct BoundingBoxEditor {
    draft: Draft,
    target: WeakEntity<GraphWorkspaceItem>,
    focus: FocusHandle,
    bounds: Rc<Cell<Option<Bounds<Pixels>>>>,
    gesture: Option<Gesture>,
    selected: Option<usize>,
    description: Entity<Editor>,
    text: Entity<Editor>,
    palette: Entity<Editor>,
    error: Option<String>,
}

impl EventEmitter<DismissEvent> for BoundingBoxEditor {}
impl ModalView for BoundingBoxEditor {}
impl Focusable for BoundingBoxEditor {
    fn focus_handle(&self, _: &App) -> FocusHandle {
        self.focus.clone()
    }
}

fn metadata(region: &Value, key: &str) -> String {
    let value = region
        .get("metadata")
        .and_then(|metadata| metadata.get(key));
    if key == "palette" {
        value
            .and_then(Value::as_array)
            .into_iter()
            .flatten()
            .filter_map(Value::as_str)
            .collect::<Vec<_>>()
            .join(", ")
    } else {
        value.and_then(Value::as_str).unwrap_or_default().to_owned()
    }
}

impl BoundingBoxEditor {
    fn new(
        draft: Draft,
        target: WeakEntity<GraphWorkspaceItem>,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) -> Self {
        let mut field = |placeholder: &'static str, multiline| {
            cx.new(|cx| {
                let mut editor = if multiline {
                    let mut description = Editor::auto_height(1, 3, window, cx);
                    description.set_show_gutter(false, cx);
                    description.set_show_indent_guides(false, cx);
                    description
                } else {
                    Editor::single_line(window, cx)
                };
                editor.set_placeholder_text(placeholder, window, cx);
                editor
            })
        };
        let description = field("Describe the region", true);
        let text = field("Text to display", false);
        let palette = field("#FF6600, #1155FF", false);
        let mut editor = Self {
            draft,
            target,
            focus: cx.focus_handle(),
            bounds: Rc::default(),
            gesture: None,
            selected: None,
            description,
            text,
            palette,
            error: None,
        };
        editor.select(0, window, cx);
        editor
    }

    fn select(&mut self, index: usize, window: &mut Window, cx: &mut Context<Self>) {
        let region = self.draft.regions.get(index);
        self.selected = region.map(|_| index);
        for (editor, name) in [
            (&self.description, "desc"),
            (&self.text, "text"),
            (&self.palette, "palette"),
        ] {
            let value = region
                .map(|region| metadata(region, name))
                .unwrap_or_default();
            editor.update(cx, |editor, cx| editor.set_text(value, window, cx));
        }
        self.error = None;
        cx.notify();
    }

    fn store_fields(&mut self, cx: &mut Context<Self>) -> bool {
        let Some(region) = self
            .selected
            .and_then(|index| self.draft.regions.get_mut(index))
        else {
            return true;
        };
        let palette = self.palette.read(cx).text(cx);
        if palette != metadata(region, "palette") {
            let colors = palette
                .split(',')
                .map(str::trim)
                .filter(|value| !value.is_empty())
                .collect::<Vec<_>>();
            if colors.len() > 5
                || colors.iter().any(|color| {
                    let hex = color.trim_start_matches('#');
                    hex.len() != 6 || !hex.bytes().all(|byte| byte.is_ascii_hexdigit())
                })
            {
                self.error =
                    Some("Enter up to five comma-separated RGB colors such as #FF6600.".into());
                cx.notify();
                return false;
            }
            region["metadata"]["palette"] = json!(colors);
        }
        // Untouched fields retain their source representation, including missing keys.
        for (editor, name) in [(&self.description, "desc"), (&self.text, "text")] {
            let value = editor.read(cx).text(cx);
            if value != metadata(region, name) {
                region["metadata"][name] = json!(value);
            }
        }
        self.error = None;
        true
    }

    fn add(&mut self, rect: Rect, window: &mut Window, cx: &mut Context<Self>) {
        if self.draft.regions.len() >= MAX_REGIONS {
            self.error = Some("The preview region limit has been reached.".into());
            cx.notify();
            return;
        }
        if !self.store_fields(cx) {
            return;
        }
        let mut region = json!({"metadata":{"type":"obj","text":"","desc":"","palette":[]}});
        rect.write(&mut region);
        self.draft.regions.push(region);
        self.select(self.draft.regions.len() - 1, window, cx);
    }

    fn remove(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        if let Some(index) = self
            .selected
            .take()
            .filter(|index| *index < self.draft.regions.len())
        {
            self.draft.regions.remove(index);
            self.select(
                index.min(self.draft.regions.len().saturating_sub(1)),
                window,
                cx,
            );
        }
    }

    fn apply(&mut self, cx: &mut Context<Self>) {
        if !self.store_fields(cx) {
            return;
        }
        match self
            .target
            .update(cx, |item, cx| self.draft.apply(item, cx))
            .and_then(|result| result)
        {
            Ok(()) => cx.emit(DismissEvent),
            Err(error) => {
                self.error = Some(error.to_string());
                cx.notify();
            }
        }
    }

    fn coordinate(&self, point: Point<Pixels>) -> Option<[i64; 2]> {
        let bounds = self.bounds.get()?;
        let offset = point - bounds.origin;
        let [width, height] = self.draft.dimensions;
        let project = |offset: Pixels, size: Pixels, dimension: i64| {
            ((f32::from(offset) / f32::from(size).max(1.)).clamp(0., 1.) * dimension as f32).round()
                as i64
        };
        Some([
            project(offset.x, bounds.size.width, width),
            project(offset.y, bounds.size.height, height),
        ])
    }

    fn begin(&mut self, event: &MouseDownEvent, window: &mut Window, cx: &mut Context<Self>) {
        window.focus(&self.focus, cx);
        cx.stop_propagation();
        let Some(start @ [x, y]) = self.coordinate(event.position) else {
            return;
        };
        let hit = self
            .draft
            .regions
            .iter()
            .enumerate()
            .rev()
            .find_map(|(index, region)| {
                let rect = Rect::read(region)?;
                ((rect.left..=rect.right).contains(&x) && (rect.top..=rect.bottom).contains(&y))
                    .then_some((index, rect))
            });
        if let Some((index, original)) = hit {
            if !self.store_fields(cx) {
                return;
            }
            self.select(index, window, cx);
            let [width, height] = self.draft.dimensions;
            let handle = self.bounds.get().is_some_and(|bounds| {
                (original.right - x) as f32 * f32::from(bounds.size.width) / width as f32 <= 12.
                    && (original.bottom - y) as f32 * f32::from(bounds.size.height) / height as f32
                        <= 12.
            });
            self.gesture = Some(if handle {
                Gesture::Resize {
                    anchor: original,
                    offset: [original.right - x, original.bottom - y],
                }
            } else {
                Gesture::Move { start, original }
            });
        } else {
            self.gesture = Some(Gesture::Draw { start });
        }
    }

    fn drag(&mut self, position: Point<Pixels>, window: &mut Window, cx: &mut Context<Self>) {
        let Some([x, y]) = self.coordinate(position) else {
            return;
        };
        let dimensions = self.draft.dimensions;
        let rect = match self.gesture {
            Some(Gesture::Move {
                start: [left, top],
                original,
            }) if x != left || y != top => original.moved(x - left, y - top, dimensions),
            Some(Gesture::Resize {
                anchor,
                offset: [dx, dy],
            }) => anchor.resize((x + dx).min(dimensions[0]), (y + dy).min(dimensions[1])),
            Some(Gesture::Draw { start: [left, top] }) if x != left && y != top => {
                let anchor = Rect {
                    left,
                    top,
                    right: left,
                    bottom: top,
                };
                let count = self.draft.regions.len();
                self.add(anchor.resize(x, y), window, cx);
                if self.draft.regions.len() != count {
                    self.gesture = Some(Gesture::Resize {
                        anchor,
                        offset: [0, 0],
                    });
                }
                return;
            }
            _ => return,
        };
        if rect.right > rect.left
            && rect.bottom > rect.top
            && let Some(region) = self
                .selected
                .and_then(|index| self.draft.regions.get_mut(index))
            && Rect::read(region) != Some(rect)
        {
            rect.write(region);
            cx.notify();
        }
    }

    fn action(&mut self, action: Edit, window: &mut Window, cx: &mut Context<Self>) {
        self.gesture = None;
        let [width, height] = self.draft.dimensions;
        match action {
            Edit::Add => self.add(
                Rect {
                    left: width / 4,
                    top: height / 4,
                    right: width * 3 / 4,
                    bottom: height * 3 / 4,
                },
                window,
                cx,
            ),
            Edit::Delete => self.remove(window, cx),
            Edit::Previous | Edit::Next => {
                let count = self.draft.regions.len();
                if let Some(index) = self.selected
                    && count > 0
                    && self.store_fields(cx)
                {
                    self.select(
                        if action == Edit::Next {
                            (index + 1) % count
                        } else {
                            (index + count - 1) % count
                        },
                        window,
                        cx,
                    );
                }
            }
            Edit::ToggleType => {
                let new_type = if self.is_text() { "obj" } else { "text" };
                if let Some(region) = self
                    .selected
                    .and_then(|index| self.draft.regions.get_mut(index))
                {
                    region["metadata"]["type"] = json!(new_type);
                    cx.notify();
                }
            }
            Edit::Cancel => {
                cx.emit(DismissEvent);
                return;
            }
            Edit::Apply => {
                self.apply(cx);
                return;
            }
        }
        window.focus(&self.focus, cx);
    }

    fn key(&mut self, event: &KeyDownEvent, window: &mut Window, cx: &mut Context<Self>) {
        let key = event.keystroke.key.as_str();
        let modifiers = event.keystroke.modifiers;
        if key == "escape" {
            cx.stop_propagation();
            cx.emit(DismissEvent);
            return;
        }
        if key == "enter"
            && (modifiers.platform || modifiers.control || self.focus.is_focused(window))
        {
            cx.stop_propagation();
            self.apply(cx);
            return;
        }
        if !self.focus.is_focused(window)
            || modifiers.platform
            || modifiers.control
            || modifiers.alt
            || self.gesture.is_some()
        {
            return;
        }
        let direction = match key {
            "left" => (-1, 0),
            "right" => (1, 0),
            "up" => (0, -1),
            "down" => (0, 1),
            "n" | "delete" | "backspace" | "[" | "]" | "t" => {
                let action = match key {
                    "n" => Edit::Add,
                    "[" => Edit::Previous,
                    "]" => Edit::Next,
                    "t" => Edit::ToggleType,
                    _ => Edit::Delete,
                };
                self.action(action, window, cx);
                cx.stop_propagation();
                return;
            }
            _ => return,
        };
        cx.stop_propagation();
        let [width, height] = self.draft.dimensions;
        if let Some(region) = self
            .selected
            .and_then(|index| self.draft.regions.get_mut(index))
            && let Some(rect) = Rect::read(region)
        {
            let (dx, dy) = direction;
            let new_rect = if modifiers.shift {
                rect.resize(
                    (rect.right + dx).min(width).max(rect.left + 1),
                    (rect.bottom + dy).min(height).max(rect.top + 1),
                )
            } else {
                rect.moved(dx, dy, self.draft.dimensions)
            };
            if new_rect != rect {
                new_rect.write(region);
                cx.notify();
            }
        }
    }

    fn is_text(&self) -> bool {
        self.selected
            .and_then(|index| self.draft.regions.get(index))
            .is_some_and(|region| region["metadata"]["type"] == "text")
    }

    fn button(&self, action: Edit, cx: &mut Context<Self>) -> impl IntoElement + use<> {
        let name = match action {
            Edit::Add => "Add",
            Edit::Delete => "Delete",
            Edit::Previous => "Previous",
            Edit::Next => "Next",
            Edit::ToggleType if self.is_text() => "Change to object",
            Edit::ToggleType => "Change to text",
            Edit::Cancel => "Cancel",
            Edit::Apply => "Apply",
        };
        Button::new(name, name)
            .style(if action == Edit::Apply {
                ButtonStyle::Filled
            } else {
                ButtonStyle::Subtle
            })
            .on_click(cx.listener(move |this, _, window, cx| this.action(action, window, cx)))
    }

    fn canvas(&self, window: &Window, cx: &mut Context<Self>) -> impl IntoElement + use<> {
        let [width, height] = self.draft.dimensions;
        let viewport = window.viewport_size();
        let scale = ((f32::from(viewport.width) - 100.).clamp(160., 680.) / width as f32)
            .min((f32::from(viewport.height) - 360.).clamp(80., 410.) / height as f32);
        let bounds = self.bounds.clone();
        let regions = self
            .draft
            .regions
            .iter()
            .enumerate()
            .filter_map(|(index, region)| {
                let rect = Rect::read(region)?;
                let selected = Some(index) == self.selected;
                let color = region["metadata"]["palette"]
                    .as_array()
                    .and_then(|palette| palette.first())
                    .and_then(Value::as_str)
                    .and_then(|color| u32::from_str_radix(color.trim_start_matches('#'), 16).ok())
                    .unwrap_or(0x46b4e6);
                Some(
                    div()
                        .absolute()
                        .left(px(rect.left as f32 * scale))
                        .top(px(rect.top as f32 * scale))
                        .w(px((rect.right - rect.left) as f32 * scale))
                        .h(px((rect.bottom - rect.top) as f32 * scale))
                        .overflow_hidden()
                        .border_2()
                        .border_color(rgb(color))
                        .when(selected, |region| {
                            region.bg(rgb(color).opacity(0.15)).child(
                                div()
                                    .absolute()
                                    .bottom_0()
                                    .right_0()
                                    .size(px(10.))
                                    .bg(rgb(0xffffff)),
                            )
                        })
                        .child(
                            div()
                                .absolute()
                                .top_0()
                                .left_0()
                                .px_1()
                                .bg(rgb(if selected { 0xf4f5f9 } else { 0x262a31 }))
                                .text_color(rgb(if selected { 0x15171b } else { 0xe3e7ea }))
                                .text_xs()
                                .child(format!("{:02}", index + 1)),
                        ),
                )
            })
            .collect::<Vec<_>>();
        div()
            .relative()
            .overflow_hidden()
            .bg(rgb(0x17191e))
            .cursor_crosshair()
            .debug_selector(|| "SIM-BOX-CANVAS".into())
            .w(px((width as f32 * scale).max(1.)))
            .h(px((height as f32 * scale).max(1.)))
            .border_1()
            .border_color(rgb(if self.focus.is_focused(window) {
                0x66adff
            } else {
                0x484e57
            }))
            .on_children_prepainted(move |children, _, _| bounds.set(children.first().copied()))
            .on_mouse_down(MouseButton::Left, cx.listener(Self::begin))
            .on_mouse_move(cx.listener(|this, event: &MouseMoveEvent, window, cx| {
                if event.pressed_button == Some(MouseButton::Left) {
                    this.drag(event.position, window, cx);
                }
            }))
            .on_mouse_up(
                MouseButton::Left,
                cx.listener(|this, event: &MouseUpEvent, window, cx| {
                    this.drag(event.position, window, cx);
                    this.gesture = None;
                }),
            )
            .on_mouse_up_out(
                MouseButton::Left,
                cx.listener(|this, event: &MouseUpEvent, window, cx| {
                    this.drag(event.position, window, cx);
                    this.gesture = None;
                }),
            )
            .child(div().size_full().relative().children(regions))
    }
}

impl Render for BoundingBoxEditor {
    fn render(&mut self, window: &mut Window, cx: &mut Context<Self>) -> impl IntoElement {
        let [width, height] = self.draft.dimensions;
        let count = self.draft.regions.len();
        let selection = self
            .selected
            .and_then(|index| {
                let rect = Rect::read(self.draft.regions.get(index)?)?;
                Some(format!(
                    "Box {} of {count}   ·   X {}   Y {}   ·   {} × {}",
                    index + 1,
                    rect.left,
                    rect.top,
                    rect.right - rect.left,
                    rect.bottom - rect.top
                ))
            })
            .unwrap_or_else(|| "No boxes".to_owned());
        let border = cx.theme().colors().border;
        let field = |label: &'static str, editor: &Entity<Editor>, height: f32| {
            v_flex()
                .gap_1()
                .flex_1()
                .child(Label::new(label).size(LabelSize::Small))
                .child(
                    div()
                        .id(label)
                        .role(Role::Group)
                        .aria_label(label)
                        .rounded_sm()
                        .border_1()
                        .border_color(border)
                        .p_1()
                        .h(px(height))
                        .overflow_hidden()
                        .child(editor.clone()),
                )
        };
        v_flex()
            .id("sim-box-editor")
            .debug_selector(|| "SIM-BOX-EDITOR".into())
            .track_focus(&self.focus)
            .role(Role::Dialog)
            .aria_label(format!(
                "Edit bounding boxes, {width} by {height}, {selection}"
            ))
            .key_context(crate::SIM_TEXT_INPUT_KEY_CONTEXT)
            .on_action(cx.listener(|_, _: &menu::Cancel, _, cx| cx.emit(DismissEvent)))
            .on_key_down(cx.listener(Self::key))
            .w(px(
                (f32::from(window.viewport_size().width) - 40.).clamp(300., 740.)
            ))
            .max_h(px(
                (f32::from(window.viewport_size().height) - 80.).max(200.)
            ))
            .overflow_y_scroll()
            .elevation_3(cx)
            .p_4()
            .gap_2()
            .child(
                h_flex()
                    .justify_between()
                    .child(Label::new(format!(
                        "Bounding boxes   ·   {width} × {height}"
                    )))
                    .child(
                        h_flex()
                            .gap_1()
                            .child(self.button(Edit::Previous, cx))
                            .child(self.button(Edit::Next, cx))
                            .child(self.button(Edit::Add, cx))
                            .child(self.button(Edit::Delete, cx)),
                    ),
            )
            .child(
                h_flex()
                    .justify_center()
                    .flex_none()
                    .child(self.canvas(window, cx)),
            )
            .child(
                Label::new("Drag to draw or move. Drag the white corner to resize.")
                    .size(LabelSize::Small),
            )
            .child(
                Label::new("N adds a box. [ and ] select. Arrows move. Shift + arrows resize.")
                    .size(LabelSize::Small),
            )
            .child(
                h_flex()
                    .justify_between()
                    .child(Label::new(selection))
                    .when(self.selected.is_some(), |row| {
                        row.child(self.button(Edit::ToggleType, cx))
                    }),
            )
            .when(self.selected.is_some(), |panel| {
                panel.child(
                    h_flex()
                        .items_start()
                        .gap_3()
                        .child(field("Description", &self.description, 72.))
                        .when(self.is_text(), |row| {
                            row.child(field("Text", &self.text, 28.))
                        })
                        .child(field("Palette", &self.palette, 28.)),
                )
            })
            .when_some(self.error.clone(), |panel, error| {
                panel.child(
                    div()
                        .id("sim-box-error")
                        .debug_selector(|| "SIM-BOX-ERROR".into())
                        .role(Role::Alert)
                        .aria_label(error.clone())
                        .child(Label::new(error).color(Color::Error)),
                )
            })
            .child(
                h_flex()
                    .justify_end()
                    .gap_2()
                    .child(self.button(Edit::Cancel, cx))
                    .child(self.button(Edit::Apply, cx)),
            )
    }
}
