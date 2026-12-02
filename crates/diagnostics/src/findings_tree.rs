use gpui::{AnyElement, App, FocusHandle, IntoElement, KeyDownEvent, ScrollStrategy, Window};
use language_tools::language_tool_tree::{
    LanguageToolNode, LanguageToolNodeId, LanguageToolSnapshot, LanguageToolTreeHost,
    LanguageToolTreeOptions, LanguageToolTreeScrollHandle, language_tool_tree,
};
use std::rc::Rc;
use ui::{IconName, prelude::*};

pub(crate) struct FindingsTree {
    host: LanguageToolTreeHost,
    focus: FocusHandle,
}

pub(crate) enum TreeAction {
    Click(LanguageToolNodeId, usize),
    Toggle(LanguageToolNodeId),
    Key(KeyDownEvent),
}

pub(crate) enum TreeKey {
    Ignored,
    Changed,
    Activate,
}

impl FindingsTree {
    pub(crate) fn new(focus: FocusHandle) -> Self {
        Self {
            host: LanguageToolTreeHost::with_focus_handle(focus.clone()),
            focus,
        }
    }

    pub(crate) fn replace(&mut self, roots: Vec<LanguageToolNode>) {
        let initial = self.host.visible_rows().is_empty();
        let first_branch = roots.first().filter(|root| !root.children.is_empty());
        let first_branch = first_branch.map(|root| root.id.clone());
        self.host.replace_snapshot(LanguageToolSnapshot {
            roots,
            ..Default::default()
        });
        if initial && let Some(branch) = first_branch {
            self.host.expand_nodes([branch]);
        }
    }

    pub(crate) fn clear(&mut self) {
        self.replace(Vec::new());
    }

    pub(crate) fn visible_row_count(&self) -> usize {
        self.host.visible_rows().len()
    }

    pub(crate) fn selected(&self) -> Option<&LanguageToolNodeId> {
        self.host.selected()
    }

    pub(crate) fn select(&mut self, id: LanguageToolNodeId) {
        self.host.select(id);
    }

    pub(crate) fn reveal(&mut self, id: LanguageToolNodeId) {
        self.host.expand_and_select(id);
        self.host.reveal_selection(ScrollStrategy::Top);
    }

    pub(crate) fn toggle(&mut self, id: &LanguageToolNodeId) {
        self.host.toggle(id);
    }

    pub(crate) fn activate_branch(&mut self) {
        self.host.toggle_selected();
    }

    pub(crate) fn keep_selection_visible(&self) {
        self.host.reveal_selection(ScrollStrategy::Center);
    }

    pub(crate) fn focus(&self, window: &mut Window, cx: &mut App) {
        self.focus.focus(window, cx);
    }

    #[cfg(test)]
    pub(crate) fn focus_handle(&self) -> FocusHandle {
        self.focus.clone()
    }

    #[cfg(test)]
    pub(crate) fn scroll_offset(&self) -> gpui::Pixels {
        self.host.scroll_handle().0.borrow().base_handle.offset().y
    }

    pub(crate) fn key(&mut self, event: &KeyDownEvent) -> TreeKey {
        let modifiers = event.keystroke.modifiers;
        if modifiers.control || modifiers.alt || modifiers.platform || modifiers.shift {
            return TreeKey::Ignored;
        }
        match event.keystroke.key.as_str() {
            "up" => self.host.select_previous(),
            "down" => self.host.select_next(),
            "home" => self.host.select_first(),
            "end" => self.host.select_last(),
            "left" => {
                if self
                    .selected()
                    .is_some_and(|id| self.host.expanded().contains(id))
                {
                    self.host.toggle_selected();
                } else {
                    self.host.select_parent();
                }
            }
            "right" => {
                if self
                    .selected()
                    .is_some_and(|id| self.host.expanded().contains(id))
                {
                    self.host.select_first_child();
                } else {
                    self.host.toggle_selected();
                }
            }
            "enter" | "space" => return TreeKey::Activate,
            _ => return TreeKey::Ignored,
        }
        self.host.reveal_selection(ScrollStrategy::Center);
        TreeKey::Changed
    }

    pub(crate) fn render(
        &self,
        label: &'static str,
        options: LanguageToolTreeOptions,
        action: impl Fn(&TreeAction, &mut Window, &mut App) + 'static,
    ) -> AnyElement {
        let action = Rc::new(action);
        ui::v_flex()
            .id(label)
            .aria_label(label)
            .min_w_0()
            .min_h_0()
            .flex_1()
            .w_full()
            .track_focus(&self.focus)
            .tab_index(0_isize)
            .on_key_down({
                let action = action.clone();
                move |event, window, cx| action(&TreeAction::Key(event.clone()), window, cx)
            })
            .child(language_tool_tree(
                self.host.visible_rows_snapshot(),
                self.selected().cloned(),
                options
                    .compact_secondary_labels()
                    .icon_color(|icon| match icon {
                        IconName::XCircle => Color::Error,
                        IconName::Warning => Color::Warning,
                        IconName::Check => Color::Success,
                        _ => Color::Muted,
                    }),
                LanguageToolTreeScrollHandle::Compact(self.host.scroll_handle().clone()),
                {
                    let action = action.clone();
                    move |id, clicks, window, cx| action(&TreeAction::Click(id, clicks), window, cx)
                },
                {
                    let action = action.clone();
                    move |id, window, cx| action(&TreeAction::Toggle(id), window, cx)
                },
                |_, _, _, _| {},
            ))
            .into_any_element()
    }
}

pub(crate) fn node(
    id: LanguageToolNodeId,
    label: String,
    secondary_label: Option<String>,
    icon: IconName,
    children: Vec<LanguageToolNode>,
) -> LanguageToolNode {
    let accessibility_label = secondary_label.as_ref().map_or_else(
        || label.clone(),
        |secondary| format!("{label}, {secondary}"),
    );
    LanguageToolNode {
        id,
        label,
        secondary_label,
        icon: Some(icon),
        accessibility_label,
        children,
        enabled: true,
        activation_label: None,
    }
}
