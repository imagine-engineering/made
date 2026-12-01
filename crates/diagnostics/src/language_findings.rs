use crate::{
    ProjectDiagnosticsEditor,
    findings_tree::{FindingsTree, TreeAction, TreeKey, node},
};
use anyhow::{Context as _, ensure};
use collections::HashMap;
use editor::{Editor, SelectionEffects, scroll::Autoscroll};
use gpui::{AnyElement, App, Context, IntoElement, Window, px, relative};
use language_tools::language_tool_tree::{LanguageToolNodeId, LanguageToolTreeOptions};
use project::{ProjectItem, ProjectPath};
use sha2::{Digest as _, Sha256};
use std::{ops::Range, rc::Rc};
use text::{BufferId, OffsetRangeExt as _};
use ui::{IconName, TintColor, prelude::*};
use util::ResultExt as _;
use workspace::{Workspace, item::Item as _};

#[derive(Clone)]
struct LanguageFinding {
    path: ProjectPath,
    buffer: BufferId,
    range: Range<text::Anchor>,
    line: u32,
    diagnostic: language::Diagnostic,
}

pub(crate) struct LanguageFindings {
    pub(crate) current_file: Option<ProjectPath>,
    current_only: bool,
    wide: bool,
    show_details: bool,
    project_tree: FindingsTree,
    file_tree: FindingsTree,
    findings: HashMap<LanguageToolNodeId, LanguageFinding>,
    suffixes: Rc<HashMap<LanguageToolNodeId, String>>,
    navigation_error: Option<String>,
}

impl LanguageFindings {
    pub(crate) fn new(cx: &mut App) -> Self {
        Self {
            current_file: None,
            current_only: false,
            wide: false,
            show_details: true,
            project_tree: FindingsTree::new(cx.focus_handle()),
            file_tree: FindingsTree::new(cx.focus_handle()),
            findings: HashMap::default(),
            suffixes: Rc::default(),
            navigation_error: None,
        }
    }

    fn tree(&self) -> &FindingsTree {
        if self.current_only {
            &self.file_tree
        } else {
            &self.project_tree
        }
    }

    fn tree_mut(&mut self) -> &mut FindingsTree {
        if self.current_only {
            &mut self.file_tree
        } else {
            &mut self.project_tree
        }
    }
}

impl ProjectDiagnosticsEditor {
    pub(crate) fn active_source_file(workspace: &Workspace, cx: &App) -> Option<ProjectPath> {
        let editor = workspace.active_item_as::<Editor>(cx)?;
        let editor = editor.read(cx);
        editor
            .buffer()
            .read(cx)
            .is_singleton()
            .then(|| editor.active_project_path(cx))?
    }

    pub(crate) fn set_current_source_file(&mut self, path: ProjectPath, cx: &mut Context<Self>) {
        if self.language_findings.current_file.as_ref() != Some(&path) {
            self.language_findings.current_file = Some(path);
            self.language_findings.file_tree.clear();
            if self.update_excerpts_task.is_none() {
                self.rebuild_language_findings(cx);
            }
        }
    }

    pub(crate) fn focus_language_tree(&self, window: &mut Window, cx: &mut App) {
        self.language_findings.tree().focus(window, cx);
    }

    pub(crate) fn rebuild_language_findings(&mut self, cx: &mut Context<Self>) {
        let buffer = self.multibuffer.read(cx);
        let mut roots = Vec::new();
        let mut current = Vec::new();
        let mut findings = HashMap::default();
        let mut suffixes = HashMap::default();
        for (&buffer_id, entries) in &self.diagnostics {
            let Some(buffer) = buffer.buffer(buffer_id) else {
                continue;
            };
            let buffer = buffer.read(cx);
            let Some(path) = buffer.project_path(cx) else {
                continue;
            };
            let snapshot = buffer.snapshot();
            let file_key = format!(
                "lsp:{}:{}",
                path.worktree_id.to_usize(),
                path.path.as_unix_str()
            );
            let mut duplicate_counts = HashMap::<String, usize>::default();
            let mut children = Vec::new();
            for entry in entries {
                let diagnostic = &entry.diagnostic;
                let icon = match diagnostic.severity {
                    lsp::DiagnosticSeverity::ERROR => IconName::XCircle,
                    lsp::DiagnosticSeverity::WARNING if self.include_warnings => IconName::Warning,
                    _ => continue,
                };
                if !diagnostic.is_primary {
                    continue;
                }
                let identity = format!(
                    "{:?}:{:?}:{:?}:{}",
                    diagnostic.source, diagnostic.code, diagnostic.severity, diagnostic.message,
                );
                let occurrence = duplicate_counts.entry(identity.clone()).or_default();
                let id = LanguageToolNodeId(format!(
                    "{file_key}:{:x}:{occurrence}",
                    Sha256::digest(identity.as_bytes()),
                ));
                *occurrence += 1;
                let line = entry.range.to_point(&snapshot).start.row + 1;
                let headline = diagnostic
                    .message
                    .lines()
                    .find(|line| !line.trim().is_empty())
                    .map(str::trim)
                    .unwrap_or("Diagnostic");
                let mut row = node(id.clone(), headline.to_owned(), None, icon, vec![]);
                row.accessibility_label =
                    format!("{:?}, {headline}, line {line}", diagnostic.severity);
                children.push(row);
                suffixes.insert(id.clone(), format!(":{line}"));
                findings.insert(
                    id,
                    LanguageFinding {
                        path: path.clone(),
                        buffer: buffer_id,
                        range: entry.range.clone(),
                        line,
                        diagnostic: diagnostic.clone(),
                    },
                );
            }
            if children.is_empty() {
                continue;
            }
            let file_id = LanguageToolNodeId(file_key);
            suffixes.insert(file_id.clone(), children.len().to_string());
            let file_path = path.path.as_std_path();
            let file_name = file_path
                .file_name()
                .map(|name| name.to_string_lossy().into_owned())
                .unwrap_or_else(|| file_path.display().to_string());
            let directory = file_path
                .parent()
                .filter(|directory| !directory.as_os_str().is_empty())
                .map(|directory| directory.display().to_string());
            let mut root = node(file_id, file_name, directory, IconName::FileCode, children);
            let count = root.children.len();
            let noun = if count == 1 { "finding" } else { "findings" };
            root.accessibility_label
                .push_str(&format!(", {count} {noun}"));
            if self.language_findings.current_file.as_ref() == Some(&path) {
                current.push(root.clone());
            }
            roots.push((path, root));
        }
        roots.sort_by(|(first, _), (second, _)| first.cmp(second));
        self.language_findings
            .project_tree
            .replace(roots.into_iter().map(|(_, root)| root).collect());
        self.language_findings.file_tree.replace(current);
        self.language_findings.findings = findings;
        self.language_findings.suffixes = Rc::new(suffixes);
    }

    fn language_tree_action(
        &mut self,
        action: &TreeAction,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) {
        let state = &mut self.language_findings;
        state.navigation_error = None;
        let activate = match action {
            TreeAction::Click(id, clicks) => {
                state.tree_mut().select(id.clone());
                state.tree().focus(window, cx);
                state.show_details = true;
                *clicks > 1
            }
            TreeAction::Toggle(id) => {
                state.tree_mut().toggle(id);
                state.tree().focus(window, cx);
                false
            }
            TreeAction::Key(event) => {
                let key = state.tree_mut().key(event);
                if matches!(key, TreeKey::Ignored) {
                    return;
                }
                state.show_details = true;
                cx.stop_propagation();
                window.prevent_default();
                matches!(key, TreeKey::Activate)
            }
        };
        if activate {
            if let Some(finding) = state
                .tree()
                .selected()
                .and_then(|id| state.findings.get(id))
                .cloned()
            {
                self.open_language_finding(finding, window, cx);
            } else {
                self.language_findings.tree_mut().activate_branch();
            }
        }
        cx.notify();
    }

    fn open_language_finding(
        &mut self,
        finding: LanguageFinding,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) {
        let workspace = self.workspace.clone();
        cx.spawn_in(window, async move |this, cx| {
            let result = async {
                let task = workspace.update_in(cx, |workspace, window, cx| {
                    workspace.open_path(finding.path.clone(), None, true, window, cx)
                })?;
                let item = task.await?;
                let editor = item
                    .downcast::<Editor>()
                    .context("The source editor is unavailable")?;
                editor.update_in(cx, |editor, window, cx| {
                    let buffer = editor.buffer().read(cx);
                    let snapshot = buffer.snapshot(cx);
                    let start = snapshot
                        .anchor_in_buffer(finding.range.start)
                        .context("The finding range changed")?;
                    let end = snapshot
                        .anchor_in_buffer(finding.range.end)
                        .context("The finding range changed")?;
                    ensure!(
                        start.buffer_id() == Some(finding.buffer)
                            && end.buffer_id() == Some(finding.buffer),
                        "The diagnostic belongs to a different source revision"
                    );
                    editor.change_selections(
                        SelectionEffects::scroll(Autoscroll::center()),
                        window,
                        cx,
                        |selections| selections.select_anchor_ranges([start..end]),
                    );
                    Ok::<_, anyhow::Error>(())
                })??;
                Ok::<_, anyhow::Error>(())
            }
            .await;
            if let Err(error) = result {
                this.update(cx, |this, cx| {
                    this.language_findings.navigation_error = Some(error.to_string());
                    cx.notify();
                })
                .log_err();
            }
        })
        .detach();
    }

    pub(crate) fn render_language_findings(&self, cx: &mut Context<Self>) -> AnyElement {
        let state = &self.language_findings;
        let selected = state
            .tree()
            .selected()
            .and_then(|id| state.findings.get(id))
            .cloned();
        let current_only = state.current_only;
        let wide = state.wide;
        let has_current_file = state.current_file.is_some();
        let (errors, warnings) = state
            .findings
            .values()
            .filter(|finding| !current_only || state.current_file.as_ref() == Some(&finding.path))
            .fold((0, 0), |(errors, warnings), finding| {
                if finding.diagnostic.severity == lsp::DiagnosticSeverity::ERROR {
                    (errors + 1, warnings)
                } else {
                    (errors, warnings + 1)
                }
            });
        let error_label = if errors == 1 { "error" } else { "errors" };
        let warning_label = if warnings == 1 { "warning" } else { "warnings" };
        let suffixes = state.suffixes.clone();
        let tree = state.tree().render(
            "Language findings",
            LanguageToolTreeOptions::with_row_end(Some(px(64.)), move |row| {
                suffixes.get(&row.id).map(|suffix| {
                    Label::new(suffix.clone())
                        .color(Color::Muted)
                        .size(LabelSize::Small)
                        .into_any_element()
                })
            }),
            cx.listener(Self::language_tree_action),
        );
        let details_open = state.show_details;
        let details = selected.map(|finding| {
            let source = finding
                .diagnostic
                .source
                .as_deref()
                .unwrap_or("Language server");
            let open = finding.clone();
            v_flex()
                .id("language-finding-detail")
                .min_w_0()
                .overflow_y_scroll()
                .p_2()
                .gap_2()
                .child(
                    h_flex()
                        .min_w_0()
                        .flex_wrap()
                        .gap_2()
                        .justify_between()
                        .child(
                            Label::new(format!(
                                "{}:{}",
                                finding.path.path.as_unix_str(),
                                finding.line
                            ))
                            .color(Color::Muted)
                            .size(LabelSize::Small),
                        )
                        .child(
                            Button::new("open-diagnostic-source", "Open source")
                                .size(ButtonSize::Compact)
                                .tab_index(0_isize)
                                .on_click(cx.listener(move |this, _, window, cx| {
                                    this.open_language_finding(open.clone(), window, cx)
                                })),
                        ),
                )
                .child(Label::new(finding.diagnostic.message.clone()))
                .child(
                    Label::new(format!(
                        "{source} · {}",
                        if finding.diagnostic.is_disk_based {
                            "Saved-file observation"
                        } else {
                            "Editor observation"
                        }
                    ))
                    .size(LabelSize::Small)
                    .color(Color::Muted),
                )
                .into_any_element()
        });
        let has_details = details.is_some();
        let entity = cx.weak_entity();
        v_flex()
            .size_full()
            .min_h_0()
            .min_w_0()
            .on_children_prepainted(move |bounds, window, cx| {
                let Some(scope) = bounds.first() else { return };
                let next = scope.size.width >= window.rem_size() * 44.;
                if next != wide {
                    let entity = entity.clone();
                    cx.defer(move |cx| {
                        entity
                            .update(cx, |this, cx| {
                                this.language_findings.wide = next;
                                cx.notify();
                            })
                            .log_err();
                    });
                }
            })
            .child(
                h_flex()
                    .w_full()
                    .min_w_0()
                    .flex_shrink_0()
                    .flex_wrap()
                    .gap_1()
                    .px_2()
                    .py_1()
                    .children(
                        [(true, "Current file"), (false, "Project")]
                            .into_iter()
                            .map(|(current, label)| {
                                Button::new(label, label)
                                    .size(ButtonSize::Compact)
                                    .toggle_state(current_only == current)
                                    .selected_style(ButtonStyle::Tinted(TintColor::Accent))
                                    .disabled(current && !has_current_file)
                                    .tab_index(0_isize)
                                    .on_click(cx.listener(move |this, _, window, cx| {
                                        this.language_findings.current_only = current;
                                        this.focus_language_tree(window, cx);
                                        cx.notify();
                                    }))
                            }),
                    )
                    .child(
                        Label::new(format!(
                            "{errors} {error_label} · {warnings} {warning_label}"
                        ))
                        .size(LabelSize::Small)
                        .color(Color::Muted),
                    )
                    .when(current_only, |row| {
                        row.when_some(state.current_file.as_ref(), |row, path| {
                            row.child(
                                Label::new(path.path.as_unix_str().to_owned())
                                    .color(Color::Muted)
                                    .truncate(),
                            )
                        })
                    }),
            )
            .when_some(state.navigation_error.as_ref(), |view, error| {
                view.child(Label::new(error.clone()).color(Color::Error))
            })
            .when(errors + warnings == 0, |view| {
                view.child(Label::new("No problems in the selected scope").color(Color::Muted))
            })
            .child(
                v_flex()
                    .when(wide, |body| body.flex_row())
                    .min_h_0()
                    .flex_1()
                    .child(v_flex().flex_1().min_h_0().min_w_0().child(tree))
                    .when(!wide && has_details, |body| {
                        body.child(
                            Button::new(
                                "toggle-language-finding-detail",
                                if details_open {
                                    "Hide details"
                                } else {
                                    "Show details"
                                },
                            )
                            .size(ButtonSize::Compact)
                            .tab_index(0_isize)
                            .on_click(cx.listener(|this, _, _, cx| {
                                this.language_findings.show_details =
                                    !this.language_findings.show_details;
                                cx.notify();
                            })),
                        )
                    })
                    .when_some(details.filter(|_| wide || details_open), |body, details| {
                        body.child(
                            v_flex()
                                .min_h_0()
                                .min_w_0()
                                .when(wide, |pane| pane.w(relative(0.43)).border_l_1())
                                .when(!wide, |pane| pane.max_h(px(220.)).border_t_1())
                                .border_color(cx.theme().colors().border)
                                .child(details),
                        )
                    }),
            )
            .into_any_element()
    }
}
