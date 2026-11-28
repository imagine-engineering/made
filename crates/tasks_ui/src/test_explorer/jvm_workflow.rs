use super::*;
use gpui::{TestAppContext, VisualTestContext};
use project::jvm_test_provider::JvmTestBuildTool;
use settings::WorktreeId;
use std::time::{Duration, Instant};

pub struct JvmWorkflowDebugContext {
    pub project: Entity<Project>,
    pub workspace: Entity<Workspace>,
    pub project_root: std::path::PathBuf,
    pub worktree_id: WorktreeId,
}

pub struct JvmWorkflowDebugTarget {
    pub session: Entity<project::debugger::session::Session>,
    pub process_id: u32,
}

// Passing the Debug phase in keeps the test support dependency directed from Debug UI to Tasks UI.
pub enum JvmWorkflowDebugHooks {
    JavaMain {
        initialize: fn(&mut App),
        run: for<'a> fn(
            JvmWorkflowDebugContext,
            &'a mut VisualTestContext,
        ) -> futures::future::LocalBoxFuture<'a, JvmWorkflowDebugTarget>,
    },
    SelectedJavaTest {
        initialize: fn(&mut App),
        run: for<'a> fn(
            JvmWorkflowDebugContext,
            &'a mut VisualTestContext,
        ) -> futures::future::LocalBoxFuture<'a, ()>,
    },
}

pub async fn run_cached_gradle_workflow(cx: &mut TestAppContext, hooks: JvmWorkflowDebugHooks) {
    selected_java_case_with_debug_hooks(
        cx,
        JvmTestBuildTool::Gradle,
        JavaTestOutcome::CombinedGradleWorkflow,
        JvmWorkflowConnection::Local,
        Some(hooks),
    )
    .await;
}

#[cfg(any(
    all(test, unix),
    all(feature = "jvm-test-actions", target_os = "macos")
))]
fn cached_jvm_fixture_path(name: &str) -> std::path::PathBuf {
    std::path::PathBuf::from(std::env::var_os(name).expect(name))
        .canonicalize()
        .expect(name)
}

#[cfg(all(test, unix))]
async fn start_cached_fixture_jdtls(
    root: &std::path::Path,
    options: serde_json::Value,
    bundles: &[std::path::PathBuf],
    cx: &mut TestAppContext,
) -> (Entity<Project>, WorktreeId, tempfile::TempDir) {
    start_cached_fixture_java_provider(root, options, bundles, None, cx).await
}

#[cfg(all(test, unix))]
async fn start_cached_fixture_java_provider(
    root: &std::path::Path,
    options: serde_json::Value,
    bundles: &[std::path::PathBuf],
    proxy: Option<std::path::PathBuf>,
    cx: &mut TestAppContext,
) -> (Entity<Project>, WorktreeId, tempfile::TempDir) {
    use language::{FakeLspAdapter, Language, LanguageConfig, LanguageMatcher};
    use project::trusted_worktrees::{self, PathTrust, TrustedWorktrees};

    struct FixtureLogger;
    impl log::Log for FixtureLogger {
        fn enabled(&self, metadata: &log::Metadata<'_>) -> bool {
            metadata.level() <= log::Level::Warn && metadata.target().starts_with("project::")
        }

        fn log(&self, record: &log::Record<'_>) {
            if self.enabled(record.metadata()) {
                eprintln!("{}: {}", record.target(), record.args());
            }
        }

        fn flush(&self) {}
    }
    if log::set_logger(&FixtureLogger).is_ok() {
        log::set_max_level(log::LevelFilter::Warn);
    }
    let launcher = cached_jvm_fixture_path("GROOVY_JDTLS_LAUNCHER");
    let provider_java = cached_jvm_fixture_path("GROOVY_LSP_JAVA_HOME");
    let provider_data = tempfile::tempdir().expect("fresh JDTLS provider state");
    let mut arguments = vec![
        format!("--java-executable={}/bin/java", provider_java.display()),
        "-data".to_owned(),
        provider_data.path().display().to_string(),
    ];
    let mut initialization_options = serde_json::json!({
        "settings": {"java": &options},
        "bundles": bundles,
    });
    let executable = if let Some(proxy) = proxy {
        arguments.splice(
            ..0,
            [
                provider_data.path().display().to_string(),
                launcher.display().to_string(),
            ],
        );
        initialization_options["extendedClientCapabilities"]["classFileContentsSupport"] =
            serde_json::Value::Bool(true);
        proxy
    } else {
        launcher
    };
    let settings = serde_json::json!({"lsp": {"jdtls": {
        "binary": {"path": executable, "arguments": arguments,
            "env": {"JAVA_HOME": provider_java, "JAVA_TOOL_OPTIONS": "-Djava.net.preferIPv4Stack=true"}},
        "settings": {"java": &options},
    }}});
    cx.executor().allow_parking();
    cx.update(|cx| {
        let _app_state = workspace::AppState::test(cx);
        cx.update_global::<SettingsStore, _>(|store, cx| {
            store
                .set_user_settings(&settings.to_string(), cx)
                .expect("offline JDTLS fixture settings");
        });
        trusted_worktrees::init(Default::default(), cx);
        editor::init(cx);
        jvm_ui::init(cx);
    });
    let project = Project::test(Arc::new(fs::RealFs::new(None, cx.executor())), [root], cx).await;
    let (worktrees, worktree_id, languages) = project.read_with(cx, |project, cx| {
        let worktrees = project.worktree_store();
        let worktree_id = worktrees
            .read(cx)
            .worktrees()
            .next()
            .expect("JDTLS graph worktree")
            .read(cx)
            .id();
        (worktrees, worktree_id, project.languages().clone())
    });
    cx.read(|cx| TrustedWorktrees::try_get_global(cx).expect("fixture trust"))
        .update(cx, |trust, cx| {
            trust.trust(
                &worktrees,
                collections::HashSet::from_iter([PathTrust::Worktree(worktree_id)]),
                cx,
            );
        });
    languages.add(Arc::new(Language::new(
        LanguageConfig {
            name: "Java".into(),
            matcher: LanguageMatcher {
                path_suffixes: vec!["java".into()],
                ..Default::default()
            }
            .into(),
            ..Default::default()
        },
        None,
    )));
    languages.register_fake_lsp_adapter(
        "Java",
        FakeLspAdapter {
            name: "jdtls",
            initialization_options: Some(initialization_options),
            ..Default::default()
        },
    );
    (project, worktree_id, provider_data)
}

#[cfg(all(test, unix))]
#[gpui::test]
#[ignore = "requires the pinned Java proxy, JDTLS, and a cached Maven Java sources archive"]
async fn cached_maven_java_definition_opens_read_only_attached_source(cx: &mut TestAppContext) {
    let root = cached_jvm_fixture_path("GROOVY_MAVEN_SOURCE_ROOT");
    let settings = cached_jvm_fixture_path("GROOVY_MAVEN_SOURCE_SETTINGS");
    let (project, worktree_id, _provider_data) = start_cached_fixture_java_provider(
        &root,
        serde_json::json!({
            "autobuild": {"enabled": false},
            "configuration": {"maven": {"userSettings": settings}},
            "import": {"gradle": {"enabled": false}, "maven": {
                "enabled": true, "offline": {"enabled": true},
            }},
            "maven": {"downloadSources": false},
            "eclipse": {"downloadSources": false},
        }),
        &[cached_jvm_fixture_path("GROOVY_MAVEN_MODEL_JAR")],
        Some(cached_jvm_fixture_path("GROOVY_JAVA_PROXY")),
        cx,
    )
    .await;
    verify_cached_maven_java_definition(project, worktree_id, &std::env::temp_dir(), cx).await;
}

#[cfg(all(test, feature = "jvm-test-actions", target_os = "macos"))]
#[gpui::test]
#[ignore = "requires a disposable Linux ARM64 Docker host with the pinned Java proxy and cached Maven source"]
async fn docker_maven_java_definition_opens_read_only_attached_source(cx: &mut TestAppContext) {
    let container = docker_test_fixture_container(JvmTestBuildTool::Maven);
    let root = std::path::Path::new("/workspaces/maven");
    let (project, worktree_id) = connect_ordered_jvm_task_fixture(root, &container, cx).await;
    let languages = project.read_with(cx, |project, _| project.languages().clone());
    languages.add(Arc::new(language::Language::new(
        language::LanguageConfig {
            name: "Java".into(),
            matcher: language::LanguageMatcher {
                path_suffixes: vec!["java".into()],
                ..Default::default()
            }
            .into(),
            ..Default::default()
        },
        None,
    )));
    languages.register_fake_lsp_adapter(
        "Java",
        language::FakeLspAdapter {
            name: "jdtls",
            ..Default::default()
        },
    );
    verify_cached_maven_java_definition(
        project,
        worktree_id,
        std::path::Path::new("/qualification/state/tmp"),
        cx,
    )
    .await;
}

#[cfg(all(test, unix))]
async fn verify_cached_maven_java_definition(
    project: Entity<Project>,
    worktree_id: WorktreeId,
    cache_root: &std::path::Path,
    cx: &mut TestAppContext,
) {
    use editor::{SelectionEffects, actions::GoToDefinition};
    use futures::FutureExt as _;
    use language::{Capability, LocalFile as _, Point};
    use project::jvm_project::JdtlsImportedBuildKind;

    let expected = std::fs::read_to_string(cached_jvm_fixture_path("GROOVY_MAVEN_ATTACHED_SOURCE"))
        .expect("exact cached dependency source");
    let java_project_path = project::ProjectPath {
        worktree_id,
        path: util::rel_path::RelPath::from_unix_str("src/main/java/evidence/ArtifactProbe.java")
            .expect("Maven fixture source path")
            .into_arc(),
    };
    let (buffer, _open) = project
        .update(cx, |project, cx| {
            project.open_buffer_with_lsp(java_project_path.clone(), cx)
        })
        .await
        .expect("attach the host Java language server");
    let contents = buffer.read_with(cx, |buffer, _| buffer.text());
    let (row, column) = contents
        .lines()
        .enumerate()
        .find_map(|(row, line)| {
            line.find("StringUtils.trim")
                .map(|column| (row, column + 2))
        })
        .expect("Maven dependency reference");
    let position = Point::new(row as u32, column as u32);
    assert_ne!(
        buffer.read_with(cx, |buffer, _| buffer.capability()),
        Capability::ReadOnly
    );
    let store = project.read_with(cx, |project, _| project.lsp_store());
    let deadline = Instant::now() + Duration::from_secs(75);
    let mut refresh_at = Instant::now();
    loop {
        cx.run_until_parked();
        if store.read_with(cx, |store, _| {
            store
                .jdtls_project_snapshot(worktree_id)
                .is_some_and(|(snapshot, current)| {
                    current
                        && snapshot.projects.iter().any(|project| {
                            project.membership.is_imported()
                                && project.imported_build_kind == JdtlsImportedBuildKind::Maven
                        })
                })
        }) {
            break;
        }
        assert!(
            Instant::now() < deadline,
            "pinned JDTLS did not import the Maven fixture"
        );
        if Instant::now() >= refresh_at {
            store.update(cx, |store, cx| store.refresh_jdtls_project(worktree_id, cx));
            refresh_at = Instant::now() + Duration::from_secs(1);
        }
        cx.background_executor
            .timer(Duration::from_millis(100))
            .await;
    }

    let definition_deadline = Instant::now() + Duration::from_secs(30);
    loop {
        let request = project
            .update(cx, |project, cx| project.definitions(&buffer, position, cx))
            .fuse();
        let timeout = cx.background_executor.timer(Duration::from_secs(15)).fuse();
        futures::pin_mut!(request, timeout);
        let definitions = futures::select_biased! {
            result = request => result.expect("request Java source definition").unwrap_or_default(),
            () = timeout => panic!("Java source definition did not complete"),
        };
        if !definitions.is_empty() {
            assert_eq!(definitions.len(), 1, "one cached source destination");
            break;
        }
        assert!(
            Instant::now() < definition_deadline,
            "JDTLS did not resolve the cached source"
        );
        cx.background_executor
            .timer(Duration::from_millis(100))
            .await;
    }

    let (container, cx) =
        cx.add_window_view(|window, cx| workspace::MultiWorkspace::test_new(project, window, cx));
    let workspace = container.read_with(cx, |container, _| container.workspace().clone());
    let origin = workspace
        .update_in(cx, |workspace, window, cx| {
            workspace.open_path(java_project_path, None, true, window, cx)
        })
        .await
        .expect("open Java in the workspace")
        .downcast::<editor::Editor>()
        .expect("source editor");
    let navigation = origin.update_in(cx, |editor, window, cx| {
        editor.change_selections(SelectionEffects::no_scroll(), window, cx, |selections| {
            selections.select_ranges([position..position])
        });
        editor.go_to_definition(&GoToDefinition::default(), window, cx)
    });
    navigation.await.expect("execute Go to Definition");
    cx.run_until_parked();
    let (project, source) = workspace.read_with(cx, |workspace, cx| {
        let destination = workspace.active_item(cx).expect("the destination editor");
        let editor = destination
            .downcast::<editor::Editor>()
            .expect("destination editor");
        let target = editor
            .read(cx)
            .buffer()
            .read(cx)
            .as_singleton()
            .expect("dependency source");
        let source = target.read(cx);
        let file = project::File::from_dyn(source.file()).expect("Java proxy source file");
        let path = file.abs_path(cx);
        assert!(
            source.text() == expected,
            "Go to Definition must open the exact attached source at {path:?} ({} vs {} bytes)",
            source.len(),
            expected.len(),
        );
        assert_eq!(
            path.file_name().and_then(|name| name.to_str()),
            Some("StringUtils.java")
        );
        let relative = path
            .strip_prefix(cache_root)
            .expect("project-host proxy cache");
        assert!(
            !file.worktree.read(cx).is_visible(),
            "cache source is outside the project tree"
        );
        assert_eq!(file.is_local, !workspace.project().read(cx).is_remote());
        assert!(relative.starts_with("jdtls_decompiled"));
        assert_eq!(
            source.capability(),
            Capability::ReadOnly,
            "Java proxy source must be read-only"
        );
        (workspace.project().clone(), target)
    });
    let error = project
        .update(cx, |project, cx| project.save_buffer(source, cx))
        .await
        .expect_err("the owning project must refuse to save a generated source");
    assert!(
        format!("{error:#}").contains("Cannot save a read-only source buffer"),
        "{error:#}"
    );
}

#[cfg(all(test, unix))]
#[gpui::test]
#[ignore = "requires pinned JDTLS, its Groovy Maven companion, Kotlin LSP and the cached Maven fixture"]
async fn cached_maven_go_to_definition_opens_kotlin_source(cx: &mut TestAppContext) {
    use editor::{MultiBufferOffset, SelectionEffects, actions::GoToDefinition};
    use language::{FakeLspAdapter, Language, LanguageConfig, LanguageMatcher, LocalFile as _};
    use project::jvm_project::JdtlsImportedBuildKind;

    let root = cached_jvm_fixture_path("GROOVY_MAVEN_NAVIGATION_FIXTURE");
    let kotlin = cached_jvm_fixture_path("GROOVY_KOTLIN_LSP");
    let kotlin_java = cached_jvm_fixture_path("GROOVY_KOTLIN_JAVA_HOME");
    let kotlin_state = tempfile::tempdir().expect("isolated Kotlin state");
    let settings = serde_json::json!({
        "import": {"maven": {"enabled": true, "offline": {"enabled": true}}},
        "configuration": {"updateBuildConfiguration": "automatic"},
        "jdt": {"ls": {"kotlinSupport": {"enabled": true}}}
    });
    let (project, worktree_id, _java_state) = start_cached_fixture_jdtls(
        &root,
        settings,
        &[cached_jvm_fixture_path("GROOVY_MAVEN_MODEL_JAR")],
        cx,
    )
    .await;
    cx.update(|cx| {
        editor::init(cx);
        cx.update_global::<SettingsStore, _>(|store, cx| {
            let mut settings = serde_json::to_value(store.raw_user_settings()).expect("fixture settings");
            settings["lsp"]["jdtls"]["initialization_options"]["extendedClientCapabilities"]
                ["classFileContentsSupport"] = serde_json::Value::Bool(true);
            settings["lsp"]["kotlin-lsp"] = serde_json::json!({
                "binary": {"path": kotlin, "arguments": ["--stdio"], "env": {
                    "JAVA_HOME": kotlin_java,
                    "JAVA_TOOL_OPTIONS": format!("-Didea.system.path={0}/system -Didea.config.path={0}/config -Didea.log.path={0}/log", kotlin_state.path().display()),
                }}
            });
            store.set_user_settings(&settings.to_string(), cx).expect("exact Kotlin binary override");
        });
    });
    let languages = project.read_with(cx, |project, _| project.languages().clone());
    for (name, suffix, grammar) in [
        ("Java", "java", Some(tree_sitter_java::LANGUAGE.into())),
        ("Kotlin", "kt", None),
    ] {
        languages.add(Arc::new(Language::new(
            LanguageConfig {
                name: name.into(),
                matcher: LanguageMatcher {
                    path_suffixes: vec![suffix.into()],
                    ..Default::default()
                }
                .into(),
                ..Default::default()
            },
            grammar,
        )));
    }
    languages.register_fake_lsp_adapter(
        "Kotlin",
        FakeLspAdapter {
            name: "kotlin-lsp",
            ..Default::default()
        },
    );

    let java_path = root.join("application/src/main/java/evidence/Main.java");
    let kotlin_path = root.join("library/src/main/kotlin/evidence/Greeting.kt");
    let (_kotlin_buffer, _kotlin_handle) = project
        .update(cx, |project, cx| {
            project.open_local_buffer_with_lsp(kotlin_path.clone(), cx)
        })
        .await
        .expect("start the preferred Kotlin provider");
    let (java_buffer, _java_handle) = project
        .update(cx, |project, cx| {
            project.open_local_buffer_with_lsp(java_path.clone(), cx)
        })
        .await
        .expect("start JDTLS and open Java");
    let store = project.read_with(cx, |project, _| project.lsp_store());
    let deadline = Instant::now() + Duration::from_secs(90);
    let mut refresh_at = Instant::now();
    loop {
        cx.run_until_parked();
        let ready = store.read_with(cx, |store, _| {
            store
                .jdtls_project_snapshot(worktree_id)
                .is_some_and(|(snapshot, current)| {
                    current
                        && snapshot.projects.iter().any(|project| {
                            project.imported_build_kind == JdtlsImportedBuildKind::Maven
                                && project
                                    .project_references
                                    .iter()
                                    .any(|reference| reference == "library")
                        })
                })
                && store
                    .kotlin_workspace_snapshot(worktree_id)
                    .is_some_and(|(snapshot, current)| current && snapshot.projects.len() >= 2)
        });
        if ready {
            break;
        }
        assert!(
            Instant::now() < deadline,
            "the pinned providers did not admit the Maven dependency and source facts: {:?}",
            store.read_with(cx, |store, _| (
                store
                    .jdtls_project_snapshot(worktree_id)
                    .map(|(snapshot, current)| (
                        snapshot
                            .projects
                            .iter()
                            .map(|project| (
                                project.module_root.clone(),
                                project.imported_build_kind,
                                project.project_references.clone()
                            ))
                            .collect::<Vec<_>>(),
                        current,
                    )),
                store
                    .kotlin_workspace_snapshot(worktree_id)
                    .map(|(snapshot, current)| (snapshot.projects.len(), current,)),
                store.kotlin_workspace_query_failed(worktree_id),
                store.kotlin_workspace_import_failed(worktree_id),
                store
                    .language_server_statuses
                    .values()
                    .map(|status| status.name.clone())
                    .collect::<Vec<_>>(),
            ))
        );
        if Instant::now() >= refresh_at {
            store.update(cx, |store, cx| {
                store.refresh_jdtls_project(worktree_id, cx);
                store.refresh_kotlin_workspace(worktree_id, cx);
            });
            refresh_at = Instant::now() + Duration::from_secs(5);
        }
        cx.background_executor
            .timer(Duration::from_millis(100))
            .await;
    }

    let (java_generation, kotlin_generation) = store.read_with(cx, |store, _| {
        (
            store
                .jdtls_project_snapshot(worktree_id)
                .expect("Java import")
                .0
                .generation,
            store
                .kotlin_workspace_snapshot(worktree_id)
                .expect("Kotlin import")
                .0
                .generation,
        )
    });
    let pom = root.join("library/pom.xml");
    let contents = std::fs::read_to_string(&pom).expect("library POM");
    std::fs::write(
        pom,
        format!("{contents}\n<!-- Reimport without a classpath change. -->\n"),
    )
    .expect("edit the disposable POM");
    let deadline = Instant::now() + Duration::from_secs(30);
    loop {
        cx.run_until_parked();
        let snapshots = store.read_with(cx, |store, _| {
            (
                store
                    .jdtls_project_snapshot(worktree_id)
                    .map(|(snapshot, current)| (snapshot.generation, current)),
                store
                    .kotlin_workspace_snapshot(worktree_id)
                    .map(|(snapshot, current)| (snapshot.generation, current)),
            )
        });
        if snapshots
            .0
            .is_some_and(|(generation, current)| current && generation > java_generation)
            && snapshots
                .1
                .is_some_and(|(generation, current)| current && generation > kotlin_generation)
        {
            break;
        }
        assert!(
            Instant::now() < deadline,
            "Maven provider facts did not refresh after reimport: {snapshots:?}"
        );
        cx.background_executor
            .timer(Duration::from_millis(100))
            .await;
    }

    let java_project_path = project.read_with(cx, |project, cx| {
        project
            .find_project_path(&java_path, cx)
            .expect("Java project path")
    });
    let source = java_buffer.read_with(cx, |buffer, _| buffer.text());
    let position = MultiBufferOffset(source.find("Greeting").expect("Kotlin type reference") + 2);
    let (row, line) = source
        .lines()
        .enumerate()
        .find(|(_, line)| line.contains("new Greeting()"))
        .expect("Java constructor reference");
    let java_server = store.read_with(cx, |store, _| {
        let (snapshot, _) = store
            .jdtls_project_snapshot(worktree_id)
            .expect("Java import");
        store
            .language_server_for_id(snapshot.server_id)
            .expect("running Java server")
    });
    let raw_definition = java_server
        .request::<lsp::request::GotoDefinition>(
            lsp::GotoDefinitionParams {
                text_document_position_params: lsp::TextDocumentPositionParams {
                    text_document: lsp::TextDocumentIdentifier {
                        uri: lsp::Uri::from_file_path(&java_path).expect("Java fixture URI"),
                    },
                    position: lsp::Position::new(
                        row as u32,
                        (line.find("Greeting").expect("Kotlin type reference") + 2) as u32,
                    ),
                },
                work_done_progress_params: Default::default(),
                partial_result_params: Default::default(),
            },
            Duration::from_secs(15),
        )
        .await
        .into_response()
        .expect("JDTLS definition request")
        .expect("JDTLS resolved the compiled class");
    let uri = match &raw_definition {
        lsp::GotoDefinitionResponse::Scalar(location) => Some(&location.uri),
        lsp::GotoDefinitionResponse::Array(locations) => {
            locations.first().map(|location| &location.uri)
        }
        lsp::GotoDefinitionResponse::Link(links) => links.first().map(|link| &link.target_uri),
    };
    assert_eq!(uri.expect("JDTLS classfile URI").scheme(), "jdt");

    let (container, cx) =
        cx.add_window_view(|window, cx| workspace::MultiWorkspace::test_new(project, window, cx));
    let workspace = container.read_with(cx, |container, _| container.workspace().clone());
    let java_item = workspace
        .update_in(cx, |workspace, window, cx| {
            workspace.open_path(java_project_path, None, true, window, cx)
        })
        .await
        .expect("open Java in the workbench");
    let java_editor = java_item.downcast::<editor::Editor>().expect("Java Editor");
    let navigation = java_editor.update_in(cx, |editor, window, cx| {
        editor.change_selections(SelectionEffects::no_scroll(), window, cx, |selections| {
            selections.select_ranges([position..position])
        });
        editor.go_to_definition(&GoToDefinition::default(), window, cx)
    });
    navigation.await.expect("execute Go to Definition");
    workspace.read_with(cx, |workspace, cx| {
        let item = workspace.active_item(cx).expect("the destination editor");
        let editor = item
            .downcast::<editor::Editor>()
            .expect("destination editor");
        let buffer = editor
            .read(cx)
            .buffer()
            .read(cx)
            .as_singleton()
            .expect("one destination buffer");
        let file =
            project::File::from_dyn(buffer.read(cx).file()).expect("a project source destination");
        assert_eq!(file.abs_path(cx), kotlin_path);
    });
}

#[cfg(all(test, unix))]
async fn mount_dependencies_panel(
    project: Entity<Project>,
    cx: &mut TestAppContext,
) -> (
    Entity<Workspace>,
    Entity<jvm_ui::DependenciesPanel>,
    &mut VisualTestContext,
) {
    use jvm_ui::DependenciesPanel;

    let (container, cx) =
        cx.add_window_view(|window, cx| workspace::MultiWorkspace::test_new(project, window, cx));
    let workspace = container.read_with(cx, |container, _| container.workspace().clone());
    let async_cx = cx.update(|window, cx| window.to_async(cx));
    let panel = DependenciesPanel::load(workspace.downgrade(), async_cx)
        .await
        .expect("existing Dependencies panel");
    workspace.update_in(cx, |workspace, window, cx| {
        workspace.add_panel(panel.clone(), window, cx);
        workspace.right_dock().update(cx, |dock, cx| {
            dock.set_open(true, window, cx);
        });
        workspace.focus_panel::<DependenciesPanel>(window, cx);
        window.activate_a11y_for_test();
    });
    (workspace, panel, cx)
}

#[cfg(all(test, unix))]
fn dispatch_graph_action(cx: &mut VisualTestContext, action_name: &str) {
    cx.update(|window, cx| {
        let action = cx.build_action(action_name, None).expect(action_name);
        window.dispatch_action(action, cx);
    });
}

#[cfg(all(test, unix))]
fn focus_control(cx: &mut VisualTestContext, label: &str) {
    assert!(
        (0..48).any(|_| cx.update(|window, cx| {
            window.focus_next(cx);
            window.draw(cx).clear(cx);
            let tree: serde_json::Value = serde_json::from_str(
                &window
                    .debug_a11y_tree_json()
                    .expect("window accessibility tree"),
            )
            .expect("accessibility JSON");
            tree["gpui_focus"]
                .as_str()
                .is_some_and(|focus| tree["nodes"][focus]["aria"]["label"] == label)
        })),
        "keyboard focus reaches {label}"
    );
}

#[cfg(all(test, unix))]
fn press_enter(cx: &mut VisualTestContext) {
    use gpui::InputEvent as _;

    let keystroke = gpui::Keystroke::parse("enter").expect("activation key");
    cx.update(|window, cx| {
        window.dispatch_event(
            gpui::KeyDownEvent {
                keystroke: keystroke.clone(),
                is_held: false,
                prefer_character_input: false,
            }
            .to_platform_input(),
            cx,
        );
        window.dispatch_event(gpui::KeyUpEvent { keystroke }.to_platform_input(), cx);
    });
    cx.run_until_parked();
}

#[cfg(all(test, unix))]
fn select_dependency_menu_command(cx: &mut VisualTestContext, label: &str) {
    for _ in 0..3 {
        cx.update(|window, cx| {
            window.simulate_next_frame(cx);
            window.draw(cx).clear(cx);
        });
    }
    dispatch_graph_action(cx, "menu::SelectFirst");
    let mut commands = std::collections::BTreeSet::new();
    let found = (0..32).any(|_| {
        let selected = cx.update(|window, cx| {
            window.draw(cx).clear(cx);
            let tree: serde_json::Value = serde_json::from_str(
                &window
                    .debug_a11y_tree_json()
                    .expect("dependency command menu"),
            )
            .expect("dependency menu accessibility JSON");
            if let Some(command) = tree["active_descendant_focus"]
                .as_str()
                .and_then(|id| tree["nodes"][id]["aria"]["label"].as_str())
            {
                commands.insert(command.to_owned());
                command == label
            } else {
                false
            }
        });
        if !selected {
            dispatch_graph_action(cx, "menu::SelectNext");
        }
        selected
    });
    assert!(
        found,
        "keyboard reaches dependency command {label}; visited {commands:?}"
    );
}

#[cfg(all(test, unix))]
fn open_dependency_row_command(
    panel: &Entity<jvm_ui::DependenciesPanel>,
    cx: &mut VisualTestContext,
    label: &str,
) {
    cx.update(|window, cx| {
        panel.read(cx).focus_handle(cx).focus(window, cx);
        window.draw(cx).clear(cx);
    });
    dispatch_graph_action(cx, "groovy_dependencies_panel::ShowDependencyRowMenu");
    select_dependency_menu_command(cx, label);
}

#[cfg(all(test, unix))]
fn invoke_dependency_row_command(
    panel: &Entity<jvm_ui::DependenciesPanel>,
    cx: &mut VisualTestContext,
    label: &str,
) {
    open_dependency_row_command(panel, cx, label);
    dispatch_graph_action(cx, "menu::Confirm");
    cx.run_until_parked();
}

#[cfg(all(test, unix))]
fn synchronize_fixture_gradle(
    panel: &Entity<jvm_ui::DependenciesPanel>,
    cx: &mut VisualTestContext,
) {
    let module = panel.read_with(cx, |panel, _| {
        let (status, rows, _) = panel.snapshot_for_test();
        matches!(
            status,
            language_tools::language_tool_tree::LanguageToolTreeStatus::Current
        )
        .then(|| {
            rows.iter()
                .position(|row| row.accessibility_label.starts_with("JDTLS module "))
        })
        .flatten()
    });
    if let Some(index) = module {
        cx.update(|window, cx| panel.read(cx).focus_handle(cx).focus(window, cx));
        dispatch_graph_action(cx, "language_tool_tree::SelectFirst");
        for _ in 0..index {
            dispatch_graph_action(cx, "language_tool_tree::SelectNext");
        }
        invoke_dependency_row_command(panel, cx, "Synchronize Gradle metadata");
        return;
    }
    focus_control(cx, "Dependency status details");
    press_enter(cx);
    select_dependency_menu_command(cx, "Synchronize Gradle metadata");
    dispatch_graph_action(cx, "menu::Confirm");
    cx.run_until_parked();
}

#[cfg(all(test, unix))]
fn type_fixture_options(
    panel: &Entity<jvm_ui::DependenciesPanel>,
    cx: &mut VisualTestContext,
    editor: &str,
    options: &str,
) {
    invoke_dependency_row_command(panel, cx, "Task options");
    for _ in 0..2 {
        cx.update(|window, cx| {
            window.draw(cx).clear(cx);
            window.simulate_next_frame(cx);
        });
    }
    focus_control(cx, editor);
    cx.simulate_input(options);
    cx.update(|window, cx| {
        window.draw(cx).clear(cx);
        let tree: serde_json::Value =
            serde_json::from_str(&window.debug_a11y_tree_json().expect("Task options editor"))
                .expect("accessibility JSON");
        let value = tree["nodes"]
            .as_object()
            .expect("accessibility nodes")
            .values()
            .find(|node| node["aria"]["label"] == editor)
            .and_then(|node| node["aria"]["value"].as_str());
        assert_eq!(value, Some(options), "keyboard input reaches {editor}");
    });
}

#[cfg(all(test, unix))]
async fn mount_fixture_terminal(
    workspace: &Entity<Workspace>,
    cx: &mut VisualTestContext,
) -> Entity<terminal_view::terminal_panel::TerminalPanel> {
    let async_cx = cx.update(|window, cx| window.to_async(cx));
    let terminal_panel =
        terminal_view::terminal_panel::TerminalPanel::load(workspace.downgrade(), async_cx)
            .await
            .expect("production terminal panel");
    workspace.update_in(cx, |workspace, window, cx| {
        workspace.add_panel(terminal_panel.clone(), window, cx);
    });
    terminal_panel
}

#[cfg(all(test, unix))]
async fn assert_fixture_task(
    terminal_panel: &Entity<terminal_view::terminal_panel::TerminalPanel>,
    root: &std::path::Path,
    executable: &std::path::Path,
    arguments: &[String],
    host_shell: Option<&str>,
    cx: &mut VisualTestContext,
) -> String {
    assert_fixture_task_outcome(
        terminal_panel,
        root,
        executable,
        arguments,
        host_shell,
        true,
        cx,
    )
    .await
}

#[cfg(all(test, unix))]
async fn assert_fixture_task_outcome(
    terminal_panel: &Entity<terminal_view::terminal_panel::TerminalPanel>,
    root: &std::path::Path,
    executable: &std::path::Path,
    arguments: &[String],
    host_shell: Option<&str>,
    expected_success: bool,
    cx: &mut VisualTestContext,
) -> String {
    use futures::future::{Either, select};
    use terminal_view::TerminalView;

    let deadline = Instant::now() + Duration::from_secs(30);
    let terminal = loop {
        cx.run_until_parked();
        let terminal = terminal_panel.read_with(cx, |panel, cx| {
            panel.panes().into_iter().find_map(|pane| {
                pane.read(cx).items().find_map(|item| {
                    let view = item.downcast::<TerminalView>()?;
                    let terminal = view.read(cx).terminal();
                    let task = terminal.read(cx).task()?;
                    let previous_task = task.structured_task.as_ref().is_some_and(|handle| {
                        let state = handle.state();
                        matches!(state, task::StructuredTaskState::Cancelled { .. })
                            || (expected_success
                                && matches!(
                                    state,
                                    task::StructuredTaskState::Completed { success: false, .. }
                                ))
                    });
                    (!previous_task).then(|| terminal.clone())
                })
            })
        });
        if let Some(terminal) = terminal {
            break terminal;
        }
        assert!(
            Instant::now() < deadline,
            "the build did not open a Task terminal"
        );
        cx.background_executor
            .timer(Duration::from_millis(100))
            .await;
    };
    let completed = terminal.read_with(cx, |terminal, cx| {
        let task = &terminal.task().expect("build Task").spawned_task;
        let host_shell = host_shell.map(|program| task::Shell::Program(program.into()));
        let (shell, shell_arguments) =
            task::ShellBuilder::new(host_shell.as_ref().unwrap_or(&task.shell), false)
                .build_with_command_intent(
                    Some(executable.to_str().expect("executable path").to_owned()),
                    arguments,
                    true,
                    arguments.len(),
                );
        assert_eq!(task.command.as_deref(), Some(shell.as_str()));
        assert_eq!(task.args, shell_arguments);
        assert_eq!(task.cwd.as_deref(), Some(root));
        terminal.wait_for_completed_task(cx)
    });
    let result = match select(
        completed,
        cx.background_executor.timer(Duration::from_secs(70)),
    )
    .await
    {
        Either::Left((result, _)) => result.expect("Task exit status"),
        Either::Right(_) => panic!("the build Task did not finish"),
    };
    let transcript = terminal.read_with(cx, |terminal, _| terminal.get_content());
    assert_eq!(result.success(), expected_success, "{transcript}");
    transcript
}

#[cfg(all(test, unix))]
#[gpui::test]
#[ignore = "requires a disposable offline Gradle graph, pinned JDTLS and its Gradle delegate"]
async fn cached_gradle_graph_reaches_mounted_dependency_diagram(cx: &mut TestAppContext) {
    run_cached_gradle_fixture(GradleFixtureRun::Diagram, cx).await;
}

#[cfg(all(test, unix))]
#[gpui::test]
#[ignore = "requires the pinned offline Gradle fixture with the ordered Task probes"]
async fn cached_gradle_ordered_operations_keep_declared_options(cx: &mut TestAppContext) {
    run_cached_gradle_fixture(GradleFixtureRun::OrderedTasks, cx).await;
}

#[cfg(all(test, feature = "jvm-test-actions", target_os = "macos"))]
#[gpui::test]
#[ignore = "requires an offline Linux ARM64 Docker host with the Gradle fixture and pinned JDTLS model support"]
async fn docker_gradle_ordered_operations_run_through_dependencies(cx: &mut TestAppContext) {
    run_docker_gradle_ordered_operations(DockerGradleRun::Restart, cx).await;
}

#[cfg(all(test, feature = "jvm-test-actions", target_os = "macos"))]
#[gpui::test]
#[ignore = "requires a fresh offline Linux ARM64 Docker host with the pinned Gradle companion"]
async fn docker_gradle_recovers_offline_import_after_java_restart(cx: &mut TestAppContext) {
    verify_docker_offline_import_recovery(OfflineImportFixture::JavaGradle, cx).await;
}

#[cfg(all(test, feature = "jvm-test-actions", target_os = "macos"))]
#[gpui::test]
#[ignore = "requires a fresh offline Linux ARM64 Docker host with the pinned Kotlin LSP"]
async fn docker_gradle_recovers_offline_import_after_kotlin_restart(cx: &mut TestAppContext) {
    verify_docker_offline_import_recovery(OfflineImportFixture::KotlinGradle, cx).await;
}

#[cfg(all(test, feature = "jvm-test-actions", target_os = "macos"))]
#[gpui::test]
#[ignore = "requires a fresh offline Linux ARM64 Docker host with the pinned Kotlin LSP"]
async fn docker_maven_recovers_offline_import_after_kotlin_restart(cx: &mut TestAppContext) {
    verify_docker_offline_import_recovery(OfflineImportFixture::KotlinMaven, cx).await;
}

#[cfg(all(test, feature = "jvm-test-actions", target_os = "macos"))]
#[gpui::test]
#[ignore = "requires a fresh offline Linux ARM64 Maven host with pinned JDTLS"]
async fn docker_maven_recovers_offline_import_after_java_restart(cx: &mut TestAppContext) {
    verify_docker_offline_import_recovery(OfflineImportFixture::JavaMaven, cx).await;
}

#[cfg(all(test, feature = "jvm-test-actions", target_os = "macos"))]
#[derive(Clone, Copy, PartialEq, Eq)]
enum OfflineImportFixture {
    JavaMaven,
    JavaGradle,
    KotlinGradle,
    KotlinMaven,
}

#[cfg(all(test, feature = "jvm-test-actions", target_os = "macos"))]
async fn verify_docker_offline_import_recovery(
    fixture: OfflineImportFixture,
    cx: &mut TestAppContext,
) {
    use jvm_ui::{ShowGradle, ShowMaven};
    use project::jvm_project::KotlinBuildSystem;
    use project::lsp_store::LspStoreEvent;
    use rpc::proto;
    use std::{cell::RefCell, path::Path, rc::Rc};

    let (server, source_path, source_marker, guidance) = match fixture {
        OfflineImportFixture::JavaMaven => (
            "jdtls",
            "application/src/main/java/evidence/Main.java",
            "class Main",
            "Java Maven import needs cached dependencies; populate the host Maven cache or disable Maven offline mode, then reimport",
        ),
        OfflineImportFixture::JavaGradle => (
            "jdtls",
            "application/src/main/java/evidence/Main.java",
            "class Main",
            "Java Gradle import could not resolve a build plugin. Restore the project host’s Gradle plugin cache or check its plugin repositories, then restart the Java language server.",
        ),
        OfflineImportFixture::KotlinGradle => (
            "kotlin-lsp",
            "library/src/main/kotlin/evidence/Greeting.kt",
            "class Greeting",
            "Kotlin Gradle import cannot resolve a build plugin. Restore the project host’s Gradle plugin cache or check its plugin repositories, then restart the Kotlin language server.",
        ),
        OfflineImportFixture::KotlinMaven => (
            "kotlin-lsp",
            "library/src/main/kotlin/evidence/Greeting.kt",
            "class Greeting",
            "Kotlin Maven import needs cached dependencies. Restore the project host’s Maven cache, then restart the Kotlin language server. Review Maven offline mode if downloads are allowed.",
        ),
    };
    let is_maven = matches!(
        fixture,
        OfflineImportFixture::JavaMaven | OfflineImportFixture::KotlinMaven
    );
    let is_java = matches!(
        fixture,
        OfflineImportFixture::JavaMaven | OfflineImportFixture::JavaGradle
    );
    let (build_tool, build_name, fixture_dir, cache_home, root) = if is_maven {
        (
            JvmTestBuildTool::Maven,
            "Maven",
            cached_jvm_fixture_path("GROOVY_MAVEN_RECOVERY_ROOT"),
            cached_jvm_fixture_path("GROOVY_MAVEN_RECOVERY_HOME"),
            Path::new("/workspaces/maven"),
        )
    } else {
        (
            JvmTestBuildTool::Gradle,
            "Gradle",
            cached_jvm_fixture_path("GROOVY_GRADLE_ORDERED_DOCKER_ROOT"),
            cached_jvm_fixture_path("GROOVY_GRADLE_RECOVERY_HOME"),
            Path::new("/workspaces/gradle"),
        )
    };
    assert_eq!(fixture_dir.parent(), cache_home.parent());
    let (missing_entry, restorable, failed) = if is_maven {
        let candidate = if is_java {
            "maven-resources-plugin/3.4.0"
        } else {
            "maven-install-plugin/3.1.4"
        };
        (
            cache_home
                .join("repository/org/apache/maven/plugins")
                .join(candidate),
            cache_home.join("restorable-plugin"),
            None,
        )
    } else {
        (
            cache_home.join("caches"),
            cache_home.join("restorable-caches"),
            Some(cache_home.join("failed-caches")),
        )
    };
    let missing_file = Path::new(match fixture {
        OfflineImportFixture::JavaMaven => "maven-resources-plugin-3.4.0.jar",
        OfflineImportFixture::KotlinMaven => "maven-install-plugin-3.1.4.jar",
        _ => "modules-2/files-2.1/org.jetbrains.kotlin/kotlin-gradle-plugin/2.0.21",
    });
    assert!(!missing_entry.join(missing_file).exists());
    assert!(restorable.join(missing_file).exists());
    if let Some(failed) = &failed {
        assert!(!failed.exists());
    }

    let container = docker_test_fixture_container(build_tool);
    let (project, worktree_id) = connect_ordered_jvm_task_fixture(root, &container, cx).await;
    let store = project.read_with(cx, |project, _| project.lsp_store());
    let health = Rc::new(RefCell::new(Vec::new()));
    let _health_subscription = cx.update(|cx| {
        cx.subscribe(&store, {
            let health = health.clone();
            move |_, event, _| {
                if let LspStoreEvent::LanguageServerUpdate {
                    language_server_id,
                    name: Some(name),
                    message: proto::update_language_server::Variant::StatusUpdate(status),
                } = event
                    && name == &lsp::LanguageServerName::new_static(server)
                    && let Some(proto::status_update::Status::Health(level)) = status.status
                    && let Some(message) = &status.message
                {
                    health
                        .borrow_mut()
                        .push((*language_server_id, level, message.clone()));
                }
            }
        })
    });
    let source = project::ProjectPath {
        worktree_id,
        path: util::rel_path::RelPath::from_unix_str(source_path)
            .expect("fixture source path")
            .into(),
    };
    let (buffer, _language_server) = project
        .update(cx, |project, cx| {
            project.open_buffer_with_lsp(source.clone(), cx)
        })
        .await
        .expect("open source on the project host");
    let (workspace, panel, cx) = mount_dependencies_panel(project, cx).await;
    cx.update(|window, cx| window.draw(cx).clear(cx));
    if is_maven {
        cx.dispatch_action(ShowMaven);
    } else {
        cx.dispatch_action(ShowGradle);
    }

    let deadline = Instant::now() + Duration::from_secs(75);
    let failed_server = loop {
        cx.run_until_parked();
        if let Some((server_id, _, _)) = health.borrow().iter().find(|(_, level, message)| {
            *level == proto::ServerHealth::Error as i32 && message == guidance
        }) {
            break *server_id;
        }
        assert!(
            Instant::now() < deadline,
            "the client did not receive {server}'s cache failure: {:?}",
            health.borrow()
        );
        cx.background_executor
            .timer(Duration::from_millis(100))
            .await;
    };
    assert!(!missing_entry.join(missing_file).exists());
    assert!(buffer.read_with(cx, |buffer, _| buffer.text().contains(source_marker)));
    {
        while !store.read_with(cx, |store, _| {
            if is_java {
                store.jdtls_project_import_failed(worktree_id)
            } else {
                store.kotlin_workspace_import_failed(worktree_id)
            }
        }) {
            cx.run_until_parked();
            assert!(
                Instant::now() < deadline,
                "the connected Dependencies store must report the terminal {server} import failure: {:?}",
                health.borrow()
            );
            cx.background_executor
                .timer(Duration::from_millis(100))
                .await;
        }
        let (status, _, navigation) = panel.read_with(cx, |panel, _| panel.snapshot_for_test());
        let failure = if is_java {
            "JVM build import failed"
        } else {
            "Kotlin project import failed."
        };
        assert!(
            language_tools::language_tool_tree::status_message(&status)
                .is_some_and(|message| message.starts_with(failure)),
            "the mounted Dependencies tree must report the {server} import failure: {status:?}",
        );
        assert!(
            navigation.is_empty(),
            "failed {server} facts must not be navigable"
        );
    }

    if !is_maven {
        panel.read_with(cx, |panel, _| {
            let (_, rows, _) = panel.snapshot_for_test();
            assert!(rows.iter().all(|row| !row.id.0.contains(":gradle-task:")));
        });
    }
    let recovery_edit = "\n// Unsaved edit during import recovery\n";
    buffer.update(cx, |buffer, cx| {
        let end = buffer.len();
        buffer.edit([(end..end, recovery_edit)], None, cx);
    });
    eprintln!(
        "Connected {build_name} reported {server}'s sanitized offline import failure and let the source be edited"
    );

    if let Some(failed) = failed {
        let stop = util::command::new_command("docker")
            .args([
                "exec",
                &container,
                "/qualification/gradle/bin/gradle",
                "--offline",
                "--gradle-user-home",
                "/qualification/gradle-home",
                "--stop",
            ])
            .output()
            .await
            .expect("stop the isolated cold-cache daemon");
        assert!(
            stop.status.success(),
            "{}",
            String::from_utf8_lossy(&stop.stderr)
        );
        std::fs::rename(&missing_entry, failed).expect("retain the cold cache under its fixture");
    } else if missing_entry.exists() {
        std::fs::rename(&missing_entry, cache_home.join("failed-plugin"))
            .expect("retain Maven's failed-resolution markers under its fixture");
    }
    std::fs::rename(restorable, missing_entry).expect("restore the primed fixture cache");

    let editor = workspace
        .update_in(cx, |workspace, window, cx| {
            workspace.open_path(source, None, true, window, cx)
        })
        .await
        .expect("keep source available during recovery")
        .downcast::<editor::Editor>()
        .expect("source editor");
    cx.update(|window, cx| editor.read(cx).focus_handle(cx).focus(window, cx));
    cx.dispatch_action(editor::actions::RestartLanguageServer);
    let deadline = Instant::now() + Duration::from_secs(90);
    let mut refresh_at = Instant::now() + Duration::from_secs(5);
    loop {
        cx.run_until_parked();
        let snapshot = store.read_with(cx, |store, _| match fixture {
            OfflineImportFixture::JavaGradle | OfflineImportFixture::JavaMaven => store
                .jdtls_project_snapshot(worktree_id)
                .map(|(snapshot, current)| {
                    use project::jvm_project::JdtlsImportedBuildKind;
                    let (kind, modules): (_, &[_]) = if is_maven {
                        (JdtlsImportedBuildKind::Maven, &["application", "library"])
                    } else {
                        (JdtlsImportedBuildKind::Gradle, &["application"])
                    };
                    let imported = modules.iter().all(|expected| {
                        snapshot.projects.iter().any(|module| {
                            module.module_root.path.as_unix_str() == *expected
                                && module.imported_build_kind == kind
                        })
                    });
                    (snapshot.server_id, current, imported)
                }),
            OfflineImportFixture::KotlinGradle | OfflineImportFixture::KotlinMaven => store
                .kotlin_workspace_snapshot(worktree_id)
                .map(|(snapshot, current)| {
                    let (system, modules): (_, &[_]) = if is_maven {
                        (KotlinBuildSystem::Maven, &["application", "library"])
                    } else {
                        (KotlinBuildSystem::Gradle, &["library"])
                    };
                    let imported = modules.iter().all(|expected| {
                        snapshot.projects.iter().any(|module| {
                            module.module_root.path.as_unix_str() == *expected
                                && module.build_system == system
                        })
                    }) && health.borrow().iter().any(|(id, level, message)| {
                        *id == snapshot.server_id
                            && *level == proto::ServerHealth::Ok as i32
                            && message == "Kotlin project imported"
                    });
                    (snapshot.server_id, current, imported)
                }),
        });
        if snapshot.is_some_and(|(server, current, imported)| {
            server != failed_server && current && imported
        }) {
            break;
        }
        assert!(
            Instant::now() < deadline,
            "{server} restart did not recover the offline {build_name} project: {snapshot:?}, health: {:?}",
            health.borrow()
        );
        if is_java && Instant::now() >= refresh_at {
            store.update(cx, |store, cx| store.refresh_jdtls_project(worktree_id, cx));
            refresh_at = Instant::now() + Duration::from_secs(5);
        }
        cx.background_executor
            .timer(Duration::from_millis(100))
            .await;
    }
    buffer.read_with(cx, |buffer, _| {
        let text = buffer.text();
        assert!(text.contains(source_marker));
        assert!(text.ends_with(recovery_edit));
    });
    assert!(
        !std::fs::read_to_string(fixture_dir.join(source_path))
            .expect("fixture source on disk")
            .contains(recovery_edit)
    );
    assert!(store.read_with(cx, |store, _| {
        store
            .language_server_statuses()
            .all(|(server_id, _)| server_id != failed_server)
    }));
    eprintln!(
        "Connected {build_name} restored the imported module from the offline cache after restarting {server}"
    );
}

#[cfg(all(test, feature = "jvm-test-actions", target_os = "macos"))]
#[gpui::test]
#[ignore = "requires a fresh offline Linux ARM64 Docker host with the pinned Gradle companion"]
async fn docker_gradle_ordered_operations_run_on_a_cold_host(cx: &mut TestAppContext) {
    run_docker_gradle_ordered_operations(DockerGradleRun::Cold, cx).await;
}

#[cfg(all(test, feature = "jvm-test-actions", target_os = "macos"))]
#[gpui::test]
#[ignore = "requires a fresh offline Linux ARM64 Docker host with the pinned Gradle companion"]
async fn docker_gradle_ordered_operations_cancel_on_host(cx: &mut TestAppContext) {
    run_docker_gradle_ordered_operations(DockerGradleRun::Cancel, cx).await;
}

#[cfg(all(test, feature = "jvm-test-actions", target_os = "macos"))]
#[gpui::test]
#[ignore = "requires a fresh offline Linux ARM64 Docker host with the pinned Gradle companion"]
async fn docker_gradle_ordered_operations_report_failure_and_recover(cx: &mut TestAppContext) {
    run_docker_gradle_ordered_operations(DockerGradleRun::Failure, cx).await;
}

#[cfg(all(test, feature = "jvm-test-actions", target_os = "macos"))]
#[derive(Clone, Copy, PartialEq, Eq)]
enum DockerGradleRun {
    Restart,
    Cold,
    Cancel,
    Failure,
}

#[cfg(all(test, feature = "jvm-test-actions", target_os = "macos"))]
async fn run_docker_gradle_ordered_operations(run: DockerGradleRun, cx: &mut TestAppContext) {
    use jvm_ui::ShowGradle;
    use language_tools::language_tool_tree::{ExpandAll, status_message};
    use rpc::proto;
    use std::path::Path;

    const FIRST: &str = ":application:parityArguments";
    const SECOND: &str = ":application:check";
    const MESSAGE: &str = "host value $ZED_FILE :library:help";
    let restart = run == DockerGradleRun::Restart;
    let fixture = cached_jvm_fixture_path("GROOVY_GRADLE_ORDERED_DOCKER_ROOT");
    let report = fixture.join("application/build/test-results/test/TEST-evidence.GreetingTest.xml");
    assert!(!report.exists(), "start with a fresh Gradle workspace");
    let root = Path::new("/workspaces/gradle");
    let container = docker_test_fixture_container(JvmTestBuildTool::Gradle);
    let (project, worktree_id) = connect_ordered_jvm_task_fixture(root, &container, cx).await;
    let lsp_store = project.read_with(cx, |project, _| project.lsp_store());
    let java =
        util::rel_path::RelPath::from_unix_str("application/src/main/java/evidence/Main.java")
            .expect("Gradle fixture Java path");
    let (_java, _java_subscription) = project
        .update(cx, |project, cx| {
            project.open_buffer_with_lsp(
                project::ProjectPath {
                    worktree_id,
                    path: java.into(),
                },
                cx,
            )
        })
        .await
        .expect("open Java on the Gradle project host");
    let kotlin = if restart {
        let path =
            util::rel_path::RelPath::from_unix_str("library/src/main/kotlin/evidence/Greeting.kt")
                .expect("Gradle fixture Kotlin path");
        Some(
            project
                .update(cx, |project, cx| {
                    project.open_buffer_with_lsp(
                        project::ProjectPath {
                            worktree_id,
                            path: path.into(),
                        },
                        cx,
                    )
                })
                .await
                .expect("open Kotlin on the Gradle project host"),
        )
    } else {
        None
    };
    let remote_client = project.read_with(cx, |project, cx| {
        project
            .remote_client()
            .expect("Gradle project host")
            .read(cx)
            .proto_client()
    });
    let (workspace, panel, cx) = mount_dependencies_panel(project, cx).await;
    cx.update(|window, cx| window.draw(cx).clear(cx));
    cx.dispatch_action(ShowGradle);
    let mut previous_server = None;
    let phases: &[_] = if restart {
        &["initial import", "provider restart"]
    } else {
        &["initial import"]
    };
    for &phase in phases {
        let deadline = Instant::now() + Duration::from_secs(90);
        let mut refresh_at = Instant::now();
        loop {
            cx.run_until_parked();
            if let Some(server_id) = lsp_store.read_with(cx, |store, cx| {
                store
                    .jdtls_project_snapshot(worktree_id)
                    .and_then(|(snapshot, current)| {
                        (current
                            && Some(snapshot.server_id) != previous_server
                            && store.can_synchronize_remote_gradle_metadata(Some(worktree_id), cx)
                            && !store.jdtls_project_query_pending(worktree_id)
                            && snapshot.projects.iter().any(|module| {
                                module.module_root.path.as_unix_str() == "application"
                            }))
                        .then_some(snapshot.server_id)
                    })
            }) {
                previous_server = Some(server_id);
                break;
            }
            assert!(
                Instant::now() < deadline,
                "the host did not expose the Gradle application after {phase}"
            );
            if Instant::now() >= refresh_at {
                lsp_store.update(cx, |store, cx| store.refresh_jdtls_project(worktree_id, cx));
                refresh_at = Instant::now() + Duration::from_secs(5);
            }
            cx.background_executor
                .timer(Duration::from_millis(100))
                .await;
        }
        if restart && phase == "initial import" {
            lsp_store.update(cx, |store, cx| store.restart_all_language_servers(cx));
        }
    }
    for version in [1, 2] {
        let rejected = remote_client
            .request(proto::ReimportRemoteGradleProjects {
                request_id: None,
                project_id: proto::REMOTE_SERVER_PROJECT_ID,
                protocol_version: version,
                session_generation: 0,
                worktree_id: worktree_id.to_proto(),
            })
            .await
            .expect_err("a stale or incompatible connection cannot reimport Gradle projects");
        let reason = if version == 1 {
            "JVM project ownership changed"
        } else {
            "Gradle reimport requires a current direct Groovy connection"
        };
        assert!(rejected.to_string().contains(reason), "{rejected:#}");
    }
    if restart {
        synchronize_fixture_gradle(&panel, cx);
        let deadline = Instant::now() + Duration::from_secs(90);
        loop {
            cx.run_until_parked();
            let notice = panel.read_with(cx, |panel, _| {
                panel.build_phase_notice_for_test().map(str::to_owned)
            });
            if let Some(message) = notice
                .as_deref()
                .filter(|message| !message.starts_with("Synchronizing Gradle metadata"))
            {
                assert!(
                    message.contains("Cached Gradle build topology is unavailable on the project host. Use Reimport Gradle projects, then Synchronize metadata."),
                    "{message}"
                );
                assert!(!message.contains("/workspaces/gradle"), "{message}");
                break;
            }
            assert!(
                Instant::now() < deadline,
                "offline synchronization did not return reimport guidance: {notice:?}"
            );
            cx.background_executor
                .timer(Duration::from_millis(100))
                .await;
        }
        let generation_before_reimport = lsp_store.read_with(cx, |store, _| {
            store
                .jdtls_project_snapshot(worktree_id)
                .expect("restarted project")
                .0
                .generation
        });
        dispatch_graph_action(cx, "language_tool_tree::SelectFirst");
        invoke_dependency_row_command(&panel, cx, "Reimport Gradle projects");
        let deadline = Instant::now() + Duration::from_secs(90);
        loop {
            cx.run_until_parked();
            let notice = panel.read_with(cx, |panel, _| {
                panel.build_phase_notice_for_test().map(str::to_owned)
            });
            if notice
                .as_deref()
                .is_some_and(|notice| notice.starts_with("Gradle projects reimported."))
                && lsp_store.read_with(cx, |store, _| {
                    store
                        .jdtls_project_snapshot(worktree_id)
                        .is_some_and(|(snapshot, current)| {
                            current && snapshot.generation > generation_before_reimport
                        })
                })
            {
                break;
            }
            assert!(
                Instant::now() < deadline,
                "offline host reimport did not complete: {notice:?}"
            );
            cx.background_executor
                .timer(Duration::from_millis(100))
                .await;
        }
    }
    panel.read_with(cx, |panel, _| {
        let (status, rows, _) = panel.snapshot_for_test();
        if restart {
            assert!(
                status_message(&status).is_some_and(|message| {
                    message.contains("Use Synchronize metadata")
                        && message.contains(
                            "executes trusted build configuration scripts on the project host",
                        )
                }),
                "the Gradle view should explain the host action before synchronization: {status:?}"
            );
        }
        assert!(rows.iter().all(|row| !row.id.0.contains(":gradle-task:")));
    });
    synchronize_fixture_gradle(&panel, cx);
    let deadline = Instant::now() + Duration::from_secs(90);
    loop {
        cx.run_until_parked();
        cx.dispatch_action(ExpandAll);
        panel.read_with(cx, |panel, _| {
            if let Some(notice) = panel.build_phase_notice_for_test() {
                assert!(
                    notice.starts_with("Synchronizing Gradle metadata")
                        || notice.starts_with("Gradle metadata synchronized."),
                    "host metadata synchronization did not complete: {notice}"
                );
            }
        });
        if !lsp_store.read_with(cx, |store, _| {
            store.jdtls_project_query_pending(worktree_id)
        }) && panel.read_with(cx, |panel, _| {
            if !panel
                .build_phase_notice_for_test()
                .is_some_and(|notice| notice.starts_with("Gradle metadata synchronized."))
            {
                return false;
            }
            let (status, rows, _) = panel.snapshot_for_test();
            let tasks_available = [FIRST, SECOND].into_iter().all(|path| {
                rows.iter()
                    .any(|row| row.label == path && row.id.0.contains(":gradle-task:"))
            });
            if tasks_available {
                assert!(
                    status_message(&status)
                        .is_none_or(|message| !message.contains("Use Synchronize metadata"))
                );
            }
            tasks_available
        }) {
            break;
        }
        assert!(
            Instant::now() < deadline,
            "the synchronized Gradle tasks did not reach Dependencies"
        );
        cx.background_executor
            .timer(Duration::from_millis(100))
            .await;
    }

    let terminal_panel = mount_fixture_terminal(&workspace, cx).await;
    let interrupted_task = match run {
        DockerGradleRun::Cancel => Some(":application:parityWait"),
        DockerGradleRun::Failure => Some(":application:parityFailure"),
        _ => None,
    };
    if let Some(first_task) = interrupted_task {
        if run == DockerGradleRun::Cancel {
            select_fixture_gradle_task(&workspace, &panel, first_task, &[], cx);
            invoke_dependency_row_command(&panel, cx, "Run offline through Tasks");
            cx.update(|window, cx| {
                panel.read(cx).focus_handle(cx).focus(window, cx);
            });
            cx.dispatch_action(language_tools::language_tool_tree::SelectPrevious);
            assert_cancelled_gradle_task(
                &terminal_panel,
                &fixture,
                &report,
                &format!("Cancel {first_task}"),
                cx,
            )
            .await;
            std::fs::remove_file(fixture.join("application/build/qualification/parity-wait-state"))
                .expect("require a fresh Gradle worker witness for the ordered run");
        }
        for path in [first_task, SECOND] {
            select_fixture_gradle_task(&workspace, &panel, path, &[], cx);
            dispatch_graph_action(cx, "groovy_dependencies_panel::AddSelectedOrderedOperation");
            assert_eq!(
                panel.read_with(cx, |panel, _| panel
                    .operation_notice_for_test()
                    .map(str::to_owned)),
                Some("Operation added. Inspect the ordered list before running it.".into())
            );
        }
        dispatch_graph_action(cx, "groovy_dependencies_panel::ShowOrderedOperations");
        assert_gradle_queue_rows(&panel, [first_task, SECOND], cx);
        invoke_dependency_row_command(&panel, cx, "Run Ordered Operations Offline");
        if run == DockerGradleRun::Cancel {
            assert_cancelled_gradle_task(
                &terminal_panel,
                &fixture,
                &report,
                "Cancel ordered operations",
                cx,
            )
            .await;
        } else {
            let arguments = [
                "--offline",
                "-Dorg.gradle.java.home=/qualification/jdk17",
                "--gradle-user-home",
                "/qualification/gradle-home",
                first_task,
                SECOND,
            ]
            .map(str::to_owned);
            let transcript = assert_fixture_task_outcome(
                &terminal_panel,
                root,
                Path::new("/qualification/gradle/bin/gradle"),
                &arguments,
                Some("/bin/bash"),
                false,
                cx,
            )
            .await;
            assert!(
                transcript.contains("Intentional Groovy parity fixture failure"),
                "{transcript}"
            );
            assert!(
                transcript.contains("finished with exit code: 1"),
                "{transcript}"
            );
            assert!(
                !transcript
                    .lines()
                    .any(|line| line.starts_with("> Task :application:check")),
                "{transcript}"
            );
            assert!(
                !report.exists(),
                "the skipped second operation wrote a report"
            );
            eprintln!(
                "Connected Gradle reported the owned Task failure and skipped the queued check:\n{transcript}"
            );
        }
        workspace.update_in(cx, |workspace, window, cx| {
            workspace.focus_panel::<jvm_ui::DependenciesPanel>(window, cx);
        });
        dispatch_graph_action(cx, "groovy_dependencies_panel::ClearOrderedOperations");
    }
    select_fixture_gradle_task(
        &workspace,
        &panel,
        FIRST,
        &["message", "emit-marker", "record-receipt"],
        cx,
    );
    let options = [
        format!("--message={MESSAGE}"),
        "--no-emit-marker".to_owned(),
        "--record-receipt".to_owned(),
    ];
    type_fixture_options(
        &panel,
        cx,
        "Gradle task options",
        &serde_json::to_string(&options).expect("option JSON"),
    );
    dispatch_graph_action(cx, "groovy_dependencies_panel::AddSelectedOrderedOperation");
    panel.read_with(cx, |panel, _| {
        assert_eq!(
            panel.operation_notice_for_test(),
            Some("Operation added. Inspect the ordered list before running it."),
            "the first Gradle operation must be admitted with its options"
        );
    });
    if let Some((buffer, _subscription)) = kotlin {
        let kotlin_name = lsp::LanguageServerName::new_static("kotlin-lsp");
        let kotlin_server_id = |cx: &VisualTestContext| {
            lsp_store.read_with(cx, |store, _| {
                store.language_server_statuses().find_map(|(id, status)| {
                    (status.name == kotlin_name && status.worktree == Some(worktree_id))
                        .then_some(id)
                })
            })
        };
        let deadline = Instant::now() + Duration::from_secs(60);
        let previous = loop {
            cx.run_until_parked();
            if let Some(id) = kotlin_server_id(cx) {
                break id;
            }
            assert!(
                Instant::now() < deadline,
                "the pinned Kotlin provider did not start"
            );
            cx.background_executor
                .timer(Duration::from_millis(100))
                .await;
        };
        let prior_jdtls = lsp_store.read_with(cx, |store, _| {
            let (snapshot, current) = store
                .jdtls_project_snapshot(worktree_id)
                .expect("configured Java data");
            assert!(current);
            (snapshot.server_id, snapshot.generation)
        });
        lsp_store.update(cx, |store, cx| {
            store.restart_language_servers_for_buffers(
                vec![buffer],
                HashSet::from_iter([lsp::LanguageServerSelector::Name(kotlin_name.clone())]),
                true,
                cx,
            );
        });
        let deadline = Instant::now() + Duration::from_secs(60);
        loop {
            cx.run_until_parked();
            if kotlin_server_id(cx).is_some_and(|id| id != previous) {
                break;
            }
            assert!(
                Instant::now() < deadline,
                "the named Kotlin restart did not finish"
            );
            cx.background_executor
                .timer(Duration::from_millis(100))
                .await;
        }
        lsp_store.read_with(cx, |store, _| {
            let (snapshot, current) = store
                .jdtls_project_snapshot(worktree_id)
                .expect("Java data after Kotlin restart");
            assert!(
                current && (snapshot.server_id, snapshot.generation) == prior_jdtls,
                "a Kotlin restart must retain the Java Task generation"
            );
        });
        eprintln!("A host Kotlin LSP restart preserved the Java-owned Gradle queue generation");
    }
    select_fixture_gradle_task(&workspace, &panel, SECOND, &[], cx);
    dispatch_graph_action(cx, "groovy_dependencies_panel::AddSelectedOrderedOperation");
    dispatch_graph_action(cx, "groovy_dependencies_panel::ShowOrderedOperations");
    assert_gradle_queue_rows(&panel, [&format!("{FIRST} (3 options)"), SECOND], cx);
    assert!(
        !report.exists(),
        "queueing operations does not start a Task"
    );
    invoke_dependency_row_command(&panel, cx, "Run Ordered Operations Offline");
    let mut arguments = [
        "--offline",
        "-Dorg.gradle.java.home=/qualification/jdk17",
        "--gradle-user-home",
        "/qualification/gradle-home",
        "--",
        FIRST,
    ]
    .map(str::to_owned)
    .to_vec();
    arguments.extend(options);
    arguments.push(SECOND.to_owned());
    let transcript = assert_fixture_task(
        &terminal_panel,
        root,
        Path::new("/qualification/gradle/bin/gradle"),
        &arguments,
        Some("/bin/bash"),
        cx,
    )
    .await;
    assert!(transcript.contains("finished successfully"), "{transcript}");
    let first = transcript
        .find(&format!("GROOVY_PARITY_MESSAGE={MESSAGE}"))
        .expect("Gradle received the exact declared option");
    let boolean_result = transcript
        .find("GROOVY_PARITY_OPTIONS=marker=false, receipt=true")
        .expect("Gradle received the primitive and property Boolean flags");
    let second = transcript
        .find("> Task :application:check")
        .expect("the later task ran");
    assert!(
        first < boolean_result && boolean_result < second,
        "{transcript}"
    );
    let hostname = util::command::new_command("docker")
        .args(["exec", &container, "hostname"])
        .output()
        .await
        .expect("project host name");
    assert!(hostname.status.success());
    let hostname = std::str::from_utf8(&hostname.stdout)
        .expect("UTF-8 project host name")
        .trim();
    let xml = std::fs::read_to_string(report).expect("the host wrote the Gradle report");
    assert!(
        !hostname.is_empty()
            && xml.contains(&format!("hostname=\"{hostname}\""))
            && xml.contains("failures=\"0\"")
    );
    eprintln!(
        "Connected Dependencies ran both tasks in one offline Task on {hostname}:\n{transcript}"
    );
}

#[cfg(all(test, feature = "jvm-test-actions", target_os = "macos"))]
async fn assert_cancelled_gradle_task(
    terminal_panel: &Entity<terminal_view::terminal_panel::TerminalPanel>,
    fixture: &std::path::Path,
    report: &std::path::Path,
    cancel_control: &str,
    cx: &mut VisualTestContext,
) {
    let witness = fixture.join("application/build/qualification/parity-wait-state");
    let (terminal, handle) =
        running_ordered_fixture_task(terminal_panel, &witness, "GROOVY_PARITY_WAIT_STARTED", cx)
            .await;
    let started = std::fs::read_to_string(&witness).expect("read live Gradle worker witness");
    let worker = started
        .trim_end()
        .strip_prefix("started ")
        .expect("live Gradle Task marker");
    assert!(worker.parse::<u32>().is_ok());
    focus_control(cx, cancel_control);
    press_enter(cx);
    let deadline = Instant::now() + Duration::from_secs(20);
    loop {
        cx.run_until_parked();
        if matches!(
            handle.state(),
            task::StructuredTaskState::Cancelled {
                termination_confirmed: true,
                ..
            }
        ) && std::fs::read_to_string(&witness)
            .expect("read stopped Gradle worker witness")
            .ends_with("stopped\n")
        {
            break;
        }
        assert!(
            Instant::now() < deadline,
            "Gradle cancellation did not stop the host Task: {:?}",
            handle.state()
        );
        cx.background_executor
            .timer(Duration::from_millis(100))
            .await;
    }
    assert_eq!(
        std::fs::read_to_string(&witness).expect("final Gradle worker witness"),
        format!("started {worker}\nstopped\n")
    );
    let transcript = terminal.read_with(cx, |view, cx| view.terminal().read(cx).get_content());
    assert!(transcript.contains("cancelled"), "{transcript}");
    assert!(
        !transcript
            .lines()
            .any(|line| line.starts_with("> Task :application:check")),
        "{transcript}"
    );
    assert!(
        !report.exists(),
        "the skipped second operation wrote a report"
    );
    eprintln!(
        "Connected Gradle used {cancel_control} to cancel Task {:?} while worker {worker} was active",
        handle.task_id()
    );
}

#[cfg(all(test, feature = "jvm-test-actions", target_os = "macos"))]
async fn running_ordered_fixture_task(
    terminal_panel: &Entity<terminal_view::terminal_panel::TerminalPanel>,
    witness: &std::path::Path,
    marker: &str,
    cx: &mut VisualTestContext,
) -> (
    Entity<terminal_view::TerminalView>,
    task::StructuredTaskHandle,
) {
    let deadline = Instant::now() + Duration::from_secs(60);
    loop {
        cx.run_until_parked();
        if witness.is_file() {
            let running = terminal_panel.read_with(cx, |panel, cx| {
                panel.panes().into_iter().find_map(|pane| {
                    pane.read(cx).items().find_map(|item| {
                        let view = item.downcast::<terminal_view::TerminalView>()?;
                        let terminal = view.read(cx).terminal();
                        let state = terminal.read(cx);
                        let handle = state.task()?.structured_task.as_ref()?;
                        (matches!(handle.state(), task::StructuredTaskState::Running { .. })
                            && state.get_content().contains(marker))
                        .then(|| (view.clone(), handle.clone()))
                    })
                })
            });
            if let Some(running) = running {
                return running;
            }
        }
        assert!(
            Instant::now() < deadline,
            "the ordered Task did not reach {marker:?} on the host (witness exists: {})",
            witness.is_file()
        );
        cx.background_executor
            .timer(Duration::from_millis(100))
            .await;
    }
}

#[cfg(all(test, unix))]
enum GradleFixtureRun {
    Diagram,
    OrderedTasks,
}

#[cfg(all(test, unix))]
async fn run_cached_gradle_fixture(run: GradleFixtureRun, cx: &mut TestAppContext) {
    use self::dispatch_graph_action as dispatch;
    use jvm_ui::{
        DependenciesPanel, ShowGradle,
        dependency_analyzer_item::{DependencyAnalyzerItem, ShowInDependencyDiagram},
        dependency_diagram_item::{DependencyDiagramItem, DependencyDiagramPopup},
        dependency_graph_canvas::{CanvasEdgeVariant, MAX_CANVAS_EDGES, MAX_CANVAS_NODES},
    };
    use language_tools::language_tool_tree::{ExpandAll, Refresh, SelectFirst, SelectNext};

    let root = cached_jvm_fixture_path("GROOVY_GRADLE_GRAPH_ROOT");
    let build_java = cached_jvm_fixture_path("GROOVY_BUILD_JAVA_HOME");
    let gradle_installation = cached_jvm_fixture_path("GROOVY_GRADLE_HOME");
    let gradle_user_home = cached_jvm_fixture_path("GRADLE_USER_HOME");
    let options = serde_json::json!({
        "autobuild": {"enabled": false},
        "configuration": {"updateBuildConfiguration": "disabled"},
        "import": {"maven": {"enabled": false}, "gradle": {
            "enabled": true, "offline": {"enabled": true}, "wrapper": {"enabled": false},
            "home": gradle_installation, "java": {"home": build_java},
            "user": {"home": gradle_user_home}, "arguments": ["--offline"],
        }},
    });
    let (project, worktree_id, _provider_data) = start_cached_fixture_jdtls(
        &root,
        options,
        &[cached_jvm_fixture_path("GROOVY_GRADLE_MODEL_JAR")],
        cx,
    )
    .await;
    let lsp_store = project.read_with(cx, |project, _| project.lsp_store());
    let (_source, _open_source) = project
        .update(cx, |project, cx| {
            project.open_local_buffer_with_lsp(
                root.join("application/src/main/java/GraphProbe.java"),
                cx,
            )
        })
        .await
        .expect("Gradle module source");
    let deadline = Instant::now() + Duration::from_secs(90);
    let mut refresh_at = Instant::now();
    loop {
        cx.run_until_parked();
        if lsp_store.read_with(cx, |store, _| {
            store
                .jdtls_project_snapshot(worktree_id)
                .is_some_and(|(snapshot, current)| {
                    current
                        && snapshot
                            .projects
                            .iter()
                            .any(|module| module.module_root.path.as_unix_str() == "application")
                })
        }) {
            break;
        }
        assert!(
            Instant::now() < deadline,
            "JDTLS did not import the Gradle module"
        );
        if Instant::now() >= refresh_at {
            lsp_store.update(cx, |store, cx| store.refresh_jdtls_project(worktree_id, cx));
            refresh_at = Instant::now() + Duration::from_secs(5);
        }
        cx.background_executor
            .timer(Duration::from_millis(100))
            .await;
    }
    if matches!(run, GradleFixtureRun::OrderedTasks) {
        cx.update(terminal_view::init);
    }
    let (workspace, panel, cx) = mount_dependencies_panel(project, cx).await;
    cx.run_until_parked();
    cx.update(|window, cx| window.draw(cx).clear(cx));
    cx.dispatch_action(ShowGradle);
    synchronize_fixture_gradle(&panel, cx);
    workspace.update_in(cx, |workspace, window, cx| {
        workspace.focus_panel::<DependenciesPanel>(window, cx);
    });
    cx.update(|window, cx| window.draw(cx).clear(cx));
    let deadline = Instant::now() + Duration::from_secs(90);
    loop {
        cx.run_until_parked();
        cx.dispatch_action(ExpandAll);
        if panel.read_with(cx, |panel, _| {
            let (_, rows, _) = panel.snapshot_for_test();
            rows.iter().any(|row| row.label == "qualificationGraph")
        }) {
            break;
        }
        if Instant::now() >= deadline
            || lsp_store.read_with(cx, |store, _| store.jdtls_project_query_failed(worktree_id))
        {
            let (status, rows, _) = panel.read_with(cx, |panel, _| panel.snapshot_for_test());
            let modules = lsp_store.read_with(cx, |store, _| {
                let (snapshot, current) = store
                    .jdtls_project_snapshot(worktree_id)
                    .expect("imported modules");
                (
                    current,
                    snapshot
                        .projects
                        .iter()
                        .map(|module| {
                            (
                                module.module_root.path.to_string(),
                                module.gradle.as_ref().map(|gradle| {
                                    gradle
                                        .configurations
                                        .iter()
                                        .map(|config| config.name.clone())
                                        .collect::<Vec<_>>()
                                }),
                            )
                        })
                        .collect::<Vec<_>>(),
                )
            });
            let labels: Vec<_> = rows.iter().map(|row| row.label.as_str()).collect();
            panic!(
                "the Dependencies tree did not receive the real Gradle configuration: {status:?}, {modules:?}, {labels:?}"
            );
        }
        cx.background_executor
            .timer(Duration::from_millis(100))
            .await;
    }
    cx.dispatch_action(Refresh);
    let refresh = lsp_store.read_with(cx, |store, _| {
        store
            .jdtls_project_query_token(worktree_id)
            .expect("the toolbar started a read refresh")
    });
    cx.dispatch_action(Refresh);
    assert_eq!(
        lsp_store.read_with(cx, |store, _| store.jdtls_project_query_token(worktree_id)),
        Some(refresh),
        "a repeated toolbar refresh must keep the read that retained configured Gradle metadata"
    );
    let deadline = Instant::now() + Duration::from_secs(30);
    loop {
        cx.run_until_parked();
        if lsp_store.read_with(cx, |store, _| {
            store
                .jdtls_project_snapshot(worktree_id)
                .is_some_and(|(_, current)| current)
        }) {
            break;
        }
        assert!(
            Instant::now() < deadline,
            "Gradle ownership did not refresh"
        );
        cx.background_executor
            .timer(Duration::from_millis(100))
            .await;
    }
    assert!(
        lsp_store.read_with(cx, |store, _| {
            store
                .jdtls_project_snapshot(worktree_id)
                .is_some_and(|(snapshot, current)| {
                    current
                        && snapshot.projects.iter().any(|module| {
                            module.module_root.path.as_unix_str() == "application"
                                && module.gradle.as_ref().is_some_and(|gradle| {
                                    gradle
                                        .configurations
                                        .iter()
                                        .any(|config| config.name == "qualificationGraph")
                                })
                        })
                })
        }),
        "the read refresh must retain the configured application graph"
    );
    if matches!(run, GradleFixtureRun::OrderedTasks) {
        verify_gradle_queue(
            &root,
            &build_java,
            &gradle_installation,
            &gradle_user_home,
            &workspace,
            &panel,
            cx,
        )
        .await;
        return;
    }
    let draw_timed_frame = |cx: &mut VisualTestContext, operation: &str, started: Instant| {
        cx.update(|window, cx| window.draw(cx).clear(cx));
        eprintln!(
            "Mounted Gradle graph timing: {operation}={:.3} ms",
            started.elapsed().as_secs_f64() * 1000.0,
        );
    };
    let select_configuration = |cx: &mut VisualTestContext| {
        workspace.update_in(cx, |workspace, window, cx| {
            workspace.focus_panel::<DependenciesPanel>(window, cx);
        });
        cx.update(|window, cx| window.draw(cx).clear(cx));
        cx.dispatch_action(ExpandAll);
        let configuration = panel.read_with(cx, |panel, _| {
            let (_, rows, _) = panel.snapshot_for_test();
            rows.iter()
                .position(|row| row.label == "qualificationGraph")
                .expect("current Gradle configuration")
        });
        cx.dispatch_action(SelectFirst);
        for _ in 0..configuration {
            cx.dispatch_action(SelectNext);
        }
    };
    select_configuration(cx);
    dispatch(cx, "groovy_dependencies_panel::CollectSelectedGraph");
    let deadline = Instant::now() + Duration::from_secs(90);
    let graph = loop {
        cx.run_until_parked();
        if let Some(graph) = lsp_store.read_with(cx, |store, _| {
            let (snapshot, current) = store.jdtls_project_snapshot(worktree_id)?;
            if !current {
                return None;
            }
            snapshot.projects.iter().find_map(|module| {
                let graph = module.gradle.as_ref()?.dependency_graph.as_ref()?;
                (graph.resolution.configuration == "qualificationGraph")
                    .then(|| graph.resolution.clone())
            })
        }) {
            break graph;
        }
        assert!(
            Instant::now() < deadline,
            "the selected offline Gradle graph was not admitted"
        );
        cx.background_executor
            .timer(Duration::from_millis(100))
            .await;
    };
    assert_eq!((graph.components.len(), graph.edges.len()), (126, 413));
    assert!(!graph.resolution_complete);
    eprintln!("Gradle Dependencies admitted 126 components and 413 edges");
    let leaf = graph
        .components
        .iter()
        .find(|component| component.module.as_deref() == Some("leaf-12-08"))
        .expect("late transitive leaf");
    let (incoming_index, incoming) = graph
        .edges
        .iter()
        .enumerate()
        .find(|(_, edge)| edge.selected.as_deref() == Some(&leaf.id))
        .expect("actual provider edge to the leaf");
    select_configuration(cx);
    open_dependency_row_command(&panel, cx, "Show Diagram");
    let started = Instant::now();
    dispatch_graph_action(cx, "menu::Confirm");
    cx.run_until_parked();
    draw_timed_frame(cx, "open", started);
    let diagram = workspace
        .read_with(cx, |workspace, cx| {
            workspace.item_of_type::<DependencyDiagramItem>(cx)
        })
        .unwrap_or_else(|| {
            let notice = cx.update(|window, cx| {
                window.draw(cx).clear(cx);
                let tree: serde_json::Value =
                    serde_json::from_str(&window.debug_a11y_tree_json().expect("window tree"))
                        .expect("accessibility JSON");
                tree["nodes"]
                    .as_object()
                    .expect("accessibility nodes")
                    .values()
                    .find(|node| node["aria"]["label"] == "Dependency graph status")
                    .map(|node| node["aria"]["value"].clone())
            });
            panic!("editor diagram from the selected Gradle configuration: {notice:?}")
        });
    diagram.read_with(cx, |diagram, cx| {
        let canvas = diagram.canvas().read(cx);
        assert!(canvas.graph.truncated);
        assert!(canvas.graph.node(&leaf.id).is_none());
    });

    let search_dependency = |cx: &mut VisualTestContext, query: &str, coordinate: &str| {
        focus_control(cx, "Search dependency diagram nodes");
        press_enter(cx);
        for _ in 0..2 {
            cx.update(|window, cx| {
                window.draw(cx).clear(cx);
                window.simulate_next_frame(cx);
            });
        }
        let started = Instant::now();
        cx.simulate_input(query);
        let presented = cx.update(|window, cx| {
            window.draw(cx).clear(cx);
            let presented = started.elapsed();
            let tree: serde_json::Value =
                serde_json::from_str(&window.debug_a11y_tree_json().expect("diagram search"))
                    .expect("accessibility JSON");
            let nodes = tree["nodes"].as_object().expect("accessibility nodes");
            assert_eq!(
                nodes
                    .values()
                    .filter(|node| node["aria"]["label"] == coordinate)
                    .count(),
                1,
                "the picker renders one exact dependency",
            );
            assert!(!nodes.values().any(|node| {
                node["aria"]["label"] == "Dependency graph status"
                    && node["aria"]["value"]
                        .as_str()
                        .is_some_and(|status| status.contains("Diagram unavailable"))
            }));
            presented
        });
        eprintln!(
            "Mounted Gradle graph timing: search-{query}={:.3} ms",
            presented.as_secs_f64() * 1000.0,
        );
        let started = Instant::now();
        dispatch(cx, "menu::Confirm");
        cx.run_until_parked();
        draw_timed_frame(cx, &format!("reveal-{query}"), started);
    };
    search_dependency(cx, "leaf-12-08", "verification:leaf-12-08:1.0");
    diagram.read_with(cx, |diagram, cx| {
        let canvas = diagram.canvas().read(cx);
        assert_eq!(canvas.focus.as_deref(), Some(leaf.id.as_str()));
        assert!(canvas.selection.contains(&leaf.id));
        assert!(canvas.graph.nodes.len() <= MAX_CANVAS_NODES);
        assert!(canvas.graph.edges.len() <= MAX_CANVAS_EDGES);
        assert!(canvas.graph.edges.iter().any(|edge| {
            edge.from == incoming.from
                && edge.to == leaf.id
                && edge.provider_index == incoming_index
                && edge.variant == CanvasEdgeVariant::Dependency
        }));
    });
    eprintln!(
        "Mounted Gradle Dependencies admitted 126 components and 413 edges and searched to the exact provider edge for verification:leaf-12-08:1.0"
    );
    let viewport = diagram.read_with(cx, |diagram, cx| diagram.canvas().read(cx).viewport.clone());
    let started = Instant::now();
    dispatch(cx, "groovy_dependencies_panel::InspectGraphNeighbours");
    cx.run_until_parked();
    draw_timed_frame(cx, "neighbours", started);
    diagram.read_with(cx, |diagram, cx| {
        let canvas = diagram.canvas().read(cx);
        assert!(canvas.inspected.contains(&incoming.from));
        assert!(canvas.inspected_edges.contains(&incoming_index));
    });
    let started = Instant::now();
    dispatch(cx, "groovy_dependencies_panel::InspectGraphRootPaths");
    cx.run_until_parked();
    draw_timed_frame(cx, "shortest-root-paths", started);
    let root_edge = graph
        .edges
        .iter()
        .position(|edge| {
            edge.from == graph.root_component
                && edge.selected.as_deref() == Some(incoming.from.as_str())
        })
        .expect("root edge to the leaf's branch");
    diagram.read_with(cx, |diagram, cx| {
        let canvas = diagram.canvas().read(cx);
        let visible_path = canvas
            .graph
            .edges
            .iter()
            .map(|edge| edge.provider_index)
            .filter(|index| [root_edge, incoming_index].contains(index))
            .collect();
        assert_eq!(canvas.inspected_edges, visible_path);
        assert_eq!(canvas.viewport, viewport);
    });
    let inspection_announces = |cx: &mut VisualTestContext, heading: &str, details: &[&str]| {
        cx.update(|window, cx| {
            window.draw(cx).clear(cx);
            let tree: serde_json::Value =
                serde_json::from_str(&window.debug_a11y_tree_json().expect("diagram inspection"))
                    .expect("accessibility JSON");
            tree["nodes"]
                .as_object()
                .expect("accessibility nodes")
                .values()
                .any(|node| {
                    node["aria"]["value"].as_str().is_some_and(|value| {
                        value.starts_with(heading)
                            && details.iter().all(|detail| value.contains(detail))
                    })
                })
        })
    };
    assert!(inspection_announces(
        cx,
        "Shortest root paths:",
        &["Shortest distance 2"]
    ));

    let observer = graph
        .components
        .iter()
        .find(|component| component.module.as_deref() == Some("shared-observer"))
        .expect("dependency with 96 root paths");
    search_dependency(cx, "shared-observer", "verification:shared-observer:1.0");
    let started = Instant::now();
    dispatch(cx, "groovy_dependencies_panel::InspectGraphAllRootPaths");
    cx.run_until_parked();
    draw_timed_frame(cx, "all-root-paths", started);
    assert!(
        inspection_announces(
            cx,
            "All root paths:",
            &["64 bounded simple paths", "Enumeration reached its limit",]
        ),
        "the diagram announces the actual path truncation"
    );
    let generation = lsp_store.read_with(cx, |store, _| {
        store
            .jdtls_project_snapshot(worktree_id)
            .expect("current graph")
            .0
            .generation
    });
    dispatch(cx, "groovy_dependencies_panel::InspectGraphAllUsages");
    cx.run_until_parked();
    let linked_analyzer = workspace
        .read_with(cx, |workspace, cx| {
            workspace.active_item_as::<DependencyAnalyzerItem>(cx)
        })
        .expect("All usages activates the analyzer");
    linked_analyzer.read_with(cx, |analyzer, _| {
        assert_eq!(analyzer.selected_key(), Some(observer.id.as_str()));
        assert_eq!(analyzer.scope().label(), "qualificationGraph");
        assert!(analyzer.usages_truncated());
    });
    cx.dispatch_action(ShowInDependencyDiagram {
        node_key: observer.id.clone(),
    });
    cx.run_until_parked();
    assert_eq!(
        workspace.read_with(cx, |workspace, cx| workspace
            .active_item_as::<DependencyDiagramItem>(cx)),
        Some(diagram.clone()),
    );
    diagram.read_with(cx, |diagram, cx| {
        assert_eq!(
            diagram.canvas().read(cx).focus.as_deref(),
            Some(observer.id.as_str())
        );
    });
    lsp_store.read_with(cx, |store, _| {
        let (snapshot, current) = store
            .jdtls_project_snapshot(worktree_id)
            .expect("current graph");
        assert!(current);
        assert_eq!(snapshot.generation, generation);
    });
    eprintln!(
        "Mounted Gradle checked neighbours, shortest paths, 64 of 96 root paths and round-trip analyzer navigation without refreshing the provider"
    );
    select_configuration(cx);
    dispatch(cx, "groovy_dependencies_panel::ShowDependencyDiagramPopup");
    cx.run_until_parked();
    assert!(workspace.read_with(cx, |workspace, cx| {
        workspace
            .active_modal::<DependencyDiagramPopup>(cx)
            .is_some()
    }));
    cx.simulate_keystrokes("escape");
    assert!(workspace.read_with(cx, |workspace, cx| {
        workspace
            .active_modal::<DependencyDiagramPopup>(cx)
            .is_none()
    }));
    select_configuration(cx);
    dispatch(cx, "groovy_dependencies_panel::AnalyzeDependencies");
    cx.run_until_parked();
    let analyzer = workspace
        .read_with(cx, |workspace, cx| {
            workspace.item_of_type::<DependencyAnalyzerItem>(cx)
        })
        .expect("analyzer from the selected Gradle configuration");
    analyzer.read_with(cx, |analyzer, _| {
        assert_eq!(analyzer.scope().label(), "qualificationGraph");
    });
    eprintln!("Mounted Gradle opened the diagram popup and analyzer from the same admitted scope");
}

#[cfg(all(test, unix))]
fn select_fixture_gradle_task(
    workspace: &Entity<Workspace>,
    panel: &Entity<jvm_ui::DependenciesPanel>,
    path: &str,
    required_options: &[&str],
    cx: &mut VisualTestContext,
) {
    use jvm_ui::DependenciesPanel;
    use language_tools::language_tool_tree::{ExpandAll, SelectFirst, SelectNext};

    workspace.update_in(cx, |workspace, window, cx| {
        workspace.focus_panel::<DependenciesPanel>(window, cx);
    });
    cx.update(|window, cx| window.draw(cx).clear(cx));
    cx.dispatch_action(ExpandAll);
    let task_row = panel.read_with(cx, |panel, _| {
        let (_, rows, _) = panel.snapshot_for_test();
        let (index, row) = rows
            .iter()
            .enumerate()
            .find(|(_, row)| row.label == path && row.id.0.contains(":gradle-task:"))
            .unwrap_or_else(|| panic!("missing provider Gradle task {path}"));
        assert!(
            row.secondary_label
                .as_deref()
                .is_some_and(|label| label.contains("run offline through Tasks"))
        );
        assert!(row.accessibility_label.contains("or Task options"));
        for option in required_options {
            assert!(
                rows.iter().any(|row| {
                    row.label == format!("--{option}")
                        && row.id.0.contains(":gradle-option:")
                        && row.id.0.ends_with(&format!("{path}:{option}"))
                }),
                "the option is declared by the Gradle provider"
            );
        }
        index
    });
    cx.dispatch_action(SelectFirst);
    for _ in 0..task_row {
        cx.dispatch_action(SelectNext);
    }
    cx.update(|window, cx| window.draw(cx).clear(cx));
}

#[cfg(all(test, unix))]
fn assert_gradle_queue_rows(
    panel: &Entity<jvm_ui::DependenciesPanel>,
    [first, second]: [&str; 2],
    cx: &mut VisualTestContext,
) {
    let queue = panel.read_with(cx, |panel, _| {
        panel
            .snapshot_for_test()
            .1
            .into_iter()
            .filter(|row| row.id.0.starts_with("groovy-ordered-operation:"))
            .map(|row| row.label.clone())
            .collect::<Vec<_>>()
    });
    assert_eq!(queue, [format!("1. {first}"), format!("2. {second}")]);
}

#[cfg(all(test, unix))]
async fn verify_gradle_queue(
    root: &std::path::Path,
    build_java: &std::path::Path,
    gradle_installation: &std::path::Path,
    gradle_user_home: &std::path::Path,
    workspace: &Entity<Workspace>,
    panel: &Entity<jvm_ui::DependenciesPanel>,
    cx: &mut VisualTestContext,
) {
    const WRITE: &str = ":application:qualificationQueueWrite";
    const READ: &str = ":application:qualificationQueueRead";
    const MESSAGE: &str = "value $ZED_FILE :library:help";
    const BOOLEAN_RESULT: &str = "marker=false, receipt=true";
    let output = root.join("application/build/qualification/queue-message.txt");
    let boolean_output = output.with_file_name("queue-options.txt");
    assert!(
        !output.exists() && !boolean_output.exists(),
        "the disposable fixture has no Task output"
    );
    let terminal_panel = mount_fixture_terminal(workspace, cx).await;
    select_fixture_gradle_task(
        workspace,
        panel,
        WRITE,
        &["project-dir", "emit-marker", "record-receipt"],
        cx,
    );
    let options = [
        format!("--project-dir={MESSAGE}"),
        "--no-emit-marker".to_owned(),
        "--record-receipt".to_owned(),
    ];
    let option_json = serde_json::to_string(&options).expect("Gradle option JSON");
    type_fixture_options(panel, cx, "Gradle task options", &option_json);
    dispatch_graph_action(cx, "groovy_dependencies_panel::AddSelectedOrderedOperation");
    select_fixture_gradle_task(workspace, panel, READ, &[], cx);
    dispatch_graph_action(cx, "groovy_dependencies_panel::AddSelectedOrderedOperation");
    dispatch_graph_action(cx, "groovy_dependencies_panel::ShowOrderedOperations");
    assert_gradle_queue_rows(panel, [&format!("{WRITE} (3 options)"), READ], cx);
    assert!(
        !output.exists() && !boolean_output.exists(),
        "queueing operations does not start a Task"
    );
    dispatch_graph_action(cx, "groovy_dependencies_panel::RunOrderedOfflineOperations");
    let mut arguments = vec![
        "--offline".to_owned(),
        format!("-Dorg.gradle.java.home={}", build_java.display()),
        "--gradle-user-home".to_owned(),
        gradle_user_home
            .to_str()
            .expect("Gradle home path")
            .to_owned(),
        "--".to_owned(),
        WRITE.to_owned(),
    ];
    arguments.extend(options);
    arguments.push(READ.to_owned());
    let transcript = assert_fixture_task(
        &terminal_panel,
        root,
        &gradle_installation.join("bin/gradle"),
        &arguments,
        None,
        cx,
    )
    .await;
    let write = transcript
        .find("QUALIFICATION_QUEUE_WRITE")
        .expect("Gradle write task");
    let read = transcript
        .find(&format!("QUALIFICATION_QUEUE_READ={MESSAGE}"))
        .expect("Gradle read task saw the exact option");
    let boolean_read = transcript
        .find(&format!("QUALIFICATION_QUEUE_OPTIONS={BOOLEAN_RESULT}"))
        .expect("Gradle read task saw the primitive and property Boolean values");
    assert!(write < read && read < boolean_read, "{transcript}");
    assert_eq!(
        std::fs::read_to_string(output).expect("Gradle output"),
        MESSAGE
    );
    assert_eq!(
        std::fs::read_to_string(boolean_output).expect("Gradle Boolean output"),
        BOOLEAN_RESULT
    );
    eprintln!(
        "Mounted Gradle ran both tasks in order and verified the literal and Boolean options in one offline Task"
    );
}

#[cfg(all(test, unix))]
async fn wait_for_maven_module(
    lsp_store: &Entity<project::LspStore>,
    worktree_id: WorktreeId,
    pom: &str,
    ready: impl Fn(&project::jvm_project::MavenProject) -> bool,
    cx: &mut TestAppContext,
) {
    let deadline = Instant::now() + Duration::from_secs(90);
    let mut refresh_at = Instant::now();
    loop {
        cx.run_until_parked();
        if lsp_store.read_with(cx, |store, _| {
            store
                .jdtls_project_snapshot(worktree_id)
                .is_some_and(|(snapshot, current)| {
                    current
                        && snapshot.projects.iter().any(|module| {
                            module.maven.as_ref().is_some_and(|maven| {
                                maven.pom.path.as_unix_str() == pom && ready(maven)
                            })
                        })
                })
        }) {
            break;
        }
        assert!(
            Instant::now() < deadline,
            "JDTLS did not import the Maven module"
        );
        if Instant::now() >= refresh_at {
            lsp_store.update(cx, |store, cx| store.refresh_jdtls_project(worktree_id, cx));
            refresh_at = Instant::now() + Duration::from_secs(5);
        }
        cx.background_executor
            .timer(Duration::from_millis(100))
            .await;
    }
}

#[cfg(all(test, unix))]
async fn show_ready_maven_view(
    lsp_store: &Entity<project::LspStore>,
    worktree_id: WorktreeId,
    cx: &mut VisualTestContext,
) {
    use jvm_ui::ShowMaven;
    use language_tools::language_tool_tree::Refresh;

    cx.update(|window, cx| window.draw(cx).clear(cx));
    cx.dispatch_action(ShowMaven);
    cx.run_until_parked();
    cx.dispatch_action(Refresh);
    let deadline = Instant::now() + Duration::from_secs(30);
    loop {
        cx.run_until_parked();
        if lsp_store.read_with(cx, |store, _| {
            !store.jdtls_project_query_pending(worktree_id)
                && store
                    .jdtls_project_snapshot(worktree_id)
                    .is_some_and(|(_, current)| current)
        }) {
            break;
        }
        assert!(Instant::now() < deadline, "Maven ownership did not refresh");
        cx.background_executor
            .timer(Duration::from_millis(100))
            .await;
    }
}

#[cfg(all(test, unix))]
#[gpui::test]
#[ignore = "requires a disposable offline Maven graph, pinned JDTLS and its Maven provider"]
async fn cached_maven_graph_reaches_mounted_dependency_analyzer(cx: &mut TestAppContext) {
    use jvm_ui::{
        DependenciesPanel,
        dependency_analyzer_item::{
            DependencyAnalyzerFilter, DependencyAnalyzerItem, DependencyAnalyzerPresentation,
            SelectDependencyAnalyzerFilter, ShowInDependencyDiagram,
            ToggleDependencyAnalyzerPresentation,
        },
        dependency_diagram_item::{DependencyDiagramItem, SelectDependencyDiagramScope},
        dependency_graph_canvas::{CanvasEdgeVariant, CanvasNodeKind},
    };
    use language_tools::language_tool_tree::{ExpandAll, SelectFirst, SelectNext};

    let root = cached_jvm_fixture_path("GROOVY_MAVEN_GRAPH_ROOT");
    let settings = cached_jvm_fixture_path("GROOVY_MAVEN_GRAPH_SETTINGS");
    let options = serde_json::json!({
        "autobuild": {"enabled": false},
        "configuration": {"maven": {"userSettings": settings}},
        "import": {"gradle": {"enabled": false}, "maven": {
            "enabled": true, "offline": {"enabled": true},
        }},
    });
    let (project, worktree_id, _provider_data) = start_cached_fixture_jdtls(
        &root,
        options,
        &[cached_jvm_fixture_path("GROOVY_MAVEN_MODEL_JAR")],
        cx,
    )
    .await;
    let lsp_store = project.read_with(cx, |project, _| project.lsp_store());
    let (_source, _open_source) = project
        .update(cx, |project, cx| {
            project.open_local_buffer_with_lsp(
                root.join("application/src/main/java/evidence/GraphProbe.java"),
                cx,
            )
        })
        .await
        .expect("Maven module source");
    let pom = "application/pom.xml";
    wait_for_maven_module(&lsp_store, worktree_id, pom, |_| true, cx).await;
    let (workspace, panel, cx) = mount_dependencies_panel(project, cx).await;
    show_ready_maven_view(&lsp_store, worktree_id, cx).await;
    let select_application = |cx: &mut VisualTestContext| {
        workspace.update_in(cx, |workspace, window, cx| {
            workspace.focus_panel::<DependenciesPanel>(window, cx);
        });
        cx.update(|window, cx| window.draw(cx).clear(cx));
        cx.dispatch_action(ExpandAll);
        let row = panel.read_with(cx, |panel, _| {
            let (status, rows, navigation) = panel.snapshot_for_test();
            rows.iter()
                .position(|row| {
                    row.is_branch
                        && row.id.0.starts_with("jdtls:")
                        && navigation.get(&row.id).is_some_and(|path| {
                            path.worktree_id == worktree_id && path.path.as_unix_str() == pom
                        })
                })
                .unwrap_or_else(|| panic!("imported Maven application is selectable: {status:?}"))
        });
        cx.dispatch_action(SelectFirst);
        for _ in 0..row {
            cx.dispatch_action(SelectNext);
        }
        cx.update(|window, cx| window.draw(cx).clear(cx));
    };
    select_application(cx);
    assert!(!lsp_store.read_with(cx, |store, _| {
        store.jdtls_project_query_pending(worktree_id)
    }));
    dispatch_graph_action(cx, "groovy_dependencies_panel::CollectSelectedGraph");
    if !lsp_store.read_with(cx, |store, _| {
        store.jdtls_project_query_pending(worktree_id)
    }) {
        let status = cx.update(|window, cx| {
            window.draw(cx).clear(cx);
            let tree: serde_json::Value =
                serde_json::from_str(&window.debug_a11y_tree_json().expect("Dependencies tree"))
                    .expect("accessibility JSON");
            tree["nodes"]
                .as_object()
                .expect("accessibility nodes")
                .values()
                .find(|node| node["aria"]["label"] == "Dependency graph status")
                .map(|node| node["aria"]["value"].clone())
        });
        panic!("the Maven graph action did not start a provider request: {status:?}");
    }
    let deadline = Instant::now() + Duration::from_secs(90);
    let (graph, generation) = loop {
        cx.run_until_parked();
        if let Some(graph) = lsp_store.read_with(cx, |store, _| {
            let (snapshot, current) = store.jdtls_project_snapshot(worktree_id)?;
            if !current {
                return None;
            }
            snapshot.projects.iter().find_map(|module| {
                let maven = module.maven.as_ref()?;
                if maven.pom.path.as_unix_str() != pom {
                    return None;
                }
                Some((maven.dependency_graph.clone()?, snapshot.generation))
            })
        }) {
            break graph;
        }
        assert!(
            Instant::now() < deadline
                && !lsp_store
                    .read_with(cx, |store, _| store.jdtls_project_query_failed(worktree_id)),
            "the selected offline Maven graph was not admitted"
        );
        cx.background_executor
            .timer(Duration::from_millis(100))
            .await;
    };
    assert_eq!((graph.components.len(), graph.edges.len()), (7, 6));
    assert!(graph.offline && graph.cached_only && graph.occurrences_known);
    let component = |name: &str, version: &str| {
        graph
            .components
            .iter()
            .find(|component| component.artifact_id == name && component.version == version)
            .expect("fixture component")
    };
    let winner = graph
        .edges
        .iter()
        .find(|edge| edge.component == component("shared", "1").id)
        .expect("first requested version");
    let loser = graph
        .edges
        .iter()
        .find(|edge| edge.component == component("shared", "2").id)
        .expect("second requested version");
    assert!(!winner.omitted && !winner.direct);
    assert!(loser.omitted && !loser.direct);
    assert_ne!(winner.target_node, loser.target_node);
    assert_eq!(loser.selected_node, winner.target_node);
    let missing = component("uncached", "1");
    let missing_edge = graph
        .edges
        .iter()
        .find(|edge| edge.component == missing.id)
        .expect("edge to the occurrence with an unavailable descriptor");
    let test_edge = graph
        .edges
        .iter()
        .find(|edge| edge.component == component("test-only", "1").id)
        .expect("test scope occurrence");
    assert_eq!(test_edge.scope, "test");
    assert!(!graph.collection_complete && !graph.structural_coverage_known);
    assert!(
        graph
            .unavailable_descriptors
            .iter()
            .any(|fact| fact.component == missing.id)
    );

    select_application(cx);
    dispatch_graph_action(cx, "groovy_dependencies_panel::ShowDependencyDiagram");
    cx.run_until_parked();
    let diagram = workspace
        .read_with(cx, |workspace, cx| {
            workspace.active_item_as::<DependencyDiagramItem>(cx)
        })
        .expect("diagram from the selected Maven project");
    let canvas = diagram.read_with(cx, |diagram, _| {
        assert_eq!(diagram.scope().label(), "All scopes");
        diagram.canvas().clone()
    });
    canvas.update(cx, |canvas, _| {
        assert!(canvas.graph.edges.iter().any(|edge| {
            edge.from == loser.from_node
                && edge.to == loser.target_node
                && edge.variant == CanvasEdgeVariant::Omitted
        }));
        assert!(canvas.graph.nodes.iter().any(|node| {
            node.component_id == missing.id && node.kind == CanvasNodeKind::Unresolved
        }));
        assert!(canvas.graph.edges.iter().any(|edge| {
            edge.from == missing_edge.from_node
                && edge.to == missing_edge.target_node
                && edge.variant == CanvasEdgeVariant::Unresolved
        }));
        assert!(
            canvas
                .graph
                .edges
                .iter()
                .any(|edge| edge.to == test_edge.target_node)
        );
    });
    cx.dispatch_action(SelectDependencyDiagramScope {
        label: "compile".to_owned(),
    });
    cx.run_until_parked();
    diagram.read_with(cx, |diagram, _| {
        assert_eq!(diagram.scope().label(), "compile")
    });
    canvas.update(cx, |canvas, _| {
        assert!(
            !canvas
                .graph
                .edges
                .iter()
                .any(|edge| edge.to == test_edge.target_node)
        );
        assert!(canvas.select_node(&winner.target_node, false, false));
    });
    dispatch_graph_action(cx, "groovy_dependencies_panel::InspectGraphAllUsages");
    cx.run_until_parked();
    let analyzer = workspace
        .read_with(cx, |workspace, cx| {
            workspace.active_item_as::<DependencyAnalyzerItem>(cx)
        })
        .expect("Maven All usages opens the analyzer");
    analyzer.read_with(cx, |analyzer, _| {
        assert_eq!(analyzer.scope().label(), "compile");
        assert_eq!(analyzer.selected_key(), Some(winner.target_node.as_str()));
        assert!(!analyzer.usages_truncated());
    });
    cx.dispatch_action(ShowInDependencyDiagram {
        node_key: winner.target_node.clone(),
    });
    cx.run_until_parked();
    assert_eq!(
        workspace.read_with(cx, |workspace, cx| {
            workspace.active_item_as::<DependencyDiagramItem>(cx)
        }),
        Some(diagram.clone())
    );
    diagram.read_with(cx, |diagram, _| {
        assert_eq!(diagram.scope().label(), "compile")
    });
    assert_eq!(
        canvas.read_with(cx, |canvas, _| canvas.focus.clone()),
        Some(winner.target_node.clone())
    );

    canvas.update(cx, |canvas, _| {
        assert!(canvas.select_node(&missing_edge.target_node, false, false));
    });
    dispatch_graph_action(cx, "groovy_dependencies_panel::InspectGraphAllUsages");
    cx.run_until_parked();
    analyzer.read_with(cx, |analyzer, _| {
        assert_eq!(
            analyzer.selected_key(),
            Some(missing_edge.target_node.as_str())
        );
    });
    cx.update(|window, cx| window.draw(cx).clear(cx));
    cx.dispatch_action(ToggleDependencyAnalyzerPresentation);
    analyzer.read_with(cx, |analyzer, _| {
        assert_eq!(
            analyzer.presentation(),
            DependencyAnalyzerPresentation::Flat
        );
    });
    for (filter, expected) in [
        (
            DependencyAnalyzerFilter::All,
            graph
                .edges
                .iter()
                .filter(|edge| edge.scope == "compile")
                .map(|edge| &edge.target_node)
                .collect(),
        ),
        (
            DependencyAnalyzerFilter::Conflicts,
            vec![&winner.target_node, &loser.target_node],
        ),
        (
            DependencyAnalyzerFilter::Unresolved,
            vec![&missing_edge.target_node],
        ),
    ] {
        cx.dispatch_action(SelectDependencyAnalyzerFilter { filter });
        cx.run_until_parked();
        analyzer.read_with(cx, |analyzer, _| assert_eq!(analyzer.filter(), filter));
        cx.dispatch_action(SelectFirst);
        let mut selected = Vec::new();
        for _ in &expected {
            selected.push(analyzer.read_with(cx, |analyzer, _| {
                analyzer
                    .selected_key()
                    .expect("filtered occurrence")
                    .to_owned()
            }));
            cx.dispatch_action(SelectNext);
        }
        assert_eq!(
            analyzer.read_with(cx, |analyzer, _| analyzer.selected_key().map(str::to_owned)),
            selected.last().cloned(),
            "the {filter:?} filter ends after its matching occurrences"
        );
        selected.sort_unstable();
        let mut expected = expected.into_iter().cloned().collect::<Vec<_>>();
        expected.sort_unstable();
        assert_eq!(selected, expected);
    }
    select_application(cx);
    for _ in 0..3 {
        dispatch_graph_action(cx, "groovy_dependencies_panel::CycleMavenGraphScope");
    }
    cx.run_until_parked();
    dispatch_graph_action(cx, "groovy_dependencies_panel::AnalyzeDependencies");
    cx.run_until_parked();
    assert_eq!(
        workspace.read_with(cx, |workspace, cx| workspace
            .active_item_as::<DependencyAnalyzerItem>(cx)),
        Some(analyzer.clone()),
        "the scoped tree reuses the open Maven analyzer",
    );
    analyzer.read_with(cx, |analyzer, _| {
        assert_eq!(analyzer.scope().label(), "test");
        assert_eq!(analyzer.filter(), DependencyAnalyzerFilter::Unresolved);
        assert_eq!(
            analyzer.presentation(),
            DependencyAnalyzerPresentation::Flat
        );
    });

    select_application(cx);
    cx.dispatch_action(ExpandAll);
    let scoped_dependency = panel.read_with(cx, |panel, _| {
        let (_, rows, _) = panel.snapshot_for_test();
        rows.iter()
            .position(|row| row.label.contains("test-only") && row.id.0.contains("maven-path"))
            .expect("test occurrence in the filtered tree")
    });
    cx.dispatch_action(SelectFirst);
    for _ in 0..scoped_dependency {
        cx.dispatch_action(SelectNext);
    }
    dispatch_graph_action(cx, "groovy_dependencies_panel::ShowDependencyDiagram");
    cx.run_until_parked();
    assert_eq!(
        workspace.read_with(cx, |workspace, cx| workspace
            .active_item_as::<DependencyDiagramItem>(cx)),
        Some(diagram.clone()),
        "the scoped tree reuses the open Maven diagram",
    );
    diagram.read_with(cx, |diagram, cx| {
        assert_eq!(diagram.scope().label(), "test");
        let canvas = diagram.canvas().read(cx);
        assert_eq!(
            canvas.focus.as_deref(),
            Some(test_edge.target_node.as_str())
        );
        assert_eq!(canvas.graph.edges.len(), 1);
        assert_eq!(canvas.graph.edges[0].to, test_edge.target_node);
    });
    eprintln!(
        "The filtered Maven tree passed test scope to its existing diagram and analyzer without refreshing the provider"
    );
    lsp_store.read_with(cx, |store, _| {
        let (snapshot, current) = store
            .jdtls_project_snapshot(worktree_id)
            .expect("admitted graph");
        assert!(current);
        assert_eq!(snapshot.generation, generation);
    });
    eprintln!(
        "Mounted Maven checked mediation and missing descriptors, diagram–analyzer navigation, and conflict and unresolved filters"
    );
}

#[cfg(all(test, unix))]
#[gpui::test]
#[ignore = "requires a cached Maven Help goal, pinned Maven wrapper and pinned JDTLS"]
async fn cached_effective_pom_runs_from_maven_view_through_tasks(cx: &mut TestAppContext) {
    run_cached_maven_goals(MavenGoalRun::EffectivePom, cx).await;
}

#[cfg(all(test, feature = "jvm-test-actions", target_os = "macos"))]
#[gpui::test]
#[ignore = "requires a fresh offline Linux ARM64 Maven host with the cached Help goal and host settings profile"]
async fn docker_effective_pom_runs_from_maven_view_through_tasks(cx: &mut TestAppContext) {
    run_maven_goal_fixture(MavenGoalRun::EffectivePom, MavenGoalConnection::Docker, cx).await;
}

#[cfg(all(test, unix))]
#[gpui::test]
#[ignore = "requires cached Maven Help goals, pinned Maven wrapper and pinned JDTLS"]
async fn cached_maven_help_goals_run_in_queue_order_with_task_options(cx: &mut TestAppContext) {
    run_cached_maven_goals(MavenGoalRun::OrderedHelp, cx).await;
}

#[cfg(all(test, feature = "jvm-test-actions", target_os = "macos"))]
#[gpui::test]
#[ignore = "requires a fresh offline Linux ARM64 Maven host with cached Help goals and pinned JDTLS"]
async fn docker_maven_help_goals_run_in_queue_order_with_task_options(cx: &mut TestAppContext) {
    run_maven_goal_fixture(MavenGoalRun::OrderedHelp, MavenGoalConnection::Docker, cx).await;
}

#[cfg(all(test, feature = "jvm-test-actions", target_os = "macos"))]
#[gpui::test]
#[ignore = "requires the offline Maven ordered cancellation fixture on a fresh Docker host"]
async fn docker_maven_ordered_operations_cancel_on_host(cx: &mut TestAppContext) {
    run_maven_goal_fixture(
        MavenGoalRun::OrderedTest { failure: false },
        MavenGoalConnection::Docker,
        cx,
    )
    .await;
}

#[cfg(all(test, feature = "jvm-test-actions", target_os = "macos"))]
#[gpui::test]
#[ignore = "requires a fresh offline Docker Maven fixture with the ordered Surefire test"]
async fn docker_maven_ordered_operations_report_failure_and_recover(cx: &mut TestAppContext) {
    run_maven_goal_fixture(
        MavenGoalRun::OrderedTest { failure: true },
        MavenGoalConnection::Docker,
        cx,
    )
    .await;
}

#[cfg(all(test, unix))]
#[gpui::test]
#[ignore = "requires a cached Maven Dependency goal, pinned Maven wrapper and pinned JDTLS"]
async fn cached_maven_sources_are_reported_in_task_terminal(cx: &mut TestAppContext) {
    run_cached_maven_goals(MavenGoalRun::ResolveSources { cached: true }, cx).await;
}

#[cfg(all(test, unix))]
#[gpui::test]
#[ignore = "requires an offline Maven fixture with its source archive omitted"]
async fn missing_maven_sources_are_reported_in_successful_task(cx: &mut TestAppContext) {
    run_cached_maven_goals(MavenGoalRun::ResolveSources { cached: false }, cx).await;
}

#[cfg(all(test, unix))]
#[gpui::test]
#[ignore = "requires a cached Maven Javadoc archive, pinned Maven wrapper and pinned JDTLS"]
async fn cached_maven_javadoc_is_reported_in_task_terminal(cx: &mut TestAppContext) {
    run_cached_maven_goals(MavenGoalRun::ResolveJavadoc, cx).await;
}

#[cfg(all(test, unix))]
#[gpui::test]
#[ignore = "requires a populated Maven repository, pinned Maven wrapper and pinned JDTLS"]
async fn cached_maven_repository_readiness_is_reported_in_task_terminal(cx: &mut TestAppContext) {
    run_cached_maven_goals(MavenGoalRun::CheckOfflineRepository, cx).await;
}

#[cfg(all(test, feature = "jvm-test-actions", target_os = "macos"))]
#[gpui::test]
#[ignore = "requires a fresh offline Docker Maven fixture with the cached sources classifier"]
async fn docker_maven_reports_cached_sources(cx: &mut TestAppContext) {
    run_maven_goal_fixture(
        MavenGoalRun::ResolveSources { cached: true },
        MavenGoalConnection::Docker,
        cx,
    )
    .await;
}

#[cfg(all(test, feature = "jvm-test-actions", target_os = "macos"))]
#[gpui::test]
#[ignore = "requires a fresh offline Docker Maven fixture without the sources classifier"]
async fn docker_maven_reports_missing_sources(cx: &mut TestAppContext) {
    run_maven_goal_fixture(
        MavenGoalRun::ResolveSources { cached: false },
        MavenGoalConnection::Docker,
        cx,
    )
    .await;
}

#[cfg(all(test, feature = "jvm-test-actions", target_os = "macos"))]
#[gpui::test]
#[ignore = "requires a fresh offline Docker Maven fixture with the cached Javadoc classifier"]
async fn docker_maven_reports_cached_javadoc(cx: &mut TestAppContext) {
    run_maven_goal_fixture(
        MavenGoalRun::ResolveJavadoc,
        MavenGoalConnection::Docker,
        cx,
    )
    .await;
}

#[cfg(all(test, feature = "jvm-test-actions", target_os = "macos"))]
#[gpui::test]
#[ignore = "requires a fresh offline Docker Maven fixture with a populated repository"]
async fn docker_maven_reports_offline_repository_readiness(cx: &mut TestAppContext) {
    run_maven_goal_fixture(
        MavenGoalRun::CheckOfflineRepository,
        MavenGoalConnection::Docker,
        cx,
    )
    .await;
}

#[cfg(all(test, unix))]
enum MavenGoalRun {
    EffectivePom,
    OrderedHelp,
    #[cfg(all(feature = "jvm-test-actions", target_os = "macos"))]
    OrderedTest {
        failure: bool,
    },
    ResolveSources {
        cached: bool,
    },
    ResolveJavadoc,
    CheckOfflineRepository,
}

#[cfg(all(test, unix))]
async fn run_cached_maven_goals(run: MavenGoalRun, cx: &mut TestAppContext) {
    run_maven_goal_fixture(run, MavenGoalConnection::Local, cx).await;
}

#[cfg(all(test, unix))]
enum MavenGoalConnection {
    Local,
    #[cfg(all(feature = "jvm-test-actions", target_os = "macos"))]
    Docker,
}

#[cfg(all(test, unix))]
async fn run_maven_goal_fixture(
    run: MavenGoalRun,
    connection: MavenGoalConnection,
    cx: &mut TestAppContext,
) {
    use jvm_ui::DependenciesPanel;
    use language_tools::language_tool_tree::{ExpandAll, SelectFirst, SelectNext};

    let (plugin, version, root_key, settings_key, source, profile) = match run {
        MavenGoalRun::ResolveSources { .. }
        | MavenGoalRun::ResolveJavadoc
        | MavenGoalRun::CheckOfflineRepository => (
            "maven-dependency-plugin",
            "3.10.0",
            "GROOVY_MAVEN_SOURCE_ROOT",
            "GROOVY_MAVEN_SOURCE_SETTINGS",
            "src/main/java/evidence/ArtifactProbe.java",
            None,
        ),
        _ => (
            "maven-help-plugin",
            "3.5.2",
            "GROOVY_EFFECTIVE_POM_ROOT",
            "GROOVY_EFFECTIVE_POM_SETTINGS",
            "src/main/java/evidence/EffectivePomProbe.java",
            Some("evidence-selected"),
        ),
    };
    let goals: &[&str] = match run {
        MavenGoalRun::EffectivePom => &["effective-pom"],
        MavenGoalRun::OrderedHelp => &["active-profiles", "effective-pom"],
        #[cfg(all(feature = "jvm-test-actions", target_os = "macos"))]
        MavenGoalRun::OrderedTest { .. } => &["effective-pom"],
        MavenGoalRun::ResolveSources { .. } => &["resolve-sources"],
        MavenGoalRun::ResolveJavadoc => &["resolve"],
        MavenGoalRun::CheckOfflineRepository => &["go-offline"],
    };
    let coordinates: Vec<_> = goals
        .iter()
        .map(|goal| format!("org.apache.maven.plugins:{plugin}:{version}:{goal}"))
        .collect();
    let fixture_root = cached_jvm_fixture_path(root_key);
    let (project, worktree_id, _provider_data, root, settings, host_shell) = match connection {
        MavenGoalConnection::Local => {
            let settings = cached_jvm_fixture_path(settings_key);
            let options = serde_json::json!({
                "autobuild": {"enabled": false},
                "configuration": {"maven": {"userSettings": settings}},
                "import": {"gradle": {"enabled": false}, "maven": {
                    "enabled": true, "offline": {"enabled": true},
                }},
            });
            let (project, worktree_id, provider_data) = start_cached_fixture_jdtls(
                &fixture_root,
                options,
                &[cached_jvm_fixture_path("GROOVY_MAVEN_MODEL_JAR")],
                cx,
            )
            .await;
            cx.update(terminal_view::init);
            (
                project,
                worktree_id,
                Some(provider_data),
                fixture_root.clone(),
                settings,
                None,
            )
        }
        #[cfg(all(feature = "jvm-test-actions", target_os = "macos"))]
        MavenGoalConnection::Docker => {
            let root = std::path::PathBuf::from("/workspaces/maven");
            let settings =
                std::path::PathBuf::from("/qualification/state/settings with spaces.xml");
            let container = docker_test_fixture_container(JvmTestBuildTool::Maven);
            let (project, worktree_id) =
                connect_ordered_jvm_task_fixture(&root, &container, cx).await;
            (
                project,
                worktree_id,
                None,
                root,
                settings,
                Some("/bin/bash"),
            )
        }
    };
    let lsp_store = project.read_with(cx, |project, _| project.lsp_store());
    let source = util::rel_path::RelPath::from_unix_str(source).expect("fixture Java source path");
    let (_source, _open_source) = project
        .update(cx, |project, cx| {
            project.open_buffer_with_lsp(
                project::ProjectPath {
                    worktree_id,
                    path: source.into(),
                },
                cx,
            )
        })
        .await
        .expect("Maven module source");
    wait_for_maven_module(
        &lsp_store,
        worktree_id,
        "pom.xml",
        |maven| {
            profile.is_none_or(|profile| maven.profiles.get(profile) == Some(&true))
                && maven.plugins.iter().any(|candidate| {
                    candidate.group_id == "org.apache.maven.plugins"
                        && candidate.artifact_id == plugin
                        && candidate.version.as_deref() == Some(version)
                        && !candidate.managed_only
                        && candidate.goals_known
                        && goals
                            .iter()
                            .all(|name| candidate.goals.iter().any(|goal| goal.name == *name))
                })
        },
        cx,
    )
    .await;

    #[cfg(all(feature = "jvm-test-actions", target_os = "macos"))]
    if host_shell.is_some() {
        use rpc::proto;

        let remote_client = project.read_with(cx, |project, cx| {
            project
                .remote_client()
                .expect("Maven project host")
                .read(cx)
                .proto_client()
        });
        for (version, reason) in [
            (1, "JVM project ownership changed"),
            (
                2,
                "Maven reimport requires a current direct Groovy connection",
            ),
        ] {
            let error = remote_client
                .request(proto::ReimportRemoteMavenProjects {
                    request_id: None,
                    project_id: proto::REMOTE_SERVER_PROJECT_ID,
                    protocol_version: version,
                    session_generation: 0,
                    worktree_id: worktree_id.to_proto(),
                })
                .await
                .expect_err("reimport must deny stale or incompatible Maven requests");
            assert!(error.to_string().contains(reason), "{error:#}");
        }
    }

    let (workspace, panel, cx) = mount_dependencies_panel(project, cx).await;
    let terminal_panel = mount_fixture_terminal(&workspace, cx).await;
    show_ready_maven_view(&lsp_store, worktree_id, cx).await;
    if host_shell.is_some() {
        let previous_generation = lsp_store.read_with(cx, |store, _| {
            store
                .jdtls_project_snapshot(worktree_id)
                .expect("initial Maven import")
                .0
                .generation
        });
        dispatch_graph_action(cx, "language_tool_tree::SelectFirst");
        invoke_dependency_row_command(&panel, cx, "Reload Maven projects");
        let deadline = Instant::now() + Duration::from_secs(180);
        loop {
            cx.run_until_parked();
            let notice = panel.read_with(cx, |panel, _| {
                panel.build_phase_notice_for_test().map(str::to_owned)
            });
            let current = lsp_store.read_with(cx, |store, _| {
                store
                    .jdtls_project_snapshot(worktree_id)
                    .is_some_and(|(snapshot, current)| {
                        current && snapshot.generation > previous_generation
                    })
            });
            if current
                && notice.as_deref()
                    == Some("Maven projects reimported. Refreshing host project facts.")
            {
                break;
            }
            if let Some(message) = notice.as_deref() {
                assert!(
                    message.starts_with("Reimporting Maven projects")
                        || message.starts_with("Maven projects reimported"),
                    "{message}"
                );
            }
            assert!(
                Instant::now() < deadline,
                "the refreshed Maven generation was not published: {notice:?}"
            );
            cx.background_executor
                .timer(Duration::from_millis(100))
                .await;
        }
        show_ready_maven_view(&lsp_store, worktree_id, cx).await;
    }
    cx.dispatch_action(ExpandAll);
    let select_operation = |cx: &mut VisualTestContext, name, row_kind| {
        workspace.update_in(cx, |workspace, window, cx| {
            workspace.focus_panel::<DependenciesPanel>(window, cx);
        });
        cx.update(|window, cx| window.draw(cx).clear(cx));
        let goal_row = panel.read_with(cx, |panel, _| {
            let (status, rows, _) = panel.snapshot_for_test();
            let (index, row) = rows.iter().enumerate()
                .find(|(_, row)| row.label == name && row.id.0.contains(row_kind))
                .unwrap_or_else(|| panic!("the {name} operation is selectable: {status:?}"));
            assert!(
                row.secondary_label.as_deref().is_some_and(|label| {
                    label.contains("offline through Tasks")
                        && !label.contains("execution unavailable")
                }),
                "the visible Maven goal description matches execution availability"
            );
            assert!(row.accessibility_label.contains("or Task options"));
            let guidance = match name {
                "resolve-sources" => Some(
                    "Check resolved sources in the Task terminal even if Maven succeeds.",
                ),
                "resolve" => Some(
                    "For Javadoc, use Task options to activate a profile with the javadoc classifier and jar type.",
                ),
                "go-offline" => Some(
                    "Check cached dependencies, plugins and reports in the Task terminal.",
                ),
                _ => None,
            };
            if let Some(guidance) = guidance {
                assert!(row.accessibility_label.contains(guidance));
                assert!(
                    row.secondary_label
                        .as_deref()
                        .is_some_and(|label| label.contains(guidance))
                );
            }
            index
        });
        cx.dispatch_action(SelectFirst);
        for _ in 0..goal_row {
            cx.dispatch_action(SelectNext);
        }
        cx.update(|window, cx| window.draw(cx).clear(cx));
    };
    let select_goal = |cx: &mut VisualTestContext, goal| {
        select_operation(cx, goal, ":maven:goal:");
    };
    let mut arguments = [
        "--offline",
        "--settings",
        settings.to_str().expect("settings path"),
        "--file",
        "pom.xml",
    ]
    .map(str::to_owned)
    .to_vec();
    let profile_option = match run {
        MavenGoalRun::OrderedHelp => Some("!evidence-selected,evidence-alternative"),
        MavenGoalRun::ResolveJavadoc => Some("artifact-javadocs"),
        _ => None,
    };
    if let Some(profile) = profile_option {
        arguments.extend(["--activate-profiles", profile].map(str::to_owned));
    }
    if matches!(run, MavenGoalRun::OrderedHelp) {
        arguments.extend(["--threads", "1C"].map(str::to_owned));
    }
    #[cfg(all(feature = "jvm-test-actions", target_os = "macos"))]
    if matches!(run, MavenGoalRun::OrderedTest { .. }) {
        arguments.push("test".into());
    }
    arguments.extend(coordinates.iter().cloned());
    let output = fixture_root.join("target/groovy-effective.xml");
    if matches!(run, MavenGoalRun::EffectivePom | MavenGoalRun::OrderedHelp) {
        assert!(
            !output.exists(),
            "the fixture starts without an effective model"
        );
    }
    match run {
        #[cfg(all(feature = "jvm-test-actions", target_os = "macos"))]
        MavenGoalRun::OrderedTest { failure } => {
            assert!(
                !output.exists(),
                "the fixture must start without an effective POM"
            );
            let target = fixture_root.join("target");
            std::fs::create_dir_all(&target).expect("create Maven output directory");
            let marker = target.join(if failure {
                "force-test-failure"
            } else {
                "await-cancellation"
            });
            let witness = target.join("ordered-test-pid");
            let completion = target.join("ordered-test-completed");
            let report = target.join("surefire-reports/TEST-evidence.OrderedTaskTest.xml");
            assert!(
                !marker.exists() && !witness.exists() && !completion.exists() && !report.exists()
            );
            std::fs::write(&marker, "").expect("configure how the forked test is interrupted");
            select_operation(cx, "test", ":maven:phase:");
            if !failure {
                invoke_dependency_row_command(&panel, cx, "Run offline through Tasks");
                assert_cancelled_maven_task(&panel, &terminal_panel, &witness, true, cx).await;
                assert!(!completion.exists() && !report.exists());
                std::fs::remove_file(&witness)
                    .expect("require a fresh Surefire worker witness for the ordered run");
                select_operation(cx, "test", ":maven:phase:");
            }
            dispatch_graph_action(cx, "groovy_dependencies_panel::AddSelectedOrderedOperation");
            select_goal(cx, "effective-pom");
            dispatch_graph_action(cx, "groovy_dependencies_panel::AddSelectedOrderedOperation");
            dispatch_graph_action(cx, "groovy_dependencies_panel::ShowOrderedOperations");
            let [help_goal] = coordinates.as_slice() else {
                panic!("the ordered test fixture has exactly one Help goal");
            };
            panel.read_with(cx, |panel, _| {
                let rows = panel.snapshot_for_test().1;
                let queue = rows
                    .iter()
                    .filter(|row| row.id.0.starts_with("groovy-ordered-operation:"))
                    .map(|row| row.label.as_str())
                    .collect::<Vec<_>>();
                assert_eq!(
                    queue,
                    ["1. default: test".to_owned(), format!("2. {help_goal}"),]
                );
            });
            const RUN: &str = "Run Ordered Operations Offline";
            invoke_dependency_row_command(&panel, cx, RUN);
            if failure {
                let transcript = assert_fixture_task_outcome(
                    &terminal_panel,
                    &root,
                    &root.join("mvnw"),
                    &arguments,
                    host_shell,
                    false,
                    cx,
                )
                .await;
                const CAUSE: &str = "Intentional Groovy ordered Maven test failure";
                assert!(transcript.contains(CAUSE), "{transcript}");
                assert!(
                    transcript.contains("finished with exit code: 1"),
                    "{transcript}"
                );
                assert!(
                    !transcript.contains("Effective-POM written to:"),
                    "{transcript}"
                );
                let xml = std::fs::read_to_string(&report).expect("fresh failing Surefire report");
                assert!(
                    xml.contains("tests=\"1\"")
                        && xml.contains("failures=\"1\"")
                        && xml.contains(CAUSE),
                    "{xml}"
                );
                std::fs::rename(report, target.join("ordered-test-failed.xml"))
                    .expect("retain the failing report and require a fresh retry report");
                eprintln!(
                    "Connected Maven reported the Surefire failure and skipped the queued goal:\n{transcript}"
                );
            } else {
                assert_cancelled_maven_task(&panel, &terminal_panel, &witness, false, cx).await;
            }
            assert!(
                !completion.exists(),
                "the forked test recorded successful completion after interruption"
            );
            assert!(
                !output.exists(),
                "the skipped Maven operation wrote an effective POM"
            );
            std::fs::remove_file(marker).expect("allow the next test to pass");
            workspace.update_in(cx, |workspace, window, cx| {
                workspace.focus_panel::<DependenciesPanel>(window, cx);
            });
            dispatch_graph_action(cx, "groovy_dependencies_panel::ShowOrderedOperations");
            invoke_dependency_row_command(&panel, cx, RUN);
        }
        MavenGoalRun::OrderedHelp => {
            select_goal(cx, "active-profiles");
            type_fixture_options(
                &panel,
                cx,
                "Maven operation options",
                r#"["--activate-profiles","!evidence-selected,+evidence-alternative","--threads","1C"]"#,
            );
            dispatch_graph_action(cx, "groovy_dependencies_panel::AddSelectedOrderedOperation");
            select_goal(cx, "effective-pom");
            dispatch_graph_action(cx, "groovy_dependencies_panel::AddSelectedOrderedOperation");
            dispatch_graph_action(cx, "groovy_dependencies_panel::ShowOrderedOperations");
            let queue_labels = |cx: &VisualTestContext| {
                panel.read_with(cx, |panel, _| {
                    panel
                        .snapshot_for_test()
                        .1
                        .into_iter()
                        .filter(|row| row.id.0.starts_with("groovy-ordered-operation:"))
                        .map(|row| row.label.clone())
                        .collect::<Vec<_>>()
                })
            };
            let [first, second] = coordinates.as_slice() else {
                panic!("the ordered fixture has two goals");
            };
            let expected_queue = [
                format!("1. {first} (3 Maven options)"),
                format!("2. {second}"),
            ];
            assert_eq!(queue_labels(cx), expected_queue);
            dispatch_graph_action(cx, "groovy_dependencies_panel::RemoveLastOrderedOperation");
            assert_eq!(queue_labels(cx), expected_queue[..1]);
            select_goal(cx, "effective-pom");
            dispatch_graph_action(cx, "groovy_dependencies_panel::AddSelectedOrderedOperation");
            assert_eq!(queue_labels(cx), expected_queue);
            assert!(!output.exists(), "editing the queue does not start a Task");
            if host_shell.is_some() {
                dispatch_graph_action(cx, "groovy_dependencies_panel::ShowOrderedOperations");
                invoke_dependency_row_command(&panel, cx, "Run Ordered Operations Offline");
            } else {
                dispatch_graph_action(cx, "groovy_dependencies_panel::RunOrderedOfflineOperations");
            }
        }
        _ => {
            let [goal] = goals else {
                panic!("the fixture has exactly one goal");
            };
            select_goal(cx, goal);
            if matches!(run, MavenGoalRun::ResolveJavadoc) {
                type_fixture_options(
                    &panel,
                    cx,
                    "Maven operation options",
                    r#"["-Partifact-javadocs"]"#,
                );
            }
            if host_shell.is_some() {
                invoke_dependency_row_command(&panel, cx, "Run offline through Tasks");
            } else {
                dispatch_graph_action(cx, "groovy_dependencies_panel::RunSelectedOfflineOperation");
            }
        }
    }
    let transcript = assert_fixture_task(
        &terminal_panel,
        &root,
        &root.join("mvnw"),
        &arguments,
        host_shell,
        cx,
    )
    .await;
    if host_shell.is_some() {
        assert!(transcript.contains("finished successfully"), "{transcript}");
    }
    match run {
        #[cfg(all(feature = "jvm-test-actions", target_os = "macos"))]
        MavenGoalRun::OrderedTest { failure } => {
            let report =
                fixture_root.join("target/surefire-reports/TEST-evidence.OrderedTaskTest.xml");
            let xml = std::fs::read_to_string(report).expect("fresh Surefire report");
            assert!(
                xml.contains("tests=\"1\"")
                    && xml.contains("failures=\"0\"")
                    && xml.contains("errors=\"0\"")
                    && xml.contains("skipped=\"0\""),
                "{xml}"
            );
            assert!(output.is_file());
            let test = transcript
                .find("Groovy ordered Maven test started")
                .expect("fresh Maven test");
            let effective = transcript
                .find("Effective-POM written to:")
                .expect("fresh effective POM");
            assert!(test < effective, "{transcript}");
            eprintln!(
                "The same connected Maven queue ran the test and wrote an effective POM after {}",
                if failure { "failure" } else { "cancellation" }
            );
        }
        MavenGoalRun::ResolveSources { cached } => {
            let (_, artifacts) = transcript
                .split_once("The following files have been resolved:")
                .expect("Maven's resolved artifact report");
            let (resolved, unresolved) = artifacts
                .split_once("The following files have NOT been resolved:")
                .expect("Maven's unresolved artifact report");
            assert!(transcript.contains("BUILD SUCCESS"));
            let source = "org.apache.commons:commons-lang3:jar:sources:3.17.0";
            if cached {
                assert!(resolved.contains(source), "{transcript}");
            } else {
                assert!(resolved.contains("none"), "{transcript}");
                assert!(!transcript.contains(source), "{transcript}");
                assert!(
                    unresolved.contains("org.apache.commons:commons-lang3:jar:3.17.0:compile"),
                    "{transcript}"
                );
            }
            eprintln!(
                "Mounted Maven reported cached sources: {cached}, with a successful offline Task"
            );
        }
        MavenGoalRun::ResolveJavadoc => {
            let (_, artifacts) = transcript
                .split_once("The following files have been resolved:")
                .expect("Maven's resolved artifact report");
            let (resolved, _) = artifacts
                .split_once("The following files have NOT been resolved:")
                .expect("Maven's unresolved artifact report");
            assert!(resolved.contains("org.apache.commons:commons-lang3:jar:javadoc:3.17.0"));
            assert!(transcript.contains("BUILD SUCCESS"));
            eprintln!("Mounted Maven reported the cached Javadoc classifier in the offline Task");
        }
        MavenGoalRun::CheckOfflineRepository => {
            assert!(transcript.contains("Resolved plugin: maven-dependency-plugin-3.10.0.jar"));
            assert!(transcript.contains("Resolved dependency: commons-lang3-3.17.0.jar"));
            assert!(transcript.contains("BUILD SUCCESS"));
            eprintln!(
                "Mounted Maven reported the cached plugin and dependency in the offline Task"
            );
        }
        MavenGoalRun::EffectivePom | MavenGoalRun::OrderedHelp => {
            let effective = std::fs::read_to_string(output).expect("generated effective POM");
            let (_, properties) = effective
                .split_once("<properties>")
                .expect("effective properties");
            let (properties, _) = properties
                .split_once("</properties>")
                .expect("end effective properties");
            if matches!(run, MavenGoalRun::OrderedHelp) {
                assert!(properties.contains("<effective.fixture>alternative</effective.fixture>"));
                assert!(transcript.contains("Using the MultiThreadedBuilder implementation"));
                let profile_report = transcript
                    .find("Active profile report written to:")
                    .expect("active profiles ran in Maven");
                let effective_pom = transcript
                    .find("Effective-POM written to:")
                    .expect("effective POM ran in Maven");
                assert!(profile_report < effective_pom);
                eprintln!(
                    "Mounted Maven ran active-profiles before effective-pom in one offline Task with grouped profiles and a thread multiplier"
                );
            } else {
                assert!(properties.contains("<effective.fixture>selected</effective.fixture>"));
                eprintln!(
                    "Mounted Maven ran the pinned Effective POM goal through the offline Task terminal with the selected settings profile"
                );
            }
        }
    }
}

#[cfg(all(test, feature = "jvm-test-actions", target_os = "macos"))]
async fn assert_cancelled_maven_task(
    panel: &Entity<jvm_ui::DependenciesPanel>,
    terminal_panel: &Entity<terminal_view::terminal_panel::TerminalPanel>,
    witness: &std::path::Path,
    individual: bool,
    cx: &mut VisualTestContext,
) {
    let (terminal, handle) = running_ordered_fixture_task(
        terminal_panel,
        witness,
        "Groovy ordered Maven test started",
        cx,
    )
    .await;
    let worker = std::fs::read_to_string(witness)
        .expect("read the forked Maven test PID")
        .parse()
        .expect("numeric Maven test PID");
    let running = || {
        selected_junit_process_running(
            JvmWorkflowConnection::Docker,
            JvmTestBuildTool::Maven,
            worker,
        )
    };
    assert!(running().await, "the Maven test must be active");
    if individual {
        cx.update(|window, cx| window.draw(cx).clear(cx));
        let bounds = cx
            .debug_bounds("groovy-cancel-build-operation")
            .expect("stop button on the running Maven row");
        cx.simulate_click(bounds.center(), Default::default());
    } else {
        invoke_dependency_row_command(panel, cx, "Cancel ordered operations");
    }
    let deadline = Instant::now() + Duration::from_secs(20);
    loop {
        cx.run_until_parked();
        if matches!(
            handle.state(),
            task::StructuredTaskState::Cancelled {
                termination_confirmed: true,
                ..
            }
        ) && !running().await
        {
            break;
        }
        assert!(
            Instant::now() < deadline,
            "Maven cancellation did not stop the fork: {:?}",
            handle.state()
        );
        cx.background_executor
            .timer(Duration::from_millis(100))
            .await;
    }
    let transcript = terminal.read_with(cx, |view, cx| view.terminal().read(cx).get_content());
    assert!(transcript.contains("cancelled"), "{transcript}");
    assert!(
        !transcript.contains("Effective-POM written to:"),
        "{transcript}"
    );
    if individual {
        cx.update(|window, cx| window.draw(cx).clear(cx));
        assert!(
            cx.debug_bounds("groovy-cancel-build-operation").is_none(),
            "finished task retains its stop button"
        );
    }
    eprintln!(
        "Connected Maven used {} to cancel Task {:?} and stop the Surefire JVM {worker}",
        if individual {
            "the row stop button"
        } else {
            "the queue menu"
        },
        handle.task_id()
    );
}

#[cfg(all(test, feature = "jvm-test-actions", target_os = "macos"))]
#[gpui::test]
#[ignore = "requires a network-disabled Maven Docker host with saved wrapper hooks"]
async fn docker_maven_build_and_rebuild_run_saved_hooks(cx: &mut TestAppContext) {
    verify_docker_wrapper_build_hooks(JvmTestBuildTool::Maven, cx).await;
}

#[cfg(all(test, feature = "jvm-test-actions", target_os = "macos"))]
#[gpui::test]
#[ignore = "requires a network-disabled Gradle Docker host with saved wrapper hooks"]
async fn docker_gradle_build_and_rebuild_run_saved_hooks(cx: &mut TestAppContext) {
    verify_docker_wrapper_build_hooks(JvmTestBuildTool::Gradle, cx).await;
}

#[cfg(all(test, feature = "jvm-test-actions", target_os = "macos"))]
async fn verify_docker_wrapper_build_hooks(build_tool: JvmTestBuildTool, cx: &mut TestAppContext) {
    use project::task_store::JvmTaskTrigger;
    use std::path::Path;

    let host_root = Path::new("/workspaces/tests/project");
    let fixture = cached_jvm_fixture_path("GROOVY_CONNECTED_WRAPPER_ROOT");
    let log = fixture.join(".groovy-build-order");
    assert!(!log.exists(), "start with a fresh host fixture");
    let container = docker_test_fixture_container(build_tool);
    let (project, worktree_id) = connect_ordered_jvm_task_fixture(host_root, &container, cx).await;
    let source_path =
        util::rel_path::RelPath::from_unix_str("application/src/main/java/evidence/Main.java")
            .expect("Java fixture source");
    let (_java, _open) = project
        .update(cx, |project, cx| {
            project.open_buffer_with_lsp(
                project::ProjectPath {
                    worktree_id,
                    path: source_path.into_arc(),
                },
                cx,
            )
        })
        .await
        .expect("open Java on the build host");
    let (store, inventory) = project.read_with(cx, |project, cx| {
        (
            project.lsp_store(),
            project
                .task_store()
                .read(cx)
                .task_inventory()
                .expect("connected Task inventory")
                .clone(),
        )
    });
    let (workspace, _, cx) = mount_dependencies_panel(project, cx).await;
    let _terminal = mount_fixture_terminal(&workspace, cx).await;
    let deadline = Instant::now() + Duration::from_secs(60);
    let jdtls = lsp::LanguageServerName::new_static("jdtls");
    loop {
        cx.run_until_parked();
        if store.read_with(cx, |store, _| {
            store
                .language_server_statuses()
                .any(|(_, status)| status.name == jdtls && status.worktree == Some(worktree_id))
        }) {
            break;
        }
        assert!(
            Instant::now() < deadline,
            "JDTLS did not start on the build host"
        );
        cx.background_executor
            .timer(Duration::from_millis(100))
            .await;
    }

    let tasks = inventory
        .read_with(cx, |inventory, cx| {
            inventory.list_tasks(None, None, Some(worktree_id), cx)
        })
        .await;
    let mut context = task::TaskContext {
        cwd: Some(host_root.to_path_buf()),
        ..Default::default()
    };
    context.task_variables.insert(
        task::VariableName::WorktreeRoot,
        host_root.to_string_lossy().into_owned(),
    );
    let (engine, goal) = match build_tool {
        JvmTestBuildTool::Maven => ("Maven", "package"),
        JvmTestBuildTool::Gradle => ("Gradle", "build"),
    };
    let find_task = |action: &str| {
        let label = format!("{action} {engine} project");
        let (source, template) = tasks
            .iter()
            .find(|(source, task)| {
                source.groovy_jvm_build_worktree() == Some(worktree_id) && task.label == label
            })
            .unwrap_or_else(|| panic!("{label} is missing from the connected Task picker"));
        (
            source.clone(),
            template
                .resolve_task(&source.to_id_base(), &context)
                .expect("exact connected wrapper Task"),
        )
    };
    let build = find_task("Build");
    let rebuild = find_task("Rebuild");
    let expected = [
        "before-build".to_string(),
        format!("wrapper:{goal}"),
        "after-build".to_string(),
        "before-rebuild".to_string(),
        format!("wrapper:clean {goal}"),
        "after-rebuild".to_string(),
    ];
    for ((source, task), trigger, count) in [
        (build, JvmTaskTrigger::BeforeBuild, 3),
        (rebuild, JvmTaskTrigger::BeforeRebuild, 6),
    ] {
        workspace.update_in(cx, |workspace, window, cx| {
            workspace.schedule_resolved_task(source, task, false, window, cx)
        });
        let deadline = Instant::now() + Duration::from_secs(100);
        loop {
            cx.run_until_parked();
            let commands = std::fs::read_to_string(&log).unwrap_or_default();
            let lines: Vec<_> = commands.lines().collect();
            assert!(
                expected[..count].starts_with(
                    &lines
                        .iter()
                        .map(|line| line.to_string())
                        .collect::<Vec<_>>()
                ),
                "unexpected connected wrapper or Task order: {lines:?}"
            );
            if lines.len() == count
                && !store.read_with(cx, |store, _| {
                    store.jvm_trigger_is_armed(worktree_id, trigger)
                })
            {
                break;
            }
            assert!(
                Instant::now() < deadline,
                "connected wrapper did not complete: {lines:?}"
            );
            cx.background_executor
                .timer(Duration::from_millis(100))
                .await;
        }
    }
    println!(
        "{engine} connected host verified saved Build and Rebuild Task order and exact wrapper arguments"
    );
}

#[cfg(all(test, feature = "jvm-test-actions", target_os = "macos"))]
#[gpui::test]
#[ignore = "requires a network-disabled Maven Docker host with saved Run Configuration Tasks"]
async fn docker_maven_saved_configuration_runs_hooks_and_prerequisites(cx: &mut TestAppContext) {
    verify_docker_saved_configuration(JvmTestBuildTool::Maven, cx).await;
}

#[cfg(all(test, feature = "jvm-test-actions", target_os = "macos"))]
#[gpui::test]
#[ignore = "requires a network-disabled Gradle Docker host with saved Run Configuration Tasks"]
async fn docker_gradle_saved_configuration_runs_hooks_and_prerequisites(cx: &mut TestAppContext) {
    verify_docker_saved_configuration(JvmTestBuildTool::Gradle, cx).await;
}

#[cfg(all(test, feature = "jvm-test-actions", target_os = "macos"))]
async fn verify_docker_saved_configuration(build_tool: JvmTestBuildTool, cx: &mut TestAppContext) {
    use project::task_store::{JvmTaskTrigger, TaskSettingsLocation};
    use std::path::Path;

    let fixture = cached_jvm_fixture_path("GROOVY_CONNECTED_WRAPPER_ROOT");
    let order = fixture.join(".groovy-run-order");
    let fail = fixture.join(".fail-run-prerequisite");
    assert!(!order.exists());
    std::fs::write(&fail, []).expect("arm the disposable prerequisite failure");
    let container = docker_test_fixture_container(build_tool);
    let (project, worktree_id) =
        connect_ordered_jvm_task_fixture(Path::new("/workspaces/tests/project"), &container, cx)
            .await;
    let source_path =
        util::rel_path::RelPath::from_unix_str("application/src/main/java/evidence/Main.java")
            .expect("Java fixture source");
    let (_java, _open) = project
        .update(cx, |project, cx| {
            project.open_buffer_with_lsp(
                project::ProjectPath {
                    worktree_id,
                    path: source_path.into_arc(),
                },
                cx,
            )
        })
        .await
        .expect("open Java on the project host");
    let (store, inventory) = project.read_with(cx, |project, cx| {
        (
            project.lsp_store(),
            project
                .task_store()
                .read(cx)
                .task_inventory()
                .expect("connected Task inventory")
                .clone(),
        )
    });
    inventory.update(cx, |inventory, _| {
        inventory
            .update_file_based_tasks(
                TaskSettingsLocation::Global(Path::new("/fixture-client/tasks.json")),
                Some(
                    r#"[
                  {"label":"second prerequisite","command":"/bin/false"},
                  {"label":"client-only hook","command":"/bin/false","tags":["before-run"]}
                ]"#,
                ),
            )
            .expect("simulate client-only user Tasks");
    });

    let (workspace, panel, cx) = mount_dependencies_panel(project, cx).await;
    let _terminal = mount_fixture_terminal(&workspace, cx).await;
    let label = "Run qualification wrapper";
    let deadline = Instant::now() + Duration::from_secs(60);
    let jdtls = lsp::LanguageServerName::new_static("jdtls");
    loop {
        cx.run_until_parked();
        dispatch_graph_action(cx, "language_tool_tree::ExpandAll");
        let java_ready = store.read_with(cx, |store, _| {
            store
                .language_server_statuses()
                .any(|(_, status)| status.name == jdtls && status.worktree == Some(worktree_id))
        });
        let visible = panel.read_with(cx, |panel, _| {
            let (_, rows, _) = panel.snapshot_for_test();
            assert!(!rows.iter().any(|row| row.label == "client-only hook"));
            rows.iter().any(|row| row.label == label)
        });
        if java_ready && visible {
            break;
        }
        assert!(
            Instant::now() < deadline,
            "the connected Run Configuration row or its Java provider is unavailable"
        );
        cx.background_executor
            .timer(Duration::from_millis(100))
            .await;
    }
    let source = inventory.read_with(cx, |inventory, _| {
        inventory
            .saved_task_templates(worktree_id)
            .find(|(_, template)| template.label == label)
            .expect("exact host configuration")
            .0
            .to_id_base()
    });
    let wrapper = match build_tool {
        JvmTestBuildTool::Maven => "wrapper:package",
        JvmTestBuildTool::Gradle => "wrapper:build",
    };
    let failure = ["before-run", "shared", "first", "second"];
    let success = [
        "before-run",
        "shared",
        "first",
        "second",
        wrapper,
        "after-run",
    ];
    for (expected, failed) in [(failure.as_slice(), true), (success.as_slice(), false)] {
        workspace.update_in(cx, |workspace, window, cx| {
            workspace.focus_panel::<jvm_ui::DependenciesPanel>(window, cx);
        });
        cx.update(|window, cx| {
            let action = cx
                .build_action(
                    "groovy_dependencies_panel::RunOrderedConfiguration",
                    Some(serde_json::json!({
                        "worktree_id": usize::from(worktree_id),
                        "label": label,
                        "source": source,
                    })),
                )
                .expect("saved configuration action");
            window.dispatch_action(action, cx);
        });
        let deadline = Instant::now() + Duration::from_secs(90);
        loop {
            cx.run_until_parked();
            let contents = std::fs::read_to_string(&order).unwrap_or_default();
            let lines: Vec<_> = contents.lines().collect();
            assert!(
                expected.starts_with(&lines),
                "unexpected run order: {lines:?}"
            );
            if lines.len() == expected.len()
                && !store.read_with(cx, |store, _| {
                    store.jvm_trigger_is_armed(worktree_id, JvmTaskTrigger::BeforeRun)
                })
            {
                break;
            }
            assert!(
                Instant::now() < deadline,
                "saved run did not complete: {lines:?}"
            );
            cx.background_executor
                .timer(Duration::from_millis(100))
                .await;
        }
        let saved_in_history = inventory.read_with(cx, |inventory, _| {
            inventory
                .last_scheduled_task(None)
                .is_some_and(|(task_source, task)| {
                    task_source.to_id_base() == source && task.original_task().label == label
                })
        });
        assert_eq!(
            saved_in_history, !failed,
            "only the selected main Task belongs in history"
        );
        if failed {
            std::fs::rename(&order, fixture.join(".groovy-failed-run-order"))
                .expect("retain the failed sequence receipt");
            std::fs::remove_file(&fail).expect("repair the disposable prerequisite");
        }
    }
    println!(
        "Connected saved Run Configuration verified failure and retry, exact Task order, and host project-only Task scope"
    );
}

#[cfg(all(test, feature = "jvm-test-actions", target_os = "macos"))]
#[gpui::test]
#[ignore = "requires a network-disabled Maven Docker host with saved sync Tasks"]
async fn docker_maven_reimport_runs_saved_sync_hooks(cx: &mut TestAppContext) {
    verify_docker_saved_sync_hooks(JvmTestBuildTool::Maven, cx).await;
}

#[cfg(all(test, feature = "jvm-test-actions", target_os = "macos"))]
#[gpui::test]
#[ignore = "requires a network-disabled Gradle Docker host with saved sync Tasks"]
async fn docker_gradle_reimport_runs_saved_sync_hooks(cx: &mut TestAppContext) {
    verify_docker_saved_sync_hooks(JvmTestBuildTool::Gradle, cx).await;
}

#[cfg(all(test, feature = "jvm-test-actions", target_os = "macos"))]
async fn verify_docker_saved_sync_hooks(build_tool: JvmTestBuildTool, cx: &mut TestAppContext) {
    use project::{task_inventory::JvmBuildTool, task_store::JvmTaskTrigger};
    use std::path::Path;

    let fixture = cached_jvm_fixture_path("GROOVY_CONNECTED_WRAPPER_ROOT");
    let order = fixture.join(".groovy-sync-order");
    let cancellation_gate = std::env::var_os("GROOVY_CONNECTED_REIMPORT_CANCELLATION_GATE")
        .map(std::path::PathBuf::from);
    if let Some(gate) = &cancellation_gate {
        assert!(
            gate.is_absolute() && !gate.exists(),
            "use a fresh provider gate"
        );
    }
    let fail = fixture.join(".fail-sync-setup");
    assert!(!order.exists());
    std::fs::write(&fail, []).expect("arm the disposable setup failure");
    let container = docker_test_fixture_container(build_tool);
    let (project, worktree_id) =
        connect_ordered_jvm_task_fixture(Path::new("/workspaces/tests/project"), &container, cx)
            .await;
    let source_path =
        util::rel_path::RelPath::from_unix_str("application/src/main/java/evidence/Main.java")
            .expect("Java fixture source");
    let (_java, _open) = project
        .update(cx, |project, cx| {
            project.open_buffer_with_lsp(
                project::ProjectPath {
                    worktree_id,
                    path: source_path.into_arc(),
                },
                cx,
            )
        })
        .await
        .expect("open Java on the project host");
    let store = project.read_with(cx, |project, _| project.lsp_store());
    let (workspace, panel, cx) = mount_dependencies_panel(project, cx).await;
    let _terminal = mount_fixture_terminal(&workspace, cx).await;
    let (tool, action) = match build_tool {
        JvmTestBuildTool::Maven => (
            JvmBuildTool::Maven,
            "groovy_dependencies_panel::ReloadMavenProjects",
        ),
        JvmTestBuildTool::Gradle => (
            JvmBuildTool::Gradle,
            "groovy_dependencies_panel::ImportGradleSelection",
        ),
    };
    let deadline = Instant::now() + Duration::from_secs(90);
    let mut refresh_at = Instant::now();
    let previous_generation = loop {
        cx.run_until_parked();
        if let Some(generation) = store.read_with(cx, |store, cx| {
            let (snapshot, current) = store.jdtls_project_snapshot(worktree_id)?;
            (current
                && snapshot.projects.len() >= 2
                && store.can_reimport_remote_build_projects(tool, Some(worktree_id), cx))
            .then_some(snapshot.generation)
        }) {
            break generation;
        }
        assert!(
            Instant::now() < deadline,
            "current connected build facts are unavailable"
        );
        if Instant::now() >= refresh_at {
            store.update(cx, |store, cx| store.refresh_jdtls_project(worktree_id, cx));
            refresh_at = Instant::now() + Duration::from_secs(5);
        }
        cx.background_executor
            .timer(Duration::from_millis(100))
            .await;
    };
    assert!(
        !order.exists(),
        "startup and metadata refresh leave saved sync Tasks idle"
    );

    let failed_setup = "before-sync Task 'sync setup' failed";
    let cancelled_import = "Selected import cancelled on the project host";
    let completed_sync = "Selected build import and sync hooks completed";
    let mut cases = vec![(&["before-sync"][..], failed_setup)];
    if cancellation_gate.is_some() {
        cases.push((&["before-sync"][..], cancelled_import));
    }
    cases.push((&["before-sync", "after-sync"][..], completed_sync));
    for (expected, expected_notice) in cases {
        workspace.update_in(cx, |workspace, window, cx| {
            workspace.focus_panel::<jvm_ui::DependenciesPanel>(window, cx);
        });
        cx.update(|window, cx| window.draw(cx).clear(cx));
        dispatch_graph_action(cx, action);
        let mut cancel_sent = false;
        let deadline = Instant::now() + Duration::from_secs(130);
        loop {
            cx.run_until_parked();
            let events = std::fs::read_to_string(&order).unwrap_or_default();
            let lines: Vec<_> = events.lines().collect();
            assert!(
                expected.starts_with(&lines),
                "unexpected connected sync order: {lines:?}"
            );
            let notice = panel.read_with(cx, |panel, _| {
                panel.build_phase_notice_for_test().map(str::to_owned)
            });
            if expected_notice == cancelled_import
                && !cancel_sent
                && cancellation_gate
                    .as_ref()
                    .is_some_and(|gate| gate.is_file())
            {
                assert_eq!(lines, ["before-sync"], "wait for the owned provider call");
                workspace.update_in(cx, |workspace, window, cx| {
                    workspace.focus_panel::<jvm_ui::DependenciesPanel>(window, cx);
                });
                cx.update(|window, cx| window.draw(cx).clear(cx));
                dispatch_graph_action(cx, "groovy_dependencies_panel::CancelSelectedImport");
                let cancelling = panel.read_with(cx, |panel, _| {
                    panel.build_phase_notice_for_test().is_some_and(|notice| {
                        notice.contains("Cancelling selected import on the project host")
                    })
                });
                assert!(
                    cancelling,
                    "the mounted panel accepted the cancellation action"
                );
                cancel_sent = true;
            }
            let complete = notice
                .as_deref()
                .is_some_and(|notice| notice.contains(expected_notice));
            if complete && lines.len() == expected.len() {
                break;
            }
            assert!(
                Instant::now() < deadline,
                "sync did not complete: {lines:?}, {notice:?}"
            );
            cx.background_executor
                .timer(Duration::from_millis(100))
                .await;
        }
        assert!(!store.read_with(cx, |store, _| {
            store.jvm_trigger_is_armed(worktree_id, JvmTaskTrigger::BeforeSync)
        }));
        if expected_notice == failed_setup {
            assert!(
                store.read_with(cx, |store, _| {
                    store
                        .jdtls_project_snapshot(worktree_id)
                        .is_some_and(|(snapshot, _)| snapshot.generation == previous_generation)
                }),
                "failed setup never requests a provider phase"
            );
            std::fs::rename(&order, fixture.join(".groovy-failed-sync-order"))
                .expect("retain the failed setup receipt");
            std::fs::remove_file(&fail).expect("repair the disposable setup Task");
        }
        if expected_notice == cancelled_import {
            assert!(cancel_sent);
            std::fs::rename(&order, fixture.join(".groovy-cancelled-sync-order"))
                .expect("retain the cancelled provider receipt");
            let deadline = Instant::now() + Duration::from_secs(45);
            let mut refresh_at = Instant::now();
            while !store.read_with(cx, |store, _| {
                store
                    .jdtls_project_snapshot(worktree_id)
                    .is_some_and(|(_, current)| current)
            }) {
                assert!(
                    Instant::now() < deadline,
                    "refresh after cancelling reimport"
                );
                if Instant::now() >= refresh_at {
                    store.update(cx, |store, cx| store.refresh_jdtls_project(worktree_id, cx));
                    refresh_at = Instant::now() + Duration::from_secs(2);
                }
                cx.background_executor
                    .timer(Duration::from_millis(100))
                    .await;
                cx.run_until_parked();
            }
        }
    }
    let deadline = Instant::now() + Duration::from_secs(45);
    loop {
        cx.run_until_parked();
        if store.read_with(cx, |store, _| {
            store
                .jdtls_project_snapshot(worktree_id)
                .is_some_and(|(snapshot, current)| {
                    current && snapshot.generation > previous_generation
                })
        }) {
            break;
        }
        assert!(
            Instant::now() < deadline,
            "connected sync did not refresh provider facts"
        );
        cx.background_executor
            .timer(Duration::from_millis(100))
            .await;
    }
    println!(
        "Connected {} sync verified failed setup, offline provider reimport, and after-sync ordering",
        tool.name()
    );
}

#[cfg(all(test, feature = "jvm-test-actions", target_os = "macos"))]
async fn connect_ordered_jvm_task_fixture(
    root: &std::path::Path,
    container: &str,
    cx: &mut TestAppContext,
) -> (Entity<Project>, WorktreeId) {
    use project::trusted_worktrees::{self, PathTrust, TrustedWorktrees};
    use remote::{DockerConnectionOptions, RemoteConnectionOptions};

    cx.executor().allow_parking();
    let app_state = cx.update(|cx| {
        let state = workspace::AppState::test(cx);
        trusted_worktrees::init(Default::default(), cx);
        editor::init(cx);
        jvm_ui::init(cx);
        terminal_view::init(cx);
        project::task_store::TaskStore::init(None);
        state
    });
    let options = RemoteConnectionOptions::Docker(DockerConnectionOptions {
        name: "Groovy ordered JVM Task qualification".into(),
        container_id: container.into(),
        remote_user: "root".into(),
        ..Default::default()
    });
    let project = connect_cached_jvm_fixture(
        root,
        app_state,
        options,
        &[("java", "6.8.30"), ("kotlin", "0.3.5")],
        cx,
    )
    .await;
    let (worktrees, worktree_id, lsp_store) = project.read_with(cx, |project, cx| {
        let worktrees = project.worktree_store();
        let worktree_id = worktrees
            .read(cx)
            .worktrees()
            .next()
            .expect("ordered JVM Task worktree")
            .read(cx)
            .id();
        (worktrees, worktree_id, project.lsp_store())
    });
    cx.read(|cx| TrustedWorktrees::try_get_global(cx).expect("fixture trust"))
        .update(cx, |trusted, cx| {
            trusted.trust(
                &worktrees,
                [PathTrust::Worktree(worktree_id)].into_iter().collect(),
                cx,
            );
        });
    lsp_store.update(cx, |store, cx| {
        store
            .set_default_jvm_project_languages_enabled(true, cx)
            .expect("enable the trusted host's JVM providers");
    });
    (project, worktree_id)
}

#[derive(Clone, Copy, Eq, PartialEq)]
pub enum JavaTestOutcome {
    Pass,
    FailAndRerun,
    Cancel,
    RestrictTrust,
    RestrictJavaProcess,
    CancelJavaProcess,
    DisconnectJavaProcess,
    MissingMavenCache,
    CombinedGradleWorkflow,
}

pub async fn run_cached_selected_java_debug(
    cx: &mut TestAppContext,
    build_tool: JvmTestBuildTool,
    hooks: JvmWorkflowDebugHooks,
) {
    assert!(matches!(
        hooks,
        JvmWorkflowDebugHooks::SelectedJavaTest { .. }
    ));
    selected_java_case_with_debug_hooks(
        cx,
        build_tool,
        JavaTestOutcome::Pass,
        JvmWorkflowConnection::Local,
        Some(hooks),
    )
    .await;
}

#[cfg(all(feature = "jvm-test-actions", target_os = "macos"))]
pub async fn run_docker_selected_java_debug(
    cx: &mut TestAppContext,
    build_tool: JvmTestBuildTool,
    hooks: JvmWorkflowDebugHooks,
) {
    assert!(matches!(
        hooks,
        JvmWorkflowDebugHooks::SelectedJavaTest { .. }
    ));
    selected_java_case_with_debug_hooks(
        cx,
        build_tool,
        JavaTestOutcome::Pass,
        JvmWorkflowConnection::Docker,
        Some(hooks),
    )
    .await;
}

#[derive(Clone, Copy, Eq, PartialEq)]
enum JvmWorkflowConnection {
    Local,
    Ssh,
    #[cfg(all(feature = "jvm-test-actions", target_os = "macos"))]
    Docker,
}

#[cfg(all(feature = "jvm-test-actions", target_os = "macos"))]
async fn selected_junit_ssh_project(
    root: &std::path::Path,
    app_state: Arc<workspace::AppState>,
    cx: &mut TestAppContext,
) -> gpui::Entity<Project> {
    use remote::{RemoteConnectionOptions, SshConnectionOptions};
    let server =
        std::env::var("ZED_COPY_REMOTE_SERVER").expect("explicit current JVM server binary");
    assert!(std::path::Path::new(&server).is_absolute() && std::path::Path::new(&server).is_file());
    let key = std::env::var("GROOVY_SSH_KEY").expect("disposable loopback client key");
    let known_hosts = std::env::var("GROOVY_SSH_KNOWN_HOSTS").expect("verified fixture host key");
    assert!(std::path::Path::new(&key).is_file() && std::path::Path::new(&known_hosts).is_file());
    let port = std::env::var("GROOVY_SSH_PORT")
        .expect("disposable loopback port")
        .parse()
        .expect("numeric SSH port");
    let options = RemoteConnectionOptions::Ssh(SshConnectionOptions {
        host: "127.0.0.1".to_string().into(),
        username: Some(std::env::var("GROOVY_SSH_USER").expect("fixture user")),
        port: Some(port),
        password: None,
        args: Some(vec![
            "-i".into(),
            key,
            "-o".into(),
            format!("UserKnownHostsFile={known_hosts}"),
            "-o".into(),
            "StrictHostKeyChecking=yes".into(),
            "-o".into(),
            "BatchMode=yes".into(),
        ]),
        port_forwards: None,
        connection_timeout: Some(10),
        nickname: None,
        upload_binary_over_ssh: true,
    });
    connect_cached_jvm_fixture(root, app_state, options, &[("java", "6.8.27")], cx).await
}

#[cfg(all(feature = "jvm-test-actions", target_os = "macos"))]
async fn connect_cached_jvm_fixture(
    root: &std::path::Path,
    app_state: Arc<workspace::AppState>,
    options: remote::RemoteConnectionOptions,
    installed_extensions: &[(&str, &str)],
    cx: &mut TestAppContext,
) -> gpui::Entity<Project> {
    use remote::{ConnectionIdentifier, RemoteClient};

    cx.update(|cx| release_channel::init(semver::Version::new(0, 0, 0), cx));
    let delegate = Arc::new(remote::MockDelegate);
    let connection = remote::connect(options, delegate.clone(), &mut cx.to_async())
        .await
        .expect("connect to the disposable JVM project host");
    let identifier = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .expect("fixture clock")
        .as_micros()
        % 1_000_000_000;
    eprintln!("Groovy remote fixture workspace identifier: {identifier}");
    let (_cancellation, cancelled) = futures::channel::oneshot::channel();
    let client = cx
        .update(|cx| {
            RemoteClient::new(
                ConnectionIdentifier::Workspace(identifier as i64),
                connection,
                cancelled,
                delegate,
                cx,
            )
        })
        .await
        .expect("remote client startup")
        .expect("uncancelled fixture connection");
    let extensions = client
        .update(cx, |client, _| {
            client.proto_client().request(rpc::proto::SyncExtensions {
                extensions: installed_extensions
                    .iter()
                    .map(|&(id, version)| rpc::proto::Extension {
                        id: id.into(),
                        version: version.into(),
                        dev: false,
                    })
                    .collect(),
            })
        })
        .await
        .expect("normal remote extension sync");
    assert!(
        extensions.missing_extensions.is_empty(),
        "provision the complete pinned extensions on the host before running this fixture"
    );
    let project = cx.update(|cx| {
        Project::remote(
            client,
            app_state.client.clone(),
            app_state.node_runtime.clone(),
            app_state.user_store.clone(),
            app_state.languages.clone(),
            app_state.fs.clone(),
            true,
            cx,
        )
    });
    project
        .update(cx, |project, cx| {
            project.find_or_create_worktree(root, true, cx)
        })
        .await
        .expect("connected JVM worktree");
    project
        .read_with(cx, |project, cx| {
            project.worktree_store().read(cx).wait_for_initial_scan()
        })
        .await;
    project
}

#[cfg(feature = "jvm-test-actions")]
pub async fn selected_java_case_through_tests_panel(
    cx: &mut TestAppContext,
    build_tool: JvmTestBuildTool,
    outcome: JavaTestOutcome,
) {
    selected_java_case_through_tests_panel_with_connection(cx, build_tool, outcome, false).await;
}

#[cfg(feature = "jvm-test-actions")]
pub async fn selected_java_case_through_tests_panel_with_connection(
    cx: &mut TestAppContext,
    build_tool: JvmTestBuildTool,
    outcome: JavaTestOutcome,
    use_ssh: bool,
) {
    let connection = if use_ssh {
        JvmWorkflowConnection::Ssh
    } else {
        JvmWorkflowConnection::Local
    };
    selected_java_case_with_debug_hooks(cx, build_tool, outcome, connection, None).await;
}

#[cfg(all(test, feature = "jvm-test-actions", target_os = "macos"))]
pub(super) async fn selected_java_case_through_docker_tests_panel(
    cx: &mut TestAppContext,
    build_tool: JvmTestBuildTool,
    outcome: JavaTestOutcome,
) {
    selected_java_case_with_debug_hooks(
        cx,
        build_tool,
        outcome,
        JvmWorkflowConnection::Docker,
        None,
    )
    .await;
}

#[cfg(all(feature = "jvm-test-actions", target_os = "macos"))]
fn docker_test_fixture_container(build_tool: JvmTestBuildTool) -> String {
    let variable = match build_tool {
        JvmTestBuildTool::Maven => "GROOVY_MAVEN_TEST_DOCKER_CONTAINER",
        JvmTestBuildTool::Gradle => "GROOVY_GRADLE_TEST_DOCKER_CONTAINER",
    };
    let container = std::env::var(variable).expect("disposable JVM test container ID");
    assert_eq!(container.len(), 64);
    assert!(container.bytes().all(|byte| byte.is_ascii_hexdigit()));
    container
}

#[cfg(unix)]
async fn selected_junit_process_running(
    connection: JvmWorkflowConnection,
    _build_tool: JvmTestBuildTool,
    process_id: u32,
) -> bool {
    match connection {
        #[cfg(all(feature = "jvm-test-actions", target_os = "macos"))]
        JvmWorkflowConnection::Docker => {
            let output = util::command::new_command("docker")
                .args([
                    "exec",
                    &docker_test_fixture_container(_build_tool),
                    "sh",
                    "-c",
                    "if read -r pid name state tail 2>/dev/null < \"/proc/$1/stat\" && test \"$state\" != Z; then printf running; else printf exited; fi",
                    "groovy-jvm-test",
                    &process_id.to_string(),
                ])
                .output()
                .await
                .expect("check the selected process on Docker");
            assert!(output.status.success(), "{:?}", output.stderr);
            match output.stdout.as_slice() {
                b"running" => true,
                b"exited" => false,
                _ => panic!("unexpected Docker process state: {:?}", output.stdout),
            }
        }
        _ => util::command::new_command("/bin/kill")
            .args(["-0", &process_id.to_string()])
            .output()
            .await
            .expect("check the selected process")
            .status
            .success(),
    }
}

#[cfg(all(test, feature = "jvm-test-actions", target_os = "macos"))]
async fn verify_docker_test_authority(
    project: &Entity<Project>,
    worktree_id: WorktreeId,
    selection: &TestExplorerSelection,
    cx: &mut VisualTestContext,
) {
    use project::jvm_test_provider::JVM_TEST_DISCOVERY_PROTOCOL_VERSION;
    use rpc::proto;
    use util::rel_path::RelPath;

    let (client, provider, worktree) = project.read_with(cx, |project, cx| {
        (
            project
                .remote_client()
                .expect("Docker connection")
                .read(cx)
                .proto_client(),
            project
                .jvm_test_provider_store()
                .expect("Java test provider")
                .clone(),
            project
                .worktree_store()
                .read(cx)
                .worktree_for_id(worktree_id, cx)
                .expect("Docker worktree"),
        )
    });
    let snapshot = provider
        .update(cx, |provider, cx| provider.refresh(cx))
        .await
        .expect("current Docker test discovery");
    assert!(
        snapshot
            .nodes
            .iter()
            .any(|node| node.id == selection.node_id)
    );
    let discovery_generation = snapshot.discovery_generation.0;
    let scope = vec![worktree_id.to_proto()];
    let mismatch = client
        .request(proto::GetJvmTestDiscovery {
            project_id: proto::REMOTE_SERVER_PROJECT_ID,
            protocol_version: u32::MAX,
            worktree_ids: scope.clone(),
            request_id: u64::MAX,
        })
        .await
        .expect("typed Docker discovery mismatch");
    assert_eq!(
        mismatch.protocol_version,
        JVM_TEST_DISCOVERY_PROTOCOL_VERSION
    );
    assert_eq!(mismatch.request_id, u64::MAX);
    assert_eq!(mismatch.discovery_generation, 0);
    assert_eq!(
        mismatch.status,
        proto::StructuredProviderStatus::Mismatch as i32
    );
    assert_eq!(
        mismatch.diagnostic.as_deref(),
        Some("Java test discovery protocol mismatch")
    );
    let mut action = proto::ResolveJvmTestAction {
        project_id: proto::REMOTE_SERVER_PROJECT_ID,
        protocol_version: u32::MAX,
        discovery_generation,
        node_id: selection.node_id.0.clone(),
        failed_run_id: None,
        worktree_ids: scope,
        report_maximum_bytes: None,
        requested_run_id: None,
    };
    let error = client
        .request(action.clone())
        .await
        .expect_err("Docker host must reject an incompatible action");
    assert!(
        error
            .to_string()
            .contains("Java test action protocol mismatch"),
        "{error}"
    );
    action.protocol_version = JVM_TEST_DISCOVERY_PROTOCOL_VERSION;

    let path = RelPath::from_unix_str("application/src/test/java/evidence/GreetingTest.java")
        .expect("relative Java source path");
    let buffer = project
        .update(cx, |project, cx| {
            project.open_buffer((worktree_id, path), cx)
        })
        .await
        .expect("Docker worktree Java test buffer");
    let source_mtime = |cx: &VisualTestContext| {
        worktree.read_with(cx, |worktree, _| {
            worktree
                .snapshot()
                .entry_for_path(path)
                .expect("Java source entry")
                .mtime
        })
    };
    let original_mtime = source_mtime(cx);
    buffer.update(cx, |buffer, cx| {
        let start = buffer
            .text()
            .find("messageIsAvailable()")
            .expect("verified Java method");
        buffer.edit(
            [(start..start + "messageIsAvailable".len(), "renamedTest")],
            None,
            cx,
        );
    });
    project
        .update(cx, |project, cx| project.save_buffer(buffer.clone(), cx))
        .await
        .expect("save the renamed Java method on Docker");
    let deadline = Instant::now() + Duration::from_secs(10);
    while source_mtime(cx) == original_mtime {
        cx.run_until_parked();
        assert!(
            Instant::now() < deadline,
            "host Java source change must reach the client"
        );
        cx.background_executor
            .timer(Duration::from_millis(50))
            .await;
    }
    let error = client
        .request(action.clone())
        .await
        .expect_err("Docker host must reject discovery from before the saved edit");
    assert!(
        error.to_string().contains("stale discovery generation"),
        "{error}"
    );

    let snapshot = provider
        .update(cx, |provider, cx| provider.refresh(cx))
        .await
        .expect("rediscover after the host edit");
    assert_ne!(snapshot.discovery_generation.0, discovery_generation);
    action.discovery_generation = snapshot.discovery_generation.0;
    let error = client
        .request(action)
        .await
        .expect_err("an old report cannot authorize a renamed Java test");
    assert!(
        error.to_string().contains("no verified method selector"),
        "{error}"
    );

    buffer.update(cx, |buffer, cx| {
        buffer.undo(cx).expect("restore the Java test method");
    });
    project
        .update(cx, |project, cx| project.save_buffer(buffer.clone(), cx))
        .await
        .expect("save the restored Java method on Docker");
    let snapshot = provider
        .update(cx, |provider, cx| provider.refresh(cx))
        .await
        .expect("rediscover after restoring the test");
    assert!(
        snapshot
            .nodes
            .iter()
            .any(|node| node.id == selection.node_id)
    );
    assert!(
        !snapshot
            .diagnostic
            .as_deref()
            .is_some_and(|message| message.contains("display-only"))
    );
    eprintln!(
        "Docker rejected mismatched protocols and stale Java source, then recovered discovery"
    );
}

async fn selected_java_case_with_debug_hooks(
    cx: &mut TestAppContext,
    build_tool: JvmTestBuildTool,
    outcome: JavaTestOutcome,
    connection: JvmWorkflowConnection,
    debug_hooks: Option<JvmWorkflowDebugHooks>,
) {
    use std::{borrow::Cow, path::Path};

    #[cfg(unix)]
    use std::os::unix::fs::PermissionsExt as _;

    use collections::HashSet;
    use language::{Language, LanguageConfig, LanguageMatcher, LanguageQueries};
    use project::trusted_worktrees::PathTrust;

    let use_ssh = connection == JvmWorkflowConnection::Ssh;
    let connected = connection != JvmWorkflowConnection::Local;
    let use_gradle = build_tool == JvmTestBuildTool::Gradle;
    let use_docker = match connection {
        #[cfg(all(feature = "jvm-test-actions", target_os = "macos"))]
        JvmWorkflowConnection::Docker => true,
        _ => false,
    };
    let with_real_providers = outcome == JavaTestOutcome::CombinedGradleWorkflow;
    let debug_selected = matches!(
        debug_hooks,
        Some(JvmWorkflowDebugHooks::SelectedJavaTest { .. })
    );
    let should_fail = outcome == JavaTestOutcome::FailAndRerun || with_real_providers;
    assert!(!with_real_providers || (use_gradle && !connected));
    let passing_assertion = if use_gradle {
        "assertEquals(\"Hello from Kotlin\", new Greeting().message())"
    } else {
        "assertEquals(\"ready\", Main.message())"
    };
    let failing_assertion = if use_gradle {
        "assertEquals(\"wrong\", new Greeting().message())"
    } else {
        "assertEquals(\"wrong\", Main.message())"
    };
    let should_cancel = matches!(
        outcome,
        JavaTestOutcome::Cancel
            | JavaTestOutcome::RestrictTrust
            | JavaTestOutcome::RestrictJavaProcess
            | JavaTestOutcome::CancelJavaProcess
            | JavaTestOutcome::DisconnectJavaProcess
    );
    let real_java_process = matches!(
        outcome,
        JavaTestOutcome::RestrictJavaProcess
            | JavaTestOutcome::CancelJavaProcess
            | JavaTestOutcome::DisconnectJavaProcess
    );
    cx.executor().allow_parking();
    let app_state = cx.update(|cx| {
        let state = workspace::AppState::test(cx);
        crate::init(cx);
        editor::init(cx);
        project::task_store::TaskStore::init(None);
        state
    });
    #[cfg(not(target_os = "macos"))]
    drop(app_state);
    cx.update(|cx| terminal_view::init(cx));
    if let Some(
        JvmWorkflowDebugHooks::JavaMain { initialize, .. }
        | JvmWorkflowDebugHooks::SelectedJavaTest { initialize, .. },
    ) = debug_hooks.as_ref()
    {
        cx.update(initialize);
    }
    let (fixture_name, files, wrapper_name, report_path) = if use_gradle {
        (
            "groovy_jvm_gradle",
            &[
                "settings.gradle.kts",
                "build.gradle.kts",
                "gradlew",
                "gradlew.bat",
                "gradle/wrapper/gradle-wrapper.jar",
                "gradle/wrapper/gradle-wrapper.properties",
                "library/build.gradle.kts",
                "library/src/main/kotlin/evidence/Greeting.kt",
                "application/build.gradle.kts",
                "application/src/main/java/evidence/Main.java",
                "application/src/test/java/evidence/GreetingTest.java",
            ][..],
            if cfg!(windows) {
                "gradlew.bat"
            } else {
                "gradlew"
            },
            "application/build/test-results/test/TEST-evidence.GreetingTest.xml",
        )
    } else {
        (
            "groovy_jvm_maven",
            &[
                "pom.xml",
                "mvnw",
                "mvnw.cmd",
                ".mvn/wrapper/maven-wrapper.properties",
                "library/pom.xml",
                "library/src/main/kotlin/evidence/Greeting.kt",
                "application/pom.xml",
                "application/src/main/java/evidence/Main.java",
                "application/src/test/java/evidence/GreetingTest.java",
            ][..],
            if cfg!(windows) { "mvnw.cmd" } else { "mvnw" },
            "application/target/surefire-reports/TEST-evidence.GreetingTest.xml",
        )
    };
    let fixture = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../project/test_data")
        .join(fixture_name);
    let root = match connection {
        #[cfg(all(feature = "jvm-test-actions", target_os = "macos"))]
        JvmWorkflowConnection::Docker => {
            tempfile::tempdir_in(cached_jvm_fixture_path(if use_gradle {
                "GROOVY_GRADLE_TEST_DOCKER_ROOT"
            } else {
                "GROOVY_MAVEN_TEST_DOCKER_ROOT"
            }))
        }
        _ => tempfile::tempdir(),
    }
    .expect("temporary JVM worktree");
    let project_root = if with_real_providers || debug_selected {
        // Providers canonicalize macOS's /var symlink in workspace exports.
        root.path()
            .canonicalize()
            .expect("canonical JVM workflow root")
    } else {
        root.path().to_path_buf()
    };
    for &relative in files {
        let destination = root.path().join(relative);
        std::fs::create_dir_all(destination.parent().expect("fixture parent"))
            .expect("create fixture parent");
        std::fs::copy(fixture.join(relative), destination).expect("copy fixture file");
    }
    #[cfg(unix)]
    std::fs::set_permissions(
        root.path().join(wrapper_name),
        std::fs::Permissions::from_mode(0o755),
    )
    .expect("make project wrapper executable");
    let provider_state = (with_real_providers || (debug_selected && !connected))
        .then(|| tempfile::tempdir().expect("isolated JVM provider state"));
    let mut java_settings = serde_json::json!({
        "import": {"gradle": {"enabled": true,
            "java": {"home": std::env::var("GROOVY_BUILD_JAVA_HOME").ok()},
            "offline": {"enabled": true}}},
        "jdt": {"ls": {"kotlinSupport": {"enabled": true}}}
    });
    if let Some(state) = &provider_state {
        let server_java_home =
            std::env::var("GROOVY_LSP_JAVA_HOME").expect("explicit provider JDK");
        let build_java_home = std::env::var("GROOVY_BUILD_JAVA_HOME").expect("explicit build JDK");
        for home in [&server_java_home, &build_java_home] {
            assert!(Path::new(home).is_absolute() && Path::new(home).join("bin/java").is_file());
        }
        if use_gradle {
            std::fs::write(
                root.path().join("gradle.properties"),
                format!("org.gradle.java.home={build_java_home}\norg.gradle.daemon=false\n"),
            )
            .expect("explicit Gradle fixture JDK");
            let wrapper = root.path().join(wrapper_name);
            let original = std::fs::read_to_string(&wrapper).expect("Gradle wrapper");
            assert!(original.starts_with("#!/bin/sh"));
            std::fs::write(
                wrapper,
                original.replacen("#!/bin/sh", "#!/bin/sh\nset -- --offline \"$@\"", 1),
            )
            .expect("require cached Gradle fixture");
        } else {
            let repository =
                std::env::var("GROOVY_MAVEN_REPOSITORY").expect("explicit primed Maven repository");
            assert!(Path::new(&repository).is_absolute() && Path::new(&repository).is_dir());
            let settings_file = state.path().join("maven-settings.xml");
            let repository_xml = repository.replace('&', "&amp;").replace('<', "&lt;");
            std::fs::write(
                &settings_file,
                format!("<settings><localRepository>{repository_xml}</localRepository><offline>true</offline></settings>"),
            )
            .expect("isolated JDTLS Maven settings");
            std::fs::write(
                root.path().join(".mvn/maven.config"),
                format!("--offline\n-Dmaven.repo.local={repository}\n"),
            )
            .expect("isolated offline Maven wrapper");
            java_settings = serde_json::json!({
                "import": {"maven": {"enabled": true, "offline": {"enabled": true}}},
                "configuration": {"maven": {"userSettings": settings_file}},
            });
        }
        let mut servers = serde_json::Map::new();
        for (name, variable) in [
            ("jdtls", "GROOVY_JDTLS_LAUNCHER"),
            ("kotlin-lsp", "GROOVY_KOTLIN_LSP"),
        ]
        .into_iter()
        .filter(|(name, _)| *name == "jdtls" || with_real_providers)
        {
            let launcher = std::env::var(variable).expect("explicit cached provider launcher");
            assert!(Path::new(&launcher).is_absolute() && Path::new(&launcher).is_file());
            let arguments = if name == "jdtls" {
                vec![
                    format!("--java-executable={server_java_home}/bin/java"),
                    "-data".to_string(),
                    state
                        .path()
                        .join("jdtls-data")
                        .to_string_lossy()
                        .into_owned(),
                ]
            } else {
                vec!["--stdio".to_string()]
            };
            let options = ["config", "system", "plugins", "log"]
                .into_iter()
                .map(|kind| {
                    format!(
                        "-Didea.{kind}.path={}",
                        state.path().join(name).join(kind).display()
                    )
                })
                .chain(std::iter::once(
                    "-Djava.net.preferIPv4Stack=true".to_string(),
                ))
                .collect::<Vec<_>>()
                .join(" ");
            servers.insert(
                name.to_string(),
                serde_json::json!({"binary": {
                    "path": launcher, "arguments": arguments,
                    "env": {"JAVA_HOME": server_java_home, "JAVA_TOOL_OPTIONS": options}
                }}),
            );
        }
        servers.get_mut("jdtls").expect("Java server settings")["settings"] =
            serde_json::json!({"java": java_settings});
        let settings = serde_json::json!({"lsp": servers});
        std::fs::create_dir_all(root.path().join(".zed")).expect("fixture settings");
        std::fs::write(root.path().join(".zed/settings.json"), settings.to_string())
            .expect("explicit provider overrides");
        cx.update(|cx| {
            cx.update_global::<SettingsStore, _>(|store, cx| {
                store
                    .set_user_settings(&settings.to_string(), cx)
                    .expect("provider settings");
            })
        });
    }
    #[cfg(windows)]
    {
        assert!(build_tool == JvmTestBuildTool::Maven && outcome == JavaTestOutcome::Pass);
        std::fs::write(
            root.path().join(wrapper_name),
            "@echo off\r\necho Groovy selected Java test started\r\necho.>> \"application\\target\\surefire-reports\\TEST-evidence.GreetingTest.xml\"\r\necho Tests run: 1\r\necho BUILD SUCCESS\r\nexit /b 0\r\n",
        )
        .expect("write selected-test command wrapper");
    }
    if should_cancel && !real_java_process {
        std::fs::write(
            root.path().join(wrapper_name),
            "#!/bin/sh\nprintf '%s\\n' \"$$\" > groovy-test-pid\nprintf 'started\\n' > groovy-test-started\nprintf 'Groovy test child started\\n'\nwhile [ ! -f groovy-test-release ]; do sleep 0.1; done\nprintf 'late\\n' > groovy-test-late\n",
        )
        .expect("write cancellable test wrapper");
    }
    if use_gradle && (real_java_process || use_docker) {
        let wrapper = root.path().join(wrapper_name);
        let original = std::fs::read_to_string(&wrapper).expect("Gradle wrapper");
        assert!(original.starts_with("#!/bin/sh"));
        std::fs::write(
            wrapper,
            original.replacen("#!/bin/sh", "#!/bin/sh\nset -- --offline \"$@\"", 1),
        )
        .expect("require cached Gradle dependencies");
    }
    if real_java_process {
        if !use_gradle {
            std::fs::write(root.path().join(".mvn/maven.config"), "-o\n")
                .expect("require cached Maven dependencies");
        }
        let source = root
            .path()
            .join("application/src/test/java/evidence/GreetingTest.java");
        let original = std::fs::read_to_string(&source).expect("Java test source");
        let body = r#"void messageIsAvailable() throws Exception {
    final java.nio.file.Path control = java.nio.file.Path.of("..");
    java.nio.file.Files.writeString(control.resolve("groovy-test-pid"),
        Long.toString(ProcessHandle.current().pid()));
    java.nio.file.Files.writeString(control.resolve("groovy-test-java-version"),
        System.getProperty("java.runtime.version"));
    java.nio.file.Files.writeString(control.resolve("groovy-test-started"), "started");
    System.out.println("Groovy test child started");
    while (!java.nio.file.Files.exists(control.resolve("groovy-test-release"))) {
        Thread.sleep(100);
    }
    java.nio.file.Files.writeString(control.resolve("groovy-test-late"), "late");"#;
        assert!(original.contains("void messageIsAvailable() {"));
        std::fs::write(
            source,
            original.replace("void messageIsAvailable() {", body),
        )
        .expect("write cancellable Java test");
    }
    if outcome == JavaTestOutcome::MissingMavenCache {
        let repository = root.path().join("empty-maven-repository");
        std::fs::create_dir(&repository).expect("create empty Maven repository");
        std::fs::write(
            root.path().join(".mvn/maven.config"),
            format!("-o\n-Dmaven.repo.local={}\n", repository.display()),
        )
        .expect("require Maven offline from an empty repository");
    }
    if debug_selected {
        let path = root
            .path()
            .join("application/src/test/java/evidence/GreetingTest.java");
        let source = std::fs::read_to_string(&path).expect("selected Java test source");
        let (body, suffix) = source.rsplit_once('}').expect("fixture class body");
        std::fs::write(
            path,
            format!("{body}\n    @Test\n    void unselectedTest() {{\n        throw new AssertionError(\"Unselected test ran\");\n    }}\n}}{suffix}"),
        )
        .expect("add a second test that must remain unselected");
    }
    if should_fail && !with_real_providers {
        let source = root
            .path()
            .join("application/src/test/java/evidence/GreetingTest.java");
        let original = std::fs::read_to_string(&source).expect("Java test source");
        assert!(original.contains(passing_assertion));
        std::fs::write(
            source,
            original.replace(passing_assertion, failing_assertion),
        )
        .expect("write failing Java assertion");
    }
    let report = root.path().join(report_path);
    std::fs::create_dir_all(report.parent().expect("report parent"))
        .expect("create cached report parent");
    std::fs::copy(
        fixture.join("reports/TEST-evidence.GreetingTest.xml"),
        &report,
    )
    .expect("copy cached JUnit report");
    let cached_report_modified = std::fs::metadata(&report)
        .expect("cached JUnit metadata")
        .modified()
        .expect("cached JUnit modification time");
    let cached_report = std::fs::read(&report).expect("cached JUnit report bytes");

    cx.update(|cx| project::trusted_worktrees::init(collections::HashMap::default(), cx));

    if connected && !debug_selected {
        std::fs::create_dir_all(root.path().join(".zed")).expect("remote fixture settings");
        std::fs::write(
            root.path().join(".zed/settings.json"),
            r#"{"languages":{"Java":{"language_servers":[]},"Kotlin":{"language_servers":[]}}}"#,
        )
        .expect("isolate selected Task evidence from provider import");
    }
    let project = match connection {
        JvmWorkflowConnection::Ssh => {
            #[cfg(target_os = "macos")]
            {
                selected_junit_ssh_project(root.path(), app_state, cx).await
            }
            #[cfg(not(target_os = "macos"))]
            {
                panic!("the opt-in loopback SSH fixture is currently macOS-only")
            }
        }
        #[cfg(all(feature = "jvm-test-actions", target_os = "macos"))]
        JvmWorkflowConnection::Docker => {
            use remote::{DockerConnectionOptions, RemoteConnectionOptions};

            let options = RemoteConnectionOptions::Docker(DockerConnectionOptions {
                name: "Groovy JVM Tests qualification".into(),
                container_id: docker_test_fixture_container(build_tool),
                remote_user: "root".into(),
                ..Default::default()
            });
            let host_root = Path::new("/workspaces/tests").join(
                root.path()
                    .file_name()
                    .expect("disposable JVM fixture name"),
            );
            if !use_gradle {
                std::fs::write(
                    root.path().join(".mvn/maven.config"),
                    "--offline\n-Dmaven.repo.local=/qualification/maven-cache/repository\n",
                )
                .expect("isolated offline Maven configuration");
            }
            if debug_selected {
                let settings = cached_jvm_fixture_path(if use_gradle {
                    "GROOVY_GRADLE_TEST_DOCKER_SETTINGS"
                } else {
                    "GROOVY_MAVEN_TEST_DOCKER_SETTINGS"
                });
                std::fs::create_dir_all(root.path().join(".zed")).expect("remote fixture settings");
                std::fs::copy(settings, root.path().join(".zed/settings.json"))
                    .expect("host-pinned Java provider settings");
                if std::env::var_os("GROOVY_VERIFY_CONNECTED_DEBUG_HOOKS").is_some() {
                    std::fs::write(
                        root.path().join(".zed/tasks.json"),
                        r#"[
                          {"label":"debug-setup","command":"/usr/bin/touch","args":[".groovy-before-debug","/qualification/state/.groovy-before-debug"],"tags":["before-debug"]},
                          {"label":"debug-finished","command":"/usr/bin/touch","args":[".groovy-after-debug","/qualification/state/.groovy-after-debug"],"tags":["after-debug"]}
                        ]"#,
                    )
                    .expect("save before- and after-debug Tasks on the project host");
                }
                if use_gradle {
                    std::fs::write(
                        root.path().join("gradle.properties"),
                        "org.gradle.java.home=/qualification/jdk17\norg.gradle.java.installations.auto-download=false\n",
                    )
                    .expect("offline host Gradle JVM configuration");
                }
            }
            let extensions: &[(&str, &str)] = if debug_selected {
                &[("java", "6.8.30"), ("kotlin", "0.3.5")]
            } else {
                &[("java", "6.8.30")]
            };
            connect_cached_jvm_fixture(&host_root, app_state, options, extensions, cx).await
        }
        JvmWorkflowConnection::Local => {
            Project::test(
                Arc::new(fs::RealFs::new(None, cx.executor())),
                [project_root.as_path()],
                cx,
            )
            .await
        }
    };
    let languages = project.read_with(cx, |project, _| project.languages().clone());
    let java = Language::new(
        LanguageConfig {
            name: "Java".into(),
            matcher: LanguageMatcher {
                path_suffixes: vec!["java".into()],
                ..Default::default()
            }
            .into(),
            ..Default::default()
        },
        Some(tree_sitter_java::LANGUAGE.into()),
    )
    .with_queries(LanguageQueries {
        runnables: Some(Cow::Borrowed(
            r#"(program
                (package_declaration [(identifier) (scoped_identifier)] @java_package_name)?
                (class_declaration
                  name: (identifier) @java_class_name
                  body: (class_body
                    (method_declaration
                      (modifiers (marker_annotation name: (identifier) @annotation_name))
                      name: (identifier) @run @java_method_name
                      (#match? @annotation_name "Test$")))) @_
                (#set! tag java-test-method))"#,
        )),
        ..Default::default()
    })
    .expect("pinned Java extension runnable contract");
    languages.add(Arc::new(java));
    if debug_selected && !connected {
        let debug_jar = std::env::var("GROOVY_JAVA_DEBUG_JAR").expect("verified Java Debug bundle");
        assert!(Path::new(&debug_jar).is_absolute() && Path::new(&debug_jar).is_file());
        languages.register_fake_lsp_adapter(
            "Java",
            language::FakeLspAdapter {
                name: "jdtls",
                initialization_options: Some(serde_json::json!({
                    "settings": {"java": &java_settings},
                    "bundles": [debug_jar],
                })),
                ..Default::default()
            },
        );
    }

    let (worktree_store, worktree_id) = project.read_with(cx, |project, cx| {
        let worktree_store = project.worktree_store();
        let worktree_id = worktree_store
            .read(cx)
            .worktrees()
            .next()
            .expect("JVM worktree")
            .read(cx)
            .id();
        (worktree_store, worktree_id)
    });
    let trust = cx.read(|cx| {
        project::trusted_worktrees::TrustedWorktrees::try_get_global(cx).expect("trust initialized")
    });
    trust.update(cx, |trust, cx| {
        trust.trust(
            &worktree_store,
            HashSet::from_iter([PathTrust::Worktree(worktree_id)]),
            cx,
        )
    });
    if connected && debug_selected {
        let store = project.read_with(cx, |project, _| project.lsp_store());
        store.update(cx, |store, cx| {
            store
                .set_default_jvm_project_languages_enabled(true, cx)
                .expect("enable the trusted host's Java provider");
        });
    }

    let provider = project.read_with(cx, |project, _| {
        project
            .jvm_test_provider_store()
            .expect("local Java test provider")
            .clone()
    });
    let snapshot = provider
        .update(cx, |provider, cx| provider.refresh(cx))
        .await
        .expect("source-backed Java discovery");
    let projection = project_test_explorer(&[snapshot], &TestExplorerFilter::default());
    let case_label = if use_gradle {
        "messageIsAvailable()"
    } else {
        "messageIsAvailable"
    };
    let case = find_node(&projection.snapshot.roots, case_label).expect("real Java JUnit case");
    let class =
        find_node(&projection.snapshot.roots, "evidence.GreetingTest").expect("Java JUnit class");
    assert!(!projection.can_run(&class.id));
    let selection = projection
        .selection(&case.id)
        .expect("source-backed selector");
    assert!(projection.can_run(&case.id));
    assert_eq!(selection.provider_id.0, JVM_JUNIT_PROVIDER_ID);
    let initial_selection = selection.clone();

    let (container, cx) = cx.add_window_view(|window, cx| {
        workspace::MultiWorkspace::test_new(project.clone(), window, cx)
    });
    let workspace = container.read_with(cx, |container, _| container.workspace().clone());
    let async_cx = cx.update(|window, cx| window.to_async(cx));
    let terminal_panel =
        terminal_view::terminal_panel::TerminalPanel::load(workspace.downgrade(), async_cx)
            .await
            .expect("production terminal panel");
    workspace.update_in(cx, |workspace, window, cx| {
        workspace.add_panel(terminal_panel.clone(), window, cx);
    });
    let mut real_provider_servers = Vec::new();
    let mut dependencies_panel = None;
    if with_real_providers {
        use futures::FutureExt as _;
        use language::FakeLspAdapter;
        use language_tools::language_tool_tree::{ExpandAll, LanguageToolTreeStatus, SelectFirst};
        use project::jvm_project::KotlinWorkspaceDependency;
        use task::{TaskContext, TaskVariables, VariableName};

        let tasks = project
            .read_with(cx, |project, cx| {
                project
                    .task_store()
                    .read(cx)
                    .task_inventory()
                    .expect("shared Task inventory")
                    .read(cx)
                    .list_tasks(None, None, Some(worktree_id), cx)
            })
            .await;
        let (source, template) = tasks
            .into_iter()
            .find(|(source, template)| {
                source.groovy_jvm_build_worktree() == Some(worktree_id)
                    && template.label == "Build Gradle project"
            })
            .expect("provider-specific generated Gradle build Task");
        let host_root = worktree_store.read_with(cx, |store, cx| {
            store
                .worktree_for_id(worktree_id, cx)
                .expect("current build worktree")
                .read(cx)
                .abs_path()
                .to_path_buf()
        });
        let mut variables = TaskVariables::default();
        variables.insert(
            VariableName::WorktreeRoot,
            host_root.to_string_lossy().into_owned(),
        );
        let resolved = template
            .resolve_task(
                &source.to_id_base(),
                &TaskContext {
                    cwd: Some(host_root),
                    task_variables: variables,
                    ..Default::default()
                },
            )
            .expect("current generated build context");
        let (sender, receiver) = futures::channel::oneshot::channel();
        workspace.update_in(cx, |workspace, window, cx| {
            workspace.schedule_resolved_task_with_completion(
                source,
                resolved,
                false,
                move |result, _| sender.send(result).expect("build completion receiver"),
                window,
                cx,
            );
        });
        let completion = receiver.fuse();
        let timeout = cx
            .background_executor
            .timer(Duration::from_secs(180))
            .fuse();
        futures::pin_mut!(completion, timeout);
        let result = futures::select_biased! {
            result = completion => result.expect("product build Task outcome"),
            () = timeout => panic!("product Gradle build exceeded 180 seconds"),
        };
        assert_eq!(result, workspace::tasks::ScheduledTaskResult::Success);
        assert!(root.path().join("application/build/generated/sources/groovyFixture/java/evidence/BuildMessage.java").is_file());
        assert!(
            root.path()
                .join("library/build/classes/kotlin/main/evidence/Greeting.class")
                .is_file()
        );
        eprintln!(
            "Combined product Gradle build Task succeeded with fresh generated/Kotlin output"
        );

        let mut java_initialization = serde_json::json!({"settings":{"java":java_settings}});
        if debug_hooks.is_some() {
            let debug_jar =
                std::env::var("GROOVY_JAVA_DEBUG_JAR").expect("explicit cached Java Debug bundle");
            assert!(Path::new(&debug_jar).is_absolute() && Path::new(&debug_jar).is_file());
            java_initialization["bundles"] = serde_json::json!([debug_jar]);
        }
        languages.register_fake_lsp_adapter(
            "Java",
            FakeLspAdapter {
                name: "jdtls",
                initialization_options: Some(java_initialization),
                ..Default::default()
            },
        );
        languages.add(Arc::new(Language::new(
            LanguageConfig {
                name: "Kotlin".into(),
                matcher: LanguageMatcher {
                    path_suffixes: vec!["kt".into()],
                    ..Default::default()
                }
                .into(),
                ..Default::default()
            },
            None,
        )));
        languages.register_fake_lsp_adapter(
            "Kotlin",
            FakeLspAdapter {
                name: "kotlin-lsp",
                ..Default::default()
            },
        );
        let java_path = project_root.join("application/src/main/java/evidence/Main.java");
        let java_source = std::fs::read_to_string(&java_path).expect("Java fixture source");
        let (java_buffer, _java_handle) = project
            .update(cx, |project, cx| {
                project.open_local_buffer_with_lsp(java_path, cx)
            })
            .await
            .expect("shared Java buffer");
        let (kotlin_buffer, _kotlin_handle) = project
            .update(cx, |project, cx| {
                project.open_local_buffer_with_lsp(
                    project_root.join("library/src/main/kotlin/evidence/Greeting.kt"),
                    cx,
                )
            })
            .await
            .expect("shared Kotlin buffer");
        let lsp_store = project.read_with(cx, |project, _| project.lsp_store());
        let deadline = Instant::now() + Duration::from_secs(240);
        let mut refresh_at = Instant::now();
        loop {
            cx.run_until_parked();
            if lsp_store.read_with(cx, |store, _| {
                store
                    .jdtls_project_snapshot(worktree_id)
                    .is_some_and(|(data, current)| current && data.projects.len() >= 2)
                    && store
                        .kotlin_workspace_snapshot(worktree_id)
                        .is_some_and(|(data, current)| current && data.projects.len() >= 2)
            }) {
                break;
            }
            assert!(
                Instant::now() < deadline,
                "current two-provider import did not complete: {:?}",
                lsp_store.read_with(cx, |store, _| (
                    store
                        .jdtls_project_snapshot(worktree_id)
                        .map(|(data, current)| (data.projects.len(), current)),
                    store
                        .kotlin_workspace_snapshot(worktree_id)
                        .map(|(data, current)| (data.projects.len(), current)),
                    store
                        .language_server_statuses
                        .keys()
                        .copied()
                        .collect::<Vec<_>>()
                ))
            );
            if Instant::now() >= refresh_at {
                lsp_store.update(cx, |store, cx| {
                    store.refresh_jdtls_project(worktree_id, cx);
                    store.refresh_kotlin_workspace(worktree_id, cx);
                });
                refresh_at = Instant::now() + Duration::from_secs(5);
            }
            cx.background_executor
                .timer(Duration::from_millis(100))
                .await;
        }
        lsp_store.read_with(cx, |store, _| {
            let java = store
                .jdtls_project_snapshot(worktree_id)
                .expect("Java import")
                .0;
            let kotlin = store
                .kotlin_workspace_snapshot(worktree_id)
                .expect("Kotlin import")
                .0;
            assert_ne!(java.server_id, kotlin.server_id);
            assert!(
                java.projects
                    .iter()
                    .any(|project| project.library_entries > 0)
            );
            assert!(
                java.projects
                    .iter()
                    .any(|project| project.source_roots.iter().any(|root| root
                        .path
                        .path
                        .as_unix_str()
                        .contains("generated/sources/groovyFixture")))
            );
            assert!(
                kotlin
                    .projects
                    .iter()
                    .any(
                        |project| project.dependencies.iter().any(|dependency| matches!(
                            dependency,
                            KotlinWorkspaceDependency::Artifact { .. }
                        ))
                    )
            );
            let local = store.as_local().expect("local provider host");
            for id in [java.server_id, kotlin.server_id] {
                let server = local
                    .running_language_server_for_id(id)
                    .expect("real provider")
                    .clone();
                let pid = server.process_id().expect("real provider PID");
                real_provider_servers.push((server, pid));
            }
            eprintln!(
                "Combined Tests Project: Java {} projects/Kotlin {} projects",
                java.projects.len(),
                kotlin.projects.len()
            );
        });
        for (needle, target) in [
            ("Greeting()", "class Greeting"),
            ("BuildMessage.value", "class BuildMessage"),
        ] {
            let definitions = project
                .update(cx, |project, cx| {
                    project.definitions(
                        &java_buffer,
                        java_source.find(needle).expect("source reference"),
                        cx,
                    )
                })
                .await
                .expect("Project definition request")
                .expect("definition result");
            assert!(definitions.iter().any(|definition| {
                definition
                    .target
                    .buffer
                    .read_with(cx, |buffer, _| buffer.text().contains(target))
            }));
        }
        let original_kotlin = kotlin_buffer.read_with(cx, |buffer, _| buffer.text());
        let probe = "\nfun combinedTestWorkflowProbe() = Greeting().message()\n";
        let offset = original_kotlin.len() + probe.find("message()").expect("Kotlin probe");
        kotlin_buffer.update(cx, |buffer, cx| {
            let end = buffer.len();
            buffer.edit([(end..end, probe)], None, cx);
        });
        project
            .update(cx, |project, cx| {
                project.save_buffer(kotlin_buffer.clone(), cx)
            })
            .await
            .expect("save Kotlin edit");
        let definitions = project
            .update(cx, |project, cx| {
                project.definitions(&kotlin_buffer, offset, cx)
            })
            .await
            .expect("edited Kotlin definition")
            .expect("Kotlin definition result");
        assert!(
            definitions
                .iter()
                .any(|definition| definition.target.buffer == kotlin_buffer)
        );
        kotlin_buffer.update(cx, |buffer, cx| {
            let end = buffer.len();
            buffer.edit([(0..end, original_kotlin)], None, cx);
        });
        project
            .update(cx, |project, cx| {
                project.save_buffer(kotlin_buffer.clone(), cx)
            })
            .await
            .expect("restore Kotlin source");

        cx.update(|_, cx| jvm_ui::init(cx));
        let async_cx = cx.update(|window, cx| window.to_async(cx));
        let panel = jvm_ui::DependenciesPanel::load(workspace.downgrade(), async_cx)
            .await
            .expect("existing Dependencies panel");
        workspace.update_in(cx, |workspace, window, cx| {
            workspace.add_panel(panel.clone(), window, cx);
            workspace.right_dock().update(cx, |dock, cx| {
                dock.set_open(true, window, cx);
            });
            workspace.toggle_panel_focus::<jvm_ui::DependenciesPanel>(window, cx);
        });
        let deadline = Instant::now() + Duration::from_secs(60);
        loop {
            cx.run_until_parked();
            let ready = panel.read_with(cx, |panel, _| {
                let (status, rows, navigation) = panel.snapshot_for_test();
                matches!(
                    status,
                    LanguageToolTreeStatus::Current | LanguageToolTreeStatus::Partial(_)
                ) && rows
                    .iter()
                    .any(|row| row.accessibility_label.contains("JDTLS module"))
                    && rows
                        .iter()
                        .any(|row| row.accessibility_label.contains("Kotlin LSP module"))
                    && navigation
                        .values()
                        .any(|path| path.path.as_unix_str() == "application/build.gradle.kts")
            });
            if ready {
                break;
            }
            assert!(
                Instant::now() < deadline,
                "provider-backed Dependencies did not become actionable"
            );
            cx.background_executor
                .timer(Duration::from_millis(100))
                .await;
        }
        panel.update_in(cx, |panel, window, cx| {
            assert!(panel.focus_handle(cx).contains_focused(window, cx));
        });
        cx.update(|window, cx| window.draw(cx).clear(cx));
        cx.dispatch_action(ExpandAll);
        cx.run_until_parked();
        let (rows, navigation) = panel.read_with(cx, |panel, _| {
            let (_, rows, navigation) = panel.snapshot_for_test();
            (rows, navigation)
        });
        assert!(
            rows.iter()
                .any(|row| row.accessibility_label.contains("JDTLS"))
        );
        assert!(
            rows.iter()
                .any(|row| row.accessibility_label.contains("Kotlin"))
        );
        let target = rows
            .iter()
            .position(|row| {
                navigation
                    .get(&row.id)
                    .is_some_and(|path| path.path.as_unix_str() == "application/build.gradle.kts")
            })
            .expect("current Gradle manifest navigation row");
        cx.dispatch_action(SelectFirst);
        for _ in 0..target {
            cx.simulate_keystrokes("down");
        }
        cx.simulate_keystrokes("enter");
        let deadline = Instant::now() + Duration::from_secs(10);
        loop {
            cx.run_until_parked();
            if workspace
                .read_with(cx, |workspace, cx| {
                    workspace.item_of_type::<editor::Editor>(cx)
                })
                .is_some()
            {
                break;
            }
            assert!(
                Instant::now() < deadline,
                "Dependencies keyboard activation did not open Editor"
            );
            cx.background_executor
                .timer(Duration::from_millis(50))
                .await;
        }
        let editor = workspace
            .read_with(cx, |workspace, cx| {
                workspace.item_of_type::<editor::Editor>(cx)
            })
            .expect("manifest Editor");
        assert!(editor.read_with(cx, |editor, cx| {
            editor.text(cx).contains("generateBuildMessage")
        }));
        eprintln!(
            "Combined Dependencies shared-tree keyboard navigation opened the current Gradle manifest"
        );
        dependencies_panel = Some(panel);

        use editor::code_context_menus::CodeContextMenu;
        use editor::{MultiBufferOffset, SelectionEffects, actions};
        use language::BufferEvent;
        use std::{cell::Cell, rc::Rc};

        let probe_path = project_root.join("application/src/main/java/evidence/LanguageProbe.java");
        let original_java = "package evidence;\npublic final class LanguageProbe {\n    public static String message() { return \"ready\"; }\n    public static void main(String[] arguments) {\n        System.out.println(message());\n    }\n}\n";
        std::fs::write(&probe_path, original_java).expect("disposable Java Editor fixture");
        let (probe_buffer, _probe_handle) = project
            .update(cx, |project, cx| {
                project.open_local_buffer_with_lsp(probe_path.clone(), cx)
            })
            .await
            .expect("current Java Editor buffer");
        let probe_project_path = project.read_with(cx, |project, cx| {
            project
                .find_project_path(&probe_path, cx)
                .expect("Java Editor project path")
        });
        let item = workspace
            .update_in(cx, |workspace, window, cx| {
                workspace.open_path(probe_project_path, None, true, window, cx)
            })
            .await
            .expect("open Java through Workspace Editor");
        let java_editor = item.downcast::<editor::Editor>().expect("Java Editor item");
        java_editor.read_with(cx, |editor, cx| {
            assert_eq!(
                editor.buffer().read(cx).as_singleton(),
                Some(probe_buffer.clone())
            );
            assert_eq!(editor.text(cx), original_java);
        });
        cx.update(|window, cx| window.draw(cx).clear(cx));
        let java_server_id = lsp_store.read_with(cx, |store, _| {
            store
                .jdtls_project_snapshot(worktree_id)
                .expect("current Java provider")
                .0
                .server_id
        });
        let completion_offset = original_java
            .find("println")
            .expect("Java completion prefix")
            + 2;
        java_editor.update_in(cx, |editor, window, cx| {
            window.focus(&editor.focus_handle(cx), cx);
            editor.change_selections(SelectionEffects::no_scroll(), window, cx, |selections| {
                selections.select_ranges([
                    MultiBufferOffset(completion_offset)..MultiBufferOffset(completion_offset)
                ]);
            });
        });
        cx.dispatch_action(actions::ShowCompletions);
        let deadline = Instant::now() + Duration::from_secs(60);
        loop {
            cx.run_until_parked();
            let visible = java_editor.read_with(cx, |editor, _| {
                let menu = editor.context_menu().borrow();
                let Some(CodeContextMenu::Completions(menu)) = menu.as_ref() else {
                    return false;
                };
                let completions = menu.completions.borrow();
                menu.entries
                    .borrow()
                    .iter()
                    .filter_map(|entry| entry.as_match())
                    .any(|entry| {
                        completions
                            .get(entry.candidate_id)
                            .is_some_and(|completion| {
                                completion.label.text.starts_with("println")
                                    && matches!(&completion.source, project::CompletionSource::Lsp { server_id, .. } if *server_id == java_server_id)
                            })
                    })
            });
            if visible {
                break;
            }
            assert!(
                Instant::now() < deadline,
                "real Java completion did not reach the Editor menu"
            );
            cx.background_executor
                .timer(Duration::from_millis(100))
                .await;
        }
        cx.update(|window, cx| window.draw(cx).clear(cx));
        java_editor.update_in(cx, |editor, window, cx| {
            assert!(editor.context_menu_visible());
            editor.cancel(&actions::Cancel, window, cx);
        });
        let diagnostic_updates = Rc::new(Cell::new(0));
        let _diagnostic_subscription = cx.update(|_, cx| {
            cx.subscribe(&probe_buffer, {
                let diagnostic_updates = diagnostic_updates.clone();
                move |_, event, _| {
                    if matches!(event, BufferEvent::DiagnosticsUpdated) {
                        diagnostic_updates.set(diagnostic_updates.get() + 1);
                    }
                }
            })
        });
        let literal_offset = original_java
            .find("\"ready\"")
            .expect("Java return literal");
        java_editor.update_in(cx, |editor, window, cx| {
            editor.change_selections(SelectionEffects::no_scroll(), window, cx, |selections| {
                selections.select_ranges([
                    MultiBufferOffset(literal_offset)..MultiBufferOffset(literal_offset + 7)
                ]);
            });
            editor.insert("missingMessage()", window, cx);
        });
        let deadline = Instant::now() + Duration::from_secs(60);
        loop {
            cx.run_until_parked();
            let diagnosed = probe_buffer.read_with(cx, |buffer, _| {
                buffer
                    .snapshot()
                    .diagnostics_in_range::<_, usize>(literal_offset..literal_offset + 14, false)
                    .any(|entry| {
                        entry.diagnostic.severity == lsp::DiagnosticSeverity::ERROR
                            && entry.diagnostic.message.contains("missingMessage")
                    })
            });
            if diagnosed {
                break;
            }
            assert!(
                Instant::now() < deadline,
                "Java Editor invalid edit did not receive its current diagnostic"
            );
            cx.background_executor
                .timer(Duration::from_millis(100))
                .await;
        }
        java_editor.update_in(cx, |editor, window, cx| {
            editor.change_selections(SelectionEffects::no_scroll(), window, cx, |selections| {
                selections.select_ranges([
                    MultiBufferOffset(literal_offset)..MultiBufferOffset(literal_offset)
                ]);
            });
            editor.go_to_diagnostic(&actions::GoToDiagnostic::default(), window, cx);
            assert!(
                editor
                    .active_diagnostic_message()
                    .is_some_and(|message| message.contains("missingMessage"))
            );
        });
        cx.update(|window, cx| window.draw(cx).clear(cx));
        cx.dispatch_action(actions::ToggleCodeActions::default());
        let deadline = Instant::now() + Duration::from_secs(60);
        let action_index = loop {
            cx.run_until_parked();
            let action_index = java_editor.read_with(cx, |editor, _| {
                let menu = editor.context_menu().borrow();
                let Some(CodeContextMenu::CodeActions(menu)) = menu.as_ref() else {
                    return None;
                };
                (0..)
                    .map_while(|index| menu.actions.get(index).map(|item| (index, item.label())))
                    .find(|(_, label)| {
                        label.starts_with("Create method") && label.contains("missingMessage")
                    })
                    .map(|(index, _)| index)
            });
            if let Some(index) = action_index {
                break index;
            }
            assert!(
                Instant::now() < deadline,
                "enabled Java quick fix did not reach the Editor action menu"
            );
            cx.background_executor
                .timer(Duration::from_millis(100))
                .await;
        };
        cx.update(|window, cx| window.draw(cx).clear(cx));
        let invalid_diagnostic_update = diagnostic_updates.get();
        java_editor
            .update_in(cx, |editor, window, cx| {
                assert!(editor.context_menu_visible());
                editor
                    .confirm_code_action(
                        &actions::ConfirmCodeAction {
                            item_ix: Some(action_index),
                        },
                        window,
                        cx,
                    )
                    .expect("Editor menu quick-fix task")
            })
            .await
            .expect("confirm real Java quick fix through Editor");
        assert!(java_editor.read_with(cx, |editor, cx| {
            editor
                .text(cx)
                .contains("private static String missingMessage()")
        }));
        let deadline = Instant::now() + Duration::from_secs(60);
        loop {
            cx.run_until_parked();
            let recovered = probe_buffer.read_with(cx, |buffer, _| {
                !buffer
                    .snapshot()
                    .diagnostics_in_range::<_, usize>(0..buffer.len(), false)
                    .any(|entry| entry.diagnostic.severity == lsp::DiagnosticSeverity::ERROR)
            });
            if recovered && diagnostic_updates.get() > invalid_diagnostic_update {
                break;
            }
            assert!(
                Instant::now() < deadline,
                "Editor-confirmed Java quick fix needs fresh error-free diagnostics"
            );
            cx.background_executor
                .timer(Duration::from_millis(100))
                .await;
        }
        let fixed_diagnostic_update = diagnostic_updates.get();
        java_editor.update_in(cx, |editor, window, cx| {
            let end = editor.text(cx).len();
            editor.change_selections(SelectionEffects::no_scroll(), window, cx, |selections| {
                selections.select_ranges([MultiBufferOffset(0)..MultiBufferOffset(end)]);
            });
            editor.insert(original_java, window, cx);
            assert_eq!(editor.text(cx), original_java);
        });
        project
            .update(cx, |project, cx| {
                project.save_buffer(probe_buffer.clone(), cx)
            })
            .await
            .expect("save restored Java Editor source");
        let deadline = Instant::now() + Duration::from_secs(60);
        loop {
            cx.run_until_parked();
            let recovered = probe_buffer.read_with(cx, |buffer, _| {
                !buffer
                    .snapshot()
                    .diagnostics_in_range::<_, usize>(0..buffer.len(), false)
                    .any(|entry| entry.diagnostic.severity == lsp::DiagnosticSeverity::ERROR)
            });
            if recovered && diagnostic_updates.get() > fixed_diagnostic_update {
                break;
            }
            assert!(
                Instant::now() < deadline,
                "restored Java Editor source needs fresh error-free diagnostics"
            );
            cx.background_executor
                .timer(Duration::from_millis(100))
                .await;
        }
        eprintln!(
            "Combined Java Editor completion menu, current diagnostic, confirmed quick fix and restored-source recovery passed"
        );

        let kotlin_project_path = project.read_with(cx, |project, cx| {
            project
                .find_project_path(
                    project_root.join("library/src/main/kotlin/evidence/Greeting.kt"),
                    cx,
                )
                .expect("Kotlin Editor project path")
        });
        let item = workspace
            .update_in(cx, |workspace, window, cx| {
                workspace.open_path(kotlin_project_path, None, true, window, cx)
            })
            .await
            .expect("open Kotlin through Workspace Editor");
        let kotlin_editor = item
            .downcast::<editor::Editor>()
            .expect("Kotlin Editor item");
        let original_kotlin = kotlin_editor.read_with(cx, |editor, cx| {
            assert_eq!(
                editor.buffer().read(cx).as_singleton(),
                Some(kotlin_buffer.clone())
            );
            editor.text(cx)
        });
        let kotlin_server_id = lsp_store.read_with(cx, |store, _| {
            store
                .kotlin_workspace_snapshot(worktree_id)
                .expect("current Kotlin provider")
                .0
                .server_id
        });
        let kotlin_diagnostic_updates = Rc::new(Cell::new(0));
        let _kotlin_diagnostic_subscription = cx.update(|_, cx| {
            cx.subscribe(&kotlin_buffer, {
                let diagnostic_updates = kotlin_diagnostic_updates.clone();
                move |_, event, _| {
                    if matches!(event, BufferEvent::DiagnosticsUpdated) {
                        diagnostic_updates.set(diagnostic_updates.get() + 1);
                    }
                }
            })
        });
        let probe = "\nfun editorWorkflowProbe() = Greeting().message()\n";
        let call_offset =
            original_kotlin.len() + probe.find("message()").expect("Kotlin completion call");
        kotlin_editor.update_in(cx, |editor, window, cx| {
            window.focus(&editor.focus_handle(cx), cx);
            let end = original_kotlin.len();
            editor.change_selections(SelectionEffects::no_scroll(), window, cx, |selections| {
                selections.select_ranges([MultiBufferOffset(end)..MultiBufferOffset(end)]);
            });
            editor.insert(probe, window, cx);
        });
        project
            .update(cx, |project, cx| {
                project.save_buffer(kotlin_buffer.clone(), cx)
            })
            .await
            .expect("save valid Kotlin Editor probe");
        cx.update(|window, cx| window.draw(cx).clear(cx));
        kotlin_editor.update_in(cx, |editor, window, cx| {
            editor.change_selections(SelectionEffects::no_scroll(), window, cx, |selections| {
                selections.select_ranges([
                    MultiBufferOffset(call_offset + 2)..MultiBufferOffset(call_offset + 2)
                ]);
            });
        });
        cx.dispatch_action(actions::ShowCompletions);
        let deadline = Instant::now() + Duration::from_secs(60);
        loop {
            cx.run_until_parked();
            let visible = kotlin_editor.read_with(cx, |editor, _| {
                let menu = editor.context_menu().borrow();
                let Some(CodeContextMenu::Completions(menu)) = menu.as_ref() else { return false; };
                let completions = menu.completions.borrow();
                menu.entries.borrow().iter().filter_map(|entry| entry.as_match())
                    .any(|entry| completions.get(entry.candidate_id)
                        .is_some_and(|completion| completion.label.text.starts_with("message")
                            && matches!(&completion.source, project::CompletionSource::Lsp { server_id, .. } if *server_id == kotlin_server_id)))
            });
            if visible {
                break;
            }
            assert!(
                Instant::now() < deadline,
                "official Kotlin completion did not reach the Editor menu"
            );
            cx.background_executor
                .timer(Duration::from_millis(100))
                .await;
        }
        cx.update(|window, cx| window.draw(cx).clear(cx));
        kotlin_editor.update_in(cx, |editor, window, cx| {
            assert!(editor.context_menu_visible());
            editor.cancel(&actions::Cancel, window, cx);
            let end = editor.text(cx).len();
            editor.change_selections(SelectionEffects::no_scroll(), window, cx, |selections| {
                selections.select_ranges([MultiBufferOffset(end)..MultiBufferOffset(end)]);
            });
            editor.insert(
                "\nfun invalidEditorWorkflowProbe() = missingKotlinWorkflow()\n",
                window,
                cx,
            );
        });
        let error_offset = kotlin_editor.read_with(cx, |editor, cx| {
            editor
                .text(cx)
                .find("missingKotlinWorkflow")
                .expect("Kotlin invalid call")
        });
        let deadline = Instant::now() + Duration::from_secs(60);
        loop {
            cx.run_until_parked();
            let diagnosed = kotlin_buffer.read_with(cx, |buffer, _| {
                buffer
                    .snapshot()
                    .diagnostics_in_range::<_, usize>(error_offset..error_offset + 21, false)
                    .any(|entry| {
                        entry.diagnostic.severity == lsp::DiagnosticSeverity::ERROR
                            && entry.diagnostic.message.contains("missingKotlinWorkflow")
                    })
            });
            if diagnosed {
                break;
            }
            assert!(
                Instant::now() < deadline,
                "Kotlin Editor invalid edit did not receive its current diagnostic"
            );
            cx.background_executor
                .timer(Duration::from_millis(100))
                .await;
        }
        kotlin_editor.update_in(cx, |editor, window, cx| {
            editor.change_selections(SelectionEffects::no_scroll(), window, cx, |selections| {
                selections.select_ranges([
                    MultiBufferOffset(error_offset)..MultiBufferOffset(error_offset)
                ]);
            });
            editor.go_to_diagnostic(&actions::GoToDiagnostic::default(), window, cx);
            assert!(
                editor
                    .active_diagnostic_message()
                    .is_some_and(|message| message.contains("missingKotlinWorkflow"))
            );
        });
        cx.update(|window, cx| window.draw(cx).clear(cx));
        let invalid_kotlin_diagnostic_update = kotlin_diagnostic_updates.get();
        kotlin_editor.update_in(cx, |editor, window, cx| {
            let end = editor.text(cx).len();
            editor.change_selections(SelectionEffects::no_scroll(), window, cx, |selections| {
                selections.select_ranges([MultiBufferOffset(0)..MultiBufferOffset(end)]);
            });
            editor.insert(&original_kotlin, window, cx);
            assert_eq!(editor.text(cx), original_kotlin);
        });
        project
            .update(cx, |project, cx| {
                project.save_buffer(kotlin_buffer.clone(), cx)
            })
            .await
            .expect("save restored Kotlin Editor source");
        let deadline = Instant::now() + Duration::from_secs(60);
        loop {
            cx.run_until_parked();
            let recovered = kotlin_buffer.read_with(cx, |buffer, _| {
                !buffer
                    .snapshot()
                    .diagnostics_in_range::<_, usize>(0..buffer.len(), false)
                    .any(|entry| entry.diagnostic.severity == lsp::DiagnosticSeverity::ERROR)
            });
            if recovered && kotlin_diagnostic_updates.get() > invalid_kotlin_diagnostic_update {
                break;
            }
            assert!(
                Instant::now() < deadline,
                "restored Kotlin Editor source needs fresh error-free diagnostics"
            );
            cx.background_executor
                .timer(Duration::from_millis(100))
                .await;
        }
        eprintln!(
            "Combined Kotlin Editor server completion menu, current diagnostic and restored-source recovery passed"
        );

        let (test_buffer, _handle) = project
            .update(cx, |project, cx| {
                project.open_local_buffer_with_lsp(
                    project_root.join("application/src/test/java/evidence/GreetingTest.java"),
                    cx,
                )
            })
            .await
            .expect("current selected-test source");
        test_buffer.update(cx, |buffer, cx| {
            let original = buffer.text();
            assert!(original.contains(passing_assertion));
            let edited = original.replace(passing_assertion, failing_assertion);
            let end = buffer.len();
            buffer.edit([(0..end, edited)], None, cx);
        });
        project
            .update(cx, |project, cx| {
                project.save_buffer(test_buffer.clone(), cx)
            })
            .await
            .expect("save controlled failing assertion");
    }
    let async_cx = cx.update(|window, cx| window.to_async(cx));
    let tests_panel = TestsPanel::load(workspace.downgrade(), async_cx)
        .await
        .expect("existing Tests panel");
    if let Some(JvmWorkflowDebugHooks::SelectedJavaTest { run, .. }) = debug_hooks.as_ref() {
        workspace.update_in(cx, |workspace, window, cx| {
            workspace.add_panel(tests_panel.clone(), window, cx);
            workspace.focus_panel::<TestsPanel>(window, cx);
        });
        tests_panel.update(cx, |panel, cx| {
            panel.active = true;
            panel.refresh(cx);
        });
        let deadline = Instant::now() + Duration::from_secs(30);
        let id = loop {
            cx.run_until_parked();
            if let Some(id) = tests_panel.read_with(cx, |panel, _| {
                let case = find_node(&panel.projection.snapshot.roots, case_label)?;
                panel.projection.can_run(&case.id).then(|| case.id.clone())
            }) {
                break id;
            }
            assert!(
                Instant::now() < deadline,
                "Tests did not publish the selected runnable Java case"
            );
            cx.background_executor
                .timer(Duration::from_millis(100))
                .await;
        };
        tests_panel.update(cx, |panel, cx| {
            panel.host.expand_all();
            panel.host.select(id);
            cx.notify();
        });
        run(
            JvmWorkflowDebugContext {
                project,
                workspace,
                project_root,
                worktree_id,
            },
            cx,
        )
        .await;
        cx.deactivate_window();
        container.update_in(cx, |_, window, _| window.remove_window());
        return;
    }
    tests_panel.update(cx, |panel, cx| {
        panel.active = true;
        if with_real_providers {
            panel.discover(cx);
        } else {
            panel.refresh(cx);
        }
    });
    cx.run_until_parked();
    if connected || with_real_providers {
        let deadline = std::time::Instant::now() + Duration::from_secs(30);
        loop {
            let ready = tests_panel.read_with(cx, |panel, _| {
                let Some(case) = find_node(&panel.projection.snapshot.roots, case_label) else {
                    return false;
                };
                !with_real_providers
                    || panel
                        .projection
                        .selection(&case.id)
                        .is_some_and(|selection| {
                            selection.node_id == initial_selection.node_id
                                && selection.discovery_generation
                                    != initial_selection.discovery_generation
                                && panel.projection.can_run(&case.id)
                        })
            });
            if ready {
                break;
            }
            assert!(
                std::time::Instant::now() < deadline,
                "Tests did not publish a current runnable Java case"
            );
            cx.background_executor
                .timer(Duration::from_millis(100))
                .await;
            cx.run_until_parked();
        }
    }
    let selection = tests_panel.update_in(cx, |panel, window, cx| {
        let case = find_node(&panel.projection.snapshot.roots, case_label)
            .expect("selected Java case in Tests");
        let id = case.id.clone();
        let selection = panel
            .projection
            .selection(&id)
            .expect("selected Java case")
            .clone();
        assert!(panel.projection.can_run(&id));
        panel.host.expand_all();
        panel.host.select(id);
        assert!(panel.host.selected().is_some());
        panel.run_selected(window, cx);
        if with_real_providers {
            assert!(panel.action_notice.is_none(), "{:?}", panel.action_notice);
        }
        selection
    });
    let structured = project.read_with(cx, |project, _| {
        project.structured_execution_store().clone()
    });
    if should_cancel {
        let started = root.path().join("groovy-test-started");
        let startup_timeout = Duration::from_secs(if real_java_process { 50 } else { 5 });
        // GPUI timers advance the test clock while the child starts on the OS clock.
        let startup_deadline = std::time::Instant::now() + startup_timeout;
        let started_with_current_run = loop {
            cx.run_until_parked();
            if started.exists()
                && structured.read_with(cx, |store, _| {
                    store
                        .state()
                        .provider(&StructuredProviderId(JVM_JUNIT_PROVIDER_ID.to_string()))
                        .and_then(|provider| provider.current_run.as_ref())
                        .is_some_and(|run| {
                            run.phase == project::structured_execution::StructuredRunPhase::Running
                        })
                })
            {
                break true;
            }
            if std::time::Instant::now() >= startup_deadline {
                break false;
            }
            cx.background_executor
                .timer(Duration::from_millis(50))
                .await;
        };
        if !started_with_current_run {
            let state = structured.read_with(cx, |store, _| {
                format!(
                    "{:#?}",
                    store
                        .state()
                        .provider(&StructuredProviderId(JVM_JUNIT_PROVIDER_ID.to_string()))
                )
            });
            let notice = tests_panel.read_with(cx, |panel, _| panel.action_notice.clone());
            let terminal_output = terminal_panel.read_with(cx, |panel, cx| {
                panel.panes().into_iter().find_map(|pane| {
                    pane.read(cx).items().find_map(|item| {
                        item.downcast::<terminal_view::TerminalView>()
                            .map(|view| view.read(cx).terminal().read(cx).get_content())
                    })
                })
            });
            panic!(
                "selected test child did not start with a current Running test run: marker={}, notice={notice:?}, terminal={terminal_output:?}, state={state}",
                started.exists()
            );
        }
        if real_java_process {
            let runtime_version =
                std::fs::read_to_string(root.path().join("groovy-test-java-version"))
                    .expect("selected JUnit runtime version");
            assert!(!runtime_version.trim().is_empty());
            eprintln!("Selected JUnit runtime: {runtime_version}");
        }
        #[cfg(unix)]
        let child_pid = std::fs::read_to_string(root.path().join("groovy-test-pid"))
            .expect("selected wrapper process ID")
            .trim()
            .parse::<u32>()
            .expect("numeric selected wrapper process ID");
        #[cfg(unix)]
        assert!(selected_junit_process_running(connection, build_tool, child_pid).await);
        let report_removed_while_running = use_gradle
            && !report
                .try_exists()
                .expect("inspect the Gradle report while the worker is active");
        #[cfg(target_os = "macos")]
        if use_ssh {
            let mut ancestor = child_pid;
            let mut found_sshd = false;
            for _ in 0..16 {
                let output = util::command::new_command("/bin/ps")
                    .args(["-o", "ppid=,comm=", "-p", &ancestor.to_string()])
                    .output()
                    .await
                    .expect("host process ancestry");
                assert!(
                    output.status.success(),
                    "host ancestor disappeared before restriction"
                );
                let text = String::from_utf8(output.stdout).expect("process ancestry text");
                let mut fields = text.split_whitespace();
                ancestor = fields
                    .next()
                    .expect("parent PID")
                    .parse()
                    .expect("numeric parent PID");
                if fields.any(|field| field.contains("sshd")) {
                    found_sshd = true;
                    break;
                }
                if ancestor <= 1 {
                    break;
                }
            }
            assert!(
                found_sshd,
                "selected JUnit must descend from the loopback SSH daemon"
            );
            eprintln!("SSH selected JUnit PID={child_pid}: host sshd ancestry verified");
        }
        let connection_states = Arc::new(std::sync::Mutex::new(Vec::new()));
        let connection_observation = if outcome == JavaTestOutcome::DisconnectJavaProcess {
            let client = project.read_with(cx, |project, _| {
                project.remote_client().expect("connected test client")
            });
            let observation = cx.update(|_, cx| {
                let connection_states = connection_states.clone();
                cx.observe(&client, move |client, cx| {
                    connection_states
                        .lock()
                        .expect("connection observations")
                        .push(client.read(cx).connection_state());
                })
            });
            client
                .update(cx, |client, cx| client.force_disconnect(cx))
                .await
                .expect("interrupt the actual project host connection");
            Some(observation)
        } else {
            None
        };
        if outcome == JavaTestOutcome::DisconnectJavaProcess {
            let client = project.read_with(cx, |project, _| {
                project.remote_client().expect("connected test client")
            });
            let deadline = std::time::Instant::now() + Duration::from_secs(30);
            while std::time::Instant::now() < deadline {
                cx.run_until_parked();
                let reconnected = {
                    let states = connection_states.lock().expect("connection observations");
                    states.contains(&remote::ConnectionState::Reconnecting)
                        && client.read_with(cx, |client, _| {
                            client.connection_state() == remote::ConnectionState::Connected
                        })
                };
                if reconnected {
                    break;
                }
                cx.background_executor
                    .timer(Duration::from_millis(100))
                    .await;
            }
            assert!(
                connection_states
                    .lock()
                    .expect("connection observations")
                    .contains(&remote::ConnectionState::Reconnecting),
                "the normal remote owner must observe the transport interruption"
            );
            assert_eq!(
                client.read_with(cx, |client, _| client.connection_state()),
                remote::ConnectionState::Connected,
                "the existing remote owner must reconnect"
            );
            let expired = provider
                .update(cx, |provider, cx| {
                    provider.plan_remote_action(
                        &selection.node_id,
                        selection.discovery_generation,
                        None,
                        cx,
                    )
                })
                .await;
            assert!(
                expired.is_err(),
                "reconnection must not revive old discovery"
            );
            eprintln!(
                "Remote reconnect states: {:?}",
                connection_states.lock().expect("connection observations")
            );
        } else if matches!(
            outcome,
            JavaTestOutcome::RestrictTrust | JavaTestOutcome::RestrictJavaProcess
        ) {
            trust.update(cx, |trust, cx| {
                trust.restrict(
                    worktree_store.downgrade(),
                    HashSet::from_iter([PathTrust::Worktree(worktree_id)]),
                    cx,
                );
            });
        } else {
            tests_panel.update_in(cx, |panel, window, cx| {
                assert!(
                    panel
                        .selected()
                        .is_some_and(|selection| selection.run_id.is_some())
                );
                panel.cancel_selected(window, cx);
            });
        }
        drop(connection_observation);
        for _ in 0..100 {
            cx.run_until_parked();
            let stopped_run = structured.read_with(cx, |store, _| {
                store
                    .state()
                    .provider(&StructuredProviderId(JVM_JUNIT_PROVIDER_ID.to_string()))
                    .and_then(|provider| provider.current_run.as_ref())
                    .is_some_and(|run| {
                        run.phase == project::structured_execution::StructuredRunPhase::Cancelled
                            || (outcome == JavaTestOutcome::DisconnectJavaProcess
                                && run.phase.is_terminal())
                    })
            });
            if stopped_run {
                break;
            }
            cx.background_executor
                .timer(Duration::from_millis(50))
                .await;
        }
        if outcome == JavaTestOutcome::DisconnectJavaProcess
            && structured.read_with(cx, |store, _| {
                store
                    .state()
                    .provider(&StructuredProviderId(JVM_JUNIT_PROVIDER_ID.to_string()))
                    .and_then(|provider| provider.current_run.as_ref())
                    .is_some_and(|run| !run.phase.is_terminal())
            })
        {
            let fresh = structured
                .update(cx, |store, cx| {
                    store.refresh_provider(StructuredProviderId(JVM_JUNIT_PROVIDER_ID.into()), cx)
                })
                .await
                .map(|snapshot| (snapshot.status, snapshot.current_run.map(|run| run.phase)));
            panic!("stopped remote test stayed active in Tests; host snapshot: {fresh:?}");
        }
        let stopped_run = structured.read_with(cx, |store, _| {
            store
                .state()
                .provider(&StructuredProviderId(JVM_JUNIT_PROVIDER_ID.to_string()))
                .and_then(|provider| provider.current_run.as_ref())
                .cloned()
                .expect("stopped Java run")
        });
        let task_exited_before_cancellation = !use_docker
            && outcome == JavaTestOutcome::DisconnectJavaProcess
            && stopped_run.phase == project::structured_execution::StructuredRunPhase::Completed;
        if task_exited_before_cancellation {
            assert_eq!(stopped_run.summary.passed, 0);
            assert!(stopped_run.events.is_empty());
            assert_eq!(
                stopped_run.diagnostic.as_deref(),
                Some("Structured run details remain on the project host."),
                "the shared remote snapshot must keep host diagnostics private"
            );
        } else {
            assert_eq!(
                stopped_run.phase,
                project::structured_execution::StructuredRunPhase::Cancelled
            );
            assert_eq!(stopped_run.summary.cancelled, 1);
        }
        let terminal = terminal_panel
            .read_with(cx, |panel, cx| {
                panel.panes().into_iter().find_map(|pane| {
                    pane.read(cx).items().find_map(|item| {
                        item.downcast::<terminal_view::TerminalView>()
                            .map(|view| view.read(cx).terminal().clone())
                    })
                })
            })
            .expect("stopped test terminal");
        for _ in 0..100 {
            cx.run_until_parked();
            let terminated = terminal.read_with(cx, |terminal, _| {
                terminal
                    .task()
                    .and_then(|task| task.structured_task.as_ref())
                    .is_some_and(|handle| {
                        matches!(
                            handle.state(),
                            task::StructuredTaskState::Cancelled {
                                termination_confirmed: true,
                                ..
                            }
                        ) || (task_exited_before_cancellation
                            && matches!(
                                handle.state(),
                                task::StructuredTaskState::Completed { success: false, .. }
                            ))
                    })
            });
            if terminated {
                break;
            }
            cx.background_executor
                .timer(Duration::from_millis(50))
                .await;
        }
        let (task_id, task_state, terminal_output) = terminal.read_with(cx, |terminal, _| {
            let handle = terminal
                .task()
                .and_then(|task| task.structured_task.as_ref())
                .expect("selected Task handle");
            (handle.task_id(), handle.state(), terminal.get_content())
        });
        if task_exited_before_cancellation {
            let task::StructuredTaskState::Completed {
                success: false,
                exit_code,
                ..
            } = task_state
            else {
                panic!("interrupted result must match the failed Task: {task_state:?}");
            };
            assert_ne!(exit_code, Some(0));
            assert!(
                terminal_output.contains("finished with exit code:"),
                "{terminal_output}"
            );
        } else {
            assert!(matches!(
                task_state,
                task::StructuredTaskState::Cancelled {
                    termination_confirmed: true,
                    ..
                }
            ));
            assert!(
                terminal_output.contains("cancelled"),
                "Task {task_id:?}: {terminal_output}"
            );
        }
        if !use_gradle || !real_java_process {
            assert!(terminal_output.contains("Groovy test child started"));
        }
        #[cfg(unix)]
        if connected {
            eprintln!(
                "Remote stopped run={:?}, Task={task_id:?}, PID={child_pid}, state={task_state:?}",
                stopped_run.id
            );
        }
        #[cfg(unix)]
        assert!(
            !selected_junit_process_running(connection, build_tool, child_pid).await,
            "the selected Java process survived cancellation"
        );
        if matches!(
            outcome,
            JavaTestOutcome::RestrictTrust | JavaTestOutcome::RestrictJavaProcess
        ) {
            if !use_ssh {
                assert!(provider.read_with(cx, |provider, _| {
                    provider.selector(&selection.node_id).is_none()
                }));
            }
            trust.update(cx, |trust, cx| {
                trust.trust(
                    &worktree_store,
                    HashSet::from_iter([PathTrust::Worktree(worktree_id)]),
                    cx,
                );
            });
            cx.run_until_parked();
            if use_ssh {
                let result = provider
                    .update(cx, |provider, cx| {
                        provider.plan_remote_action(
                            &selection.node_id,
                            selection.discovery_generation,
                            None,
                            cx,
                        )
                    })
                    .await;
                assert!(
                    result.is_err(),
                    "restored trust must not revive old discovery"
                );
            } else {
                assert!(provider.read_with(cx, |provider, cx| {
                    provider
                        .plan_selected_case(&selection.node_id, selection.discovery_generation, cx)
                        .is_err()
                }));
            }
        }
        std::fs::write(root.path().join("groovy-test-release"), "continue")
            .expect("release cancelled test child");
        cx.background_executor.timer(Duration::from_secs(1)).await;
        cx.run_until_parked();
        assert!(!root.path().join("groovy-test-late").exists());
        match std::fs::read(&report) {
            Ok(bytes) => {
                assert!(
                    !report_removed_while_running,
                    "a late Gradle report appeared"
                );
                assert_eq!(bytes, cached_report);
                assert_eq!(
                    std::fs::metadata(&report)
                        .and_then(|metadata| metadata.modified())
                        .expect("retained report modification time"),
                    cached_report_modified
                );
            }
            Err(error)
                if error.kind() == std::io::ErrorKind::NotFound && (use_gradle || !connected) =>
            {
                if use_gradle && connected {
                    eprintln!(
                        "Gradle removed the old report. Absent while worker ran: {report_removed_while_running}"
                    );
                }
            }
            Err(error) => panic!("could not read the retained JUnit report: {error}"),
        }
        assert!(structured.read_with(cx, |store, _| {
            store
                .state()
                .provider(&StructuredProviderId(JVM_JUNIT_PROVIDER_ID.to_string()))
                .and_then(|provider| provider.last_complete_run.as_ref())
                .is_none_or(|run| {
                    task_exited_before_cancellation
                        && run.id == stopped_run.id
                        && run.summary.passed == 0
                        && run.events.is_empty()
                })
        }));
        let recover_reportless_gradle = use_docker && use_gradle && report_removed_while_running;
        if outcome == JavaTestOutcome::DisconnectJavaProcess || recover_reportless_gradle {
            if use_docker {
                let host_run = structured
                    .update(cx, |store, cx| {
                        store.refresh_provider(
                            StructuredProviderId(JVM_JUNIT_PROVIDER_ID.into()),
                            cx,
                        )
                    })
                    .await
                    .expect("query the reconnected host's test result")
                    .current_run
                    .expect("the host retains the interrupted run");
                assert_eq!(host_run.id, stopped_run.id);
                assert_eq!(
                    host_run.phase,
                    project::structured_execution::StructuredRunPhase::Cancelled
                );
                assert_eq!(host_run.summary.cancelled, 1);
                assert_eq!(host_run.summary.passed, 0);
                eprintln!("The project host confirmed cancelled run {:?}", host_run.id);
            }
            if recover_reportless_gradle {
                assert!(!report.exists(), "Gradle recovery must start without XML");
                let source = util::rel_path::RelPath::from_unix_str(
                    "application/src/test/java/evidence/GreetingTest.java",
                )
                .expect("relative Gradle test source");
                let buffer = project
                    .update(cx, |project, cx| {
                        project.open_buffer((worktree_id, source), cx)
                    })
                    .await
                    .expect("open the host test source");
                buffer.update(cx, |buffer, cx| {
                    let start = buffer
                        .text()
                        .find("messageIsAvailable()")
                        .expect("interrupted test method");
                    buffer.edit(
                        [(start..start + "messageIsAvailable".len(), "renamedTest")],
                        None,
                        cx,
                    );
                });
                project
                    .update(cx, |project, cx| project.save_buffer(buffer.clone(), cx))
                    .await
                    .expect("save the renamed Gradle method");
                let renamed = provider
                    .update(cx, |provider, cx| provider.refresh(cx))
                    .await
                    .expect("refresh after renaming the reportless test");
                assert!(
                    !renamed
                        .nodes
                        .iter()
                        .any(|node| node.id == selection.node_id),
                    "the old method cannot be rediscovered from the interrupted run alone"
                );
                buffer.update(cx, |buffer, cx| {
                    buffer.undo(cx).expect("restore the interrupted method");
                });
                project
                    .update(cx, |project, cx| project.save_buffer(buffer, cx))
                    .await
                    .expect("save the restored Gradle method");
                eprintln!(
                    "Gradle recovery refused the renamed source before the method was restored"
                );
            }
            tests_panel.update(cx, |panel, cx| panel.discover(cx));
            let deadline = std::time::Instant::now() + Duration::from_secs(30);
            while std::time::Instant::now() < deadline {
                cx.run_until_parked();
                let fresh = tests_panel.read_with(cx, |panel, _| {
                    find_node(&panel.projection.snapshot.roots, case_label)
                        .and_then(|case| panel.projection.selection(&case.id))
                        .is_some_and(|fresh| {
                            fresh.discovery_generation != selection.discovery_generation
                        })
                });
                if fresh {
                    break;
                }
                cx.background_executor
                    .timer(Duration::from_millis(100))
                    .await;
            }
            tests_panel.update_in(cx, |panel, window, cx| {
                let case = find_node(&panel.projection.snapshot.roots, case_label)
                    .expect("Java case after fresh remote discovery");
                let fresh = panel
                    .projection
                    .selection(&case.id)
                    .expect("fresh selection");
                assert_ne!(fresh.discovery_generation, selection.discovery_generation);
                assert_eq!(fresh.node_id, selection.node_id);
                let case_id = case.id.clone();
                assert!(panel.projection.can_run(&case_id));
                panel.host.expand_all();
                panel.host.select(case_id);
                panel.run_selected(window, cx);
            });
            let deadline = std::time::Instant::now() + Duration::from_secs(40);
            let recovered = loop {
                cx.run_until_parked();
                let completed = structured.read_with(cx, |store, _| {
                    store
                        .state()
                        .provider(&StructuredProviderId(JVM_JUNIT_PROVIDER_ID.to_string()))
                        .and_then(|provider| provider.last_complete_run.clone())
                        .filter(|run| run.id != stopped_run.id)
                });
                if let Some(completed) = completed {
                    break completed;
                }
                assert!(
                    std::time::Instant::now() < deadline,
                    "fresh remote run did not complete"
                );
                cx.background_executor
                    .timer(Duration::from_millis(100))
                    .await;
            };
            assert_ne!(recovered.id, stopped_run.id);
            assert_eq!(recovered.summary.passed, 1);
            assert_eq!(recovered.events.len(), 1);
            assert_eq!(recovered.events[0].node_id, selection.node_id);
            assert_eq!(recovered.events[0].state, StructuredNodeState::Passed);
            assert!(
                std::fs::metadata(&report)
                    .expect("fresh host JUnit report")
                    .modified()
                    .expect("fresh report modification time")
                    > cached_report_modified
            );
            eprintln!(
                "Remote fresh recovery run={:?}, summary={:?}",
                recovered.id, recovered.summary
            );
        }
        if use_ssh {
            let client = project.read_with(cx, |project, _| {
                project.remote_client().expect("SSH test client")
            });
            let shutdown = client
                .update(cx, |client, cx| {
                    client.shutdown_processes::<rpc::proto::ShutdownRemoteServer>(
                        Some(rpc::proto::ShutdownRemoteServer {}),
                        cx.background_executor().clone(),
                    )
                })
                .expect("connected fixture shutdown");
            shutdown.await;
        }
        return;
    }
    let mut completed = None;
    for _ in 0..160 {
        cx.run_until_parked();
        completed = structured.read_with(cx, |store, _| {
            store
                .state()
                .provider(&StructuredProviderId(JVM_JUNIT_PROVIDER_ID.to_string()))
                .and_then(|provider| provider.last_complete_run.clone())
        });
        if completed.is_some() {
            break;
        }
        cx.background_executor
            .timer(Duration::from_millis(250))
            .await;
    }
    let completed = completed.unwrap_or_else(|| {
        let state = structured.read_with(cx, |store, _| {
            format!(
                "{:#?}",
                store
                    .state()
                    .provider(&StructuredProviderId(JVM_JUNIT_PROVIDER_ID.to_string()))
            )
        });
        let notice = tests_panel.read_with(cx, |panel, _| panel.action_notice.clone());
        let terminal_output = terminal_panel.read_with(cx, |panel, cx| {
            panel.panes().into_iter().find_map(|pane| {
                pane.read(cx).items().find_map(|item| {
                    item.downcast::<terminal_view::TerminalView>()
                        .map(|view| view.read(cx).terminal().read(cx).get_content())
                })
            })
        });
        panic!(
            "real selected Java test did not complete: notice={notice:?}, terminal={terminal_output:?}, state={state}"
        )
    });
    let terminal_output = terminal_panel
        .read_with(cx, |panel, cx| {
            panel.panes().into_iter().find_map(|pane| {
                pane.read(cx).items().find_map(|item| {
                    item.downcast::<terminal_view::TerminalView>()
                        .and_then(|view| {
                            let terminal = view.read(cx).terminal().read(cx);
                            (!with_real_providers
                                || terminal
                                    .task()
                                    .is_some_and(|task| task.structured_task.is_some()))
                            .then(|| terminal.get_content())
                        })
                })
            })
        })
        .expect("selected Java Task terminal");
    if outcome == JavaTestOutcome::MissingMavenCache {
        assert_eq!(
            completed.phase,
            project::structured_execution::StructuredRunPhase::Completed
        );
        assert!(completed.events.is_empty());
        assert_eq!(completed.summary.passed, 0);
        assert!(completed.diagnostic.as_deref().is_some_and(|diagnostic| {
            diagnostic.contains("without a fresh readable JUnit result")
        }));
        assert!(terminal_output.contains("offline"), "{terminal_output}");
        assert!(terminal_output.contains("plugin"), "{terminal_output}");
        assert_eq!(
            std::fs::read_to_string(&report).expect("cached JUnit report"),
            std::fs::read_to_string(fixture.join("reports/TEST-evidence.GreetingTest.xml"))
                .expect("fixture JUnit report")
        );
        return;
    }
    assert_eq!(
        completed.phase,
        project::structured_execution::StructuredRunPhase::Completed
    );
    if should_fail {
        assert_eq!(completed.summary.failed, 1);
    } else {
        assert_eq!(
            completed.summary.passed, 1,
            "{completed:#?}; terminal={terminal_output}"
        );
    }
    assert_eq!(completed.events.len(), 1);
    assert_eq!(completed.events[0].node_id, selection.node_id);
    assert_eq!(
        completed.events[0].state,
        if should_fail {
            StructuredNodeState::Failed
        } else {
            StructuredNodeState::Passed
        }
    );
    let run_count = structured.read_with(cx, |store, _| {
        store
            .state()
            .provider(&StructuredProviderId(JVM_JUNIT_PROVIDER_ID.to_string()))
            .expect("Java provider")
            .completed_runs
            .len()
    });
    // Connected snapshots carry the latest completed run. The history stays on the host.
    assert_eq!(run_count, usize::from(!connected));
    if !use_gradle {
        assert!(terminal_output.contains("Tests run: 1"));
    }
    assert!(terminal_output.contains(if should_fail && use_gradle {
        "BUILD FAILED"
    } else if should_fail {
        "BUILD FAILURE"
    } else if use_gradle {
        "BUILD SUCCESSFUL"
    } else {
        "BUILD SUCCESS"
    }));
    let fresh_report = std::fs::read_to_string(&report).expect("fresh JUnit report");
    assert!(fresh_report.contains("messageIsAvailable"));
    #[cfg(all(test, feature = "jvm-test-actions", target_os = "macos"))]
    if connection == JvmWorkflowConnection::Docker && use_gradle {
        let host = util::command::new_command("docker")
            .args([
                "exec",
                &docker_test_fixture_container(build_tool),
                "hostname",
            ])
            .output()
            .await
            .expect("read Gradle project host name");
        assert!(host.status.success());
        let host = std::str::from_utf8(&host.stdout)
            .expect("UTF-8 Gradle host name")
            .trim();
        assert!(!host.is_empty() && fresh_report.contains(&format!("hostname=\"{host}\"")));
        assert_ne!(fresh_report.as_bytes(), cached_report);
        eprintln!("Selected Gradle case produced a new report on Docker host {host}");
    }
    #[cfg(all(test, feature = "jvm-test-actions", target_os = "macos"))]
    if connection == JvmWorkflowConnection::Docker && !use_gradle {
        assert!(fresh_report.contains(r#"name="os.name" value="Linux""#));
        assert!(fresh_report.contains(r#"name="os.arch" value="aarch64""#));
        assert!(fresh_report.contains(r#"name="user.dir" value="/workspaces/tests/"#));
        eprintln!("Selected Maven case passed in Linux ARM64 with host-produced Surefire XML");
    }
    #[cfg(all(test, feature = "jvm-test-actions", target_os = "macos"))]
    if connection == JvmWorkflowConnection::Docker && outcome == JavaTestOutcome::Pass {
        let report_mtime = std::fs::metadata(&report)
            .and_then(|metadata| metadata.modified())
            .expect("Docker test report time");
        verify_docker_test_authority(&project, worktree_id, &selection, cx).await;
        assert_eq!(
            std::fs::read_to_string(&report).expect("retained report"),
            fresh_report
        );
        assert_eq!(
            std::fs::metadata(&report)
                .and_then(|metadata| metadata.modified())
                .expect("retained report time"),
            report_mtime,
        );
    }
    if should_fail {
        assert!(fresh_report.contains("<failure"));
        let first_run_id = completed.id.clone();
        cx.run_until_parked();
        tests_panel.update_in(cx, |panel, window, cx| {
            assert_eq!(panel.projection.failed.len(), 1);
            panel.rerun_failed(window, cx);
        });
        let mut rerun = None;
        for _ in 0..120 {
            cx.run_until_parked();
            rerun = structured.read_with(cx, |store, _| {
                store
                    .state()
                    .provider(&StructuredProviderId(JVM_JUNIT_PROVIDER_ID.to_string()))
                    .and_then(|provider| provider.last_complete_run.clone())
                    .filter(|run| run.id != first_run_id)
            });
            if rerun.is_some() {
                break;
            }
            cx.background_executor
                .timer(Duration::from_millis(250))
                .await;
        }
        let rerun = rerun.expect("real failed-case rerun completed");
        assert_ne!(rerun.id, first_run_id);
        assert_eq!(rerun.summary.failed, 1);
        assert_eq!(rerun.events[0].node_id, selection.node_id);
        assert_ne!(
            std::fs::read_to_string(&report).expect("fresh failed-case rerun report"),
            fresh_report
        );
        if with_real_providers {
            let (test_buffer, _handle) = project
                .update(cx, |project, cx| {
                    project.open_local_buffer_with_lsp(
                        project_root.join("application/src/test/java/evidence/GreetingTest.java"),
                        cx,
                    )
                })
                .await
                .expect("current Java test source");
            test_buffer.update(cx, |buffer, cx| {
                let original = buffer.text();
                assert!(original.contains(failing_assertion));
                let restored = original.replace(failing_assertion, passing_assertion);
                let end = buffer.len();
                buffer.edit([(0..end, restored)], None, cx);
            });
            project
                .update(cx, |project, cx| {
                    project.save_buffer(test_buffer.clone(), cx)
                })
                .await
                .expect("save repaired Java assertion");
            tests_panel.update(cx, |panel, cx| panel.discover(cx));
            let deadline = Instant::now() + Duration::from_secs(30);
            loop {
                cx.run_until_parked();
                let fresh = tests_panel.read_with(cx, |panel, _| {
                    find_node(&panel.projection.snapshot.roots, case_label)
                        .and_then(|case| panel.projection.selection(&case.id))
                        .is_some_and(|fresh| {
                            fresh.node_id == selection.node_id
                                && fresh.discovery_generation != selection.discovery_generation
                        })
                });
                if fresh {
                    break;
                }
                assert!(
                    Instant::now() < deadline,
                    "repaired source needs fresh stable case discovery"
                );
                cx.background_executor
                    .timer(Duration::from_millis(100))
                    .await;
            }
            tests_panel.update_in(cx, |panel, window, cx| {
                let retained_failure_visible = !panel.projection.failed.is_empty();
                panel.rerun_failed(window, cx);
                assert_eq!(
                    panel.action_notice.as_deref(),
                    Some(if retained_failure_visible {
                        "The selected Java test is no longer a current failed case"
                    } else {
                        "No failed tests are available to rerun"
                    })
                );
                let case = find_node(&panel.projection.snapshot.roots, case_label)
                    .expect("fresh repaired test case");
                let fresh = panel
                    .projection
                    .selection(&case.id)
                    .expect("fresh selection");
                project
                    .read(cx)
                    .jvm_test_provider_store()
                    .expect("Java test provider")
                    .read_with(cx, |provider, cx| {
                        let error = provider
                            .plan_failed_case(
                                &fresh.node_id,
                                fresh.discovery_generation,
                                &rerun.id,
                                cx,
                            )
                            .expect_err("the retained failed result has expired");
                        assert_eq!(
                            error.to_string(),
                            "The selected Java test is no longer a current failed case"
                        );
                    });
                panel.host.expand_all();
                panel.host.select(case.id.clone());
                panel.run_selected(window, cx);
                assert!(panel.action_notice.is_none());
            });
            eprintln!(
                "Combined Tests: rediscovery rejected the retained failed generation; Run Selected uses the repaired current case"
            );
            let deadline = Instant::now() + Duration::from_secs(60);
            let recovered = loop {
                cx.run_until_parked();
                let recovered = structured.read_with(cx, |store, _| {
                    store
                        .state()
                        .provider(&StructuredProviderId(JVM_JUNIT_PROVIDER_ID.to_string()))
                        .filter(|provider| provider.completed_runs.len() == 3)
                        .and_then(|provider| provider.last_complete_run.clone())
                });
                if let Some(recovered) = recovered {
                    break recovered;
                }
                assert!(
                    Instant::now() < deadline,
                    "repaired source selected run did not finish"
                );
                cx.background_executor
                    .timer(Duration::from_millis(100))
                    .await;
            };
            assert_ne!(recovered.id, rerun.id);
            assert_eq!(recovered.summary.passed, 1);
            assert_eq!(recovered.summary.failed, 0);
            assert_eq!(recovered.events.len(), 1);
            assert_eq!(recovered.events[0].node_id, selection.node_id);
            assert_eq!(recovered.events[0].state, StructuredNodeState::Passed);
            let fresh_report = std::fs::read_to_string(&report).expect("repaired JUnit report");
            assert!(
                fresh_report.contains("messageIsAvailable") && !fresh_report.contains("<failure")
            );
            eprintln!(
                "Combined Tests: selected failure, distinct failed rerun and repaired pass share stable case {:?}",
                selection.node_id
            );
        }
    }
    if with_real_providers {
        let active_debug = if let Some(JvmWorkflowDebugHooks::JavaMain { run, .. }) = debug_hooks {
            Some(
                run(
                    JvmWorkflowDebugContext {
                        project: project.clone(),
                        workspace: workspace.clone(),
                        project_root: project_root.clone(),
                        worktree_id,
                    },
                    cx,
                )
                .await,
            )
        } else {
            None
        };

        trust.update(cx, |trust, cx| {
            trust.restrict(
                worktree_store.downgrade(),
                HashSet::from_iter([PathTrust::Worktree(worktree_id)]),
                cx,
            )
        });
        cx.run_until_parked();
        let panel = dependencies_panel.expect("combined Dependencies panel");
        panel.read_with(cx, |panel, _| {
            let (status, rows, navigation) = panel.snapshot_for_test();
            assert!(matches!(
                status,
                language_tools::language_tool_tree::LanguageToolTreeStatus::Restricted(_)
            ));
            assert!(rows.is_empty() && navigation.is_empty());
        });
        let deadline = Instant::now() + Duration::from_secs(30);
        loop {
            let mut stopped = true;
            for (server, pid) in &real_provider_servers {
                let present = util::command::new_command("/bin/kill")
                    .args(["-0", &pid.to_string()])
                    .stderr(util::command::Stdio::null())
                    .status()
                    .await
                    .expect("probe restricted provider")
                    .success();
                stopped &= !present && server.process_id().is_none();
            }
            if let Some(target) = active_debug.as_ref() {
                let present = util::command::new_command("/bin/kill")
                    .args(["-0", &target.process_id.to_string()])
                    .stderr(util::command::Stdio::null())
                    .status()
                    .await
                    .expect("probe restricted Java debuggee")
                    .success();
                stopped &= !present
                    && target
                        .session
                        .read_with(cx, |session, _| session.is_terminated());
            }
            if stopped {
                break;
            }
            assert!(
                Instant::now() < deadline,
                "combined providers or active Java Debug process did not exit after restriction"
            );
            cx.background_executor
                .timer(Duration::from_millis(100))
                .await;
            cx.run_until_parked();
        }
        if let Some(target) = active_debug {
            assert!(project.read_with(cx, |project, cx| {
                project
                    .breakpoint_store()
                    .read(cx)
                    .active_position()
                    .is_none()
            }));
            eprintln!(
                "Combined Java Debug trust restriction terminated the paused session and actual process PID {}",
                target.process_id
            );
        }
        assert_eq!(real_provider_servers.len(), 2);
        for (_, pid) in real_provider_servers {
            eprintln!("Combined Tests provider PID {pid} stopped after restriction");
        }
        cx.deactivate_window();
        container.update_in(cx, |_, window, _| window.remove_window());
    }
}

pub(super) fn find_node<'a>(
    nodes: &'a [LanguageToolNode],
    label: &str,
) -> Option<&'a LanguageToolNode> {
    for node in nodes {
        if node.label == label {
            return Some(node);
        }
        if let Some(found) = find_node(&node.children, label) {
            return Some(found);
        }
    }
    None
}
