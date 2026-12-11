use gh_workflow::{
    Concurrency, Expression, Job, Level, Permissions, Run, Step, Strategy, Use, Workflow,
};
use indoc::formatdoc;
use serde_json::{Value, json};

use crate::tasks::workflows::{
    run_bundling::upload_artifact,
    runners,
    steps::{
        self, CommonPermissionSets, DownloadArtifactStep, IfNoFilesFound, NamedJob, dependant_job,
        named,
    },
    vars::{self, JobOutput, StepOutput, assets},
};

const CURRENT_ACTION_RUN_URL: &str =
    "${{ github.server_url }}/${{ github.repository }}/actions/runs/${{ github.run_id }}";

pub(crate) fn release_copper() -> Workflow {
    release_pipeline("release_copper", false)
}

pub(crate) fn release_groovy() -> Workflow {
    release_pipeline("release_groovy", true).add_env(("ZED_PRODUCT_GROOVY_RELEASE_PACKAGE", "1"))
}

fn release_pipeline(name: &str, groovy: bool) -> Workflow {
    let (prepare, prepared) = prepare_release(groovy);
    let create_tag = create_release_tag(&prepare, &prepared, groovy);
    let mut preflight = signing_preflight(&prepare, &create_tag, &prepared);
    preflight.job = preflight.job.cond(Expression::new(
        "!cancelled() && needs.prepare_release.result == 'success' && needs.prepare_release.outputs.already_published != 'true' && (needs.create_release_tag.result == 'success' || (needs.prepare_release.outputs.qualification_only == 'true' && needs.create_release_tag.result == 'skipped'))",
    ));
    let licenses = release_licenses(&prepare, &prepared);
    let applications = application_builds(&prepare, &prepared, &licenses, groovy);
    let remote_servers = remote_server_builds(&prepare, &prepared);
    let packages = product_builds(
        &prepare,
        &prepared,
        &licenses,
        &applications,
        &remote_servers,
        groovy,
    );
    let upload = upload_release(&prepare, &prepared, &packages, groovy);
    // Base tags and explicit rc.1 tags can resolve to the same release.
    let concurrency = format!(
        "{name}-${{{{ inputs.qualification_version || inputs.release_type == 'stable' && inputs.tag || 'prerelease' }}}}"
    );
    named::workflow()
        .name(name)
        .concurrency(Concurrency::new(Expression::new(concurrency)).cancel_in_progress(false))
        .with_minimal_permissions()
        .add_env(("CARGO_TERM_COLOR", "always"))
        .add_env(("RUST_BACKTRACE", "1"))
        .add_job(prepare.name, prepare.job)
        .add_job(create_tag.name, create_tag.job)
        .add_job(preflight.name, preflight.job)
        .add_job(licenses.name, licenses.job)
        .add_job(applications.name, applications.job)
        .add_job(remote_servers.name, remote_servers.job)
        .add_job(packages.name, packages.job)
        .add_job(upload.name, upload.job)
}

pub(crate) fn release_copper_yaml(workflow: &Workflow) -> anyhow::Result<String> {
    release_yaml(workflow, "Copper", "copper-v")
}

pub(crate) fn release_groovy_yaml(workflow: &Workflow) -> anyhow::Result<String> {
    release_yaml(workflow, "Groovy", "groovy-v")
}

fn release_yaml(workflow: &Workflow, product: &str, prefix: &str) -> anyhow::Result<String> {
    // gh-workflow does not serialize dispatch choices.
    let mut workflow = serde_yaml::to_value(workflow)?;
    workflow["name"] = serde_yaml::Value::from(format!("Release {product}"));
    workflow["on"] = serde_yaml::from_str(&formatdoc! {"
        workflow_dispatch:
          inputs:
            tag:
              description: {product} tag (for example, {prefix}0.1.2-rc.1 or {prefix}0.1.2)
              required: false
              type: string
            release_type:
              description: Release type
              required: true
              type: choice
              default: prerelease
              options:
                - prerelease
                - stable
            include_unsigned_downloads:
              description: Include unsigned Windows and Linux downloads
              type: boolean
              default: false
            qualification_version:
              description: Version for tagless qualification (for example, 0.1.2-rc.1 or 0.1.2)
              type: string
    "})?;
    Ok(serde_yaml::to_string(&workflow)?)
}

fn setup_signing_python() -> Step<Use> {
    named::uses(
        "actions",
        "setup-python",
        "a26af69be951a213d495a4c3e4e4022e16d87065",
    )
    .add_with(("python-version", "3.12"))
}

fn signing_preflight(
    prepare: &NamedJob,
    create_tag: &NamedJob,
    prepared: &PreparedRelease,
) -> NamedJob {
    let mut job = Job::default()
        .needs([prepare.name.clone(), create_tag.name.clone()])
        .runs_on("ubuntu-22.04")
        .timeout_minutes(5u32)
        .permissions(Permissions::default().contents(Level::Read))
        .add_step(steps::checkout_repo().with_ref(prepared.commit_sha.to_string()));
    for (platform, names) in [
        (
            "macos",
            &[
                "MACOS_SIGNING_IDENTITY",
                "MACOS_CERTIFICATE",
                "MACOS_CERTIFICATE_PASSWORD",
                "APPLE_NOTARIZATION_KEY",
                "APPLE_NOTARIZATION_KEY_ID",
                "APPLE_NOTARIZATION_ISSUER_ID",
            ][..],
        ),
        (
            "windows",
            &[
                "AZURE_TENANT_ID",
                "AZURE_CLIENT_ID",
                "AZURE_CLIENT_SECRET",
                "ACCOUNT_NAME",
                "CERT_PROFILE_NAME",
                "ENDPOINT",
                "WINDOWS_SIGNING_PUBLISHER",
                "FILE_DIGEST",
                "TIMESTAMP_DIGEST",
                "TIMESTAMP_SERVER",
            ][..],
        ),
        (
            "linux",
            &[
                "LINUX_SIGNING_KEY",
                "LINUX_SIGNING_KEY_PASSWORD",
                "LINUX_SIGNING_KEY_FINGERPRINT",
            ][..],
        ),
    ] {
        let mut step = named::bash(format!(
            "python3 script/check-signing-environment --platform {platform} --policy required"
        ));
        step = step.if_condition(Expression::new(format!(
            "contains(needs.prepare_release.outputs.signed_platforms, '\"{platform}\"')"
        )));
        for name in names {
            step = step.add_env((*name, format!("${{{{ secrets.{name} }}}}")));
        }
        job = job.add_step(step);
    }
    named::job(job)
}

struct PreparedRelease {
    commit_sha: JobOutput,
    version: JobOutput,
    tag: JobOutput,
    product: JobOutput,
    matrix: JobOutput,
    controller_sha: JobOutput,
}

fn prepare_release(groovy: bool) -> (NamedJob, PreparedRelease) {
    let (product_id, product_slug) = if groovy {
        ("jvm", "groovy")
    } else {
        ("rust", "copper")
    };
    let resolve = named::bash(formatdoc! {r#"
            if [[ -n "$RELEASE_TAG" && -z "$QUALIFICATION_VERSION" ]]; then
                options=(--tag "$RELEASE_TAG" --release-type "$PUBLISH_RELEASE_TYPE")
                if [[ "$INCLUDE_UNSIGNED_DOWNLOADS" == true ]]; then
                    options+=(--include-unsigned-downloads)
                fi
                python3 script/product_release.py plan-{product_slug}-release "${{options[@]}}"
            elif [[ -z "$RELEASE_TAG" && -n "$QUALIFICATION_VERSION" ]]; then
                if [[ "$INCLUDE_UNSIGNED_DOWNLOADS" == true ]]; then
                    echo "Leave Include unsigned Windows and Linux downloads unchecked for qualification" >&2
                    exit 1
                fi
                python3 script/product_release.py qualify --product {product_id} --version "$QUALIFICATION_VERSION" --commit "$GITHUB_SHA" --release-type "$PUBLISH_RELEASE_TYPE"
            else
                echo "Supply exactly one of tag or qualification_version" >&2
                exit 1
            fi
        "#})
    .id("resolve-release")
    .add_env(("RELEASE_TAG", "${{ inputs.tag }}"))
    .add_env(("QUALIFICATION_VERSION", "${{ inputs.qualification_version }}"))
    .add_env(("PUBLISH_RELEASE_TYPE", "${{ inputs.release_type || 'invalid' }}"))
    .add_env(("INCLUDE_UNSIGNED_DOWNLOADS", "${{ inputs.include_unsigned_downloads }}"))
    .add_env(("GH_TOKEN", vars::GITHUB_TOKEN));
    let qualification_only = StepOutput::new_unchecked(&resolve, "qualification_only");
    let commit_sha = StepOutput::new_unchecked(&resolve, "commit_sha");
    let version = StepOutput::new_unchecked(&resolve, "version");
    let tag = StepOutput::new_unchecked(&resolve, "tag");
    let product = StepOutput::new_unchecked(&resolve, "product_id");
    let channel = StepOutput::new_unchecked(&resolve, "channel");
    let matrix = StepOutput::new_unchecked(&resolve, "matrix");
    let preparation_scope = StepOutput::new_unchecked(&resolve, "preparation_scope");
    let controller_sha = StepOutput::new_unchecked(&resolve, "controller_sha");
    let signed_platforms = StepOutput::new_unchecked(&resolve, "signed_platforms");
    let already_published = StepOutput::new_unchecked(&resolve, "already_published");
    let job = Job::default()
        .runs_on(runners::MADE_RELEASE_LINUX_ARM64)
        .timeout_minutes(20u32)
        .permissions(
            Permissions::default()
                .contents(Level::Read)
                .actions(Level::Read),
        )
        .add_step(
            Step::<Use>::from(
                steps::checkout_repo()
                    .with_ref("${{ github.sha }}")
                    .with_full_history()
                    .with_fetch_tags(),
            )
            .add_with(("persist-credentials", false)),
        )
        .add_step(setup_signing_python())
        .add_step(named::bash(
            "CARGO_BUILD_JOBS=2 cargo build -p xtask --locked",
        ))
        .add_step(resolve)
        .add_step(
            generate_release_bundle_plans()
                .if_condition(Expression::new(
                    "steps.resolve-release.outputs.already_published != 'true'",
                ))
                .add_env(("COMMIT_SHA", commit_sha.to_string()))
                .add_env(("RELEASE_VERSION", version.to_string()))
                .add_env(("ZED_RELEASE_CHANNEL", channel.to_string())),
        )
        .add_step(
            Step::<Use>::from(
                steps::upload_artifact("release-bundle-plans", "release-bundle-plans")
                    .if_no_files_found(IfNoFilesFound::Error),
            )
            .if_condition(Expression::new(
                "steps.resolve-release.outputs.already_published != 'true'",
            )),
        );
    let outputs = indexmap::IndexMap::from([
        (commit_sha.name.to_owned(), commit_sha.to_string()),
        (version.name.to_owned(), version.to_string()),
        (tag.name.to_owned(), tag.to_string()),
        (product.name.to_owned(), product.to_string()),
        (channel.name.to_owned(), channel.to_string()),
        (matrix.name.to_owned(), matrix.to_string()),
        (
            preparation_scope.name.to_owned(),
            preparation_scope.to_string(),
        ),
        (controller_sha.name.to_owned(), controller_sha.to_string()),
        (
            signed_platforms.name.to_owned(),
            signed_platforms.to_string(),
        ),
        (
            already_published.name.to_owned(),
            already_published.to_string(),
        ),
        (
            qualification_only.name.to_owned(),
            qualification_only.to_string(),
        ),
    ]);
    let job = job.outputs(outputs);
    let job = named::job(job);
    let prepared = PreparedRelease {
        commit_sha: commit_sha.as_job_output(&job),
        version: version.as_job_output(&job),
        tag: tag.as_job_output(&job),
        product: product.as_job_output(&job),
        matrix: matrix.as_job_output(&job),
        controller_sha: controller_sha.as_job_output(&job),
    };
    (job, prepared)
}

fn verified_release_step(command: &str, prepared: &PreparedRelease, groovy: bool) -> Step<Run> {
    let step = named::bash(command)
        .add_env(("GH_TOKEN", vars::GITHUB_TOKEN))
        .add_env(("EXPECTED_COMMIT", prepared.commit_sha.to_string()))
        .add_env(("EXPECTED_PRODUCT", prepared.product.to_string()))
        .add_env(("EXPECTED_TAG", prepared.tag.to_string()))
        .add_env((
            "EXPECTED_SCOPE",
            "${{ needs.prepare_release.outputs.preparation_scope }}",
        ))
        .add_env((
            "EXPECTED_RELEASE_TYPE",
            "${{ inputs.release_type || 'invalid' }}",
        ))
        .add_env((
            "EXPECTED_UNSIGNED_DOWNLOADS",
            "${{ inputs.include_unsigned_downloads }}",
        ));
    if groovy {
        step.add_env(("EXPECTED_RELEASE_PRODUCT", "jvm"))
    } else {
        step
    }
}

fn create_release_tag(prepare: &NamedJob, prepared: &PreparedRelease, groovy: bool) -> NamedJob {
    let command = if groovy {
        "python3 script/product_release.py create-groovy-tag"
    } else {
        "python3 script/product_release.py create-copper-tag"
    };
    named::job(
        Job::default()
            .needs([prepare.name.clone()])
            .cond(Expression::new("needs.prepare_release.outputs.qualification_only == 'false' && needs.prepare_release.outputs.already_published != 'true'"))
            .runs_on(runners::MADE_RELEASE_LINUX_ARM64)
            .timeout_minutes(5u32)
            .permissions(
                Permissions::default()
                    .contents(Level::Write)
                    .actions(Level::Read),
            )
            .add_step(
                Step::<Use>::from(
                    steps::checkout_repo().with_ref(prepared.controller_sha.to_string()),
                )
                .add_with(("persist-credentials", false)),
            )
            .add_step(setup_signing_python())
            .add_step(
                steps::download_artifact()
                    .artifact_name("release-bundle-plans")
                    .path("release-bundle-plans"),
            )
            .add_step(verified_release_step(command, prepared, groovy)),
    )
}

pub(crate) fn product_matrix(product: &crate::product_manifest::Product) -> Vec<Value> {
    let mut include = Vec::new();
    let application_features = product.cargo_features.join(",");
    let remote_features = product.remote_server_features.join(",");
    for target in &product.targets {
        let row = match target.as_str() {
            "linux-x86_64" => json!({
                "product": product.id,
                "display_name": product.display_name,
                "executable_name": product.executable_name,
                "bundle_identifier": product.bundle_identifier,
                "url_scheme": product.url_scheme,
                "icon_set": product.icon_set,
                "data_namespace": product.data_namespace,
                "update_namespace": product.update_namespace,
                "windows_installer_id": product.windows_installer_id,
                "platform": "linux",
                "runner": runners::MADE_RELEASE_LINUX_X64.label,
                "runner_os": runners::MADE_RELEASE_LINUX_X64.os,
                "runner_arch": runners::MADE_RELEASE_LINUX_X64.arch,
                "hosted_runner": "ubuntu-22.04",
                "target": "x86_64-unknown-linux-gnu",
                "remote_target": "x86_64-unknown-linux-musl",
                "application_features": application_features,
                "remote_features": remote_features,
                "application_artifact": format!("{}-application-linux-x86_64", product.id),
                "remote_artifact": format!("{}-remote-server-linux-x86_64", product.id),
                "plan_file": format!("{}-linux-x86_64.json", product.id),
                "artifact": format!("{}-linux-x86_64", product.id),
                "artifact_suffix": "linux-x86_64.tar.gz",
                "artifact_path": format!("target/products/{}/release/{}-*-linux-x86_64.tar.gz*", product.id, product.id),
            }),
            "macos-aarch64" => json!({
                "product": product.id,
                "display_name": product.display_name,
                "executable_name": product.executable_name,
                "bundle_identifier": product.bundle_identifier,
                "url_scheme": product.url_scheme,
                "icon_set": product.icon_set,
                "data_namespace": product.data_namespace,
                "update_namespace": product.update_namespace,
                "windows_installer_id": product.windows_installer_id,
                "platform": "macos",
                "runner": runners::MADE_RELEASE_MACOS_ARM64.label,
                "runner_os": runners::MADE_RELEASE_MACOS_ARM64.os,
                "runner_arch": runners::MADE_RELEASE_MACOS_ARM64.arch,
                "hosted_runner": "macos-15",
                "target": "aarch64-apple-darwin",
                "remote_target": "aarch64-apple-darwin",
                "application_features": application_features,
                "remote_features": remote_features,
                "application_artifact": format!("{}-application-macos-aarch64", product.id),
                "remote_artifact": format!("{}-remote-server-macos-aarch64", product.id),
                "plan_file": format!("{}-macos-aarch64.json", product.id),
                "artifact": format!("{}-macos-aarch64", product.id),
                "artifact_suffix": "macos-aarch64.dmg",
                "artifact_path": format!("target/products/{}/release/{}-*-macos-aarch64.dmg", product.id, product.id),
            }),
            "windows-x86_64" => json!({
                "product": product.id,
                "display_name": product.display_name,
                "executable_name": product.executable_name,
                "bundle_identifier": product.bundle_identifier,
                "url_scheme": product.url_scheme,
                "icon_set": product.icon_set,
                "data_namespace": product.data_namespace,
                "update_namespace": product.update_namespace,
                "windows_installer_id": product.windows_installer_id,
                "platform": "windows",
                "runner": runners::MADE_RELEASE_WINDOWS_X64.label,
                "runner_os": runners::MADE_RELEASE_WINDOWS_X64.os,
                "runner_arch": runners::MADE_RELEASE_WINDOWS_X64.arch,
                "hosted_runner": "windows-2022",
                "target": "x86_64-pc-windows-msvc",
                "remote_target": "x86_64-pc-windows-msvc",
                "application_features": application_features,
                "remote_features": remote_features,
                "application_artifact": format!("{}-application-windows-x86_64", product.id),
                "remote_artifact": format!("{}-remote-server-windows-x86_64", product.id),
                "plan_file": format!("{}-windows-x86_64.json", product.id),
                "artifact": format!("{}-windows-x86_64", product.id),
                "artifact_suffix": "windows-x86_64.exe",
                "artifact_path": format!("target/products/{}/release/{}-*-windows-x86_64.exe", product.id, product.id),
            }),
            unsupported => {
                panic!("validated catalog contains unsupported target {unsupported}")
            }
        };
        include.push(row);
    }
    include
}

fn generate_release_bundle_plans() -> Step<Run> {
    named::bash("python3 script/product_release.py bundle-plans")
}

fn release_cache_environment(job: Job) -> Job {
    job.add_env(("SCCACHE_GHA_ENABLED", "on"))
        .add_env(("SCCACHE_IDLE_TIMEOUT", "0"))
        .add_env(("RUSTC_WRAPPER", "sccache"))
}

fn release_bundle_environment(job: Job) -> Job {
    job.add_env(("CARGO_TARGET_DIR", "target/products/${{ matrix.product }}"))
        .add_env(("ZED_PRODUCT_ID", "${{ matrix.product }}"))
        .add_env(("ZED_PRODUCT_ARTIFACT_NAME", "${{ matrix.artifact_name }}"))
        .add_env(("ZED_PRODUCT_DISPLAY_NAME", "${{ matrix.display_name }}"))
        .add_env(("ZED_PRODUCT_EXECUTABLE", "${{ matrix.executable_name }}"))
        .add_env(("ZED_PRODUCT_BUNDLE_ID", "${{ matrix.bundle_identifier }}"))
        .add_env(("ZED_PRODUCT_URL_SCHEME", "${{ matrix.url_scheme }}"))
        .add_env((
            "ZED_PRODUCT_ICON_SET",
            "${{ github.workspace }}/${{ matrix.icon_set }}",
        ))
        .add_env(("ZED_PRODUCT_DATA_NAMESPACE", "${{ matrix.data_namespace }}"))
        .add_env((
            "ZED_PRODUCT_UPDATE_NAMESPACE",
            "${{ matrix.update_namespace }}",
        ))
        .add_env((
            "ZED_PRODUCT_WINDOWS_INSTALLER_ID",
            "${{ matrix.windows_installer_id }}",
        ))
        .add_env((
            "ZED_PRODUCT_APP_FEATURES",
            "${{ matrix.application_features }}",
        ))
        .add_env((
            "ZED_PRODUCT_REMOTE_FEATURES",
            "${{ matrix.remote_features }}",
        ))
        .add_env(("RELEASE_TAG", "${{ needs.prepare_release.outputs.tag }}"))
        .add_env((
            "RELEASE_PREPARATION_SCOPE",
            "${{ needs.prepare_release.outputs.preparation_scope }}",
        ))
        .add_env((
            "ZED_RELEASE_CHANNEL",
            "${{ needs.prepare_release.outputs.channel }}",
        ))
}

fn cache_macos_cargo_bundle() -> Step<Use> {
    named::uses(
        "actions",
        "cache",
        "0057852bfaa89a56745cba8c7296529d2fc39830", // v4.3.0
    )
    .add_with(("path", "~/.cargo/bin/cargo-bundle"))
    .add_with((
        "key",
        "release-tool-v1-cargo-bundle-0.11.0-${{ runner.os }}-${{ runner.arch }}",
    ))
}

fn configure_release_cache_namespace(target: &str) -> Step<Run> {
    named::bash(indoc::indoc! {r#"
        TOOLCHAIN_HASH="$(git hash-object rust-toolchain.toml)"
        echo "SCCACHE_GHA_VERSION=release-v2-${RUNNER_OS}-${CACHE_TARGET}-${TOOLCHAIN_HASH}" >> "$GITHUB_ENV"
    "#})
    .add_env(("CACHE_TARGET", target))
}

fn release_licenses(prepare: &NamedJob, prepared: &PreparedRelease) -> NamedJob {
    let stage = named::bash(indoc::indoc! {r#"
        sha256_file() {
            sha256sum "$1" | awk '{print $1}'
        }
        test "$(git rev-parse HEAD)" = "$COMMIT_SHA"
        git diff --quiet "$COMMIT_SHA" -- Cargo.lock
        script/generate-licenses
        mkdir -p release-licenses
        cp assets/licenses.md release-licenses/licenses.md
        CARGO_LOCK_BLOB="$(git rev-parse "${COMMIT_SHA}:Cargo.lock")"
        LICENSES_HASH="$(sha256_file release-licenses/licenses.md)"
        jq -n \
            --arg commit_sha "$COMMIT_SHA" \
            --arg cargo_lock_blob "$CARGO_LOCK_BLOB" \
            --arg licenses_hash "$LICENSES_HASH" \
            '{commit_sha: $commit_sha, cargo_lock_blob: $cargo_lock_blob, licenses_hash: $licenses_hash}' \
            > release-licenses/metadata.json
    "#})
    .add_env(("COMMIT_SHA", prepared.commit_sha.to_string()));

    named::job(
        Job::default()
            .needs([prepare.name.clone(), "signing_preflight".to_owned()])
            .runs_on(runners::MADE_RELEASE_LINUX_ARM64)
            .timeout_minutes(20u32)
            .permissions(Permissions::default().contents(Level::Read))
            .add_step(steps::checkout_repo().with_ref(prepared.commit_sha.to_string()))
            .add_step(steps::install_cargo_about())
            .add_step(stage)
            .add_step(
                steps::upload_artifact("release-licenses", "release-licenses")
                    .if_no_files_found(IfNoFilesFound::Error),
            ),
    )
}

fn verify_release_licenses() -> Step<Run> {
    named::bash(indoc::indoc! {r#"
        sha256_file() {
            if [[ "$RUNNER_OS" == "macOS" ]]; then
                shasum -a 256 "$1" | awk '{print $1}'
            else
                sha256sum "$1" | awk '{print $1}'
            fi
        }
        test -s release-licenses/licenses.md
        test -s release-licenses/metadata.json
        test "$(git rev-parse HEAD)" = "$COMMIT_SHA"
        git diff --quiet "$COMMIT_SHA" -- Cargo.lock
        CARGO_LOCK_BLOB="$(git rev-parse "${COMMIT_SHA}:Cargo.lock")"
        LICENSES_HASH="$(sha256_file release-licenses/licenses.md)"
        jq -e \
            --arg commit_sha "$COMMIT_SHA" \
            --arg cargo_lock_blob "$CARGO_LOCK_BLOB" \
            --arg licenses_hash "$LICENSES_HASH" \
            '.commit_sha == $commit_sha and .cargo_lock_blob == $cargo_lock_blob and .licenses_hash == $licenses_hash' \
            release-licenses/metadata.json >/dev/null
        cp release-licenses/licenses.md assets/licenses.md
    "#})
    .add_env(("COMMIT_SHA", "${{ needs.prepare_release.outputs.commit_sha }}"))
}

fn application_builds(
    prepare: &NamedJob,
    prepared: &PreparedRelease,
    licenses: &NamedJob,
    groovy: bool,
) -> NamedJob {
    let windows_updater_checks = named::pwsh(indoc::indoc! {r#"
        cargo test -p auto_update_helper --locked
        if ($LASTEXITCODE -ne 0) { throw "Windows updater tests failed" }
        bash ./script/clippy --no-all-features -p auto_update_helper
        if ($LASTEXITCODE -ne 0) { throw "Windows updater Clippy failed" }
    "#})
    .if_condition(Expression::new("matrix.platform == 'windows'"));
    let windows_updater_checks = if groovy {
        windows_updater_checks.add_env(("ZED_PRODUCT_ID", "rust"))
    } else {
        windows_updater_checks
    };
    let job = Job::default()
        .needs([prepare.name.clone(), licenses.name.clone()])
        .runs_on(runners::MADE_MATRIX_RUNNER)
        // A cold ARM64 application build took 178 minutes before artifact upload.
        .timeout_minutes(360u32)
        .permissions(Permissions::default().contents(Level::Read))
        .add_env(("RELEASE_VERSION", prepared.version.to_string()))
        .strategy(
            Strategy::default()
                .fail_fast(false)
                .matrix(format!("${{{{ fromJSON({}) }}}}", prepared.matrix.to_string().trim_start_matches("${{ ").trim_end_matches(" }}"))),
        )
        .add_step(steps::checkout_repo().with_ref(prepared.commit_sha.to_string()))
        .add_step(
            steps::report_linux_workspace_space()
                .if_condition(Expression::new("matrix.platform == 'linux'")),
        )
        .add_step(
            steps::download_artifact()
                .artifact_name("release-licenses")
                .path("release-licenses"),
        )
        .add_step(verify_release_licenses())
        .add_step(configure_release_cache_namespace("${{ matrix.target }}"))
        .add_step(steps::setup_release_sccache())
        .add_step(
            steps::enable_windows_long_paths()
                .if_condition(Expression::new("matrix.platform == 'windows'")),
        )
        .add_step(
            steps::download_wasi_sdk()
                .if_condition(Expression::new("matrix.platform == 'linux'")),
        )
        .add_step(
            named::bash(indoc::indoc! {r#"
                export ZED_BUNDLE_PHASE=application
                script/bundle-linux
            "#})
                .if_condition(Expression::new("matrix.platform == 'linux'"))
                .add_env(("ARTIFACT_SUFFIX", "${{ matrix.artifact_suffix }}"))
                .add_env(("ZED_PREGENERATED_LICENSES", "1"))
                // Linux packaging strips debug info from these binaries.
                .add_env(("CARGO_PROFILE_RELEASE_DEBUG", "0"))
                .add_env(("CC", "clang"))
                .add_env(("CXX", "clang++")),
        )
        .add_step(
            named::bash(indoc::indoc! {r#"
                export ZED_BUNDLE_PHASE=application
                script/bundle-mac "$TARGET"
            "#})
                .if_condition(Expression::new("matrix.platform == 'macos'"))
                .add_env(("ARTIFACT_SUFFIX", "${{ matrix.artifact_suffix }}"))
                .add_env(("TARGET", "${{ matrix.target }}"))
                .add_env(("ZED_PREGENERATED_LICENSES", "1")),
        )
        .add_step(windows_updater_checks)
        .add_step(
            named::pwsh(indoc::indoc! {r#"
                $env:ZED_BUNDLE_PHASE = "application"
                script/bundle-windows.ps1 -Architecture x86_64
            "#})
                .if_condition(Expression::new("matrix.platform == 'windows'"))
                .add_env(("ARTIFACT_SUFFIX", "${{ matrix.artifact_suffix }}"))
                .add_env(("ZED_PREGENERATED_LICENSES", "1")),
        )
        .add_step(
            named::bash(indoc::indoc! {r#"
                SOURCE="target/products/${PRODUCT_ID}/${TARGET}/release"
                mkdir -p release-application
                cp "$SOURCE/zed" "$SOURCE/cli" release-application/
                if [[ "$TARGET" == *-apple-darwin && "$PRODUCT_ID" == rust ]] ||
                   [[ "$TARGET" == *-linux-* && ",${FEATURES}," == *,rust-tools,* ]]; then
                    cp "$SOURCE/native-cargo-runtime-observer" release-application/
                fi
                jq -n --arg commit_sha "$COMMIT_SHA" --arg target "$TARGET" --arg features "$FEATURES" \
                    '{commit_sha: $commit_sha, target: $target, features: $features, version: env.RELEASE_VERSION, product_id: env.ZED_PRODUCT_ID, channel: env.ZED_RELEASE_CHANNEL}' > release-application/metadata.json
            "#})
            .if_condition(Expression::new("matrix.platform != 'windows'"))
            .add_env(("PRODUCT_ID", "${{ matrix.product }}"))
            .add_env(("TARGET", "${{ matrix.target }}"))
            .add_env(("FEATURES", "${{ matrix.application_features }}"))
            .add_env(("COMMIT_SHA", prepared.commit_sha.to_string())),
        )
        .add_step(
            named::pwsh(indoc::indoc! {r#"
                $source = "target/products/$env:PRODUCT_ID/$env:TARGET/release"
                New-Item -ItemType Directory -Path release-application -Force | Out-Null
                Copy-Item "$source/zed.exe", "$source/cli.exe", "$source/auto_update_helper.exe", "$source/zed.pdb", "$source/cli.pdb", "$source/auto_update_helper.pdb" -Destination release-application
                @{
                    commit_sha = $env:COMMIT_SHA
                    target = $env:TARGET
                    features = $env:FEATURES
                    version = $env:RELEASE_VERSION
                    product_id = $env:ZED_PRODUCT_ID
                    channel = $env:ZED_RELEASE_CHANNEL
                } | ConvertTo-Json | Set-Content release-application/metadata.json
            "#})
            .if_condition(Expression::new("matrix.platform == 'windows'"))
            .add_env(("PRODUCT_ID", "${{ matrix.product }}"))
            .add_env(("TARGET", "${{ matrix.target }}"))
            .add_env(("FEATURES", "${{ matrix.application_features }}"))
            .add_env(("COMMIT_SHA", prepared.commit_sha.to_string())),
        )
        .add_step(
            steps::upload_artifact("${{ matrix.application_artifact }}", "release-application")
                .if_no_files_found(IfNoFilesFound::Error),
        )
        .add_step(
            steps::finalize_release_sccache(runners::Platform::Linux)
                .if_condition(Expression::new("always() && matrix.platform != 'windows'")),
        )
        .add_step(
            steps::finalize_release_sccache(runners::Platform::Windows)
                .if_condition(Expression::new("always() && matrix.platform == 'windows'")),
        );
    named::job(release_bundle_environment(release_cache_environment(job)))
}

fn remote_server_builds(prepare: &NamedJob, prepared: &PreparedRelease) -> NamedJob {
    let job = Job::default()
        .needs([prepare.name.clone(), "signing_preflight".to_owned()])
        .runs_on(runners::MADE_MATRIX_RUNNER)
        .timeout_minutes(120u32)
        .permissions(Permissions::default().contents(Level::Read))
        .add_env(("RELEASE_VERSION", prepared.version.to_string()))
        .strategy(
            Strategy::default()
                .fail_fast(false)
                .matrix(format!("${{{{ fromJSON({}) }}}}", prepared.matrix.to_string().trim_start_matches("${{ ").trim_end_matches(" }}"))),
        )
        .add_step(steps::checkout_repo().with_ref(prepared.commit_sha.to_string()))
        .add_step(configure_release_cache_namespace(
            "${{ matrix.remote_target }}",
        ))
        .add_step(steps::setup_release_sccache())
        .add_step(
            steps::enable_windows_long_paths()
                .if_condition(Expression::new("matrix.platform == 'windows'")),
        )
        .add_step(
            steps::download_wasi_sdk()
                .if_condition(Expression::new("matrix.platform == 'linux'")),
        )
        .add_step(
            named::bash(indoc::indoc! {r#"
                export ZED_BUNDLE_PHASE=remote-server
                script/bundle-linux
            "#})
                .if_condition(Expression::new("matrix.platform == 'linux'"))
                .add_env(("ARTIFACT_SUFFIX", "${{ matrix.artifact_suffix }}"))
                .add_env(("CC", "clang"))
                .add_env(("CXX", "clang++")),
        )
        .add_step(
            named::bash(indoc::indoc! {r#"
                export ZED_BUNDLE_PHASE=remote-server
                script/bundle-mac "$TARGET"
            "#})
                .if_condition(Expression::new("matrix.platform == 'macos'"))
                .add_env(("ARTIFACT_SUFFIX", "${{ matrix.artifact_suffix }}"))
                .add_env(("TARGET", "${{ matrix.target }}")),
        )
        .add_step(
            named::pwsh(indoc::indoc! {r#"
                $env:ZED_BUNDLE_PHASE = "remote-server"
                script/bundle-windows.ps1 -Architecture x86_64
            "#})
                .if_condition(Expression::new("matrix.platform == 'windows'"))
                .add_env(("ARTIFACT_SUFFIX", "${{ matrix.artifact_suffix }}")),
        )
        .add_step(
            named::bash(indoc::indoc! {r#"
                SOURCE="target/products/${PRODUCT_ID}/${REMOTE_TARGET}/release"
                mkdir -p release-remote-server
                cp "$SOURCE/remote_server" release-remote-server/
                jq -n --arg commit_sha "$COMMIT_SHA" --arg target "$REMOTE_TARGET" --arg features "$FEATURES" \
                    '{commit_sha: $commit_sha, target: $target, features: $features, version: env.RELEASE_VERSION, product_id: env.ZED_PRODUCT_ID, channel: env.ZED_RELEASE_CHANNEL}' > release-remote-server/metadata.json
            "#})
            .if_condition(Expression::new("matrix.platform != 'windows'"))
            .add_env(("PRODUCT_ID", "${{ matrix.product }}"))
            .add_env(("REMOTE_TARGET", "${{ matrix.remote_target }}"))
            .add_env(("FEATURES", "${{ matrix.remote_features }}"))
            .add_env(("COMMIT_SHA", prepared.commit_sha.to_string())),
        )
        .add_step(
            named::pwsh(indoc::indoc! {r#"
                $source = "target/products/$env:PRODUCT_ID/$env:REMOTE_TARGET/release"
                New-Item -ItemType Directory -Path release-remote-server -Force | Out-Null
                Copy-Item "$source/remote_server.exe", "$source/remote_server.pdb" -Destination release-remote-server
                @{
                    commit_sha = $env:COMMIT_SHA
                    target = $env:REMOTE_TARGET
                    features = $env:FEATURES
                    version = $env:RELEASE_VERSION
                    product_id = $env:ZED_PRODUCT_ID
                    channel = $env:ZED_RELEASE_CHANNEL
                } | ConvertTo-Json | Set-Content release-remote-server/metadata.json
            "#})
            .if_condition(Expression::new("matrix.platform == 'windows'"))
            .add_env(("PRODUCT_ID", "${{ matrix.product }}"))
            .add_env(("REMOTE_TARGET", "${{ matrix.remote_target }}"))
            .add_env(("FEATURES", "${{ matrix.remote_features }}"))
            .add_env(("COMMIT_SHA", prepared.commit_sha.to_string())),
        )
        .add_step(
            steps::upload_artifact("${{ matrix.remote_artifact }}", "release-remote-server")
                .if_no_files_found(IfNoFilesFound::Error),
        )
        .add_step(
            steps::finalize_release_sccache(runners::Platform::Linux)
                .if_condition(Expression::new("always() && matrix.platform != 'windows'")),
        )
        .add_step(
            steps::finalize_release_sccache(runners::Platform::Windows)
                .if_condition(Expression::new("always() && matrix.platform == 'windows'")),
        );
    named::job(release_bundle_environment(release_cache_environment(job)))
}

fn product_builds(
    prepare: &NamedJob,
    prepared: &PreparedRelease,
    licenses: &NamedJob,
    applications: &NamedJob,
    remote_servers: &NamedJob,
    groovy: bool,
) -> NamedJob {
    let (unix_options, unix_arguments, windows_options, windows_arguments) = if groovy {
        (
            concat!(
                "options=(--signing \"$ZED_PRODUCT_SIGNING\")\n",
                r#"if [[ "$GROOVY_QUALIFICATION" == true ]]; then options+=(--groovy-qualification); fi"#,
                "\n",
            ),
            r#" "${options[@]}""#,
            "$options = @()
if ($env:GROOVY_QUALIFICATION -eq 'true') { $options += '--groovy-qualification' }
",
            " @options",
        )
    } else {
        ("", r#" --signing "$ZED_PRODUCT_SIGNING""#, "", "")
    };
    let job = Job::default()
        .needs([
            prepare.name.clone(),
            licenses.name.clone(),
            applications.name.clone(),
            remote_servers.name.clone(),
        ])
        // A custom label on GitHub Free selects a runner but cannot restrict who can use it.
        .runs_on(r#"${{ fromJSON(matrix.signing == 'off' && format('["self-hosted","{0}","{1}","{2}"]', matrix.runner_os, matrix.runner_arch, matrix.runner) || toJSON(matrix.hosted_runner)) }}"#)
        .timeout_minutes(90u32)
        .permissions(Permissions::default().contents(Level::Read))
        .add_env(("RELEASE_VERSION", prepared.version.to_string()))
        .add_env(("ZED_PRODUCT_SIGNING", "${{ matrix.signing }}"))
        .strategy(
            Strategy::default()
                .fail_fast(false)
                .matrix(format!("${{{{ fromJSON({}) }}}}", prepared.matrix.to_string().trim_start_matches("${{ ").trim_end_matches(" }}"))),
        )
        .add_step(steps::checkout_repo().with_ref(prepared.commit_sha.to_string()))
        .add_step(setup_signing_python())
        .add_step(
            steps::download_artifact()
                .artifact_name("release-licenses")
                .path("release-licenses"),
        )
        .add_step(
            steps::download_artifact()
                .artifact_name("release-bundle-plans")
                .path("release-bundle-plans"),
        )
        .add_step(
            steps::download_artifact()
                .artifact_name("${{ matrix.application_artifact }}")
                .path("release-application"),
        )
        .add_step(
            steps::download_artifact()
                .artifact_name("${{ matrix.remote_artifact }}")
                .path("release-remote-server"),
        )
        .add_step(verify_release_licenses())
        .add_step(
            named::bash(indoc::indoc! {r#"
                jq -e --arg commit_sha "$COMMIT_SHA" --arg target "$TARGET" --arg features "$APPLICATION_FEATURES" \
                    '.commit_sha == $commit_sha and .target == $target and .features == $features and .version == env.RELEASE_VERSION and .product_id == env.ZED_PRODUCT_ID and .channel == env.ZED_RELEASE_CHANNEL' \
                    release-application/metadata.json >/dev/null
                jq -e --arg commit_sha "$COMMIT_SHA" --arg target "$REMOTE_TARGET" --arg features "$REMOTE_FEATURES" \
                    '.commit_sha == $commit_sha and .target == $target and .features == $features and .version == env.RELEASE_VERSION and .product_id == env.ZED_PRODUCT_ID and .channel == env.ZED_RELEASE_CHANNEL' \
                    release-remote-server/metadata.json >/dev/null
                APPLICATION_DEST="target/products/${PRODUCT_ID}/${TARGET}/release"
                REMOTE_DEST="target/products/${PRODUCT_ID}/${REMOTE_TARGET}/release"
                mkdir -p "$APPLICATION_DEST" "$REMOTE_DEST"
                cp release-application/zed release-application/cli "$APPLICATION_DEST/"
                cp release-remote-server/remote_server "$REMOTE_DEST/"
                if [[ "$TARGET" == *-apple-darwin && "$PRODUCT_ID" == rust ]] ||
                   [[ "$TARGET" == *-linux-* && ",${APPLICATION_FEATURES}," == *,rust-tools,* ]]; then
                    cp release-application/native-cargo-runtime-observer "$APPLICATION_DEST/"
                    chmod +x "$APPLICATION_DEST/native-cargo-runtime-observer"
                fi
                chmod +x "$APPLICATION_DEST/zed" "$APPLICATION_DEST/cli" "$REMOTE_DEST/remote_server"
            "#})
            .if_condition(Expression::new("matrix.platform != 'windows'"))
            .add_env(("PRODUCT_ID", "${{ matrix.product }}"))
            .add_env(("TARGET", "${{ matrix.target }}"))
            .add_env(("REMOTE_TARGET", "${{ matrix.remote_target }}"))
            .add_env(("APPLICATION_FEATURES", "${{ matrix.application_features }}"))
            .add_env(("REMOTE_FEATURES", "${{ matrix.remote_features }}"))
            .add_env(("COMMIT_SHA", prepared.commit_sha.to_string())),
        )
        .add_step(
            named::pwsh(indoc::indoc! {r#"
                $applicationMetadata = Get-Content release-application/metadata.json | ConvertFrom-Json
                $remoteMetadata = Get-Content release-remote-server/metadata.json | ConvertFrom-Json
                if ($applicationMetadata.commit_sha -ne $env:COMMIT_SHA -or $applicationMetadata.target -ne $env:TARGET -or $applicationMetadata.features -ne $env:APPLICATION_FEATURES -or $applicationMetadata.version -ne $env:RELEASE_VERSION -or $applicationMetadata.product_id -ne $env:ZED_PRODUCT_ID -or $applicationMetadata.channel -ne $env:ZED_RELEASE_CHANNEL) {
                    throw "Application artifact metadata does not match the release plan"
                }
                if ($remoteMetadata.commit_sha -ne $env:COMMIT_SHA -or $remoteMetadata.target -ne $env:REMOTE_TARGET -or $remoteMetadata.features -ne $env:REMOTE_FEATURES -or $remoteMetadata.version -ne $env:RELEASE_VERSION -or $remoteMetadata.product_id -ne $env:ZED_PRODUCT_ID -or $remoteMetadata.channel -ne $env:ZED_RELEASE_CHANNEL) {
                    throw "Remote-server artifact metadata does not match the release plan"
                }
                $applicationDest = "target/products/$env:PRODUCT_ID/$env:TARGET/release"
                $remoteDest = "target/products/$env:PRODUCT_ID/$env:REMOTE_TARGET/release"
                New-Item -ItemType Directory -Path $applicationDest, $remoteDest -Force | Out-Null
                Copy-Item release-application/zed.exe, release-application/cli.exe, release-application/auto_update_helper.exe, release-application/zed.pdb, release-application/cli.pdb, release-application/auto_update_helper.pdb -Destination $applicationDest
                Copy-Item release-remote-server/remote_server.exe, release-remote-server/remote_server.pdb -Destination $remoteDest
            "#})
            .if_condition(Expression::new("matrix.platform == 'windows'"))
            .add_env(("PRODUCT_ID", "${{ matrix.product }}"))
            .add_env(("TARGET", "${{ matrix.target }}"))
            .add_env(("REMOTE_TARGET", "${{ matrix.remote_target }}"))
            .add_env(("APPLICATION_FEATURES", "${{ matrix.application_features }}"))
            .add_env(("REMOTE_FEATURES", "${{ matrix.remote_features }}"))
            .add_env(("COMMIT_SHA", prepared.commit_sha.to_string()))
        )
        .add_step(
            cache_macos_cargo_bundle()
                .if_condition(Expression::new("matrix.platform == 'macos'")),
        )
        .add_step(
            named::bash("uname -m && rustc -vV && df -h . && xcode-select -p")
                .if_condition(Expression::new("matrix.platform == 'macos'")),
        )
        .add_step(
            steps::enable_windows_long_paths()
                .if_condition(Expression::new("matrix.platform == 'windows'")),
        )
        .add_step(steps::setup_linux().if_condition(Expression::new(
            "matrix.platform == 'linux' && matrix.signing != 'off'",
        )))
        .add_step(
            steps::download_wasi_sdk()
                .if_condition(Expression::new("matrix.platform == 'linux'")),
        )
        .add_step(
            named::bash(formatdoc! {r#"
                {unix_options}cargo xtask bundle --product "$ZED_PRODUCT_ID" --platform linux --target "$TARGET" --channel "$ZED_RELEASE_CHANNEL" --phase package{unix_arguments}
            "#})
                .if_condition(Expression::new("matrix.platform == 'linux'"))
                .add_env(("TARGET", "${{ matrix.target }}"))
                .add_env(("CC", "clang"))
                .add_env(("CXX", "clang++"))
                .add_env(("LINUX_SIGNING_KEY", "${{ matrix.signing == 'required' && secrets.LINUX_SIGNING_KEY || '' }}"))
                .add_env(("LINUX_SIGNING_KEY_PASSWORD", "${{ matrix.signing == 'required' && secrets.LINUX_SIGNING_KEY_PASSWORD || '' }}"))
                .add_env(("LINUX_SIGNING_KEY_FINGERPRINT", "${{ matrix.signing == 'required' && secrets.LINUX_SIGNING_KEY_FINGERPRINT || '' }}")),
        )
        .add_step(
            named::bash(formatdoc! {r#"
                {unix_options}cargo xtask bundle --product "$ZED_PRODUCT_ID" --platform macos --target "$TARGET" --channel "$ZED_RELEASE_CHANNEL" --phase package{unix_arguments}
            "#})
                .if_condition(Expression::new("matrix.platform == 'macos'"))
                .add_env(("ARTIFACT_SUFFIX", "${{ matrix.artifact_suffix }}"))
                .add_env(("TARGET", "${{ matrix.target }}"))
                .add_env(("MACOS_SIGNING_IDENTITY", "${{ matrix.signing == 'required' && secrets.MACOS_SIGNING_IDENTITY || '' }}"))
                .add_env(("MACOS_CERTIFICATE", "${{ matrix.signing == 'required' && secrets.MACOS_CERTIFICATE || '' }}"))
                .add_env(("MACOS_CERTIFICATE_PASSWORD", "${{ matrix.signing == 'required' && secrets.MACOS_CERTIFICATE_PASSWORD || '' }}"))
                .add_env(("APPLE_NOTARIZATION_KEY", "${{ matrix.signing == 'required' && secrets.APPLE_NOTARIZATION_KEY || '' }}"))
                .add_env(("APPLE_NOTARIZATION_KEY_ID", "${{ matrix.signing == 'required' && secrets.APPLE_NOTARIZATION_KEY_ID || '' }}"))
                .add_env(("APPLE_NOTARIZATION_ISSUER_ID", "${{ matrix.signing == 'required' && secrets.APPLE_NOTARIZATION_ISSUER_ID || '' }}")),
        )
        .add_step(
            named::pwsh(&formatdoc! {r#"
                {windows_options}cargo xtask bundle --product $env:ZED_PRODUCT_ID --platform windows --target $env:TARGET --channel $env:ZED_RELEASE_CHANNEL --phase package --signing $env:ZED_PRODUCT_SIGNING{windows_arguments}
                if ($LASTEXITCODE -ne 0) {{ throw "Product-aware Windows bundling failed" }}
            "#})
                .if_condition(Expression::new("matrix.platform == 'windows'"))
                .add_env(("TARGET", "${{ matrix.target }}"))
                .add_env(("AZURE_TENANT_ID", "${{ matrix.signing == 'required' && secrets.AZURE_TENANT_ID || '' }}"))
                .add_env(("AZURE_CLIENT_ID", "${{ matrix.signing == 'required' && secrets.AZURE_CLIENT_ID || '' }}"))
                .add_env(("AZURE_CLIENT_SECRET", "${{ matrix.signing == 'required' && secrets.AZURE_CLIENT_SECRET || '' }}"))
                .add_env(("ACCOUNT_NAME", "${{ matrix.signing == 'required' && secrets.ACCOUNT_NAME || '' }}"))
                .add_env(("CERT_PROFILE_NAME", "${{ matrix.signing == 'required' && secrets.CERT_PROFILE_NAME || '' }}"))
                .add_env(("ENDPOINT", "${{ matrix.signing == 'required' && secrets.ENDPOINT || '' }}"))
                .add_env(("WINDOWS_SIGNING_PUBLISHER", "${{ matrix.signing == 'required' && secrets.WINDOWS_SIGNING_PUBLISHER || '' }}"))
                .add_env(("FILE_DIGEST", "${{ matrix.signing == 'required' && secrets.FILE_DIGEST || '' }}"))
                .add_env(("TIMESTAMP_DIGEST", "${{ matrix.signing == 'required' && secrets.TIMESTAMP_DIGEST || '' }}"))
                .add_env(("TIMESTAMP_SERVER", "${{ matrix.signing == 'required' && secrets.TIMESTAMP_SERVER || '' }}")),
        )
        .add_step(
            named::bash(indoc::indoc! {r#"
                python3 script/smoke-product-bundle \
                    --product "$PRODUCT_ID" \
                    --platform "$PLATFORM" \
                    --target "$TARGET" \
                    --plan "release-bundle-plans/$PLAN_FILE" \
                    --commit-sha "$COMMIT_SHA"
            "#})
                .if_condition(Expression::new("matrix.platform != 'windows'"))
                .add_env(("PRODUCT_ID", "${{ matrix.product }}"))
                .add_env(("PLATFORM", "${{ matrix.platform }}"))
                .add_env(("TARGET", "${{ matrix.target }}"))
                .add_env(("PLAN_FILE", "${{ matrix.plan_file }}"))
                .add_env(("ARTIFACT_SUFFIX", "${{ matrix.artifact_suffix }}"))
                .add_env(("MACOS_SIGNING_IDENTITY", "${{ matrix.signing == 'required' && secrets.MACOS_SIGNING_IDENTITY || '' }}"))
                .add_env(("LINUX_SIGNING_KEY_FINGERPRINT", "${{ matrix.signing == 'required' && secrets.LINUX_SIGNING_KEY_FINGERPRINT || '' }}"))
                .add_env(("COMMIT_SHA", prepared.commit_sha.to_string())),
        )
        .add_step(
            named::pwsh(indoc::indoc! {r#"
                python script/smoke-product-bundle `
                    --product $env:PRODUCT_ID `
                    --platform windows `
                    --target $env:TARGET `
                    --plan "release-bundle-plans/$env:PLAN_FILE" `
                    --commit-sha $env:COMMIT_SHA
            "#})
                .if_condition(Expression::new("matrix.platform == 'windows'"))
                .add_env(("PRODUCT_ID", "${{ matrix.product }}"))
                .add_env(("TARGET", "${{ matrix.target }}"))
                .add_env(("PLAN_FILE", "${{ matrix.plan_file }}"))
                .add_env(("ARTIFACT_SUFFIX", "${{ matrix.artifact_suffix }}"))
                .add_env(("WINDOWS_SIGNING_PUBLISHER", "${{ matrix.signing == 'required' && secrets.WINDOWS_SIGNING_PUBLISHER || '' }}"))
                .add_env(("COMMIT_SHA", prepared.commit_sha.to_string())),
        )
        .add_step(
            steps::upload_artifact("${{ matrix.artifact }}-signing-evidence-attempt-${{ github.run_attempt }}", "target/products/${{ matrix.product }}/signing-evidence")
                .if_condition(Expression::new("always() && matrix.platform == 'macos'")),
        )
        .add_step(
            steps::upload_artifact("${{ matrix.upload_artifact }}", "${{ matrix.artifact_path }}\ntarget/products/${{ matrix.product }}/release/verification-*.json")
                .if_no_files_found(IfNoFilesFound::Error),
        )
        .add_step(
            named::bash(indoc::indoc! {r#"
                printf '### sccache: package-only job\n\nOnly the xtask orchestrator is compiled here; this job consumed commit-bound application, remote-server, license, and bundle-plan artifacts. Cache requests: 0.\n' >> "$GITHUB_STEP_SUMMARY"
            "#})
                .if_condition(Expression::new("always() && matrix.platform != 'windows'")),
        )
        .add_step(
            named::pwsh(indoc::indoc! {r#"
                Add-Content -Path $env:GITHUB_STEP_SUMMARY -Value '### sccache: package-only job'
                Add-Content -Path $env:GITHUB_STEP_SUMMARY -Value ''
                Add-Content -Path $env:GITHUB_STEP_SUMMARY -Value 'Only the xtask orchestrator is compiled here; this job consumed commit-bound application, remote-server, license, and bundle-plan artifacts. Cache requests: 0.'
            "#})
                .if_condition(Expression::new("always() && matrix.platform == 'windows'")),
        )
        .add_step(
            named::bash("df -h . && du -sh target")
                .if_condition(Expression::new("always() && matrix.platform == 'macos'")),
        );

    let job = if groovy {
        job.add_env((
            "GROOVY_QUALIFICATION",
            "${{ needs.prepare_release.outputs.qualification_only }}",
        ))
    } else {
        job
    };
    named::job(release_bundle_environment(job))
}

fn upload_release(
    prepare: &NamedJob,
    prepared: &PreparedRelease,
    build: &NamedJob,
    groovy: bool,
) -> NamedJob {
    named::job(
        Job::default()
            .needs([prepare.name.clone(), build.name.clone()])
            .cond(Expression::new("needs.prepare_release.outputs.qualification_only == 'false' && needs.product_builds.result == 'success'"))
            .runs_on(runners::MADE_RELEASE_LINUX_ARM64)
            .timeout_minutes(20u32)
            .permissions(
                Permissions::default()
                    .contents(Level::Write)
                    .actions(Level::Read),
            )
            .add_step(
                Step::<Use>::from(
                    steps::checkout_repo().with_ref(prepared.controller_sha.to_string()),
                )
                .add_with(("persist-credentials", false)),
            )
            .add_step(setup_signing_python())
            .add_step(
                steps::download_artifact()
                    .artifact_name("release-bundle-plans")
                    .path("release-bundle-plans"),
            )
            .add_step(
                named::bash("python3 script/product_release.py download-packages")
                    .add_env(("GH_TOKEN", vars::GITHUB_TOKEN)),
            )
            .add_step(
                verified_release_step("python3 script/product_release.py draft", prepared, groovy)
                    .add_env((
                        "LINUX_SIGNING_KEY_FINGERPRINT",
                        "${{ secrets.LINUX_SIGNING_KEY_FINGERPRINT }}",
                    )),
            ),
    )
}

#[cfg(test)]
mod release_workflow_tests {
    use super::*;
    use anyhow::Context as _;

    #[test]
    fn linux_release_builds_use_preprovisioned_runner_dependencies() -> anyhow::Result<()> {
        for workflow in [release_copper(), release_groovy()] {
            let workflow = serde_json::to_value(workflow)?;
            let steps = workflow["jobs"]["application_builds"]["steps"]
                .as_array()
                .context("release application build steps")?;
            let disk_report = steps
                .iter()
                .position(|step| step["name"] == "steps::report_linux_workspace_space")
                .context("report Linux working filesystem space")?;
            let setup = steps
                .iter()
                .position(|step| step["run"] == "./script/download-wasi-sdk")
                .context("download the workspace-local WASI SDK")?;
            assert!(disk_report < setup);
            assert_eq!(steps[disk_report]["if"], "matrix.platform == 'linux'");
            assert!(
                !steps
                    .iter()
                    .any(|step| step["name"] == "steps::free_linux_disk_space")
            );
            let compile = steps
                .iter()
                .find(|step| {
                    step["run"]
                        .as_str()
                        .is_some_and(|run| run.contains("script/bundle-linux"))
                })
                .context("compile the Linux application")?;
            assert_eq!(compile["if"], "matrix.platform == 'linux'");
            assert_eq!(compile["env"]["CARGO_PROFILE_RELEASE_DEBUG"], "0");
        }
        Ok(())
    }

    #[test]
    fn release_matrix_preserves_native_hosts_for_signed_packages() -> anyhow::Result<()> {
        let manifest = crate::product_manifest::ProductManifest::load()?;
        for product_id in ["rust", "jvm"] {
            let rows = product_matrix(manifest.product(product_id)?);
            for (target, runner, hosted_runner) in [
                ("linux", runners::MADE_RELEASE_LINUX_X64, "ubuntu-22.04"),
                ("macos", runners::MADE_RELEASE_MACOS_ARM64, "macos-15"),
                ("windows", runners::MADE_RELEASE_WINDOWS_X64, "windows-2022"),
            ] {
                let row = rows
                    .iter()
                    .find(|row| row["platform"] == target)
                    .with_context(|| format!("{product_id} release matrix is missing {target}"))?;
                assert_eq!(row["runner"], runner.label);
                assert_eq!(row["runner_os"], runner.os);
                assert_eq!(row["runner_arch"], runner.arch);
                assert_eq!(row["hosted_runner"], hosted_runner);
            }
        }
        Ok(())
    }

    #[test]
    fn release_copper_runs_the_verified_package_pipeline() -> anyhow::Result<()> {
        let yaml = release_copper_yaml(&release_copper())?;
        let workflow: Value = serde_yaml::from_str(&yaml)?;
        let jobs = &workflow["jobs"];
        assert_eq!(jobs.as_object().expect("jobs").len(), 8);
        assert_eq!(
            jobs["upload_release"]["needs"],
            json!(["prepare_release", "product_builds"])
        );
        for forbidden in [
            "git tag -a",
            "git push",
            "--draft=false",
            "publish_product",
            "refresh_website",
            "workflow_run:",
            "refs/heads/release",
        ] {
            assert!(!yaml.contains(forbidden), "{forbidden}");
        }
        assert_eq!(yaml.matches("contents: write").count(), 2);
        for phase in ["application", "remote-server", "package"] {
            assert!(yaml.contains(phase));
        }
        assert!(yaml.contains("cargo xtask bundle --product"));
        assert!(yaml.contains("ZED_PRODUCT_SIGNING: ${{ matrix.signing }}"));
        assert!(yaml.contains("script/smoke-product-bundle"));
        assert!(yaml.contains("fromJSON(needs.prepare_release.outputs.matrix)"));
        assert!(yaml.contains("RELEASE_VERSION: ${{ needs.prepare_release.outputs.version }}"));
        assert!(yaml.contains("ZED_RELEASE_CHANNEL: ${{ needs.prepare_release.outputs.channel }}"));
        assert!(yaml.contains("version: env.RELEASE_VERSION"));
        assert!(yaml.contains("MACOS_CERTIFICATE:"));
        assert!(yaml.contains("AZURE_CLIENT_SECRET:"));
        assert!(yaml.contains("LINUX_SIGNING_KEY:"));
        Ok(())
    }

    #[test]
    fn signing_and_upload_are_gated_by_job_dependencies() -> anyhow::Result<()> {
        let workflow = serde_json::to_value(release_copper())?;
        let jobs = &workflow["jobs"];
        let prepare = &jobs["prepare_release"];
        assert!(prepare["if"].is_null());
        assert!(!serde_json::to_string(prepare)?.contains("MACOS_CERTIFICATE"));
        let create_tag = &jobs["create_release_tag"];
        assert_eq!(create_tag["needs"], json!(["prepare_release"]));
        assert_eq!(create_tag["permissions"]["contents"], "write");
        let preflight = &jobs["signing_preflight"];
        assert_eq!(
            preflight["needs"],
            json!(["prepare_release", "create_release_tag"])
        );
        assert!(
            preflight["if"]
                .as_str()
                .expect("preflight condition")
                .contains("needs.prepare_release.outputs.qualification_only == 'true'")
        );
        for name in ["release_licenses", "remote_server_builds"] {
            assert!(
                jobs[name]["needs"]
                    .as_array()
                    .expect("job dependencies")
                    .contains(&json!("signing_preflight"))
            );
        }
        let upload = &jobs["upload_release"];
        assert_eq!(upload["permissions"]["contents"], "write");
        assert!(
            upload["if"]
                .as_str()
                .expect("upload condition")
                .contains("needs.product_builds.result == 'success'")
        );
        let yaml = release_copper_yaml(&release_copper())?;
        assert!(!yaml.contains("product_release.py resolve-tag-push"));
        assert!(yaml.contains("product_release.py plan-copper-release"));
        assert!(yaml.contains("product_release.py create-copper-tag"));
        assert!(yaml.contains("product_release.py draft"));
        assert!(!yaml.contains("attach-prerelease"));
        assert!(yaml.contains("name: ${{ matrix.upload_artifact }}"));
        assert!(
            yaml.contains("contains(needs.prepare_release.outputs.signed_platforms, '\"macos\"')")
        );
        assert!(yaml.contains("--signing \"$ZED_PRODUCT_SIGNING\""));
        assert!(!yaml.contains("product_release.py contract"));
        assert!(yaml.contains("persist-credentials: false"));
        Ok(())
    }

    #[test]
    fn release_copper_dispatch_exposes_tag_and_release_type() -> anyhow::Result<()> {
        let checked_in: serde_yaml::Value = serde_yaml::from_str(include_str!(
            "../../../../../.github/workflows/release_copper.yml"
        ))?;
        let workflow: serde_yaml::Value =
            serde_yaml::from_str(&release_copper_yaml(&release_copper())?)?;
        assert_eq!(workflow, checked_in);
        assert_eq!(workflow["name"], "Release Copper");
        let events = &workflow["on"];
        assert_eq!(events.as_mapping().map(|events| events.len()), Some(1));
        let inputs = &events["workflow_dispatch"]["inputs"];
        assert_eq!(inputs.as_mapping().map(|inputs| inputs.len()), Some(4));
        assert_eq!(inputs["tag"]["required"], false);
        assert_eq!(inputs["release_type"]["type"], "choice");
        assert_eq!(inputs["release_type"]["default"], "prerelease");
        assert_eq!(inputs["release_type"]["options"][0], "prerelease");
        assert_eq!(inputs["release_type"]["options"][1], "stable");
        assert_eq!(inputs["include_unsigned_downloads"]["type"], "boolean");
        assert_eq!(inputs["include_unsigned_downloads"]["default"], false);
        assert_eq!(inputs["qualification_version"]["type"], "string");
        assert_eq!(
            workflow["concurrency"]["group"],
            "release_copper-${{ inputs.qualification_version || inputs.release_type == 'stable' && inputs.tag || 'prerelease' }}"
        );
        Ok(())
    }
}

pub(crate) struct ReleaseBundleJobs {
    pub linux_aarch64: NamedJob,
    pub linux_x86_64: NamedJob,
    pub bwrap_linux_aarch64: NamedJob,
    pub bwrap_linux_x86_64: NamedJob,
    pub mac_aarch64: NamedJob,
    pub mac_x86_64: NamedJob,
    pub windows_aarch64: NamedJob,
    pub windows_x86_64: NamedJob,
}

impl ReleaseBundleJobs {
    pub fn jobs(&self) -> Vec<&NamedJob> {
        vec![
            &self.linux_aarch64,
            &self.linux_x86_64,
            &self.bwrap_linux_aarch64,
            &self.bwrap_linux_x86_64,
            &self.mac_aarch64,
            &self.mac_x86_64,
            &self.windows_aarch64,
            &self.windows_x86_64,
        ]
    }

    pub fn into_jobs(self) -> Vec<NamedJob> {
        vec![
            self.linux_aarch64,
            self.linux_x86_64,
            self.bwrap_linux_aarch64,
            self.bwrap_linux_x86_64,
            self.mac_aarch64,
            self.mac_x86_64,
            self.windows_aarch64,
            self.windows_x86_64,
        ]
    }
}

pub(crate) fn create_sentry_release() -> Step<Use> {
    named::uses(
        "getsentry",
        "action-release",
        "526942b68292201ac6bbb99b9a0747d4abee354c", // v3
    )
    .add_env(("SENTRY_ORG", "zed-dev"))
    .add_env(("SENTRY_PROJECT", "zed"))
    .add_env(("SENTRY_AUTH_TOKEN", vars::SENTRY_AUTH_TOKEN))
    .add_with(("environment", "production"))
}

pub(crate) const COMPLIANCE_REPORT_PATH: &str = "compliance-report-${GITHUB_REF_NAME}.md";
pub(crate) const COMPLIANCE_REPORT_ARTIFACT_PATH: &str =
    "compliance-report-${{ github.ref_name }}.md";
pub(crate) const COMPLIANCE_STEP_ID: &str = "run-compliance-check";
const NEEDS_REVIEW_PULLS_URL: &str = "https://github.com/imagine-engineering/made/pulls?q=is%3Apr+is%3Aclosed+label%3A%22PR+state%3Aneeds+review%22";

pub(crate) enum ComplianceContext {
    Scheduled { tag_source: StepOutput },
}

pub(crate) fn add_compliance_steps(
    job: gh_workflow::Job,
    context: ComplianceContext,
) -> (gh_workflow::Job, StepOutput) {
    let ComplianceContext::Scheduled { tag_source } = context;
    let tag_source = tag_source.to_string();
    let compliance_step = named::bash(formatdoc! {r#"
        cargo xtask compliance version "$LATEST_TAG" --branch main --report-path "{COMPLIANCE_REPORT_PATH}"
    "#})
    .id(COMPLIANCE_STEP_ID)
    .add_env(("GITHUB_APP_ID", vars::ZED_ZIPPY_APP_ID))
    .add_env(("GITHUB_APP_KEY", vars::ZED_ZIPPY_APP_PRIVATE_KEY))
    .add_env(("LATEST_TAG", tag_source.clone()))
    .continue_on_error(true);
    let check_result = StepOutput::new_unchecked(&compliance_step, "outcome");

    let notification_script = formatdoc! {r#"
        if [ "$COMPLIANCE_OUTCOME" == "success" ]; then
            STATUS="✅ Scheduled compliance check passed for $COMPLIANCE_TAG"
            MESSAGE=$(printf "%s\n\nReport: %s" "$STATUS" "$ARTIFACT_URL")
        else
            STATUS="⚠️ Scheduled compliance check failed for $COMPLIANCE_TAG"
            MESSAGE=$(printf "%s\n\nReport: %s\nPRs needing review: %s" "$STATUS" "$ARTIFACT_URL" "{NEEDS_REVIEW_PULLS_URL}")
        fi

        curl -X POST -H 'Content-type: application/json' \
            --data "$(jq -n --arg text "$MESSAGE" '{{"text": $text}}')" \
            "$SLACK_WEBHOOK"
    "#};

    let notification_step = Step::new("send_compliance_slack_notification")
        .run(notification_script)
        .if_condition(Expression::new("${{ always() }}"))
        .add_env(("SLACK_WEBHOOK", vars::SLACK_WEBHOOK_WORKFLOW_FAILURES))
        .add_env((
            "COMPLIANCE_OUTCOME",
            format!("${{{{ steps.{COMPLIANCE_STEP_ID}.outcome }}}}"),
        ))
        .add_env(("COMPLIANCE_TAG", tag_source))
        .add_env((
            "ARTIFACT_URL",
            format!("{CURRENT_ACTION_RUN_URL}#artifacts"),
        ));

    (
        job.add_step(compliance_step)
            .add_step(
                upload_artifact(COMPLIANCE_REPORT_ARTIFACT_PATH)
                    .if_condition(Expression::new("always()")),
            )
            .add_step(notification_step),
        check_result,
    )
}

pub(crate) fn download_workflow_artifacts() -> DownloadArtifactStep {
    steps::download_artifact().path("./artifacts/")
}

pub(crate) fn prep_release_artifacts() -> Step<Run> {
    let mut script_lines = vec!["mkdir -p release-artifacts/\n".to_string()];
    for asset in assets::all() {
        let mv_command = format!("mv ./artifacts/{asset}/{asset} release-artifacts/{asset}");
        script_lines.push(mv_command)
    }

    named::bash(&script_lines.join("\n"))
}

pub(crate) fn notify_on_failure(deps: &[&NamedJob]) -> NamedJob {
    let failure_message = format!("❌ ${{{{ github.workflow }}}} failed: {CURRENT_ACTION_RUN_URL}");
    let notification = named::bash(
        r#"curl -X POST -H 'Content-type: application/json' --data "$(jq -n --arg text "$SLACK_MESSAGE" '{"text": $text}')" "$SLACK_WEBHOOK""#,
    )
    .add_env(("SLACK_WEBHOOK", vars::SLACK_WEBHOOK_WORKFLOW_FAILURES))
    .add_env(("SLACK_MESSAGE", failure_message));

    named::job(
        dependant_job(deps)
            .runs_on(runners::LINUX_SMALL)
            .cond(Expression::new("failure()"))
            .add_step(notification),
    )
}
