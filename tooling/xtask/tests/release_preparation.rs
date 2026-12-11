#![allow(
    clippy::disallowed_methods,
    reason = "isolated Git fixture integration tests"
)]

use std::{fs, path::Path, process::Command};

use anyhow::{Context as _, Result, ensure};
use serde_json::Value;

fn git(directory: &Path, arguments: &[&str]) -> Result<String> {
    let output = Command::new("git")
        .current_dir(directory)
        .args(arguments)
        .output()?;
    ensure!(
        output.status.success(),
        "git fixture failed: {}",
        String::from_utf8_lossy(&output.stderr)
    );
    Ok(String::from_utf8(output.stdout)?.trim().to_owned())
}

#[test]
fn existing_annotated_and_lightweight_tags_require_main_ancestry() -> Result<()> {
    let directory = tempfile::tempdir()?;
    let root = directory.path();
    git(root, &["init", "--initial-branch=main"])?;
    git(root, &["config", "user.name", "Release fixture"])?;
    git(root, &["config", "user.email", "fixture@example.invalid"])?;
    fs::write(root.join("source"), "fixture")?;
    fs::create_dir(root.join("products"))?;
    let catalog = fs::read_to_string(
        Path::new(env!("CARGO_MANIFEST_DIR")).join("../../products/flavors.toml"),
    )?
    .replacen(
        "display_name = \"Copper\"",
        "display_name = \"Tagged Copper\"",
        1,
    );
    fs::write(root.join("products/flavors.toml"), catalog)?;
    git(root, &["add", "source", "products/flavors.toml"])?;
    git(root, &["commit", "-m", "Main fixture"])?;
    let main = git(root, &["rev-parse", "HEAD"])?;
    git(root, &["update-ref", "refs/remotes/origin/main", &main])?;
    git(root, &["tag", "copper-v0.1.0"])?;
    git(
        root,
        &[
            "tag",
            "-a",
            "copper-v0.2.0-rc.1",
            "-m",
            "Prerelease fixture",
        ],
    )?;
    for tag in ["copper-v0.1.0", "copper-v0.2.0-rc.1"] {
        for scope in ["full", "macos-only"] {
            let output = Command::new(env!("CARGO_BIN_EXE_xtask"))
                .current_dir(root)
                .args([
                    "release-version",
                    "--tag",
                    tag,
                    "--preparation-scope",
                    scope,
                ])
                .output()?;
            ensure!(
                output.status.success(),
                "{}",
                String::from_utf8_lossy(&output.stderr)
            );
            let decision: Value = serde_json::from_slice(&output.stdout)?;
            assert!(decision.get("release_gate_variable").is_none());
            assert_eq!(decision["preparation_scope"], scope);
            assert_eq!(
                decision["matrix"]["include"]
                    .as_array()
                    .context("matrix")?
                    .len(),
                if scope == "full" { 3 } else { 1 }
            );
            assert_eq!(decision["commit_sha"], main);
            assert_eq!(decision["tag"], tag);
            assert_eq!(decision["product_id"], "rust");
            assert_eq!(decision["display_name"], "Tagged Copper");
            let plan = Command::new(env!("CARGO_BIN_EXE_xtask"))
                .current_dir(root)
                .env(
                    "RELEASE_VERSION",
                    decision["version"].as_str().context("version")?,
                )
                .args([
                    "bundle",
                    "--product",
                    "rust",
                    "--platform",
                    "macos",
                    "--target",
                    "aarch64-apple-darwin",
                    "--channel",
                    decision["channel"].as_str().context("channel")?,
                    "--catalog-commit",
                    &main,
                    "--dry-run",
                ])
                .output()?;
            ensure!(
                plan.status.success(),
                "{}",
                String::from_utf8_lossy(&plan.stderr)
            );
            let plan: Value = serde_json::from_slice(&plan.stdout)?;
            assert_eq!(plan["macos_minimum_system_version"], "13.3");
            assert!(
                plan["display_name"]
                    .as_str()
                    .context("display name")?
                    .starts_with("Tagged Copper")
            );
            #[cfg(unix)]
            {
                fs::create_dir_all(root.join("target/debug"))?;
                fs::copy(env!("CARGO_BIN_EXE_xtask"), root.join("target/debug/xtask"))?;
                fs::create_dir_all(root.join("release-bundle-plans"))?;
                fs::write(
                    root.join("release-bundle-plans/decision.json"),
                    serde_json::to_string(&decision)?,
                )?;
                let script =
                    Path::new(env!("CARGO_MANIFEST_DIR")).join("../../script/product_release.py");
                let output = Command::new("python3")
                    .current_dir(root)
                    .arg(&script)
                    .arg("bundle-plans")
                    .output()?;
                ensure!(
                    output.status.success(),
                    "{}",
                    String::from_utf8_lossy(&output.stderr)
                );
                for row in decision["matrix"]["include"].as_array().context("matrix")? {
                    let plan: Value = serde_json::from_str(&fs::read_to_string(
                        root.join("release-bundle-plans")
                            .join(row["plan_file"].as_str().context("plan file")?),
                    )?)?;
                    assert_eq!(plan["artifact_name"], row["artifact_name"]);
                    assert_eq!(plan["version"], decision["version"]);
                    assert_eq!(plan["channel"], decision["channel"]);
                    assert!(
                        plan["display_name"]
                            .as_str()
                            .context("display")?
                            .starts_with("Tagged Copper")
                    );
                }
                let output = Command::new("python3")
                    .current_dir(root)
                    .env("GITHUB_OUTPUT", root.join("qualification-output"))
                    .arg(&script)
                    .args([
                        "contract",
                        "--development",
                        "--version",
                        decision["version"].as_str().context("version")?,
                        "--commit",
                        &main,
                        "--preparation-scope",
                        scope,
                    ])
                    .output()?;
                ensure!(
                    output.status.success(),
                    "{}",
                    String::from_utf8_lossy(&output.stderr)
                );
                let development: Value = serde_json::from_str(&fs::read_to_string(
                    root.join("release-bundle-plans/decision.json"),
                )?)?;
                assert_eq!(development["tag"], "");
                assert_eq!(development["signing"], "off");
                let rows = development["matrix"]["include"]
                    .as_array()
                    .context("matrix")?;
                let tagged_rows = decision["matrix"]["include"].as_array().context("matrix")?;
                assert_eq!(rows.len(), tagged_rows.len());
                for (row, tagged_row) in rows.iter().zip(tagged_rows) {
                    for key in [
                        "target",
                        "platform",
                        "artifact_name",
                        "application_features",
                        "remote_features",
                    ] {
                        assert_eq!(row[key], tagged_row[key]);
                    }
                }
                let output = Command::new("python3")
                    .current_dir(root)
                    .arg(&script)
                    .arg("bundle-plans")
                    .output()?;
                ensure!(
                    output.status.success(),
                    "{}",
                    String::from_utf8_lossy(&output.stderr)
                );
                for row in development["matrix"]["include"]
                    .as_array()
                    .context("matrix")?
                {
                    let plan: Value = serde_json::from_str(&fs::read_to_string(
                        root.join("release-bundle-plans")
                            .join(row["plan_file"].as_str().context("plan file")?),
                    )?)?;
                    assert_eq!(plan["signing"], "off");
                    assert_eq!(plan["version"], development["version"]);
                    assert_eq!(plan["artifact_name"], row["artifact_name"]);
                }
            }
        }
    }
    git(root, &["checkout", "-b", "not-main"])?;
    git(root, &["commit", "--allow-empty", "-m", "Unmerged fixture"])?;
    git(root, &["tag", "copper-v9.0.0"])?;
    for tag in [
        "copper-v9.0.0",
        "copper-v1.0.0",
        "groovy-v1.0.0",
        "unknown-v1.0.0",
    ] {
        let output = Command::new(env!("CARGO_BIN_EXE_xtask"))
            .current_dir(root)
            .args(["release-version", "--tag", tag])
            .output()?;
        assert!(!output.status.success(), "accepted {tag}");
    }
    assert_eq!(git(root, &["tag", "--list"])?.lines().count(), 3);
    Ok(())
}

#[test]
fn generated_release_workflow_preserves_permission_and_trigger_boundaries() -> Result<()> {
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
    for name in [
        "release",
        "release_prepare",
        "release_promotion",
        "release_signing_check",
    ] {
        assert!(!root.join(format!(".github/workflows/{name}.yml")).exists());
    }
    let workflow: Value = serde_yaml::from_str(&fs::read_to_string(
        root.join(".github/workflows/release_copper.yml"),
    )?)?;
    assert_eq!(
        workflow["on"].as_object().context("release events")?.len(),
        1
    );
    assert!(workflow["on"]["workflow_dispatch"]["inputs"]["tag"].is_object());
    assert_eq!(workflow["permissions"]["contents"], "read");
    for (name, job) in workflow["jobs"].as_object().context("jobs")? {
        assert_eq!(
            job["permissions"]["contents"],
            if matches!(name.as_str(), "upload_release" | "create_release_tag") {
                "write"
            } else {
                "read"
            }
        );
    }
    let website: Value = serde_yaml::from_str(&fs::read_to_string(
        root.join(".github/workflows/website_refresh.yml"),
    )?)?;
    assert_eq!(website["jobs"]["refresh_website"]["if"], "false");
    assert!(website["on"]["release"].is_null());
    assert!(website["on"]["push"].is_null());
    Ok(())
}

#[test]
fn only_release_jobs_have_release_write_permissions() -> Result<()> {
    let directory = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../.github/workflows");
    for entry in fs::read_dir(directory)? {
        let path = entry?.path();
        if path.extension().is_none_or(|extension| extension != "yml") {
            continue;
        }
        let workflow: Value = serde_yaml::from_str(&fs::read_to_string(&path)?)?;
        assert_ne!(
            workflow["permissions"]["contents"],
            "write",
            "{}",
            path.display()
        );
        for (name, job) in workflow["jobs"].as_object().context("jobs")? {
            let release_workflow = path.file_name().is_some_and(|filename| {
                filename == "release_copper.yml" || filename == "release_groovy.yml"
            });
            if release_workflow {
                assert!(job["environment"].is_null());
                match name.as_str() {
                    "signing_preflight" => assert_eq!(job["runs-on"], "ubuntu-22.04"),
                    "product_builds" => assert_eq!(
                        job["runs-on"],
                        r#"${{ fromJSON(matrix.signing == 'off' && format('["self-hosted","{0}","{1}","{2}"]', matrix.runner_os, matrix.runner_arch, matrix.runner) || toJSON(matrix.hosted_runner)) }}"#
                    ),
                    "application_builds" | "remote_server_builds" => {
                        assert_eq!(
                            job["runs-on"],
                            serde_json::json!([
                                "self-hosted",
                                "${{ matrix.runner_os }}",
                                "${{ matrix.runner_arch }}",
                                "${{ matrix.runner }}"
                            ])
                        );
                    }
                    _ => assert_eq!(
                        job["runs-on"],
                        serde_json::json!([
                            "self-hosted",
                            "Linux",
                            "ARM64",
                            "made-release-linux-arm64"
                        ])
                    ),
                }
            }
            if release_workflow && matches!(name.as_str(), "upload_release" | "create_release_tag")
            {
                assert_eq!(job["permissions"]["contents"], "write");
                continue;
            }
            assert_ne!(
                job["permissions"]["contents"],
                "write",
                "{}",
                path.display()
            );
        }
    }
    Ok(())
}

#[test]
fn groovy_dispatch_separates_qualification_from_release_writes() -> Result<()> {
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../.github/workflows");
    let yaml = fs::read_to_string(root.join("release_groovy.yml"))?;
    let groovy: Value = serde_yaml::from_str(&yaml)?;
    assert_eq!(groovy["name"], "Release Groovy");
    assert_eq!(groovy["on"].as_object().context("Groovy events")?.len(), 1);
    let inputs = &groovy["on"]["workflow_dispatch"]["inputs"];
    assert_eq!(inputs["tag"]["type"], "string");
    assert_eq!(inputs["qualification_version"]["type"], "string");
    assert_eq!(inputs["tag"]["required"], false);
    assert!(inputs["qualification_version"]["required"].is_null());
    assert_eq!(inputs["release_type"]["type"], "choice");
    assert_eq!(inputs["release_type"]["default"], "prerelease");
    assert_eq!(
        inputs["release_type"]["options"],
        serde_json::json!(["prerelease", "stable"])
    );
    assert_eq!(inputs["include_unsigned_downloads"]["type"], "boolean");
    assert_eq!(inputs["include_unsigned_downloads"]["default"], false);
    assert!(
        inputs["tag"]["description"]
            .as_str()
            .context("tag description")?
            .contains("groovy-v0.1.2")
    );
    assert!(!yaml.contains("release_prepare.yml"));
    assert!(!yaml.contains("create-copper-tag"));
    assert!(yaml.contains("create-groovy-tag"));
    assert!(yaml.contains("plan-groovy-release \"${options[@]}\""));
    assert!(yaml.contains("qualify --product jvm --version"));
    assert!(yaml.contains("ZED_PRODUCT_GROOVY_RELEASE_PACKAGE"));
    check_qualification_job_guards(&groovy)
}

#[test]
fn copper_dispatch_separates_qualification_from_release_writes() -> Result<()> {
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../.github/workflows");
    let yaml = fs::read_to_string(root.join("release_copper.yml"))?;
    let copper: Value = serde_yaml::from_str(&yaml)?;
    let inputs = &copper["on"]["workflow_dispatch"]["inputs"];
    assert_eq!(inputs["tag"]["required"], false);
    assert_eq!(inputs["qualification_version"]["type"], "string");
    assert!(yaml.contains("qualify --product rust --version"));
    check_qualification_job_guards(&copper)
}

fn check_qualification_job_guards(workflow: &Value) -> Result<()> {
    let jobs = &workflow["jobs"];
    assert_eq!(
        jobs["prepare_release"]["outputs"]["qualification_only"],
        "${{ steps.resolve-release.outputs.qualification_only }}"
    );
    assert_eq!(
        jobs["prepare_release"]["outputs"]["commit_sha"],
        "${{ steps.resolve-release.outputs.commit_sha }}"
    );
    for write_job in ["create_release_tag", "upload_release"] {
        assert!(
            jobs[write_job]["if"]
                .as_str()
                .context("write job guard")?
                .contains("needs.prepare_release.outputs.qualification_only == 'false'")
        );
        let steps = jobs[write_job]["steps"]
            .as_array()
            .context("write job steps")?;
        let env = &steps.last().context("verified write step")?["env"];
        assert_eq!(
            env["EXPECTED_TAG"],
            "${{ needs.prepare_release.outputs.tag }}"
        );
        assert_eq!(
            env["EXPECTED_RELEASE_TYPE"],
            "${{ inputs.release_type || 'invalid' }}"
        );
        assert_eq!(
            env["EXPECTED_UNSIGNED_DOWNLOADS"],
            "${{ inputs.include_unsigned_downloads }}"
        );
    }
    assert!(
        jobs["signing_preflight"]["if"]
            .as_str()
            .context("signing condition")?
            .contains("needs.create_release_tag.result == 'skipped'")
    );
    assert_eq!(
        jobs["upload_release"]["needs"],
        serde_json::json!(["prepare_release", "product_builds"])
    );
    Ok(())
}

#[test]
fn local_groovy_qualification_cannot_resolve_a_release_tag() -> Result<()> {
    let xtask = env!("CARGO_BIN_EXE_xtask");
    let version = "0.1.0-rc.1";
    for (platform, target, signing, filename) in [
        (
            "macos",
            "aarch64-apple-darwin",
            "required",
            "jvm-0.1.0-rc.1-macos-aarch64.dmg",
        ),
        (
            "linux",
            "x86_64-unknown-linux-gnu",
            "off",
            "jvm-0.1.0-rc.1-linux-x86_64-unsigned-manual-install.tar.gz",
        ),
        (
            "windows",
            "x86_64-pc-windows-msvc",
            "off",
            "jvm-0.1.0-rc.1-windows-x86_64-unsigned-manual-install.exe",
        ),
    ] {
        let output = Command::new(xtask)
            .env("RELEASE_VERSION", version)
            .args([
                "bundle",
                "--product",
                "jvm",
                "--groovy-qualification",
                "--channel",
                "preview",
                "--platform",
                platform,
                "--target",
                target,
                "--signing",
                signing,
                "--dry-run",
            ])
            .output()?;
        ensure!(
            output.status.success(),
            "{}",
            String::from_utf8_lossy(&output.stderr)
        );
        let plan: Value = serde_json::from_slice(&output.stdout)?;
        assert_eq!(plan["qualification_only"], true);
        assert_eq!(plan["product_id"], "jvm");
        assert_eq!(plan["bundle_identifier"], "dev.ideflavors.jvm.preview");
        assert_eq!(plan["display_name"], "Groovy Preview");
        assert_eq!(plan["update_namespace"], "jvm");
        assert_eq!(plan["artifact_name"], filename);
        assert_eq!(plan["signing"], signing);
        if platform == "macos" {
            assert_eq!(plan["macos_minimum_system_version"], "13.3");
        }
    }
    let hosted = Command::new(xtask)
        .args([
            "release-version",
            "--tag",
            "groovy-v0.1.0-rc.1",
            "--plan-only",
            "--groovy-qualification",
        ])
        .output()?;
    ensure!(
        hosted.status.success(),
        "{}",
        String::from_utf8_lossy(&hosted.stderr)
    );
    let hosted: Value = serde_json::from_slice(&hosted.stdout)?;
    assert_eq!(hosted["product_id"], "jvm");
    assert!(hosted.get("release_gate_variable").is_none());
    assert_eq!(
        hosted["matrix"]["include"]
            .as_array()
            .context("matrix")?
            .len(),
        3
    );
    let without_plan = Command::new(xtask)
        .args([
            "release-version",
            "--tag",
            "groovy-v0.1.0-rc.1",
            "--groovy-qualification",
        ])
        .output()?;
    assert!(!without_plan.status.success());
    let publish_plan = Command::new(xtask)
        .args([
            "release-version",
            "--tag",
            "groovy-v0.1.0-rc.1",
            "--plan-only",
        ])
        .output()?;
    ensure!(
        publish_plan.status.success(),
        "{}",
        String::from_utf8_lossy(&publish_plan.stderr)
    );
    let publish_plan: Value = serde_json::from_slice(&publish_plan.stdout)?;
    assert_eq!(hosted, publish_plan);
    let rejected = Command::new(xtask)
        .env("RELEASE_VERSION", version)
        .args([
            "bundle",
            "--product",
            "jvm",
            "--groovy-qualification",
            "--channel",
            "preview",
            "--platform",
            "macos",
            "--signing",
            "off",
            "--dry-run",
        ])
        .output()?;
    assert!(!rejected.status.success());
    assert!(String::from_utf8_lossy(&rejected.stderr).contains("require macOS signing"));
    Ok(())
}
