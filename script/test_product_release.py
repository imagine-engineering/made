"""Non-publishing release policy tests. No GitHub writes or live signing."""
import contextlib
import importlib.machinery
import importlib.util
import hashlib
import io
import json
import os
from pathlib import Path
import plistlib
import shutil
import subprocess
import sys
import tarfile
import tempfile
import unittest
from unittest.mock import patch

import product_release as release


DECISION = {
    "preparation_scope": "full",
    "product_id": "rust", "display_name": "Copper", "update_namespace": "rust",
    "tag": "copper-v0.1.0-rc.1", "version": "0.1.0-rc.1", "channel": "preview", "prerelease": True,
    "commit_sha": "a" * 40, "required_ci_workflows": ["run_tests.yml"],
}


def run(**changes):
    result = {"id": 10, "head_sha": DECISION["commit_sha"], "head_branch": "main", "event": "push",
              "path": ".github/workflows/run_tests.yml", "repository": {"full_name": "owner/repo"},
              "head_repository": {"full_name": "owner/repo"}, "status": "completed", "conclusion": "success",
              "html_url": "https://github.com/owner/repo/actions/runs/10"}
    result.update(changes)
    return result


def draft(**changes):
    result = {"id": 1, "draft": True, "tag_name": DECISION["tag"], "target_commitish": DECISION["commit_sha"],
              "body": release.marker(DECISION), "prerelease": True, "published_at": None, "assets": []}
    result.update(changes)
    return result


def published_release(version, scope="full"):
    decision = dict(DECISION, version=version, tag="copper-v" + version,
                    channel="preview" if "-" in version else "stable", prerelease="-" in version,
                    preparation_scope=scope)
    names = list(release.verification_asset_names(f"rust-{version}"))
    names += [f"rust-{version}-macos-aarch64.dmg", "verification-rust-macos-aarch64.json"]
    if scope == "full":
        linux = f"rust-{version}-linux-x86_64.tar.gz"
        names += [linux, linux + ".asc", linux + ".pub", "verification-rust-linux-x86_64.json",
                  f"rust-{version}-windows-x86_64.exe", "verification-rust-windows-x86_64.json"]
    elif scope == release.MIXED_PREVIEW_SCOPE:
        names += [f"rust-{version}-linux-x86_64-unsigned-manual-install.tar.gz", "verification-rust-linux-x86_64.json",
                  f"rust-{version}-windows-x86_64-unsigned-manual-install.exe", "verification-rust-windows-x86_64.json"]
    return dict(draft(), tag_name=decision["tag"], draft=False, published_at="date", prerelease=decision["prerelease"],
                body=release.marker(decision) + "\n" + release.ready_marker(decision),
                assets=[{"name": name, "state": "uploaded", "digest": "sha256:" + "a" * 64} for name in names])


class LinuxBundleSmoke(unittest.TestCase):
    @unittest.skipUnless(os.name == "posix", "requires POSIX package executables")
    def test_stable_and_preview_archive_roots(self):
        smoke_script = Path(__file__).resolve().with_name("smoke-product-bundle")
        for channel, version, bundle_root, display_name, bundle_identifier, scope in (
            ("stable", "0.1.1", "copper.app", "Copper", "dev.ideflavors.rust", "full"),
            ("preview", "0.1.1-rc.1", "copper-preview.app", "Copper Preview",
             "dev.ideflavors.rust.preview", release.MIXED_PREVIEW_SCOPE),
        ):
            with self.subTest(channel=channel), tempfile.TemporaryDirectory() as temporary:
                directory = Path(temporary)
                target = "x86_64-unknown-linux-gnu"
                package_dir = directory / "target" / "release"
                package_dir.mkdir(parents=True)
                application = directory / bundle_root
                desktop = application / "share/applications" / f"{bundle_identifier}.desktop"
                desktop.parent.mkdir(parents=True)
                desktop.write_text(f"[Desktop Entry]\nName={display_name}\nExec=copper %U\n")
                for name, contents in (
                    ("bin/copper", '#!/bin/sh\n[ "$1" = --version ] || exit 1\n'
                     f'printf "%s\\n" "{display_name} {version} (test)"\n'),
                    ("libexec/copper-editor", '#!/bin/sh\n[ "$1" = --help ]\n'),
                ):
                    executable = application / name
                    executable.parent.mkdir()
                    executable.write_text(contents)
                    executable.chmod(0o755)
                archive = package_dir / f"rust-{version}-linux-x86_64.tar.gz"
                with tarfile.open(archive, "w:gz") as bundle:
                    bundle.add(application, arcname=bundle_root)

                plan = {
                    "commit_sha": DECISION["commit_sha"], "product_id": "rust", "platform": "linux",
                    "target": target, "channel": channel, "version": version, "display_name": display_name,
                    "application_features": ["agentic-tools", "rust-tools"], "remote_server_features": ["rust-tools"],
                    "artifact_name": archive.name, "preparation_scope": scope, "target_dir": str(package_dir.parent),
                    "executable_name": "copper", "bundle_identifier": bundle_identifier, "update_namespace": "rust",
                    "signing": "off",
                }
                plan_file = directory / "plan.json"
                plan_file.write_text(json.dumps(plan))
                environment = dict(os.environ, CARGO_TARGET_DIR=plan["target_dir"], RELEASE_VERSION=version,
                                   RELEASE_TAG=f"copper-v{version}", RELEASE_PREPARATION_SCOPE=scope,
                                   ZED_RELEASE_CHANNEL=channel, ZED_PRODUCT_SIGNING="off",
                                   ZED_PRODUCT_ARTIFACT_NAME=archive.name,
                                   ZED_PRODUCT_APP_FEATURES=",".join(plan["application_features"]),
                                   ZED_PRODUCT_REMOTE_FEATURES=",".join(plan["remote_server_features"]))
                result = subprocess.run(
                    [sys.executable, str(smoke_script), "--product", "rust", "--platform", "linux",
                     "--target", target, "--plan", str(plan_file), "--commit-sha", DECISION["commit_sha"]],
                    env=environment, capture_output=True, text=True, timeout=30,
                )
                self.assertEqual(result.returncode, 0, result.stderr)
                receipt_file = package_dir / "verification-rust-linux-x86_64.json"
                if channel == "preview":
                    receipt = json.loads(receipt_file.read_text())
                    self.assertTrue(receipt["smoke_passed"])
                    self.assertEqual(receipt["sha256"], hashlib.sha256(archive.read_bytes()).hexdigest())
                    plan_file.write_text(json.dumps(dict(plan, qualification_only=True)))
                    environment["RELEASE_TAG"] = ""
                    result = subprocess.run(result.args, env=environment, capture_output=True, text=True, timeout=30)
                    self.assertEqual(result.returncode, 0, result.stderr)
                    receipt = json.loads(receipt_file.read_text())
                    self.assertEqual(receipt["tag"], "")
                    self.assertTrue(receipt["qualification_only"])
                else:
                    self.assertFalse(receipt_file.exists())


class GroovyLinuxBundleSmoke(unittest.TestCase):
    def test_groovy_preview_archive_and_tagless_receipt(self):
        script = Path(__file__).resolve().with_name("smoke-product-bundle")
        loader = importlib.machinery.SourceFileLoader("smoke_product_bundle", str(script))
        smoke = importlib.util.module_from_spec(importlib.util.spec_from_loader(loader.name, loader))
        loader.exec_module(smoke)
        cases = (
            ("jvm", "Groovy Preview", "groovy", "preview", "0.1.0-rc.1", release.MIXED_PREVIEW_SCOPE),
        )
        for product, display, executable, channel, version, scope in cases:
            with self.subTest(product=product, channel=channel), tempfile.TemporaryDirectory() as temporary:
                root = Path(temporary)
                target = "x86_64-unknown-linux-gnu"
                release_dir = root / "release"
                release_dir.mkdir()
                suffix = "" if channel == "stable" else f"-{channel}"
                application = root / f"{executable}{suffix}.app"
                identifier = "dev.ideflavors." + product + (".preview" if channel == "preview" else "")
                scheme = f"ide-{product}"
                desktop = application / "share/applications" / f"{identifier}.desktop"
                desktop.parent.mkdir(parents=True)
                desktop.write_text(
                    f"[Desktop Entry]\nName={display}\nExec={executable} %U\nIcon={executable}\n"
                    f"MimeType=x-scheme-handler/{scheme};\n"
                )
                cli = application / "bin" / executable
                editor = application / "libexec" / f"{executable}-editor"
                for binary in (cli, editor):
                    binary.parent.mkdir()
                    binary.write_bytes(b"\x7fELF\x02\x01" + bytes(12) + b"\x3e\x00")
                icon_set = Path("assets/product_flavors") / product
                icon_sources = {512: icon_set / "app-icon.png", 1024: icon_set / "app-icon@2x.png"}
                icon_sources.update({int(path.stem.rsplit("-", 1)[1]): path
                                     for path in (icon_set / "icons").glob("app-icon-*.png")})
                for size, source in icon_sources.items():
                    path = application / f"share/icons/hicolor/{size}x{size}/apps/{executable}.png"
                    path.parent.mkdir(parents=True)
                    shutil.copyfile(source, path)
                archive = release_dir / f"{product}-{version}-linux-x86_64-unsigned-manual-install.tar.gz"
                with tarfile.open(archive, "w:gz") as bundle:
                    bundle.add(application, arcname=application.name)
                plan = {
                    "commit_sha": DECISION["commit_sha"], "product_id": product, "platform": "linux",
                    "target": target, "channel": channel, "version": version, "display_name": display,
                    "application_features": ["agentic-tools"], "remote_server_features": [f"{product}-tools"],
                    "artifact_name": archive.name, "preparation_scope": scope, "target_dir": str(root),
                    "executable_name": executable, "bundle_identifier": identifier, "update_namespace": product,
                    "url_scheme": scheme, "signing": "off", "qualification_only": True,
                }
                plan_file = root / "plan.json"
                plan_file.write_text(json.dumps(plan))
                environment = dict(CARGO_TARGET_DIR=str(root), RELEASE_VERSION=version,
                                   RELEASE_TAG="", RELEASE_PREPARATION_SCOPE=scope,
                                   ZED_RELEASE_CHANNEL=channel, ZED_PRODUCT_SIGNING="off",
                                   ZED_PRODUCT_ARTIFACT_NAME=archive.name,
                                   ZED_PRODUCT_APP_FEATURES=",".join(plan["application_features"]),
                                   ZED_PRODUCT_REMOTE_FEATURES=",".join(plan["remote_server_features"]))
                argv = [str(script), "--product", product, "--platform", "linux", "--target", target,
                        "--plan", str(plan_file), "--commit-sha", DECISION["commit_sha"]]
                with patch.dict(os.environ, environment), patch.object(sys, "argv", argv), \
                        patch.object(smoke, "check_launch") as launch:
                    smoke.main()
                    launch.assert_called_once()
                    self.assertEqual(launch.call_args.args[0].name, executable)
                    self.assertEqual(launch.call_args.args[1].name, editor.name)
                receipt_path = release_dir / f"verification-{product}-linux-x86_64.json"
                receipt = json.loads(receipt_path.read_text())
                self.assertTrue(receipt["smoke_passed"])
                self.assertEqual(receipt["sha256"], release.checksum(archive))
                self.assertTrue(receipt["product_identity_and_artwork_verified"])
                self.assertTrue(receipt["qualification_only"])
                self.assertEqual(receipt["tag"], "")


class GroovyMacosBundleSmoke(unittest.TestCase):
    def test_groovy_macos_lipo_verify_arch_argument_order(self):
        script = Path(__file__).resolve().with_name("smoke-product-bundle")
        loader = importlib.machinery.SourceFileLoader("smoke_product_bundle", str(script))
        smoke = importlib.util.module_from_spec(importlib.util.spec_from_loader(loader.name, loader))
        loader.exec_module(smoke)
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            target = "aarch64-apple-darwin"
            version = "0.1.0-rc.1"
            display = "Groovy Preview"
            executable = "groovy"
            identifier = "dev.ideflavors.jvm.preview"
            release_dir = root / "release"
            release_dir.mkdir()
            artifact = release_dir / f"jvm-{version}-macos-aarch64.dmg"
            artifact.write_bytes(b"dmg")
            plan = {
                "commit_sha": DECISION["commit_sha"], "product_id": "jvm", "platform": "macos",
                "target": target, "channel": "preview", "version": version, "display_name": display,
                "application_features": ["agentic-tools", "jvm-tools"], "remote_server_features": ["jvm-tools"],
                "artifact_name": artifact.name, "preparation_scope": release.MIXED_PREVIEW_SCOPE,
                "target_dir": str(root), "executable_name": executable, "bundle_identifier": identifier,
                "update_namespace": "jvm", "url_scheme": "ide-jvm", "signing": "off",
                "macos_minimum_system_version": "13.3",
            }
            plan_file = root / "plan.json"
            plan_file.write_text(json.dumps(plan))
            icon_set = Path("assets/product_flavors/jvm")
            lipo_calls = []
            otool_calls = []

            def fake_run(arguments, **kwargs):
                command = arguments[0]
                if command == "ditto":
                    application = Path(arguments[2])
                    resources = application / "Contents/Resources"
                    macos = application / "Contents/MacOS"
                    git_core = resources / "git/libexec/git-core"
                    resources.mkdir(parents=True)
                    macos.mkdir(parents=True)
                    git_core.mkdir(parents=True)
                    shutil.copyfile(icon_set / "app-icon.png", resources / "product-app-icon.png")
                    if (icon_set / "app-icon.icns").is_file():
                        shutil.copyfile(icon_set / "app-icon.icns", resources / "product-app-icon.icns")
                        shutil.copyfile(icon_set / "app-icon.icns", resources / "Document.icns")
                    metadata = {
                        "CFBundleName": display,
                        "CFBundleIdentifier": identifier,
                        "CFBundleExecutable": executable,
                        "CFBundleShortVersionString": "0.1.0",
                        "ProductReleaseVersion": version,
                        "CFBundleVersion": "0.1.0",
                        "LSMinimumSystemVersion": "13.3",
                    }
                    if (icon_set / "app-icon.icns").is_file():
                        metadata["CFBundleIconFile"] = "product-app-icon.icns"
                    with (application / "Contents/Info.plist").open("wb") as handle:
                        plistlib.dump(metadata, handle)
                    (macos / "cli").write_bytes(b"")
                    (macos / executable).write_bytes(b"")
                    return subprocess.CompletedProcess(arguments, 0, "", "")
                if command.endswith("/launch-git"):
                    if arguments[1] == "--version":
                        return subprocess.CompletedProcess(arguments, 0, "git version 2.47.0\n", "")
                    if arguments[1] == "--exec-path":
                        git_core = Path(command).parent / "libexec/git-core"
                        return subprocess.CompletedProcess(arguments, 0, f"{git_core}\n", "")
                    return subprocess.CompletedProcess(arguments, 0, "", "")
                if command == "otool":
                    otool_calls.append(list(arguments))
                    stdout = (
                        f"{arguments[2]}:\n"
                        "\t/System/Library/Frameworks/CoreFoundation.framework/Versions/A/CoreFoundation (compatibility version 150.0.0, current version 2420.0.0)\n"
                        "\t/usr/lib/libSystem.B.dylib (compatibility version 1.0.0, current version 1345.100.2)\n"
                        "\t@rpath/libswiftCore.dylib (compatibility version 1.0.0, current version 5.10.0)\n"
                    )
                    return subprocess.CompletedProcess(arguments, 0, stdout, "")
                if command == "lipo":
                    lipo_calls.append(list(arguments))
                    return subprocess.CompletedProcess(arguments, 0, "", "")
                return subprocess.CompletedProcess(arguments, 0, "", "")

            environment = dict(
                CARGO_TARGET_DIR=str(root), RELEASE_VERSION=version, RELEASE_TAG="",
                RELEASE_PREPARATION_SCOPE=release.MIXED_PREVIEW_SCOPE, ZED_RELEASE_CHANNEL="preview",
                ZED_PRODUCT_SIGNING="off", ZED_PRODUCT_ARTIFACT_NAME=artifact.name,
                ZED_PRODUCT_APP_FEATURES=",".join(plan["application_features"]),
                ZED_PRODUCT_REMOTE_FEATURES=",".join(plan["remote_server_features"]),
            )
            argv = [str(script), "--product", "jvm", "--platform", "macos", "--target", target,
                    "--plan", str(plan_file), "--commit-sha", DECISION["commit_sha"]]
            with patch.dict(os.environ, environment), patch.object(sys, "argv", argv), \
                    patch.object(smoke, "run", side_effect=fake_run), \
                    patch.object(smoke, "check_launch") as launch:
                smoke.main()
                launch.assert_called_once()
            self.assertEqual(len(otool_calls), 2)
            for call, binary_name in zip(otool_calls, ("cli", executable)):
                self.assertEqual(call[:2], ["otool", "-L"])
                self.assertTrue(call[2].endswith(f"/Contents/MacOS/{binary_name}"), call)
            self.assertEqual(len(lipo_calls), 2)
            for call, binary_name in zip(lipo_calls, ("cli", executable)):
                self.assertEqual(call[0], "lipo")
                self.assertTrue(call[1].endswith(f"/Contents/MacOS/{binary_name}"), call)
                self.assertEqual(call[2:], ["-verify_arch", "arm64"])

    def test_macos_smoke_rejects_non_system_dylibs(self):
        script = Path(__file__).resolve().with_name("smoke-product-bundle")
        loader = importlib.machinery.SourceFileLoader("smoke_product_bundle", str(script))
        smoke = importlib.util.module_from_spec(importlib.util.spec_from_loader(loader.name, loader))
        loader.exec_module(smoke)
        binary = Path("/tmp/Groovy Preview.app/Contents/MacOS/groovy")
        for bad_dependency in (
            "/opt/homebrew/opt/freetype/lib/libfreetype.6.dylib",
            "/usr/local/lib/libfreetype.6.dylib",
            "@rpath/libfreetype.6.dylib",
            "/usr/lib/../opt/homebrew/lib/libfreetype.6.dylib",
        ):
            with self.subTest(dependency=bad_dependency):
                stdout = (
                    f"{binary}:\n"
                    "\t/usr/lib/libSystem.B.dylib (compatibility version 1.0.0, current version 1345.100.2)\n"
                    f"\t{bad_dependency} (compatibility version 27.0.0, current version 27.2.0)\n"
                )
                with patch.object(smoke, "run", return_value=subprocess.CompletedProcess(["otool", "-L", str(binary)], 0, stdout, "")):
                    with self.assertRaisesRegex(RuntimeError, "Non-system macOS dynamic library dependencies"):
                        smoke.check_macos_dynamic_libraries(binary)
        with patch.object(smoke, "run", return_value=subprocess.CompletedProcess(["otool", "-L", str(binary)], 0, f"{binary}:\n", "")):
            with self.assertRaisesRegex(RuntimeError, "Empty macOS dynamic library inventory"):
                smoke.check_macos_dynamic_libraries(binary)


class Eligibility(unittest.TestCase):
    def test_exact_commit_success_and_latest_attempt(self):
        self.assertEqual(release.eligible_ci([run()], DECISION, "owner/repo", "run_tests.yml")["id"], 10)
        for change in ({"head_sha": "b" * 40}, {"head_branch": "release"}, {"event": "pull_request"},
                       {"path": ".github/workflows/other.yml"}, {"head_repository": {"full_name": "fork/repo"}},
                       {"repository": {"full_name": "fork/repo"}}, {"conclusion": "failure"},
                       {"status": "in_progress"}, {"conclusion": "cancelled"}, {"conclusion": "skipped"}):
            with self.subTest(change=change), self.assertRaises(ValueError):
                release.eligible_ci([run(**change)], DECISION, "owner/repo", "run_tests.yml")
        with self.assertRaises(ValueError):
            release.eligible_ci([run(), run(id=11, conclusion="failure")], DECISION, "owner/repo", "run_tests.yml")
        with self.assertRaises(ValueError):
            release.eligible_ci([run(run_attempt=1), run(run_attempt=2, conclusion="failure")], DECISION, "owner/repo", "run_tests.yml")

    def test_remote_annotated_tag_peels_to_exact_commit(self):
        reference = {"type": "tag", "sha": "tag-object"}
        with patch.object(release, "api", return_value={"object": {"type": "commit", "sha": DECISION["commit_sha"]}}):
            self.assertEqual(release.peel_tag("owner/repo", reference), DECISION["commit_sha"])
        with self.assertRaises(ValueError):
            release.peel_tag("owner/repo", {"type": "tree", "sha": "invalid"})
        with patch.object(release, "tag_reference", return_value=None):
            with self.assertRaisesRegex(ValueError, "tag was removed"):
                release.check_tag("owner/repo", DECISION)

    def test_copper_requires_tag_main_and_exact_ci_without_enablement(self):
        with patch.object(release, "repository", return_value="owner/repo"), \
                patch.dict(os.environ, RELEASE_GATES="{}"), \
                patch.object(release, "check_tag") as check_tag, \
                patch.object(release, "api", side_effect=[{"sha": "main"}, {"status": "ahead"}]), \
                patch.object(release, "pages", return_value=[run()]), \
                patch.object(release, "existing_release", return_value=None):
            self.assertEqual(release.guard(DECISION)[0], "owner/repo")
            check_tag.assert_called_once()
        with patch.object(release, "tag_reference", return_value={"object": {"type": "commit", "sha": "b" * 40}}):
            with self.assertRaisesRegex(ValueError, "tag changed"):
                release.check_tag("owner/repo", DECISION)
        with patch.object(release, "repository", return_value="owner/repo"), \
                patch.dict(os.environ, RELEASE_GATES="{}"), \
                patch.object(release, "check_tag"), \
                patch.object(release, "api", side_effect=[{"sha": "main"}, {"status": "diverged"}]):
            with self.assertRaisesRegex(ValueError, "main history"):
                release.guard(DECISION)

    def test_forge_still_requires_its_release_gate(self):
        forge = dict(DECISION, product_id="game", release_gate_variable="FORGE_RELEASE_ENABLED")
        with patch.dict(os.environ, RELEASE_GATES="{}"), patch.object(release, "api") as api:
            with self.assertRaisesRegex(ValueError, "FORGE_RELEASE_ENABLED"):
                release.check_release_ci("owner/repo", forge)
            api.assert_not_called()
        with patch.dict(os.environ, RELEASE_GATES='{"FORGE_RELEASE_ENABLED":"true"}'), \
                patch.object(release, "api", side_effect=[{"sha": "main"}, {"status": "ahead"}]), \
                patch.object(release, "pages", return_value=[run()]):
            self.assertEqual(release.check_release_ci("owner/repo", forge)[0]["id"], 10)

    def test_api_failures_do_not_expose_credentials(self):
        from types import SimpleNamespace
        with patch.object(release.subprocess, "run", return_value=SimpleNamespace(returncode=1, stderr=b"HTTP 403 PRIVATE_TOKEN", stdout=b"")):
            with self.assertRaises(RuntimeError) as error:
                release.api("repos/owner/repo/releases")
            self.assertNotIn("PRIVATE_TOKEN", str(error.exception))
        with patch.object(release.subprocess, "run", return_value=SimpleNamespace(returncode=1, stderr=b"HTTP 404", stdout=b"")):
            self.assertIsNone(release.api("repos/owner/repo/releases/tags/absent", optional=True))

    def test_wrong_repository_fails(self):
        with patch.dict(os.environ, GITHUB_REPOSITORY="owner/repo"), patch.object(release, "command", return_value="https://github.com/fork/repo.git"):
            with self.assertRaisesRegex(ValueError, "workflow repository"):
                release.repository()


class HostedProductQualification(unittest.TestCase):
    def test_uses_a_tagless_matrix_and_refuses_to_publish_qualification_receipts(self):
        targets = {
            "macos": ("aarch64-apple-darwin", "aarch64", "dmg"),
            "linux": ("x86_64-unknown-linux-gnu", "x86_64", "tar.gz"),
            "windows": ("x86_64-pc-windows-msvc", "x86_64", "exe"),
        }
        rows = [
            {"platform": platform, "target": target, "artifact": f"jvm-{platform}-{arch}",
             "artifact_path": f"target/products/jvm/release/jvm-0.1.0-rc.1-{platform}-{arch}.{extension}",
             "artifact_name": f"jvm-0.1.0-rc.1-{platform}-{arch}.{extension}",
             "plan_file": f"jvm-{platform}.json"}
            for platform, (target, arch, extension) in targets.items()
        ]
        plan = dict(DECISION, product_id="jvm", update_namespace="jvm", matrix={"include": rows})
        groovy = next(product for product in release.catalog_products() if product["id"] == "jvm")
        with tempfile.TemporaryDirectory() as temporary, contextlib.chdir(temporary), \
                patch.dict(os.environ, GITHUB_EVENT_NAME="workflow_dispatch",
                           GITHUB_SHA=DECISION["commit_sha"], GITHUB_OUTPUT="outputs"), \
                patch.object(release, "catalog_products", return_value=[groovy]), \
                patch.object(release, "command", side_effect=[DECISION["commit_sha"], json.dumps(plan)]) as command, \
                patch.object(release, "api") as api:
            release.qualify_product("jvm", "0.1.0-rc.1", DECISION["commit_sha"], "prerelease")
            self.assertIn("--groovy-qualification", command.call_args.args)
            api.assert_not_called()
            result = release.load_decision()
            self.assertEqual(result["tag"], "")
            self.assertTrue(result["qualification_only"])
            self.assertIn('signed_platforms=["macos"]', Path("outputs").read_text())
            for row in result["matrix"]["include"]:
                self.assertTrue(row["upload_artifact"].startswith("QUALIFICATION-"))
                self.assertIn(row["artifact_name"], row["artifact_path"])
                if row["platform"] == "macos":
                    self.assertEqual(row["signing"], "required")
                else:
                    self.assertEqual(row["signing"], "off")
                    self.assertIn("-unsigned-manual-install.", row["artifact_name"])
            with patch.dict(os.environ, EXPECTED_COMMIT=result["commit_sha"], EXPECTED_PRODUCT="jvm",
                            EXPECTED_TAG="", EXPECTED_SCOPE=result["preparation_scope"]):
                with self.assertRaisesRegex(ValueError, "qualification or development"):
                    release.checked_decision()

    def test_wrong_event_or_mismatched_version_cannot_qualify(self):
        with patch.dict(os.environ, GITHUB_EVENT_NAME="push"), patch.object(release, "command") as command:
            with self.assertRaisesRegex(ValueError, "manual run"):
                release.qualify_product("jvm", "0.1.0-rc.1", DECISION["commit_sha"], "prerelease")
            command.assert_not_called()
        with patch.dict(os.environ, GITHUB_EVENT_NAME="workflow_dispatch", GITHUB_SHA=DECISION["commit_sha"]), \
                patch.object(release, "command", return_value=DECISION["commit_sha"]) as command:
            with self.assertRaisesRegex(ValueError, "version must match"):
                release.qualify_product("jvm", "0.1.0", DECISION["commit_sha"], "prerelease")
            command.assert_called_once_with("git", "rev-parse", "HEAD")

    def test_stable_qualification_uses_only_signed_macos_and_has_no_release_authority(self):
        for product_id, prefix in (("rust", "copper-v"), ("jvm", "groovy-v")):
            row = {"platform": "macos", "target": release.APPLE_SILICON_TARGET,
                   "artifact": f"{product_id}-macos-aarch64", "plan_file": "macos.json"}
            decision = dict(DECISION, product_id=product_id, channel="stable", prerelease=False,
                            tag=prefix + "0.1.0", version="0.1.0", matrix={"include": [row]})
            with self.subTest(product_id=product_id), tempfile.TemporaryDirectory() as temporary, \
                    contextlib.chdir(temporary), patch.dict(os.environ, GITHUB_EVENT_NAME="workflow_dispatch",
                       GITHUB_SHA=DECISION["commit_sha"], GITHUB_OUTPUT="outputs"), \
                    patch.object(release, "catalog_products", return_value=[{"id": product_id, "release_tag_prefix": prefix}]), \
                    patch.object(release, "command", side_effect=[DECISION["commit_sha"], json.dumps(decision), "{}"]) as command, \
                    patch.object(release, "api") as api:
                release.qualify_product(product_id, "0.1.0", DECISION["commit_sha"], "stable")
                self.assertIn("macos-only", command.call_args.args)
                self.assertEqual("--groovy-qualification" in command.call_args.args, product_id == "jvm")
                release.bundle_plans()
                result = release.load_decision()
                self.assertEqual(result["tag"], "")
                self.assertTrue(result["qualification_only"])
                self.assertEqual(result["matrix"]["include"][0]["signing"], "required")
                self.assertTrue(json.loads(Path("release-bundle-plans/macos.json").read_text())["qualification_only"])
                with patch.dict(os.environ, EXPECTED_COMMIT=result["commit_sha"], EXPECTED_PRODUCT=product_id,
                                EXPECTED_TAG="", EXPECTED_SCOPE="macos-only"):
                    with self.assertRaisesRegex(ValueError, "qualification or development"):
                        release.create_product_tag(product_id, product_id)
                    with self.assertRaisesRegex(ValueError, "qualification or development"):
                        release.draft()
                api.assert_not_called()


class DraftSafety(unittest.TestCase):
    def test_draft_lookup_does_not_depend_on_published_tag_endpoint(self):
        with patch.object(release, "api", return_value=None), patch.object(release, "pages", return_value=[draft()]):
            self.assertEqual(release.existing_release("owner/repo", DECISION["tag"])["id"], 1)
        with patch.object(release, "api", return_value=None), patch.object(release, "pages", return_value=[draft(), draft(id=2)]):
            with self.assertRaisesRegex(ValueError, "multiple releases"):
                release.existing_release("owner/repo", DECISION["tag"])

    def test_only_owned_unpublished_matching_draft_can_resume(self):
        release.check_draft(None, DECISION)
        release.check_draft(draft(), DECISION)
        for change in ({"draft": False}, {"published_at": "date"}, {"target_commitish": "b" * 40},
                       {"tag_name": "groovy-v0.1.0"}, {"body": "unowned draft"}, {"prerelease": False}):
            with self.subTest(change=change), self.assertRaises(ValueError):
                release.check_draft(draft(**change), DECISION)

    def test_partial_resume_requires_exact_asset_digests(self):
        hashes = {"rust-0.1.0.dmg": "1234", "verification.json": "4567"}
        asset = {"name": "rust-0.1.0.dmg", "state": "uploaded", "digest": "sha256:1234"}
        self.assertEqual(release.verify_remote_assets([asset], hashes), {asset["name"]})
        for changes in ({"digest": "sha256:different"}, {"digest": None}, {"name": "jvm-0.1.0.dmg"}, {"state": "starter"}):
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                release.verify_remote_assets([dict(asset, **changes)], hashes)
        with self.assertRaises(ValueError):
            release.verify_remote_assets([asset, asset], hashes)

    def test_packaged_evidence_binds_commit_version_channel_product_and_hash(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            row = {"platform": "macos", "target": "aarch64-apple-darwin", "artifact": "rust-macos-aarch64",
                   "artifact_suffix": "macos-aarch64.dmg", "plan_file": "rust-macos-aarch64.json"}
            decision = dict(DECISION, matrix={"include": [row]})
            filename = f"rust-{decision['version']}-macos-aarch64.dmg"
            row["artifact_name"] = filename
            plan = {**release.identity(decision), "platform": "macos", "target": row["target"], "signing": "required", "artifact_name": filename}
            receipt = {**release.identity(decision), "platform": "macos", "signing": "required", "artifact_name": filename, "signing_identity": "fixture identity"}
            receipt["macos_verification"] = {
                kind: {"stapled_ticket_validated": True, "gatekeeper_assessed": True,
                       "signature": {"timestamp": "fixture"}, "nested_code": ["fixture"], "entitlements": {"fixture": True}}
                for kind in ("application", "dmg")}
            (root / filename).write_bytes(b"package fixture, not signed")
            receipt["sha256"] = release.checksum(root / filename)
            receipt_path = root / "verification-rust-macos-aarch64.json"
            receipt_path.write_text(json.dumps(receipt))
            with patch.object(release.Path, "read_text", autospec=True) as read:
                def text(path, *args, **kwargs):
                    return json.dumps(plan if path.name == row["plan_file"] else receipt)
                read.side_effect = text
                assets, _ = release.package_inventory(decision, root)
                self.assertEqual(assets, {
                    f"{decision['tag']}-macos-aarch64.dmg": root / filename,
                    f"{decision['tag']}-macos-aarch64-verification.json": receipt_path,
                })
                for key, value in (("commit_sha", "b" * 40), ("product_id", "jvm"), ("version", "0.2.0"), ("channel", "stable"), ("signing", "off"), ("sha256", "bad")):
                    bad = dict(receipt, **{key: value})
                    read.side_effect = lambda path, *args, **kwargs: json.dumps(plan if path.name == row["plan_file"] else bad)
                    with self.subTest(key=key), self.assertRaises(ValueError):
                        release.package_inventory(decision, root)
                for verification in ({}, {"application": receipt["macos_verification"]["application"]},
                                     {**receipt["macos_verification"], "application": {"stapled_ticket_validated": False}}):
                    bad = dict(receipt, macos_verification=verification)
                    read.side_effect = lambda path, *args, **kwargs: json.dumps(plan if path.name == row["plan_file"] else bad)
                    with self.subTest(verification=verification), self.assertRaises(ValueError):
                        release.package_inventory(decision, root)
                read.side_effect = text
                (root / "unrelated.exe").write_bytes(b"extra")
                with self.assertRaisesRegex(ValueError, "inventory"):
                    release.package_inventory(decision, root)

    def test_draft_operation_never_publishes_and_rechecks_before_upload(self):
        with tempfile.TemporaryDirectory() as directory, patch.object(release, "load_decision", return_value=DECISION), \
                patch.dict(os.environ, EXPECTED_COMMIT=DECISION["commit_sha"], EXPECTED_PRODUCT="rust", EXPECTED_TAG=DECISION["tag"], EXPECTED_SCOPE="full", GITHUB_RUN_ID="123"), \
                patch.object(release, "guard", return_value=("owner/repo", [run()])) as guard, \
                patch.object(release, "package_inventory", return_value=({"package": Path("package")}, [])), \
                patch.object(release, "release_notes", return_value="notes"), \
                patch.object(release, "existing_release", return_value=None), \
                patch.object(release, "checksum", return_value="digest"), \
                patch.object(release, "command") as command, \
                patch.object(release, "upload_asset"), \
                patch.object(release, "api") as api:
            previous = Path.cwd()
            os.chdir(directory)
            try:
                Path("release-artifacts").mkdir()
                assets = [{"name": name, "state": "uploaded", "digest": "sha256:digest"} for name in ("package", "copper-v0.1.0-rc.1-verification.json", "copper-v0.1.0-rc.1-SHA256SUMS")]
                api.side_effect = [draft(), draft(), draft(), draft(), draft(assets=assets), draft(assets=assets)]
                with contextlib.redirect_stdout(io.StringIO()):
                    release.draft()
                self.assertGreaterEqual(guard.call_count, 5)
                payloads = [call.args[2] for call in api.call_args_list if len(call.args) == 3]
                self.assertTrue(payloads[0]["draft"])
                self.assertTrue(payloads[0]["prerelease"])
                self.assertEqual(payloads[0]["make_latest"], "false")
                self.assertTrue(all(payload.get("draft", True) for payload in payloads))
                self.assertFalse(any("tag" in call.args[:2] or "push" in call.args for call in command.call_args_list))
            finally:
                os.chdir(previous)

    def test_published_release_race_stops_before_upload(self):
        # The same check executes before every upload, not just before builds start.
        with self.assertRaisesRegex(ValueError, "already published"):
            release.check_draft(draft(draft=False), DECISION)


class TagPushAndDraft(unittest.TestCase):
    def setUp(self):
        products = release.catalog_products()
        self.enterContext(patch.object(release, "catalog_products", return_value=products))
        self.directory = self.enterContext(tempfile.TemporaryDirectory())
        self.root = Path(self.directory)
        self.addCleanup(os.chdir, Path.cwd())
        os.chdir(self.root)
        self.row = {
            "platform": "macos", "target": "aarch64-apple-darwin",
            "artifact": "rust-macos-aarch64", "plan_file": "rust-macos-aarch64.json",
            "artifact_name": "rust-0.1.0-rc.1-macos-aarch64.dmg",
        }
        self.decision = dict(DECISION, preparation_scope="macos-only", signing="required",
                             matrix={"include": [self.row]}, repository="owner/repo")
        self.live = None
        self.event = {"ref": f"refs/tags/{DECISION['tag']}", "after": DECISION["commit_sha"],
                      "deleted": False, "forced": False, "repository": {"full_name": "owner/repo"}}
        self.event_path = self.root / "event.json"
        self.event_path.write_text(json.dumps(self.event))
        self.enterContext(patch.dict(
            os.environ, GITHUB_EVENT_NAME="push", GITHUB_REF_TYPE="tag", GITHUB_REF_NAME=DECISION["tag"],
            GITHUB_EVENT_PATH=str(self.event_path), GITHUB_SHA=DECISION["commit_sha"],
            GITHUB_REF=f"refs/tags/{DECISION['tag']}", RELEASE_GATES="{}", GITHUB_RUN_ID="123",
            EXPECTED_COMMIT=DECISION["commit_sha"], EXPECTED_PRODUCT="rust", EXPECTED_TAG=DECISION["tag"],
            EXPECTED_SCOPE="macos-only",
        ))
        self.enterContext(patch.object(release, "repository", return_value="owner/repo"))
        self.api = self.enterContext(patch.object(release, "api", side_effect=self.github))
        self.ci = self.enterContext(patch.object(release, "eligible_ci", wraps=release.eligible_ci))
        self.runs = [run()]
        self.enterContext(patch.object(release, "pages", side_effect=self.page))
        self.tag_sha = DECISION["commit_sha"]
        self.changes = []
        self.uploaded = []
        self.real_upload = release.upload_asset
        self.upload = self.enterContext(patch.object(release, "upload_asset", side_effect=self.store_asset))
        self.enterContext(patch.object(release, "release_notes", return_value="Product notes"))

    def page(self, path):
        if path.endswith("/releases"):
            return [self.live.copy()] if self.live else []
        return self.runs

    def github(self, path, method="GET", payload=None, **kwargs):
        if method != "GET":
            self.changes.append((path, method, payload))
        if path.endswith("/git/refs") and method == "POST":
            self.assertIsNone(self.tag_sha)
            self.assertEqual(payload["ref"], f"refs/tags/{self.decision['tag']}")
            self.tag_sha = payload["sha"]
            return {"object": {"type": "commit", "sha": self.tag_sha}}
        if path.endswith("/releases") and method == "POST":
            self.assertTrue(payload["draft"])
            self.live = dict(payload, id=42, assets=[], published_at=None,
                             upload_url="https://uploads.github.com/repos/owner/repo/releases/42/assets{?name,label}")
            return self.live.copy()
        if "/releases/tags/" in path:
            return self.live.copy() if self.live and not self.live["draft"] else None
        if path.endswith("/releases/42"):
            if method == "PATCH":
                if payload.get("draft") is False:
                    self.assertIn(release.ready_marker(self.decision), payload["body"])
                    self.assertEqual(len(self.live["assets"]), 2 + 2 * len(self.decision["matrix"]["include"]))
                    self.live["published_at"] = "date"
                self.live.update(payload)
            return self.live.copy()
        if "/git/ref/tags/" in path:
            return {"object": {"type": "commit", "sha": self.tag_sha}} if self.tag_sha else None
        if path.endswith("/commits/main"):
            return {"sha": DECISION["commit_sha"]}
        if "/compare/" in path:
            return {"status": "identical"}
        self.fail(f"unexpected API request: {path}")

    def store_asset(self, name, live, path, filename):
        self.assertEqual(name, "owner/repo")
        self.assertEqual(live["id"], 42)
        self.uploaded.append(filename)
        self.live["assets"].append({"name": filename, "state": "uploaded",
                                    "digest": "sha256:" + release.checksum(path)})

    def prepare_files(self):
        # Draft upload validates the same source plan on manual recovery.
        os.environ["GITHUB_EVENT_NAME"] = "workflow_dispatch"
        plans = Path("release-bundle-plans")
        plans.mkdir(exist_ok=True)
        (plans / "decision.json").write_text(json.dumps(self.decision))
        plan = {**release.identity(self.decision), "platform": "macos", "target": self.row["target"],
                "artifact_name": self.row["artifact_name"], "signing": "required"}
        (plans / self.row["plan_file"]).write_text(json.dumps(plan))
        packages = Path("release-artifacts")
        packages.mkdir(exist_ok=True)
        for file in packages.iterdir():
            file.unlink()
        package = packages / self.row["artifact_name"]
        package.write_bytes(b"test fixture, not a signed artifact")
        receipt = dict(plan, sha256=release.checksum(package), signing_identity="fixture",
                       product_identity_and_artwork_verified=True,
                       macos_verification={kind: {"stapled_ticket_validated": True, "gatekeeper_assessed": True,
                                                  "signature": {"timestamp": "fixture"}, "nested_code": ["fixture"],
                                                  "entitlements": {"fixture": True}}
                                           for kind in ("application", "dmg")})
        self.receipt_path = packages / f"verification-{self.row['artifact']}.json"
        self.receipt_path.write_text(json.dumps(receipt))

    def test_push_stable_and_prerelease_bind_event_sha_and_select_only_apple_silicon(self):
        for version, channel, prerelease in (("0.1.0", "stable", False), ("0.1.0-rc.1", "preview", True)):
            tag = "copper-v" + version
            self.event["ref"] = f"refs/tags/{tag}"
            self.event_path.write_text(json.dumps(self.event))
            decision = dict(self.decision, tag=tag, version=version, channel=channel, prerelease=prerelease)
            with self.subTest(version=version), patch.dict(os.environ, GITHUB_REF_NAME=tag, GITHUB_REF=self.event["ref"]), \
                    patch.object(release, "command", side_effect=[json.dumps(decision), self.tag_sha, "controller"]) as command, \
                    patch.object(release, "write_outputs") as output:
                release.resolve_tag_push()
                result = output.call_args.args[0]
                self.assertEqual(result["tag_object_sha"], self.event["after"])
                self.assertEqual(result["matrix"]["include"], [self.row])
                self.assertEqual(result["ci"][0]["head_sha"], DECISION["commit_sha"])
                self.assertEqual(result["prerelease"], prerelease)
                self.assertIn("macos-only", command.call_args_list[0].args)

    def test_invalid_push_context_is_rejected_before_planning(self):
        for changes in ({"deleted": True}, {"forced": True}, {"ref": "refs/heads/main"},
                        {"after": "invalid"}, {"repository": {"full_name": "fork/repo"}}):
            self.event_path.write_text(json.dumps(dict(self.event, **changes)))
            with self.subTest(changes=changes), patch.object(release, "command") as command:
                with self.assertRaises(ValueError):
                    release.resolve_tag_push()
                command.assert_not_called()
        with patch.dict(os.environ, GITHUB_EVENT_NAME="release"), self.assertRaisesRegex(ValueError, "tag push"):
            release.resolve_tag_push()

    def test_unknown_product_or_non_apple_silicon_matrix_cannot_access_signing(self):
        for changes in ({"product_id": "jvm"}, {"matrix": {"include": [dict(self.row, target="x86_64-apple-darwin")]}}):
            with self.subTest(changes=changes), patch.object(release, "command", side_effect=[json.dumps(dict(self.decision, **changes)), self.tag_sha]), \
                    patch.object(release, "write_outputs") as output:
                with self.assertRaises(ValueError):
                    release.resolve_tag_push()
                output.assert_not_called()
        self.ci.assert_not_called()

    def test_missing_moved_tags_failed_pending_and_absent_ci_cannot_plan(self):
        for error, sha, runs in (("removed or moved", None, [run()]),
                                ("removed or moved", "b" * 40, [run()]),
                                ("CI is not successful", DECISION["commit_sha"], [run(conclusion="failure")]),
                                ("CI is not successful", DECISION["commit_sha"], [run(status="in_progress")]),
                                ("missing exact-commit", DECISION["commit_sha"], [])):
            self.tag_sha, self.runs = sha, runs
            with self.subTest(error=error), patch.object(release, "command", side_effect=[json.dumps(self.decision), DECISION["commit_sha"]]), \
                    patch.object(release, "write_outputs") as output:
                with self.assertRaisesRegex(ValueError, error):
                    release.resolve_tag_push()
                output.assert_not_called()
        self.upload.assert_not_called()

    def test_moved_annotated_tag_object_is_rejected_even_with_same_commit(self):
        decision = dict(self.decision, tag_object_sha="b" * 40)
        with self.assertRaisesRegex(ValueError, "removed or moved"):
            release.guard(decision)

    def test_full_preparation_uses_the_same_ci_policy_without_enablement(self):
        full = dict(self.decision, preparation_scope="full", matrix={"include": [
            self.row, dict(self.row, platform="windows"), dict(self.row, platform="linux")]})
        release.guard(full)
        for runs in ([], [run(conclusion="failure")], [run(status="queued")]):
            self.runs = runs
            with self.subTest(runs=runs), self.assertRaises(ValueError):
                release.guard(full)

    def test_stable_draft_is_not_a_prerelease_or_publication(self):
        self.decision.update(tag="copper-v0.1.0", version="0.1.0", channel="stable", prerelease=False)
        os.environ["EXPECTED_TAG"] = self.decision["tag"]
        self.row["artifact_name"] = "rust-0.1.0-macos-aarch64.dmg"
        self.prepare_files()
        release.draft()
        self.assertTrue(self.live["draft"])
        self.assertFalse(self.live["prerelease"])
        self.assertEqual(self.live["make_latest"], "false")
        self.assertIn(release.ready_marker(self.decision), self.live["body"])

    def test_downloaded_decision_cannot_change_tag_push_identity(self):
        for change in ({"commit_sha": "b" * 40}, {"preparation_scope": "full"},
                       {"tag_object_sha": "b" * 40}):
            with self.subTest(change=change), patch.object(release, "load_decision", return_value=dict(self.decision, **change)):
                with self.assertRaisesRegex(ValueError, "decision differs"):
                    release.checked_decision()

    def dispatch(self, release_type="prerelease"):
        self.enterContext(patch.dict(os.environ, GITHUB_EVENT_NAME="workflow_dispatch", GITHUB_REF="refs/heads/main",
                                     EXPECTED_RELEASE_TYPE=release_type, GITHUB_STEP_SUMMARY=str(self.root / "summary")))
        if release_type == "stable":
            self.decision.update(tag="copper-v0.1.0", version="0.1.0", channel="stable", prerelease=False)
            self.row["artifact_name"] = "rust-0.1.0-macos-aarch64.dmg"
            os.environ["EXPECTED_TAG"] = self.decision["tag"]
        self.planner = self.enterContext(patch.object(release, "command", side_effect=lambda command, *args:
                                        DECISION["commit_sha"] if command == "git" else json.dumps(self.decision)))

    def groovy_dispatch(self, version):
        groovy = next(product for product in release.catalog_products() if product["id"] == "jvm")
        self.enterContext(patch.object(release, "catalog_products", return_value=[groovy]))
        self.decision.update(product_id="jvm", display_name="Groovy", update_namespace="jvm",
                             tag=f"groovy-v{version}", version=version)
        self.row.update(artifact="jvm-macos-aarch64", plan_file="jvm-macos-aarch64.json",
                        artifact_name=f"jvm-{version}-macos-aarch64.dmg")
        self.enterContext(patch.dict(os.environ, EXPECTED_PRODUCT="jvm", EXPECTED_RELEASE_PRODUCT="jvm",
                                     EXPECTED_TAG=self.decision["tag"], GITHUB_OUTPUT=str(self.root / "outputs")))

    def prepare_mixed_prerelease(self, planner=release.plan_copper_release):
        self.dispatch()
        self.enterContext(patch.dict(os.environ, EXPECTED_UNSIGNED_DOWNLOADS="true",
                                     EXPECTED_SCOPE=release.MIXED_PREVIEW_SCOPE,
                                     GITHUB_OUTPUT=str(self.root / "outputs")))
        for platform, target, extension in (("linux", "x86_64-unknown-linux-gnu", "tar.gz"),
                                            ("windows", "x86_64-pc-windows-msvc", "exe")):
            product = self.decision["product_id"]
            artifact = f"{product}-{platform}-x86_64"
            self.decision["matrix"]["include"].append({
                "platform": platform, "target": target, "artifact": artifact, "plan_file": f"{artifact}.json",
                "artifact_name": f"{product}-{self.decision['version']}-{platform}-x86_64.{extension}",
            })
        planner(self.decision["tag"], "prerelease", include_unsigned_downloads=True)
        self.assertIn(self.decision["tag"], self.planner.call_args.args)
        self.decision = release.load_decision()
        self.prepare_files()
        for row in self.decision["matrix"]["include"]:
            if row["platform"] == "macos":
                continue
            plan = dict(release.identity(self.decision), platform=row["platform"], target=row["target"],
                        artifact_name=row["artifact_name"], signing="off")
            Path("release-bundle-plans", row["plan_file"]).write_text(json.dumps(plan))
            package = Path("release-artifacts", row["artifact_name"])
            package.write_bytes(row["platform"].encode())
            receipt = dict(plan, sha256=release.checksum(package), smoke_passed=True,
                           product_identity_and_artwork_verified=True)
            Path("release-artifacts", f"verification-{row['artifact']}.json").write_text(json.dumps(receipt))

    def test_mixed_prerelease_checks_all_downloads_and_only_feeds_macos(self):
        self.prepare_mixed_prerelease()
        self.assertIn('signed_platforms=["macos"]', (self.root / "outputs").read_text())
        rows = {row["platform"]: row for row in self.decision["matrix"]["include"]}
        self.assertEqual(rows["macos"]["signing"], "required")
        for platform in ("windows", "linux"):
            self.assertEqual(rows[platform]["signing"], "off")
            self.assertTrue(rows[platform]["upload_artifact"].startswith("UNSIGNED-MANUAL-INSTALL-"))
        release.draft()
        self.assertFalse(self.live["draft"])
        self.assertTrue(self.live["prerelease"])
        self.assertIn("unsigned, manual install", self.live["body"])
        assets = {asset["name"]: asset["digest"] for asset in self.live["assets"]}
        tag = self.decision["tag"]
        macos_package = f"{tag}-macos-aarch64.dmg"
        manifest_name = f"{tag}-verification.json"
        checksum_name = f"{tag}-SHA256SUMS"
        self.assertEqual(set(assets), {
            macos_package, f"{tag}-macos-aarch64-verification.json",
            f"{tag}-windows-x86_64-unsigned-manual-install.exe", f"{tag}-windows-x86_64-verification.json",
            f"{tag}-linux-x86_64-unsigned-manual-install.tar.gz", f"{tag}-linux-x86_64-verification.json",
            manifest_name, checksum_name,
        })
        directory = Path("release-artifacts")
        expected_digests = {name: digest.removeprefix("sha256:") for name, digest in assets.items()}
        manifest = json.loads((directory / manifest_name).read_text())
        self.assertEqual(manifest["sha256"], {name: digest for name, digest in expected_digests.items()
                                               if name not in (manifest_name, checksum_name)})
        for record in manifest["packages"]:
            self.assertEqual(record["sha256"], expected_digests[record["release_asset_name"]])
            self.assertIn(record["release_receipt_name"], manifest["sha256"])
            self.assertEqual(record["sha256"], release.checksum(directory / record["artifact_name"]))
        self.assertEqual((directory / checksum_name).read_text().splitlines(),
                         [f"{digest}  {name}" for name, digest in sorted(expected_digests.items()) if name != checksum_name])
        product = next(product for product in release.catalog_products() if product["id"] == "rust")
        for platform in (None, "windows", "linux"):
            self.assertIsNone(release.latest_release([self.live], product, "preview", platform))
        self.assertEqual(release.latest_release([self.live], product, "preview", "macos"), self.live)
        self.assertIsNone(release.latest_release([self.live], product, "stable", "macos"))
        with contextlib.redirect_stdout(io.StringIO()) as output:
            release.latest("rust", "preview", "macos")
        self.assertEqual([asset["name"] for asset in json.loads(output.getvalue())["assets"]], [macos_package])
        mixed_names = dict(self.live, assets=[dict(asset, name=rows["macos"]["artifact_name"])
                                             if asset["name"] == macos_package else asset
                                             for asset in self.live["assets"]])
        self.assertIsNone(release.latest_release([mixed_names], product, "preview", "macos"))
        changes = self.changes.copy()
        release.plan_copper_release(self.decision["tag"], "prerelease", include_unsigned_downloads=True)
        self.assertEqual(self.changes, changes)
        self.assertIn("already_published=true", (self.root / "outputs").read_text())

    def test_mixed_prerelease_requires_every_build_smoke_receipt_and_digest(self):
        self.prepare_mixed_prerelease()
        release_directory = Path("release-artifacts")
        receipt_path = release_directory / "verification-rust-windows-x86_64.json"
        receipt_text = receipt_path.read_text()
        receipt_path.unlink()
        with self.assertRaises(FileNotFoundError):
            release.draft()
        receipt_path.write_text(json.dumps(dict(json.loads(receipt_text), smoke_passed=False)))
        with self.assertRaisesRegex(ValueError, "successful manual-download smoke"):
            release.draft()
        receipt_path.write_text(receipt_text)
        package_path = release_directory / f"rust-{self.decision['version']}-linux-x86_64.tar.gz"
        package_path.write_bytes(b"tampered")
        with self.assertRaisesRegex(ValueError, "hash changed"):
            release.draft()
        package_path.write_bytes(b"linux")
        self.assertEqual(self.changes, [])

        def corrupt_uploaded_digest(name, live, path, filename):
            self.store_asset(name, live, path, filename)
            if filename.endswith("-unsigned-manual-install.tar.gz"):
                self.live["assets"][-1]["digest"] = "sha256:" + "0" * 64

        self.upload.side_effect = corrupt_uploaded_digest
        with self.assertRaisesRegex(ValueError, "asset conflicts"):
            release.draft()
        self.assertTrue(self.live["draft"])
        self.assertTrue(all(payload.get("draft", True) for _, _, payload in self.changes))

    def test_unsigned_downloads_are_rejected_for_stable(self):
        self.dispatch("stable")
        with self.assertRaisesRegex(ValueError, "require a Copper prerelease"):
            release.plan_copper_release(self.decision["tag"], "stable", include_unsigned_downloads=True)
        self.assertEqual(self.changes, [])

    def test_dispatch_creates_tag_only_after_validation_and_reuses_same_commit(self):
        self.dispatch()
        self.tag_sha = None
        os.environ["GITHUB_OUTPUT"] = str(self.root / "outputs")
        release.plan_copper_release("copper-v0.1.0", "prerelease")
        self.assertIn("copper-v0.1.0-rc.1", self.planner.call_args.args)
        self.assertIn('signed_platforms=["macos"]', (self.root / "outputs").read_text())
        self.assertEqual(len(release.load_decision()["matrix"]["include"]), 1)
        self.assertEqual(self.changes, [])
        self.assertIsNone(self.tag_sha)
        release.create_copper_tag()
        release.create_copper_tag()
        self.assertEqual(self.tag_sha, self.decision["commit_sha"])
        self.assertEqual(self.changes, [("repos/owner/repo/git/refs", "POST", {
            "ref": f"refs/tags/{self.decision['tag']}", "sha": self.decision["commit_sha"]})])
        self.tag_sha = "b" * 40
        with self.assertRaisesRegex(ValueError, "different commit"):
            release.plan_copper_release(self.decision["tag"], "prerelease")
        with self.assertRaisesRegex(ValueError, "tag changed"):
            release.create_copper_tag()
        self.assertEqual(len(self.changes), 1)

    def test_groovy_base_tag_creates_and_publishes_a_signed_macos_prerelease(self):
        self.groovy_dispatch("0.1.0-rc.1")
        self.dispatch()
        self.tag_sha = None
        release.plan_groovy_release("groovy-v0.1.0", "prerelease")
        self.assertIn("groovy-v0.1.0-rc.1", self.planner.call_args.args)
        self.assertEqual(self.changes, [])
        self.decision = release.load_decision()
        release.create_product_tag("jvm", "Groovy")
        self.assertEqual(self.tag_sha, self.decision["commit_sha"])
        self.prepare_files()
        release.draft()
        self.assertFalse(self.live["draft"])
        self.assertTrue(self.live["prerelease"])
        self.assertEqual(self.live["make_latest"], "false")
        self.assertEqual({asset["name"] for asset in self.live["assets"]}, {
            "groovy-v0.1.0-rc.1-macos-aarch64.dmg", "groovy-v0.1.0-rc.1-macos-aarch64-verification.json",
            "groovy-v0.1.0-rc.1-verification.json", "groovy-v0.1.0-rc.1-SHA256SUMS",
        })
        changes = self.changes.copy()
        release.plan_groovy_release("groovy-v0.1.0-rc.1", "prerelease")
        self.assertEqual(release.load_decision()["already_published"], "true")
        self.tag_sha = "b" * 40
        with self.assertRaisesRegex(ValueError, "different commit"):
            release.plan_groovy_release("groovy-v0.1.0", "prerelease")
        self.assertEqual(self.changes, changes)

    def test_copper_explicit_candidate_is_unchanged(self):
        self.decision.update(tag="copper-v0.1.0-rc.2", version="0.1.0-rc.2")
        self.dispatch()
        os.environ["GITHUB_OUTPUT"] = str(self.root / "outputs")
        release.plan_copper_release("copper-v0.1.0-rc.2", "prerelease")
        self.assertIn("copper-v0.1.0-rc.2", self.planner.call_args.args)
        self.assertEqual(release.load_decision()["tag"], "copper-v0.1.0-rc.2")
        self.assertEqual(self.changes, [])

    def test_tag_created_during_the_write_is_rechecked(self):
        self.dispatch()
        self.tag_sha = None
        os.environ["GITHUB_OUTPUT"] = str(self.root / "outputs")
        release.plan_copper_release("copper-v0.1.0", "prerelease")

        def competing_create(path, method="GET", payload=None, **kwargs):
            if path == "repos/owner/repo/git/refs" and method == "POST":
                self.tag_sha = competing_commit
                raise RuntimeError("GitHub POST did not succeed")
            return self.github(path, method, payload, **kwargs)

        with patch.object(self.api, "side_effect", competing_create):
            competing_commit = self.decision["commit_sha"]
            release.create_copper_tag()
            self.tag_sha = None
            competing_commit = "b" * 40
            with self.assertRaisesRegex(ValueError, "tag changed"):
                release.create_copper_tag()

    def test_groovy_explicit_candidate_preserves_unsigned_download_policy(self):
        self.groovy_dispatch("0.1.0-rc.2")
        self.tag_sha = None
        self.prepare_mixed_prerelease(release.plan_groovy_release)
        self.assertEqual(self.decision["tag"], "groovy-v0.1.0-rc.2")
        self.assertEqual({row["platform"]: row["signing"] for row in self.decision["matrix"]["include"]},
                         {"macos": "required", "windows": "off", "linux": "off"})
        release.create_product_tag("jvm", "Groovy")
        release.draft()
        names = {asset["name"] for asset in self.live["assets"]}
        self.assertIn("groovy-v0.1.0-rc.2-linux-x86_64-unsigned-manual-install.tar.gz", names)
        self.assertIn("groovy-v0.1.0-rc.2-windows-x86_64-unsigned-manual-install.exe", names)

    def test_groovy_stable_publishes_signed_macos_and_marks_it_latest(self):
        self.dispatch("stable")
        self.groovy_dispatch("0.1.0")
        self.tag_sha = None
        self.runs = [run(conclusion="failure")]
        with self.assertRaisesRegex(ValueError, "exact-commit required CI is not successful"):
            release.plan_groovy_release("groovy-v0.1.0", "stable")
        self.assertEqual(self.changes, [])
        self.runs = [run()]
        release.plan_groovy_release("groovy-v0.1.0", "stable")
        self.decision = release.load_decision()
        release.create_product_tag("jvm", "Groovy")
        self.prepare_files()
        release.draft()
        self.assertEqual(self.live["tag_name"], "groovy-v0.1.0")
        self.assertFalse(self.live["draft"])
        self.assertFalse(self.live["prerelease"])
        self.assertEqual(self.live["make_latest"], "true")
        product, = release.catalog_products()
        self.assertEqual(release.latest_release([self.live], product, "stable", "macos"), self.live)
        for platform in (None, "linux", "windows"):
            self.assertIsNone(release.latest_release([self.live], product, "stable", platform))
        changes = self.changes.copy()
        release.plan_groovy_release("groovy-v0.1.0", "stable")
        self.assertEqual(release.load_decision()["already_published"], "true")
        self.assertEqual(self.changes, changes)

    def test_groovy_stable_rejects_candidates_and_unsigned_downloads(self):
        self.dispatch()
        self.groovy_dispatch("0.1.0-rc.1")
        with self.assertRaisesRegex(ValueError, "tag version must match"):
            release.plan_groovy_release("groovy-v0.1.0-rc.1", "stable")
        with self.assertRaisesRegex(ValueError, "require a Groovy prerelease"):
            release.plan_groovy_release("groovy-v0.1.0", "stable", include_unsigned_downloads=True)
        self.assertEqual(self.changes, [])

    def test_dispatch_rejects_release_type_wrong_ref_and_unsuccessful_ci(self):
        self.dispatch()
        self.tag_sha = None
        with self.assertRaisesRegex(ValueError, "tag version must match"):
            release.plan_copper_release(self.decision["tag"], "stable")
        with patch.dict(os.environ, GITHUB_REF="refs/heads/dev"), self.assertRaisesRegex(ValueError, "from main"):
            release.plan_copper_release(self.decision["tag"], "prerelease")
        self.runs = [run(conclusion="failure")]
        with self.assertRaisesRegex(ValueError, "CI is not successful"):
            release.plan_copper_release(self.decision["tag"], "prerelease")
        self.assertEqual(self.changes, [])

    def test_prerelease_dispatch_publishes_verified_assets_and_returns_existing_link(self):
        self.assert_dispatch_publication("prerelease")

    def test_stable_dispatch_marks_verified_release_latest(self):
        self.assert_dispatch_publication("stable")

    def assert_dispatch_publication(self, release_type):
        self.dispatch(release_type)
        self.decision.update(publish_release_type=release_type, tag_object_sha=self.tag_sha)
        self.prepare_files()
        release.draft()
        prerelease = release_type == "prerelease"
        self.assertEqual(self.live["prerelease"], prerelease)
        self.assertEqual(self.live["make_latest"], "false" if prerelease else "true")
        self.assertFalse(self.live["draft"])
        self.assertIn(f"/releases/tag/{self.decision['tag']}", (self.root / "summary").read_text())
        self.assertEqual({asset["name"] for asset in self.live["assets"]},
                         {f"{self.decision['tag']}-{suffix}" for suffix in (
                             "macos-aarch64.dmg", "macos-aarch64-verification.json", "verification.json", "SHA256SUMS")})
        changes = self.changes.copy()
        release.draft()
        os.environ["GITHUB_OUTPUT"] = str(self.root / "outputs")
        release.plan_copper_release(self.decision["tag"], release_type)
        self.assertIn("already_published=true", (self.root / "outputs").read_text())
        self.assertEqual(self.changes, changes)

    def test_dispatch_failure_cannot_publish(self):
        self.dispatch()
        self.decision.update(publish_release_type="prerelease", tag_object_sha=self.tag_sha)
        self.prepare_files()
        with patch.dict(os.environ, EXPECTED_RELEASE_TYPE="stable"), self.assertRaisesRegex(ValueError, "requested release type"):
            release.draft()
        self.assertEqual(self.changes, [])
        self.upload.side_effect = RuntimeError("interrupted asset upload")
        with self.assertRaisesRegex(RuntimeError, "interrupted asset upload"):
            release.draft()
        self.assertTrue(self.live["draft"])
        self.assertTrue(all(payload.get("draft", True) for _, _, payload in self.changes))

    def test_failed_signature_or_unsigned_artifacts_cannot_upload(self):
        self.prepare_files()
        receipt = json.loads(self.receipt_path.read_text())
        receipt["macos_verification"]["dmg"]["stapled_ticket_validated"] = False
        self.receipt_path.write_text(json.dumps(receipt))
        with self.assertRaisesRegex(ValueError, "ticket"):
            release.draft()
        self.prepare_files()
        with patch.object(release, "load_decision", return_value=dict(self.decision, signing="off")):
            with self.assertRaisesRegex(ValueError, "development artifacts"):
                release.draft()
        self.upload.assert_not_called()

    def test_interrupted_upload_reuses_identical_assets_preserves_notes_and_completes(self):
        self.prepare_files()
        def interrupt(name, live, path, filename):
            if self.uploaded:
                raise RuntimeError("simulated transport failure")
            self.store_asset(name, live, path, filename)
        self.upload.side_effect = interrupt
        with self.assertRaisesRegex(RuntimeError, "transport failure"):
            release.draft()
        self.assertEqual(len(self.uploaded), 1)
        reviewed = release.marker(self.decision) + "\nMy reviewed release notes"
        self.live["body"] = reviewed
        self.prepare_files()
        self.upload.side_effect = self.store_asset
        release.draft()
        self.assertEqual(len(self.uploaded), 4)
        self.assertEqual(len(set(self.uploaded)), 4)
        self.assertEqual(self.live["body"], reviewed + "\n\n" + release.ready_marker(self.decision))
        self.assertTrue(self.live["draft"])
        self.assertIn("macOS only", self.live["name"])
        self.prepare_files()
        release.draft()
        self.assertEqual(len(self.uploaded), 4)

    def test_moved_tag_stops_mid_upload(self):
        self.prepare_files()
        def move_tag(name, live, path, filename):
            self.store_asset(name, live, path, filename)
            self.tag_sha = "b" * 40
        self.upload.side_effect = move_tag
        with self.assertRaisesRegex(ValueError, "tag changed"):
            release.draft()
        self.assertEqual(len(self.uploaded), 1)

    def test_retagging_the_draft_stops_mid_upload(self):
        self.prepare_files()
        def retag_draft(name, live, path, filename):
            self.store_asset(name, live, path, filename)
            self.live["tag_name"] = "copper-v0.2.0-rc.1"
        self.upload.side_effect = retag_draft
        with self.assertRaisesRegex(ValueError, "different product, commit, version"):
            release.draft()
        self.assertEqual(len(self.uploaded), 1)

    def test_published_immutable_and_conflicting_assets_stop_upload(self):
        self.prepare_files()
        self.live = dict(draft(), body=release.marker(self.decision))
        for changes in ({"draft": False}, {"immutable": True}, {"prerelease": False},
                        {"assets": [{"name": self.row["artifact_name"], "state": "uploaded", "digest": "sha256:wrong"}]}):
            with self.subTest(changes=changes), patch.dict(self.live, changes):
                with self.assertRaises(ValueError):
                    release.draft()
            self.prepare_files()
        self.upload.assert_not_called()
        with self.assertRaisesRegex(ValueError, "release ID changed"):
            release.check_draft(self.live, self.decision, 99)

    def test_upload_transport_is_bound_to_the_release_id(self):
        self.prepare_files()
        path = Path("release-artifacts", self.row["artifact_name"])
        filename = f"{self.decision['tag']}-macos-aarch64.dmg"
        live = {"id": 42, "upload_url": "https://uploads.github.com/repos/owner/repo/releases/42/assets{?name,label}"}
        with patch.object(release, "HTTPSConnection") as connection, patch.dict(os.environ, GH_TOKEN="test-token"):
            connection.return_value.getresponse.return_value.status = 201
            self.real_upload("owner/repo", live, path, filename)
            args = connection.return_value.request.call_args.args
            self.assertEqual(args[:2], ("POST", f"/repos/owner/repo/releases/42/assets?name={filename}"))
            self.assertEqual(args[3]["Content-Length"], str(path.stat().st_size))
            connection.return_value.getresponse.return_value.status = 403
            with self.assertRaisesRegex(RuntimeError, "immutability"):
                self.real_upload("owner/repo", live, path, filename)
            with self.assertRaisesRegex(ValueError, "endpoint does not match"):
                self.real_upload("owner/repo", dict(live, upload_url="https://example.com/assets"), path, filename)


class ProductIsolation(unittest.TestCase):
    def test_historical_mixed_downloads_keep_preview_update_eligibility(self):
        product = next(product for product in release.catalog_products() if product["id"] == "rust")
        published = published_release("0.1.1-rc.1", release.MIXED_PREVIEW_SCOPE)
        self.assertEqual(release.latest_release([published], product, "preview", "macos"), published)
        for platform in (None, "linux", "windows"):
            self.assertIsNone(release.latest_release([published], product, "preview", platform))

    def test_macos_only_publication_never_becomes_a_windows_linux_or_generic_update(self):
        partial = dict(DECISION, tag="copper-v0.2.0", version="0.2.0", channel="stable", prerelease=False,
                       preparation_scope="macos-only", matrix={"include": [{"platform": "macos"}]})
        published = published_release("0.2.0", "macos-only")
        product = next(product for product in release.catalog_products() if product["id"] == "rust")
        for platform in (None, "linux", "windows"):
            self.assertIsNone(release.latest_release([published], product, "stable", platform))
        self.assertEqual(release.latest_release([published], product, "stable", "macos"), published)
        self.assertIsNone(release.latest_release([dict(published, draft=True)], product, "stable", "macos"))
        self.assertIsNone(release.latest_release([dict(published, assets=[])], product, "stable", "macos"))
        full_marker = release.marker(dict(partial, preparation_scope="full"))
        self.assertIsNone(release.latest_release([dict(published, body=full_marker)], product, "stable"))
        self.assertIsNone(release.latest_release([dict(published, body="<!-- made-product-release invalid -->")], product, "stable", "macos"))

    def test_scope_is_bound_to_draft_ownership_and_cannot_expand_partial_matrix(self):
        partial = dict(DECISION, preparation_scope="macos-only", matrix={"include": [{"platform": "windows"}]})
        with self.assertRaisesRegex(ValueError, "exactly the catalog Apple Silicon target"):
            release.check_release_ci("owner/repo", partial)
        with self.assertRaisesRegex(ValueError, "different product, commit, version"):
            release.check_draft(draft(), partial)

    def test_latest_is_semantic_product_and_channel_specific_and_excludes_drafts(self):
        def published(tag, prerelease=False, **changes):
            return {"tag_name": tag, "draft": False, "prerelease": prerelease, "published_at": "date", **changes}
        releases = [published("groovy-v99.0.0"), published("copper-v0.9.0"), published("copper-v0.10.0"),
                    published("copper-v0.11.0-rc.10", True), published("copper-v0.11.0-rc.2", True),
                    published("copper-v9.0.0", draft=True), published("copper-v2.0.0", published_at=None),
                    published("copper-v3.0.0-rc.1", False), published("copper-v01.1.0")]
        copper = {"release_tag_prefix": "copper-v"}
        groovy = {"release_tag_prefix": "groovy-v"}
        self.assertEqual(release.latest_release(releases, copper, "stable")["tag_name"], "copper-v0.10.0")
        self.assertEqual(release.latest_release(releases, groovy, "stable")["tag_name"], "groovy-v99.0.0")
        self.assertIsNone(release.latest_release(releases, groovy, "preview"))

    def test_stable_and_preview_feeds_wait_for_verified_assets_and_isolate_platforms(self):
        copper = next(product for product in release.catalog_products() if product["id"] == "rust")
        for version, channel in (("0.2.0", "stable"), ("0.2.0-rc.10", "preview")):
            complete = published_release(version, "macos-only")
            fallback = published_release("0.1.0" if channel == "stable" else "0.1.0-rc.1")
            for missing in complete["assets"]:
                partial = dict(complete, assets=[asset for asset in complete["assets"] if asset != missing])
                with self.subTest(version=version, missing=missing["name"]):
                    self.assertEqual(release.latest_release([fallback, partial], copper, channel, "macos"), fallback)
            for change in ({"draft": True}, {"body": "Operator notes"},
                           {"body": complete["body"].split("\n")[0]},
                           {"assets": [dict(complete["assets"][0], state="starter"), *complete["assets"][1:]]},
                           {"assets": [dict(complete["assets"][0], digest=None), *complete["assets"][1:]]},
                           {"assets": complete["assets"] + [complete["assets"][0]]}):
                with self.subTest(change=change):
                    self.assertIsNone(release.latest_release([dict(complete, **change)], copper, channel, "macos"))
            self.assertEqual(release.latest_release([fallback, complete], copper, channel, "macos"), complete)
            for platform in (None, "windows", "linux"):
                self.assertEqual(release.latest_release([fallback, complete], copper, channel, platform), fallback)
            self.assertIsNone(release.latest_release([complete], copper, "preview" if channel == "stable" else "stable", "macos"))


    def test_groovy_exact_ci_and_macos_only_update_feed(self):
        groovy = next(product for product in release.catalog_products() if product["id"] == "jvm")
        decision = dict(DECISION, product_id="jvm", display_name="Groovy", update_namespace="jvm",
                        tag="groovy-v0.1.0-rc.1", preparation_scope=release.MIXED_PREVIEW_SCOPE,
                        publish_release_type="prerelease",
                        matrix={"include": [{"platform": platform, "target": target}
                                            for platform, target in release.MIXED_PREVIEW_TARGETS]})
        with patch.dict(os.environ, RELEASE_GATES="{}"), \
                patch.object(release, "api", side_effect=[{"sha": "main"}, {"status": "ahead"}]), \
                patch.object(release, "pages", return_value=[run()]):
            self.assertEqual(release.check_release_ci("owner/repo", decision)[0]["id"], 10)
        with self.assertRaisesRegex(ValueError, "package scope"):
            release.check_release_ci("owner/repo", dict(decision, preparation_scope="full"))
        names = ["groovy-v0.1.0-rc.1-verification.json", "groovy-v0.1.0-rc.1-SHA256SUMS",
                 "groovy-v0.1.0-rc.1-macos-aarch64.dmg", "groovy-v0.1.0-rc.1-macos-aarch64-verification.json",
                 "groovy-v0.1.0-rc.1-linux-x86_64-unsigned-manual-install.tar.gz",
                 "groovy-v0.1.0-rc.1-windows-x86_64-unsigned-manual-install.exe",
                 "groovy-v0.1.0-rc.1-linux-x86_64-verification.json",
                 "groovy-v0.1.0-rc.1-windows-x86_64-verification.json"]
        published = dict(draft(), tag_name=decision["tag"], draft=False, published_at="date",
                         body=release.marker(decision) + "\n" + release.ready_marker(decision),
                         assets=[{"name": name, "state": "uploaded", "digest": "sha256:" + "a" * 64}
                                 for name in names])
        self.assertEqual(release.latest_release([published], groovy, "preview", "macos"), published)
        for platform in (None, "linux", "windows"):
            self.assertIsNone(release.latest_release([published], groovy, "preview", platform))
        self.assertIsNone(release.latest_release([published], groovy, "stable", "macos"))
        wrong = dict(published, assets=[dict(asset, name=asset["name"].replace("-unsigned-manual-install", ""))
                                        for asset in published["assets"]])
        self.assertIsNone(release.latest_release([wrong], groovy, "preview", "macos"))

    def test_copper_does_not_accept_a_groovy_plan(self):
        with patch.object(release, "dispatch_commit", return_value=DECISION["commit_sha"]), \
                patch.object(release, "command", return_value=json.dumps(dict(DECISION, product_id="jvm"))), \
                patch.object(release, "repository") as repository:
            with self.assertRaisesRegex(ValueError, "Copper release requires its own"):
                release.plan_copper_release("groovy-v0.1.0-rc.1", "prerelease", True)
            repository.assert_not_called()

    def test_catalog_rejects_ambiguous_product_prefixes_and_namespaces(self):
        copper = {"id": "rust", "update_namespace": "rust", "release_tag_prefix": "copper-v"}
        groovy = {"id": "jvm", "update_namespace": "jvm", "release_tag_prefix": "groovy-v"}
        release.validate_catalog([copper, groovy])
        for changes in ({"release_tag_prefix": "copper-v"}, {"release_tag_prefix": "copper-v-extra-v"},
                        {"update_namespace": "rust"}, {"id": "rust"}):
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                release.validate_catalog([copper, dict(groovy, **changes)])

    def test_semver_validation_and_precedence(self):
        ordered = ["1.0.0-alpha", "1.0.0-alpha.1", "1.0.0-alpha.beta", "1.0.0-beta", "1.0.0-beta.2", "1.0.0-beta.11", "1.0.0-rc.1", "1.0.0"]
        self.assertEqual(sorted(ordered[::-1], key=release.semver_key), ordered)
        self.assertEqual(release.semver_key("1.0.0+build.1"), release.semver_key("1.0.0+build.2"))
        for value in ("01.0.0", "1.2", "1.0.0-01", "1.0.0-", "1.0.0\n"):
            with self.subTest(value=value), self.assertRaises(ValueError):
                release.semver_key(value)

    def test_notes_use_product_baseline_without_copying_other_product_commit_messages(self):
        releases = [
            {"tag_name": "groovy-v99.0.0", "draft": False, "published_at": "date", "prerelease": False},
            {"tag_name": "copper-v0.0.9", "draft": False, "published_at": "date", "prerelease": False},
            {"tag_name": "copper-v0.1.0-rc.1", "draft": False, "published_at": "date", "prerelease": True},
        ]
        releases[1] = published_release("0.0.9")
        with patch.object(release, "pages", return_value=releases), patch.object(release, "api") as api:
            notes = release.release_notes(dict(DECISION, tag="copper-v0.1.0", version="0.1.0", channel="stable", prerelease=False), "owner/repo")
            self.assertIn("copper-v0.0.9...copper-v0.1.0", notes)
            self.assertNotIn("jvm", notes)
            self.assertNotIn("rc.1", notes)
            api.assert_not_called()

    def test_notes_baseline_cannot_use_other_products(self):
        releases = [{"tag_name": "groovy-v9.0.0", "draft": False, "published_at": "date", "prerelease": False}]
        with patch.object(release, "pages", return_value=releases), patch.object(release, "api") as api:
            notes = release.release_notes(dict(DECISION, version="0.1.0", prerelease=False, channel="stable"), "owner/repo")
            self.assertIn("Copper 0.1.0", notes)
            api.assert_not_called()


if __name__ == "__main__":
    unittest.main()
