#!/usr/bin/env python3
"""Prepare and publish verified product packages on explicit dispatch."""
import argparse
import hashlib
from http.client import HTTPSConnection, HTTPException
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import tomllib
from urllib.parse import quote, urlencode


APPLE_SILICON_TARGET = "aarch64-apple-darwin"
MIXED_PREVIEW_SCOPE = "macos-with-unsigned-downloads"
MIXED_PREVIEW_TARGETS = {("macos", APPLE_SILICON_TARGET), ("linux", "x86_64-unknown-linux-gnu"),
                         ("windows", "x86_64-pc-windows-msvc")}
PACKAGE_EXTENSIONS = {"macos": ".dmg", "linux": ".tar.gz", "windows": ".exe"}
GROOVY_RELEASE_GATE = "GROOVY_RELEASE_ENABLED"
UNSIGNED_DOWNLOAD_NOTE = (
    "**Windows and Linux: unsigned, manual install.** These packages passed platform smoke checks "
    "and have SHA-256 checksums. Download them here for manual installation. Automatic updates "
    "from this prerelease are available for the signed and notarized macOS package only."
)


def validate_catalog(products):
    for key in ("id", "update_namespace", "release_tag_prefix"):
        values = [product[key] for product in products]
        if len(set(values)) != len(values):
            raise ValueError(f"ambiguous catalog {key}")
    prefixes = [product["release_tag_prefix"] for product in products]
    for index, prefix in enumerate(prefixes):
        if not re.fullmatch(r"[a-z0-9-]+-v", prefix):
            raise ValueError("invalid catalog release prefix")
        if any(prefix.startswith(other) or other.startswith(prefix) for other in prefixes[index + 1:]):
            raise ValueError("ambiguous catalog release prefixes")
    return products


def catalog_products():
    return validate_catalog(tomllib.loads(Path("products/flavors.toml").read_text())["products"])


def command(*arguments, **options):
    result = subprocess.run(arguments, capture_output=True, **options)
    if result.returncode:
        if Path(arguments[0]).name == "xtask":
            raise RuntimeError("Release planner rejected the request: " + result.stderr.decode().strip())
        raise RuntimeError(f"{arguments[0]} failed (exit {result.returncode}); inspect the preceding build/CI logs")
    return result.stdout.decode().strip()


def api(path, method="GET", payload=None, optional=False):
    arguments = ["gh", "api", "--method", method, path]
    data = None
    if payload is not None:
        arguments += ["--input", "-"]
        data = json.dumps(payload).encode()
    result = subprocess.run(arguments, input=data, capture_output=True)
    if optional and result.returncode and b"HTTP 404" in result.stderr:
        return None
    if result.returncode:
        raise RuntimeError(f"GitHub {method} {path} failed; check token permissions and service availability")
    return json.loads(result.stdout)


def pages(path):
    items = []
    for page in range(1, 1001):
        response = api(path + ("&" if "?" in path else "?") + f"per_page=100&page={page}")
        entries = response if isinstance(response, list) else response["workflow_runs"]
        items.extend(entries)
        if len(entries) < 100:
            return items
    raise RuntimeError("GitHub pagination exceeded its safety limit")


def repository():
    name = os.environ.get("GITHUB_REPOSITORY") or json.loads(command("gh", "repo", "view", "--json", "nameWithOwner"))["nameWithOwner"]
    if not re.fullmatch(r"[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+", name):
        raise ValueError("invalid repository identity")
    remote = command("git", "remote", "get-url", "origin")
    if remote not in (f"https://github.com/{name}", f"https://github.com/{name}.git", f"git@github.com:{name}.git"):
        raise ValueError("origin is not the workflow repository")
    return name


def tag_reference(name, tag):
    return api(f"repos/{name}/git/ref/tags/{quote(tag, safe='')}", optional=True)


def peel_tag(name, reference):
    for _ in range(10):
        if reference["type"] == "commit":
            return reference["sha"]
        if reference["type"] != "tag":
            break
        reference = api(f"repos/{name}/git/tags/{reference['sha']}")["object"]
    raise ValueError("release tag does not resolve to a commit")


def eligible_ci(runs, decision, name, workflow):
    candidates = [run for run in runs if run.get("head_sha") == decision["commit_sha"]
                  and run.get("head_branch") == "main" and run.get("event") == "push"
                  and run.get("path") == f".github/workflows/{workflow}"
                  and (run.get("head_repository") or {}).get("full_name") == name
                  and (run.get("repository") or {}).get("full_name") == name]
    if not candidates:
        raise ValueError(f"missing exact-commit main push CI: {workflow}; run required CI on main, then retry")
    latest = max(candidates, key=lambda run: (run["id"], run.get("run_attempt", 1)))
    if latest.get("status") != "completed" or latest.get("conclusion") != "success":
        raise ValueError(f"latest exact-commit required CI is not successful: {workflow}; wait for or fix CI, then retry")
    return {key: latest[key] for key in ("id", "head_sha", "html_url", "conclusion")}


def identity(decision):
    return {key: decision[key] for key in ("product_id", "tag", "version", "commit_sha", "channel", "update_namespace", "preparation_scope")}


def ready_marker(decision):
    return "<!-- made-product-release-verified " + json.dumps(identity(decision), sort_keys=True, separators=(",", ":")) + " -->"


def marker(decision):
    return "<!-- made-product-release " + json.dumps(identity(decision), sort_keys=True, separators=(",", ":")) + " -->"


def existing_release(name, tag):
    published = api(f"repos/{name}/releases/tags/{quote(tag, safe='')}", optional=True)
    # The tag endpoint promises published releases; list releases also exposes owned drafts.
    matches = [release for release in pages(f"repos/{name}/releases") if release.get("tag_name") == tag]
    if published and not any(release["id"] == published["id"] for release in matches):
        matches.append(published)
    if len(matches) > 1:
        raise ValueError("multiple releases use this tag; review conflicting drafts before retrying")
    return matches[0] if matches else None


def check_draft(release, decision, release_id=None):
    if release is None:
        return
    if release.get("draft") is not True or release.get("published_at"):
        raise ValueError("release is already published; it cannot be overwritten")
    if release.get("immutable"):
        raise ValueError("release is immutable; asset preparation requires a mutable draft")
    if release_id is not None and release["id"] != release_id:
        raise ValueError("release ID changed while preparing")
    if (release["tag_name"] != decision["tag"] or release["target_commitish"] != decision["commit_sha"]
            or marker(decision) not in (release.get("body") or "")
            or release["prerelease"] != decision["prerelease"]):
        raise ValueError("existing draft belongs to a different product, commit, version, scope, or preparation owner")


def check_tag(name, decision):
    reference = tag_reference(name, decision["tag"])
    if reference is None or (decision.get("tag_object_sha")
                             and reference["object"]["sha"] != decision["tag_object_sha"]):
        raise ValueError("release tag was removed or moved")
    if peel_tag(name, reference["object"]) != decision["commit_sha"]:
        raise ValueError("tag changed while preparing; refusing stale packages")


def check_release_ci(name, decision):
    if decision["preparation_scope"] not in ("full", "macos-only", MIXED_PREVIEW_SCOPE):
        raise ValueError("unknown release preparation scope")
    if decision["preparation_scope"] == MIXED_PREVIEW_SCOPE:
        check_mixed_preview(decision)
    if decision["preparation_scope"] == "macos-only":
        check_macos_only(decision)
    if decision["product_id"] != "rust":
        variable = decision.get("release_gate_variable")
        gates = json.loads(os.environ.get("RELEASE_GATES", "{}"))
        if not variable or gates.get(variable) != "true":
            raise ValueError(f"{variable or 'product release gate'} must be configured after release qualification")
        if decision["product_id"] == "jvm":
            check_groovy_scope(decision)
    # GitHub's compare endpoint also proves both commits exist in this repository.
    main = api(f"repos/{name}/commits/main")["sha"]
    comparison = api(f"repos/{name}/compare/{decision['commit_sha']}...{main}")
    if comparison["status"] not in ("ahead", "identical"):
        raise ValueError("tag commit is not on main history")
    evidence = []
    for workflow in decision["required_ci_workflows"]:
        runs = pages(f"repos/{name}/actions/workflows/{workflow}/runs?event=push&branch=main&head_sha={decision['commit_sha']}")
        evidence.append(eligible_ci(runs, decision, name, workflow))
    return evidence


def guard(decision):
    name = repository()
    check_tag(name, decision)
    evidence = check_release_ci(name, decision)
    check_draft(existing_release(name, decision["tag"]), decision)
    return name, evidence


def write_outputs(decision):
    decision.setdefault("signing", "required")
    signed_platforms = []
    for row in decision["matrix"]["include"]:
        row["signing"] = package_signing(decision, row["platform"])
        if row["signing"] == "required":
            signed_platforms.append(row["platform"])
        prefix = ("UNSIGNED-MANUAL-INSTALL-" if decision["preparation_scope"] == MIXED_PREVIEW_SCOPE
                  else "UNSIGNED-DEVELOPMENT-") if row["signing"] == "off" else ""
        if decision.get("qualification_only"):
            prefix = "QUALIFICATION-" + prefix
        row["upload_artifact"] = prefix + row["artifact"]
    Path("release-bundle-plans").mkdir(exist_ok=True)
    Path("release-bundle-plans/decision.json").write_text(json.dumps(decision, indent=2) + "\n")
    with open(os.environ["GITHUB_OUTPUT"], "a") as output:
        for key in ("commit_sha", "product_id", "version", "tag", "channel", "matrix", "preparation_scope",
                    "controller_sha", "already_published", "publish_release_type"):
            value = decision.get(key, "")
            output.write(f"{key}={json.dumps(value, separators=(',', ':')) if isinstance(value, dict) else value}\n")
        output.write(f"signed_platforms={json.dumps(signed_platforms)}\n")
        output.write(f"qualification_only={str(bool(decision.get('qualification_only'))).lower()}\n")


def resolve(tag, preparation_scope):
    # Validation and planning are read-only. The Rust owner uses the catalog and exact local tag.
    decision = json.loads(command("target/debug/xtask", "release-version", "--tag", tag, "--preparation-scope", preparation_scope))
    reference = tag_reference(repository(), tag)
    if reference is None:
        raise ValueError("existing release tag is missing")
    decision["tag_object_sha"] = reference["object"]["sha"]
    name, evidence = guard(decision)
    decision["repository"] = name
    decision["ci"] = evidence
    decision["controller_sha"] = command("git", "rev-parse", "HEAD")
    write_outputs(decision)


def resolve_tag_push():
    if os.environ.get("GITHUB_EVENT_NAME") != "push" or os.environ.get("GITHUB_REF_TYPE") != "tag":
        raise ValueError("automatic draft preparation requires a tag push")
    event = json.loads(Path(os.environ["GITHUB_EVENT_PATH"]).read_text())
    name = repository()
    tag = os.environ.get("GITHUB_REF_NAME", "")
    if (event.get("ref") != f"refs/tags/{tag}" or os.environ.get("GITHUB_REF") != event["ref"]
            or event.get("deleted") is not False or event.get("forced") is not False
            or event.get("repository", {}).get("full_name") != name):
        raise ValueError("tag push repository/ref is invalid, deleted or force-updated")
    tag_object = event.get("after", "")
    if not re.fullmatch(r"[0-9a-f]{40}", tag_object):
        raise ValueError("tag push does not identify a valid Git object")
    decision = json.loads(command("target/debug/xtask", "release-version", "--tag", tag, "--preparation-scope", "macos-only"))
    if decision["product_id"] != "rust":
        raise ValueError("automatic releases are limited to Copper")
    check_macos_only(decision)
    if decision["commit_sha"] != command("git", "rev-parse", "--verify", f"{tag_object}^{{commit}}"):
        raise ValueError("tag commit changed since the push")
    decision["tag_object_sha"] = tag_object
    name, evidence = guard(decision)
    decision.update(repository=name, ci=evidence, controller_sha=command("git", "rev-parse", "HEAD"))
    write_outputs(decision)


def check_macos_only(decision):
    rows = decision["matrix"]["include"]
    if (decision["product_id"] not in ("rust", "jvm") or decision["preparation_scope"] != "macos-only"
            or len(rows) != 1 or rows[0]["platform"] != "macos" or rows[0]["target"] != APPLE_SILICON_TARGET):
        raise ValueError("macOS-only releases require exactly the catalog Apple Silicon target")


def check_mixed_preview(decision):
    if (decision["product_id"] not in ("rust", "jvm") or decision["channel"] != "preview"
            or decision.get("publish_release_type") != "prerelease" or decision["prerelease"] is not True):
        raise ValueError("unsigned Windows and Linux downloads require a supported prerelease")
    check_mixed_preview_targets(decision["matrix"]["include"])


def check_mixed_preview_targets(rows):
    if len(rows) != len(MIXED_PREVIEW_TARGETS) or {(row["platform"], row["target"]) for row in rows} != MIXED_PREVIEW_TARGETS:
        raise ValueError("unsigned downloads require the Apple Silicon macOS, Windows x86_64, and Linux x86_64 catalog targets")


def check_groovy_scope(decision):
    if (decision["preparation_scope"] not in ("macos-only", MIXED_PREVIEW_SCOPE)
            or decision.get("release_gate_variable") != GROOVY_RELEASE_GATE):
        raise ValueError("Groovy requires its independent gate and an approved package scope")


def package_signing(decision, platform):
    if decision["preparation_scope"] == MIXED_PREVIEW_SCOPE and platform != "macos":
        return "off"
    return decision.get("signing", "required")


def unsigned_download_name(filename, platform):
    extension = PACKAGE_EXTENSIONS[platform]
    if not filename.endswith(extension):
        raise ValueError("unsigned package filename has the wrong platform extension")
    return filename.removesuffix(extension) + "-unsigned-manual-install" + extension


def tagged_package_names(tag, target, manual_download):
    platform = target.split("-", 1)[0]
    stem = f"{tag}-{target}"
    package = stem + PACKAGE_EXTENSIONS[platform]
    return (unsigned_download_name(package, platform) if manual_download else package,
            f"{stem}-verification.json")


def dispatch_commit(product_name="Copper"):
    commit = os.environ.get("GITHUB_SHA", "")
    if (os.environ.get("GITHUB_EVENT_NAME") != "workflow_dispatch"
            or os.environ.get("GITHUB_REF") != "refs/heads/main"
            or not re.fullmatch(r"[0-9a-f]{40}", commit)
            or command("git", "rev-parse", "HEAD") != commit):
        raise ValueError(f"run Release {product_name} from main at the dispatch commit")
    return commit


def check_release_type(decision, release_type):
    if release_type not in ("prerelease", "stable"):
        raise ValueError("release type must be prerelease or stable")
    if decision["prerelease"] != (release_type == "prerelease"):
        raise ValueError("tag version must match the release type")


def report_published(name, decision, release):
    if release is None or release.get("draft") is True:
        return False
    product = next(product for product in catalog_products() if product["id"] == decision["product_id"])
    if (release.get("draft") is not False or not release.get("published_at")
            or release.get("tag_name") != decision["tag"]
            or release.get("target_commitish") != decision["commit_sha"]
            or release.get("prerelease") != decision["prerelease"]
            or not verified_release(release, product, decision["version"], decision["preparation_scope"])):
        raise ValueError("tag already has a published release with different identity or verification")
    url = f"https://github.com/{name}/releases/tag/{quote(decision['tag'], safe='')}"
    print(f"Published {decision['display_name']} release: {url}")
    if summary := os.environ.get("GITHUB_STEP_SUMMARY"):
        with open(summary, "a") as output:
            output.write(f"[Published {decision['display_name']} {decision['version']}]({url})\n")
    return True


def plan_copper_release(tag, release_type, include_unsigned_downloads=False):
    plan_product_release("rust", "Copper", tag, release_type, include_unsigned_downloads)


def plan_groovy_release(tag, release_type, include_unsigned_downloads=False):
    plan_product_release("jvm", "Groovy", tag, release_type, include_unsigned_downloads)


def plan_product_release(product_id, product_name, tag, release_type, include_unsigned_downloads):
    commit = dispatch_commit(product_name)
    if include_unsigned_downloads and release_type != "prerelease":
        raise ValueError(f"unsigned Windows and Linux downloads require a {product_name} prerelease")
    if release_type == "prerelease" and re.fullmatch(r"[a-z0-9-]+-v[0-9]+\.[0-9]+\.[0-9]+", tag):
        tag += "-rc.1"
    catalog_scope = "full" if include_unsigned_downloads else "macos-only"
    decision = json.loads(command("target/debug/xtask", "release-version", "--tag", tag,
                                  "--preparation-scope", catalog_scope, "--plan-only"))
    if decision["product_id"] != product_id:
        raise ValueError(f"{product_name} release requires its own catalog tag prefix")
    check_release_type(decision, release_type)
    decision["publish_release_type"] = release_type
    if include_unsigned_downloads:
        decision["preparation_scope"] = MIXED_PREVIEW_SCOPE
        check_mixed_preview(decision)
    else:
        check_macos_only(decision)
    name = repository()
    reference = tag_reference(name, tag)
    if reference and peel_tag(name, reference["object"]) != commit:
        raise ValueError("tag already points to a different commit; rerun the original workflow or choose a new tag")
    decision.update(commit_sha=commit, controller_sha=commit, repository=name,
                    tag_object_sha=reference["object"]["sha"] if reference else None,
                    create_tag=reference is None)
    if product_id == "jvm":
        # Check the independent gate even on the already-published recovery path.
        decision["ci"] = check_release_ci(name, decision)
    release = existing_release(name, tag)
    if reference and report_published(name, decision, release):
        decision["already_published"] = "true"
    else:
        check_draft(release, decision)
        if "ci" not in decision:
            decision["ci"] = check_release_ci(name, decision)
    write_outputs(decision)


def create_copper_tag():
    create_product_tag("rust", "Copper")


def create_product_tag(product_id, product_name):
    decision = checked_decision()
    if not decision.get("publish_release_type") or decision["product_id"] != product_id:
        raise ValueError(f"tag creation requires a Release {product_name} dispatch")
    name = repository()
    check_release_ci(name, decision)
    check_draft(existing_release(name, decision["tag"]), decision)
    if decision["create_tag"] and tag_reference(name, decision["tag"]) is None:
        try:
            api(f"repos/{name}/git/refs", "POST", {
                "ref": f"refs/tags/{decision['tag']}", "sha": decision["commit_sha"]})
        except RuntimeError:
            # The tag may have been created while this request was in flight.
            if tag_reference(name, decision["tag"]) is None:
                raise
    check_tag(name, decision)


def load_decision():
    return json.loads(Path("release-bundle-plans/decision.json").read_text())


def bundle_plans():
    decision = load_decision()
    for row in decision["matrix"]["include"]:
        environment = dict(os.environ, RELEASE_VERSION=decision["version"])
        if decision.get("qualification_only") and decision["product_id"] == "jvm":
            catalog_arguments = ["--groovy-qualification"]
        elif decision["tag"]:
            catalog_arguments = ["--catalog-commit", decision["commit_sha"]]
        else:
            catalog_arguments = []
        plan = json.loads(command("target/debug/xtask", "bundle", "--product", decision["product_id"],
                                  "--platform", row["platform"], "--target", row["target"], "--channel", decision["channel"],
                                  "--signing", package_signing(decision, row["platform"]), "--dry-run", *catalog_arguments, env=environment))
        plan["commit_sha"] = decision["commit_sha"]
        plan["preparation_scope"] = decision["preparation_scope"]
        if decision.get("qualification_only"):
            plan["qualification_only"] = True
        Path("release-bundle-plans", row["plan_file"]).write_text(json.dumps(plan, indent=2) + "\n")


def checksum(path):
    with path.open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def package_inventory(decision, directory):
    expected = set()
    records = []
    assets = {}
    for row in decision["matrix"]["include"]:
        platform = row["platform"]
        signing = package_signing(decision, platform)
        plan = json.loads(Path("release-bundle-plans", row["plan_file"]).read_text())
        for key, value in {"product_id": decision["product_id"], "commit_sha": decision["commit_sha"],
                           "channel": decision["channel"], "version": decision["version"], "update_namespace": decision["update_namespace"],
                           "platform": platform, "target": row["target"], "signing": signing,
                           "preparation_scope": decision["preparation_scope"]}.items():
            if plan.get(key) != value:
                raise ValueError(f"bundle plan {key} does not match approved release")
        if plan.get("qualification_only"):
            raise ValueError("local qualification packages cannot be attached to a release")
        filename = plan["artifact_name"]
        if Path(filename).name != filename or filename != row["artifact_name"]:
            raise ValueError("package filename does not match product/version")
        expected.add(filename)
        package = directory / filename
        receipt_name = f"verification-{row['artifact']}.json"
        expected.add(receipt_name)
        receipt_path = directory / receipt_name
        receipt = json.loads(receipt_path.read_text())
        for key, value in dict(identity(decision), platform=platform, artifact_name=filename, signing=signing).items():
            if receipt.get(key) != value:
                raise ValueError(f"verification evidence {key} does not match approved release")
        if decision["product_id"] == "jvm" and (
                receipt.get("product_identity_and_artwork_verified") is not True
                or receipt.get("qualification_only")):
            raise ValueError("verified Groovy identity and artwork evidence is missing")
        if signing == "required" and not receipt.get("signing_identity"):
            raise ValueError("verified signing identity is missing")
        if receipt.get("sha256") != checksum(package):
            raise ValueError("verified artifact hash changed")
        if signing == "off":
            if (decision["preparation_scope"] != MIXED_PREVIEW_SCOPE or platform == "macos"
                    or receipt.get("smoke_passed") is not True or "signing_identity" in receipt):
                raise ValueError("unsigned package requires a successful manual-download smoke receipt")
        if platform == "macos":
            verification = receipt.get("macos_verification", {})
            for kind in ("application", "dmg"):
                code = verification.get(kind, {})
                if (not code.get("stapled_ticket_validated") or not code.get("gatekeeper_assessed")
                        or not code.get("signature", {}).get("timestamp")):
                    raise ValueError("macOS notarization, ticket, timestamp or Gatekeeper evidence missing")
            if not verification["application"].get("nested_code") or not verification["application"].get("entitlements"):
                raise ValueError("macOS nested code or entitlement evidence missing")
        architecture = row["target"].split("-", 1)[0]
        public_package, public_receipt = tagged_package_names(
            decision["tag"], f"{platform}-{architecture}", signing == "off")
        assets[public_package] = package
        assets[public_receipt] = receipt_path
        receipt["release_asset_name"] = public_package
        receipt["release_receipt_name"] = public_receipt
        if platform == "linux" and signing == "required":
            for extension in (".asc", ".pub"):
                expected.add(filename + extension)
                assets[public_package + extension] = directory / (filename + extension)
            command("python3", "script/sign-linux-archive", "--verify-only", str(package))
        records.append(receipt)
    actual = {path.name for path in directory.iterdir() if path.is_file()}
    if actual != expected or any(path.is_dir() or path.is_symlink() for path in directory.iterdir()):
        raise ValueError("downloaded files do not exactly match selected product/platform inventory")
    if len(assets) != len(expected):
        raise ValueError("selected packages map to duplicate release asset names")
    return assets, records


def verify_remote_assets(assets, hashes):
    names = set()
    for asset in assets:
        name = asset["name"]
        if name in names or name not in hashes or asset.get("state") != "uploaded" or asset.get("digest") != "sha256:" + hashes[name]:
            raise ValueError(f"existing release asset conflicts with this verified build: {name}; review the release before retrying")
        names.add(name)
    return names


def download_packages():
    decision = load_decision()
    destination = Path("release-artifacts")
    destination.mkdir(exist_ok=False)
    for row in decision["matrix"]["include"]:
        command("gh", "run", "download", os.environ["GITHUB_RUN_ID"], "--repo", repository(), "--name", row["upload_artifact"], "--dir", str(destination))


def semver_key(value):
    match = re.fullmatch(r"(0|[1-9][0-9]*)\.(0|[1-9][0-9]*)\.(0|[1-9][0-9]*)(?:-([0-9A-Za-z-]+(?:\.[0-9A-Za-z-]+)*))?(?:\+[0-9A-Za-z-]+(?:\.[0-9A-Za-z-]+)*)?", value)
    if not match:
        raise ValueError("invalid semantic version")
    pre = match[4]
    identifiers = []
    if pre:
        for part in pre.split("."):
            if part.isdecimal():
                if part != str(int(part)):
                    raise ValueError("invalid numeric prerelease")
                identifiers.append((0, int(part)))
            else:
                identifiers.append((1, part))
    return tuple(map(int, match.group(1, 2, 3))) + (not bool(pre), tuple(identifiers))


def published_scope(release):
    body = release.get("body") or ""
    marker_match = re.search(r"<!-- made-product-release (\{[^\n]*\}) -->", body)
    if marker_match:
        return json.loads(marker_match[1]).get("preparation_scope", "full")
    if "made-product-release" in body:
        raise ValueError("malformed product release ownership marker")
    return "full"


def verification_asset_names(prefix):
    return f"{prefix}-verification.json", f"{prefix}-SHA256SUMS"


def verified_release(release, product, version, scope):
    body = release.get("body") or ""
    ownership = re.search(r"<!-- made-product-release (\{[^\n]*\}) -->", body)
    if not ownership:
        return False
    decision = json.loads(ownership[1])
    if scope == MIXED_PREVIEW_SCOPE and (product["id"] not in ("rust", "jvm") or release["prerelease"] is not True):
        return False
    if product["id"] == "jvm" and scope not in ("macos-only", MIXED_PREVIEW_SCOPE):
        return False
    if (decision.get("product_id") != product["id"] or decision.get("version") != version
            or decision.get("tag") != release["tag_name"]
            or decision.get("update_namespace") != product["update_namespace"]
            or decision.get("preparation_scope") != scope
            or decision.get("channel") != ("preview" if release["prerelease"] else "stable")
            or decision.get("commit_sha") != release.get("target_commitish")
            or not re.fullmatch(r"[0-9a-f]{40}", decision.get("commit_sha", ""))
            or ready_marker(decision) not in body):
        return False
    targets = [target for target in product.get("targets", [])
               if scope in ("full", MIXED_PREVIEW_SCOPE) or target.startswith("macos-")]
    if not targets:
        return False
    required = set(verification_asset_names(release["tag_name"]))
    # Historical releases use the build filenames in their published checksums and download URLs.
    historical = set(verification_asset_names(f"{product['id']}-{version}"))
    for target in targets:
        system, architecture = target.split("-", 1)
        extension = PACKAGE_EXTENSIONS[system].removeprefix(".")
        package = product["artifact_name"].format(product=product["id"], version=version,
                                                  platform=system, arch=architecture, extension=extension)
        manual_download = scope == MIXED_PREVIEW_SCOPE and system != "macos"
        tagged_package, tagged_receipt = tagged_package_names(release["tag_name"], target, manual_download)
        required.update((tagged_package, tagged_receipt))
        historical.update((unsigned_download_name(package, system) if manual_download else package,
                           f"verification-{product['id']}-{target}.json"))
        if system == "linux" and not manual_download:
            required.update((tagged_package + ".asc", tagged_package + ".pub"))
            historical.update((package + ".asc", package + ".pub"))
    assets = release.get("assets", [])
    names = {asset["name"] for asset in assets
             if asset.get("state") == "uploaded" and re.fullmatch(r"sha256:[0-9a-f]{64}", asset.get("digest") or "")}
    return len(assets) == len(names) and names in (required, historical)


def latest_release(releases, product, channel, platform=None):
    if channel not in ("stable", "preview"):
        raise ValueError("unsupported product release channel")
    candidates = []
    for release in releases:
        tag = release.get("tag_name", "")
        prefix = product["release_tag_prefix"]
        if release.get("draft") is not False or not release.get("published_at") or not tag.startswith(prefix):
            continue
        try:
            scope = published_scope(release)
            if scope not in ("full", "macos-only", MIXED_PREVIEW_SCOPE) or (scope != "full" and platform != "macos"):
                continue
            version = tag[len(prefix):]
            key = semver_key(version)
        except ValueError:
            continue
        prerelease = not key[3]
        if prerelease != release.get("prerelease") or prerelease != (channel == "preview"):
            continue
        if product.get("id") in ("rust", "jvm") or prerelease:
            if not verified_release(release, product, version, scope):
                continue
        elif "targets" in product:
            names = {asset.get("name") for asset in release.get("assets", []) if asset.get("state") == "uploaded"}
            expected = set()
            for target in product["targets"]:
                target_platform, architecture = target.split("-", 1)
                if platform and platform != target_platform:
                    continue
                extension = {"macos": "dmg", "windows": "exe", "linux": "tar.gz"}[target_platform]
                expected.add(product["artifact_name"].format(product=product["id"], version=version,
                                                            platform=target_platform, arch=architecture, extension=extension))
            if not expected or not expected <= names:
                continue
        elif platform:
            continue
        candidates.append((key, release))
    return max(candidates, key=lambda entry: (entry[0], entry[1]["published_at"], entry[1]["tag_name"]))[1] if candidates else None


def release_notes(decision, name):
    products = catalog_products()
    product = next(product for product in products if product["id"] == decision["product_id"])
    releases = pages(f"repos/{name}/releases")
    # Only earlier releases of this product/channel delimit these notes.
    previous = latest_release([release for release in releases if release.get("tag_name") != decision["tag"]
                               and release.get("tag_name", "").startswith(product["release_tag_prefix"])
                               and _older(release["tag_name"][len(product["release_tag_prefix"]):], decision["version"])], product, decision["channel"])
    if previous:
        comparison = f"https://github.com/{name}/compare/{quote(previous['tag_name'], safe='')}...{quote(decision['tag'], safe='')}"
        return (f"{decision['display_name']} {decision['version']} ({decision['channel']}).\n\n"
                f"[Changes from the preceding published {decision['display_name']} release in this channel]({comparison}).")
    return (f"{decision['display_name']} {decision['version']} from `{decision['commit_sha']}`. "
            "No earlier published release of this product/channel is available as a notes baseline.")


def _older(version, target):
    try:
        return semver_key(version) < semver_key(target)
    except ValueError:
        return False


def checked_decision():
    decision = load_decision()
    for key, environment_key in (("commit_sha", "EXPECTED_COMMIT"), ("product_id", "EXPECTED_PRODUCT"),
                                 ("tag", "EXPECTED_TAG"), ("preparation_scope", "EXPECTED_SCOPE")):
        if os.environ.get(environment_key) != decision[key]:
            raise ValueError("downloaded decision differs from approved job outputs")
    if (decision.get("qualification_only") or decision.get("signing", "required") != "required"
            or not decision["tag"] or decision["channel"] not in ("stable", "preview")):
        raise ValueError("qualification or development artifacts cannot be attached to a release")
    if not re.fullmatch(r"[a-z0-9-]+-v[0-9A-Za-z.+-]+", decision["tag"]):
        raise ValueError("release tag cannot be used as an asset filename prefix")
    release_type = os.environ.get("EXPECTED_RELEASE_TYPE", "")
    if decision.get("publish_release_type", "") != release_type:
        raise ValueError("downloaded decision differs from the requested release type")
    include_unsigned_downloads = os.environ.get("EXPECTED_UNSIGNED_DOWNLOADS") == "true"
    if include_unsigned_downloads != (decision["preparation_scope"] == MIXED_PREVIEW_SCOPE):
        raise ValueError("downloaded decision differs from the requested unsigned downloads")
    if release_type:
        product_id = os.environ.get("EXPECTED_RELEASE_PRODUCT", "rust")
        if product_id not in ("rust", "jvm") or decision["product_id"] != product_id:
            raise ValueError("downloaded decision differs from the requested release product")
        check_release_type(decision, release_type)
        if product_id == "jvm":
            check_groovy_scope(decision)
        if include_unsigned_downloads:
            check_mixed_preview(decision)
        else:
            check_macos_only(decision)
        if decision["commit_sha"] != dispatch_commit(decision["display_name"]):
            raise ValueError("downloaded decision differs from the dispatch commit")
    if os.environ.get("GITHUB_EVENT_NAME") == "push" and os.environ.get("GITHUB_REF_TYPE") == "tag":
        event = json.loads(Path(os.environ["GITHUB_EVENT_PATH"]).read_text())
        if decision.get("tag_object_sha") != event.get("after") or event.get("ref") != f"refs/tags/{decision['tag']}":
            raise ValueError("downloaded decision differs from the approved tag push")
    return decision


def draft():
    decision = checked_decision()
    publish = bool(decision.get("publish_release_type"))
    if publish:
        name = repository()
        check_tag(name, decision)
        if report_published(name, decision, existing_release(name, decision["tag"])):
            return
    name, evidence = guard(decision)
    directory = Path("release-artifacts")
    assets, records = package_inventory(decision, directory)
    hashes = {filename: checksum(path) for filename, path in assets.items()}
    notes = release_notes(decision, name)
    manifest_name, checksum_name = verification_asset_names(decision["tag"])
    assets[manifest_name] = directory / manifest_name
    assets[checksum_name] = directory / checksum_name
    assets[manifest_name].write_text(json.dumps({**identity(decision), "packages": records, "sha256": hashes}, indent=2, sort_keys=True) + "\n")
    hashes[manifest_name] = checksum(assets[manifest_name])
    assets[checksum_name].write_text("".join(f"{digest}  {filename}\n" for filename, digest in sorted(hashes.items())))
    hashes[checksum_name] = checksum(assets[checksum_name])
    run_url = f"https://github.com/{name}/actions/runs/{os.environ['GITHUB_RUN_ID']}"
    mixed_preview = decision["preparation_scope"] == MIXED_PREVIEW_SCOPE
    verification = ("All packages passed platform smoke verification. The macOS package passed signing and notarization verification. "
                    if mixed_preview else "Packages passed required signing and platform smoke verification. ")
    body = (f"{marker(decision)}\n\n{notes}\n\n### Verification\n\n"
            f"Product: `{decision['product_id']}` · Version: `{decision['version']}` · Channel: `{decision['channel']}`\n\n"
            f"Commit: `{decision['commit_sha']}`\n\n{verification}"
            f"See `{manifest_name}` and `{checksum_name}`.\n\nPreparation: {run_url}\n\n"
            + "\n".join(f"Required CI: {run['html_url']}" for run in evidence) + "\n")
    if not publish:
        body += "\nReview the packages and verification evidence before clicking **Publish release**.\n"
    label = " (macOS only)" if decision["preparation_scope"] == "macos-only" else ""
    if label:
        body += "\n**macOS-only preparation.** Windows and Linux packages are not included or qualified by this release. This release is excluded from their updater selection and from the default full-platform release feed.\n"
    release = existing_release(name, decision["tag"])
    check_draft(release, decision)
    verify_remote_assets(release["assets"] if release else [], hashes)
    if release is None:
        # guard() verified the existing tag. target_commitish cannot cause a new tag in this path.
        guard(decision)
        release = api(f"repos/{name}/releases", "POST", {
            "tag_name": decision["tag"], "target_commitish": decision["commit_sha"],
            "name": f"{decision['display_name']} {decision['version']}{label} (preparing)",
            "body": marker(decision) + "\n\nPreparation is incomplete. Do not publish.",
            "draft": True, "prerelease": decision["prerelease"], "make_latest": "false"})
    release_id = release["id"]
    for filename in sorted(hashes):
        guard(decision)
        release = api(f"repos/{name}/releases/{release_id}")
        check_draft(release, decision, release_id)
        present = verify_remote_assets(release["assets"], hashes)
        if filename not in present:
            upload_asset(name, release, assets[filename], filename)
    guard(decision)
    release = api(f"repos/{name}/releases/{release_id}")
    check_draft(release, decision, release_id)
    if verify_remote_assets(release["assets"], hashes) != set(hashes):
        raise ValueError("draft asset inventory is incomplete")
    placeholder = marker(decision) + "\n\nPreparation is incomplete. Do not publish."
    if release.get("body") != placeholder:
        body = release["body"]
    if mixed_preview and UNSIGNED_DOWNLOAD_NOTE not in body:
        body += "\n\n" + UNSIGNED_DOWNLOAD_NOTE
    if ready_marker(decision) not in body:
        body += "\n\n" + ready_marker(decision)
    update = {"name": f"{decision['display_name']} {decision['version']}{label}",
              "body": body, "make_latest": "false"}
    if publish:
        update.update(draft=False, prerelease=decision["prerelease"],
                      make_latest="false" if decision["prerelease"] else "true")
    release = api(f"repos/{name}/releases/{release_id}", "PATCH", update)
    if publish:
        if verify_remote_assets(release["assets"], hashes) != set(hashes) or not report_published(name, decision, release):
            raise ValueError("GitHub did not confirm publication with the verified assets")
    else:
        print(f"Verified draft ready for human review: https://github.com/{name}/releases")


def upload_asset(name, release, path, filename):
    # Keep the write token on GitHub's uploads host and stream the package.
    endpoint = f"/repos/{name}/releases/{release['id']}/assets"
    if release.get("upload_url", "").split("{", 1)[0] != "https://uploads.github.com" + endpoint:
        raise ValueError("release asset endpoint does not match the verified release ID")
    connection = HTTPSConnection("uploads.github.com", timeout=120)
    try:
        with path.open("rb") as source:
            connection.request("POST", endpoint + "?" + urlencode({"name": filename}), source, {
                "Authorization": "Bearer " + os.environ["GH_TOKEN"],
                "Content-Type": "application/octet-stream",
                "Content-Length": str(path.stat().st_size),
                "Accept": "application/vnd.github+json",
            })
            status = connection.getresponse().status
    except (OSError, HTTPException):
        raise RuntimeError(f"upload interrupted for {filename}; retry the upload job with the same build artifacts") from None
    finally:
        connection.close()
    if status != 201:
        raise RuntimeError(f"upload failed for {filename} (HTTP {status}); check release immutability, asset conflicts and token permissions")


def contract(version, commit, preparation_scope, development=False):
    # Non-publishing signing validation reuses the same catalog/matrix and bundlers.
    semver_key(version)
    product = next(product for product in catalog_products() if product["id"] == "rust")
    # The resolver remains authoritative; contract validation never resolves or creates a Git tag.
    result = json.loads(command("target/debug/xtask", "release-version", "--tag", product["release_tag_prefix"] + version, "--preparation-scope", preparation_scope, "--plan-only"))
    result["commit_sha"] = commit
    result["tag"] = ""
    result["signing"] = "off" if development else "required"
    write_outputs(result)


def qualify_product(product_id, version, commit, release_type):
    if (os.environ.get("GITHUB_EVENT_NAME") != "workflow_dispatch"
            or not re.fullmatch(r"[0-9a-f]{40}", commit)
            or commit != os.environ.get("GITHUB_SHA")
            or command("git", "rev-parse", "HEAD") != commit):
        raise ValueError("qualification requires a manual run at the exact checkout commit")
    prerelease = not semver_key(version)[3]
    if prerelease != (release_type == "prerelease"):
        raise ValueError("qualification version must match the selected release type")
    product = next(product for product in catalog_products() if product["id"] == product_id)
    catalog_scope = "full" if prerelease else "macos-only"
    options = ["--groovy-qualification"] if product_id == "jvm" else []
    result = json.loads(command("target/debug/xtask", "release-version",
                                "--tag", product["release_tag_prefix"] + version,
                                "--preparation-scope", catalog_scope, "--plan-only", *options))
    if result["product_id"] != product_id:
        raise ValueError("qualification plan differs from the requested product")
    check_release_type(result, release_type)
    result.update(commit_sha=commit, controller_sha=commit, tag="", signing="required",
                  preparation_scope=MIXED_PREVIEW_SCOPE if prerelease else "macos-only", qualification_only=True)
    if prerelease:
        check_mixed_preview_targets(result["matrix"]["include"])
    else:
        check_macos_only(result)
    if product_id == "jvm":
        check_groovy_scope(result)
        for row in result["matrix"]["include"]:
            if row["platform"] == "macos":
                continue
            old_name = row["artifact_name"]
            row["artifact_name"] = unsigned_download_name(old_name, row["platform"])
            row["artifact_path"] = row["artifact_path"].replace(old_name, row["artifact_name"])
    write_outputs(result)


def latest(product_id, channel, platform):
    products = [product for product in catalog_products() if product["id"] == product_id]
    if len(products) != 1 or products[0]["status"] != "enabled":
        raise ValueError("unknown or unqualified product")
    product = products[0]
    release = latest_release(pages(f"repos/{repository()}/releases"), product, channel, platform)
    if release is None:
        raise ValueError("no published release for this product/channel")
    assets = release["assets"]
    if platform:
        suffix = PACKAGE_EXTENSIONS[platform]
        assets = [asset for asset in assets if asset["name"].endswith(suffix)]
    print(json.dumps({"product_id": product_id, "update_namespace": product["update_namespace"],
                      "channel": channel, "version": release["tag_name"][len(product["release_tag_prefix"]):],
                      "tag": release["tag_name"], "assets": assets}))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="operation", required=True)
    resolve_parser = commands.add_parser("resolve")
    resolve_parser.add_argument("--tag", required=True)
    resolve_parser.add_argument("--preparation-scope", choices=("full", "macos-only"), default="full")
    contract_parser = commands.add_parser("contract")
    contract_parser.add_argument("--development", action="store_true")
    contract_parser.add_argument("--version", required=True)
    contract_parser.add_argument("--commit", required=True)
    contract_parser.add_argument("--preparation-scope", choices=("full", "macos-only"), default="full")
    qualification_parser = commands.add_parser("qualify")
    qualification_parser.add_argument("--product", choices=("rust", "jvm"), required=True)
    qualification_parser.add_argument("--version", required=True)
    qualification_parser.add_argument("--commit", required=True)
    qualification_parser.add_argument("--release-type", choices=("prerelease", "stable"), required=True)
    latest_parser = commands.add_parser("latest")
    latest_parser.add_argument("--product", required=True)
    latest_parser.add_argument("--channel", choices=("stable", "preview"), required=True)
    latest_parser.add_argument("--platform", choices=("macos", "linux", "windows"))
    for name in ("plan-copper-release", "plan-groovy-release"):
        release_parser = commands.add_parser(name)
        release_parser.add_argument("--tag", required=True)
        release_parser.add_argument("--release-type", choices=("prerelease", "stable"), required=True)
        release_parser.add_argument("--include-unsigned-downloads", action="store_true")
    for name in ("bundle-plans", "download-packages", "draft", "resolve-tag-push",
                 "create-copper-tag", "create-groovy-tag"):
        commands.add_parser(name)
    arguments = parser.parse_args()
    try:
        if arguments.operation == "resolve":
            resolve(arguments.tag, arguments.preparation_scope)
        elif arguments.operation == "contract":
            contract(arguments.version, arguments.commit, arguments.preparation_scope, arguments.development)
        elif arguments.operation == "qualify":
            qualify_product(arguments.product, arguments.version, arguments.commit, arguments.release_type)
        elif arguments.operation == "latest":
            latest(arguments.product, arguments.channel, arguments.platform)
        elif arguments.operation == "bundle-plans":
            bundle_plans()
        elif arguments.operation == "download-packages":
            download_packages()
        elif arguments.operation == "resolve-tag-push":
            resolve_tag_push()
        elif arguments.operation == "plan-copper-release":
            plan_copper_release(arguments.tag, arguments.release_type, arguments.include_unsigned_downloads)
        elif arguments.operation == "plan-groovy-release":
            plan_groovy_release(arguments.tag, arguments.release_type, arguments.include_unsigned_downloads)
        elif arguments.operation == "create-copper-tag":
            create_copper_tag()
        elif arguments.operation == "create-groovy-tag":
            create_product_tag("jvm", "Groovy")
        elif arguments.operation == "draft":
            draft()
    except (RuntimeError, ValueError, KeyError, OSError) as error:
        print(f"Release preparation blocked: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
