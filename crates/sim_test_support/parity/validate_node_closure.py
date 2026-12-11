#!/usr/bin/env python3

import csv
from hashlib import sha256
import json
import os
from pathlib import Path
import re
import subprocess
import sys
from tempfile import TemporaryDirectory


WORKSPACE = Path(__file__).resolve().parents[3]
VALIDATION = "VAL-NODE-CLOSURE-001"
CATALOGS = Path(__file__).resolve().parent / "catalogs"
NODE_CATALOGS = {
    "backend-nodes.csv": True,
    "backend-inactive-nodes.csv": False,
}
FIXTURES = (*NODE_CATALOGS, "backend-node-contracts.json")
PROFILES = ("default", "diffusion_fixture")


def reconcile_profile(case, registered, identifier):
    behavior = case.get("behavior")
    admission = case.get("runtime_admission")
    if admission in {"missing_descriptor", "descriptor_only"}:
        expected = ("missing_descriptor", "runtime_descriptor_missing") if registered else (
            "descriptor_only", "source_inactive_rejected"
        )
        if (admission, behavior) != expected or case.get("compiler_rejection") != "unknown_node_type":
            raise ValueError(f"row has an invalid descriptor-only result for {identifier}")
        return
    if admission not in {"executable", "provider_required", "unavailable"}:
        raise ValueError(f"row has no checked runtime admission for {identifier}")
    if not re.fullmatch(r"[a-f0-9]{64}", case.get("runtime_schema_sha256", "")):
        raise ValueError(f"row has no checked runtime schema for {identifier}")
    if registered:
        if behavior == "source_execution_comparison_pending":
            return
        if behavior != "source_behavior_verified" or admission != "executable":
            raise ValueError(f"row has no explicit behavior result for {identifier}")
    elif behavior != "source_inactive_rejected" or admission != "unavailable":
        raise ValueError(f"inactive row was not rejected for {identifier}")


def reconcile(report):
    if report.get("validation_id") != VALIDATION:
        raise ValueError("validation identity differs")
    digests = {name: sha256((CATALOGS / name).read_bytes()).hexdigest() for name in FIXTURES}
    if report.get("fixture_digests") != digests:
        raise ValueError("fixture digests differ from the current catalog")
    environment = report.get("environment")
    if not isinstance(environment, dict) or not all(
        environment.get(key) for key in ("operating_system", "architecture", "backend_identity")
    ):
        raise ValueError("receipt has no execution environment")
    cases = report.get("cases")
    if not isinstance(cases, dict):
        raise ValueError("receipt has no per-node results")

    csv.field_size_limit(2 * 1024 * 1024)
    inventory = {}
    for name, registered in NODE_CATALOGS.items():
        with (CATALOGS / name).open(newline="", encoding="utf-8") as source:
            for row in csv.DictReader(source):
                identifier = row["node_identifier"]
                if identifier in inventory:
                    raise ValueError(f"duplicate catalog row {identifier}")
                inventory[identifier] = (row["feature_id"], registered)
    if not inventory or cases.keys() != inventory.keys():
        missing = sorted(inventory.keys() - cases.keys())
        extra = sorted(cases.keys() - inventory.keys())
        raise ValueError(f"case coverage differs from the catalog (missing {missing}, extra {extra})")

    missing_descriptors, pending_comparisons = [], []
    for identifier, (feature_id, registered) in sorted(inventory.items()):
        case = cases[identifier]
        if case.get("feature_id") != feature_id or case.get("registered") is not registered:
            raise ValueError(f"row identity differs for {identifier}")
        if not re.fullmatch(r"[a-f0-9]{64}", case.get("source_object_info_sha256", "")):
            raise ValueError(f"row has no source object-info identity for {identifier}")
        profiles = case.get("profiles")
        if not isinstance(profiles, dict) or profiles.keys() != set(PROFILES):
            raise ValueError(f"row has an incomplete runtime profile set for {identifier}")
        for profile in PROFILES:
            reconcile_profile(profiles[profile], registered, f"{identifier}/{profile}")
        behaviors = {profiles[profile]["behavior"] for profile in PROFILES}
        if behaviors == {"runtime_descriptor_missing"}:
            missing_descriptors.append(identifier)
        elif "source_execution_comparison_pending" in behaviors:
            pending_comparisons.append(identifier)
    report["missing_runtime_descriptors"] = missing_descriptors
    report["pending_behavior_comparisons"] = pending_comparisons
    report["status"] = "partial" if missing_descriptors or pending_comparisons else "complete"
    return report


def main():
    cargo = os.environ.get("CARGO", "cargo")
    metadata = subprocess.run(
        [cargo, "metadata", "--locked", "--no-deps", "--format-version", "1"],
        cwd=WORKSPACE,
        text=True,
        stdout=subprocess.PIPE,
        check=True,
    )
    target = Path(json.loads(metadata.stdout)["target_directory"])
    receipt = target / "comfy-parity" / "val-node-closure-001.json"
    receipt.parent.mkdir(parents=True, exist_ok=True)

    with TemporaryDirectory(dir=receipt.parent, prefix="node-closure-") as directory:
        candidate = Path(directory) / "receipt.json"
        result = subprocess.run(
            [cargo, "test", "--locked", "--color", "never", "-p", "sim_test_support",
             "--test", "native_node_family_e2e", "val_node_closure_001", "--", "--exact"],
            cwd=WORKSPACE,
            env=dict(os.environ, SIM_NODE_CLOSURE_RECEIPT=str(candidate)),
            text=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
        )
        print(result.stdout, end="")
        if result.returncode:
            return result.returncode
        if not re.search(r"^test val_node_closure_001 \.\.\. ok$", result.stdout, re.MULTILINE):
            print(f"{VALIDATION} selected no passing closure test.", file=sys.stderr)
            return 1
        try:
            report = reconcile(json.loads(candidate.read_bytes()))
            candidate.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
            candidate.replace(receipt)
        except (OSError, ValueError, TypeError, AttributeError, KeyError) as error:
            print(f"{VALIDATION} could not verify its fresh receipt ({error}).", file=sys.stderr)
            return 1

    print(f"{VALIDATION} {report['status']} ({len(report['cases'])} rows, "
          f"{len(report['missing_runtime_descriptors'])} missing runtime descriptors, "
          f"{len(report['pending_behavior_comparisons'])} pending behavioral comparisons): {receipt}")
    return 0 if report["status"] == "complete" else 1


if __name__ == "__main__":
    raise SystemExit(main())
