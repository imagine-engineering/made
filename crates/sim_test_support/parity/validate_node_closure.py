#!/usr/bin/env python3

import json
import os
from pathlib import Path
import re
import subprocess
import sys
import time


WORKSPACE = Path(__file__).resolve().parents[3]
VALIDATION = "VAL-NODE-CLOSURE-001"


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
    started = time.time_ns()

    result = subprocess.run(
        [cargo, "test", "--locked", "--color", "never", "-p", "sim_nodes", "val_node_closure_001"],
        cwd=WORKSPACE,
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
    )
    print(result.stdout, end="")
    if result.returncode:
        return result.returncode

    passed = re.findall(r"^test result: ok\. (\d+) passed;", result.stdout, re.MULTILINE)
    if not any(int(count) for count in passed):
        print(f"{VALIDATION} selected no passing tests.", file=sys.stderr)
        return 1

    try:
        if receipt.stat().st_mtime_ns < started:
            print(f"{VALIDATION} did not refresh {receipt}.", file=sys.stderr)
            return 1
        report = json.loads(receipt.read_bytes())
    except (OSError, ValueError) as error:
        print(f"{VALIDATION} could not read its receipt at {receipt} ({error}).", file=sys.stderr)
        return 1

    cases = report.get("cases") if isinstance(report, dict) else None
    if not isinstance(cases, (dict, list)) or not cases or report.get("validation_id") != VALIDATION:
        print(f"{VALIDATION} did not write a receipt with case results at {receipt}.", file=sys.stderr)
        return 1

    print(f"{VALIDATION} wrote {receipt}.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
