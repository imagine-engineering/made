from __future__ import annotations

import argparse
import ast
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace


def capture(root):
    path = root / "comfy_extras" / "nodes_preview_any.py"
    source = path.read_bytes()
    digest = hashlib.sha256(source).hexdigest()
    if digest != "06539abd0ccfd7d85503b87cf416948ee2eca80dec6dac35dfc8710f3b493a8a":
        raise ValueError("PreviewAny source digest changed")
    tree = ast.parse(source, filename=path.name)
    node = next(item for item in tree.body if isinstance(item, ast.ClassDef) and item.name == "PreviewAny")
    method = next(item for item in node.body if isinstance(item, ast.FunctionDef) and item.name == "main")
    # Only JSON inputs are captured. No tensor formatting is exercised.
    scope = {"json": json, "torch": SimpleNamespace(set_printoptions=lambda **kwargs: None)}
    exec(compile(ast.Module(body=[method], type_ignores=[]), path.name, "exec"), scope)
    values = [
        None, True, False, -9, 2**64 - 1, 0.0, -0.0, 1e-6, 1e17, "", "Hello\n🌍",
        ["a", 0], {}, {"café": ["🌍", 1e-6, True, None], "a": {"b": "a\nb"}},
    ]
    return {
        "source_sha256": digest,
        "cases": [{"input": value, **scope["main"](None, value)} for value in values],
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("source_root", type=Path)
    print(json.dumps(capture(parser.parse_args().source_root), indent=2, allow_nan=False))
