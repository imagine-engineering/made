from __future__ import annotations

import argparse
import ast
import hashlib
import json
import math
from pathlib import Path
from types import SimpleNamespace


def capture(root, tensors):
    path = root / "comfy_extras" / "nodes_preview_any.py"
    source = path.read_bytes()
    digest = hashlib.sha256(source).hexdigest()
    if digest != "06539abd0ccfd7d85503b87cf416948ee2eca80dec6dac35dfc8710f3b493a8a":
        raise ValueError("PreviewAny source digest changed")
    tree = ast.parse(source, filename=path.name)
    node = next(item for item in tree.body if isinstance(item, ast.ClassDef) and item.name == "PreviewAny")
    method = next(item for item in node.body if isinstance(item, ast.FunctionDef) and item.name == "main")
    if tensors:
        import torch
        if torch.__version__ != "2.10.0":
            raise ValueError("Tensor previews require the reference torch 2.10.0")
    else:
        torch = SimpleNamespace(set_printoptions=lambda **kwargs: None)
    scope = {"json": json, "torch": torch}
    exec(compile(ast.Module(body=[method], type_ignores=[]), path.name, "exec"), scope)
    if tensors:
        cases = []
        for shape, pattern in [
            ([1, 1, 2, 3], [-0.0, 0.0, 1.0, 12.0, -100.0, 4.0]),
            ([1, 2, 3, 4], [0.125, 0.25, -0.3, 0.0, 1.0]),
            ([2, 13, 13, 3], [0.0, 0.125, 0.5, 1.0]),
            ([1, 1, 1001, 1], [1e-6, -0.125, 0.0, 1e8]),
            ([1, 2, 17], [0.0, 0.5, 0.75, -1.0]),
            ([1000], [0.0, 1.0]),
            ([1001], [1e-7, -2.5, 1.0]),
            ([16], [0.0]),
        ]:
            count = math.prod(shape)
            pixels = [pattern[index % len(pattern)] for index in range(count)]
            source = torch.tensor(pixels, dtype=torch.float32).reshape(shape)
            result = scope["main"](None, source)
            if result["ui"]["text"] != result["result"]:
                raise ValueError("Preview text does not match returned text")
            cases.append({"shape": shape, "pattern": pattern, "text": result["result"][0]})
        return {"source_sha256": digest, "torch": torch.__version__, "cases": cases}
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
    parser.add_argument("--tensors", action="store_true")
    args = parser.parse_args()
    print(json.dumps(capture(args.source_root, args.tensors), indent=2, allow_nan=False))
