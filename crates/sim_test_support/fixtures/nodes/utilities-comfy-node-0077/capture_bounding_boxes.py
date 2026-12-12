from __future__ import annotations

import argparse
import ast
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import PIL
from PIL import Image, ImageDraw, ImageEnhance, ImageFont
import torch


def checked(path, digest):
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != digest:
        raise ValueError(f"Source changed: {path.name}")
    return ast.parse(data).body


def capture(root):
    if PIL.__version__ != "12.3.0":
        raise ValueError("Expected Pillow 12.3.0")
    color = checked(root / "comfy_extras/color_util.py",
                    "37d0395fad834def499b97e17ced4301ba21c6c7bed7192210d088634ecc4109")
    boxes = checked(root / "comfy_extras/nodes_bounding_boxes.py",
                    "9352fd01817cbb7ef876fc5d0f77a4f4d7d7281d30431fa40a7edf4430154984")
    node = next(item for item in boxes if getattr(item, "name", None) == "CreateBoundingBoxes")
    execute = next(item for item in node.body if getattr(item, "name", None) == "execute")
    execute.decorator_list = []
    scope = dict(globals(), io=SimpleNamespace(NodeOutput=lambda *args, ui: (args, ui)))
    definitions = [item for item in color + boxes if isinstance(item, (ast.Assign, ast.FunctionDef))]
    exec(compile(ast.Module(body=definitions + [execute], type_ignores=[]), "nodes_bounding_boxes.py", "exec"), scope)
    cases = []
    for width, height, state, background in [
        (64, 64, [], None),
        (320, 192, [
            {"x": 12, "y": 10, "width": 124, "height": 160,
             "metadata": {"type": "text", "text": "SIM", "desc": "Lines of text that wrap\nwith a break", "palette": ["#fab232", "#E432c1"]}},
            {"x": 156, "y": 46, "width": 140, "height": 100,
             "metadata": {"desc": "A blue object", "palette": ["#1440cc", "#56edbb", "#344556", "#ddeeff", "#eeeeFF", "#000000"]}},
        ], None),
        (128, 96, [None, {"x": 110, "y": 90, "width": -115, "height": -105},
                   {"x": 20.5, "y": 24.5, "width": 42.5, "height": 55.5,
                    "metadata": {"palette": ["", "bad"], "type": "other", "desc": "second box"}}], None),
        (1600, 800, [{"x": 16, "y": 24, "width": 1400, "height": 640}], None),
        (64, 64, [{"x": 8, "y": 8, "width": 48, "height": 48}], [2, 48, 96, 4]),
        (64, 64, [], [1, 64, 1152, 3]),
    ]:
        image = None
        if background:
            image = torch.arange(np.prod(background), dtype=torch.float32).remainder(256).div(255.0).reshape(background)
        (preview, pixels, elements), ui = scope["execute"](None, width, height, state, image)
        rgb = (preview.numpy() * 255.0).round().astype(np.uint8)
        cases.append({"width": width, "height": height, "editor_state": state, "background": background,
                      "pixels": pixels, "elements": elements, "ui": ui, "shape": list(preview.shape),
                      "rgb_sha256": hashlib.sha256(rgb.tobytes()).hexdigest()})
    return cases


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("source_root", type=Path)
    print(json.dumps(capture(parser.parse_args().source_root), indent=2, allow_nan=False))
