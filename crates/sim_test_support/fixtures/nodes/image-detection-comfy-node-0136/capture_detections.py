from __future__ import annotations

import argparse
import ast
import hashlib
import json
import math
from pathlib import Path
from types import SimpleNamespace

import PIL
from PIL import ImageDraw, ImageFont
import torch
import torchvision
from torchvision.transforms import ToPILImage, ToTensor


def definitions(path, digest):
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != digest:
        raise ValueError(f"Source changed: {path.name}")
    return ast.parse(data).body


def capture(root):
    if (torch.__version__.split("+")[0], torchvision.__version__.split("+")[0], PIL.__version__) != ("2.10.0", "0.25.0", "12.3.0"):
        raise ValueError("Expected Torch 2.10.0, Torchvision 0.25.0 and Pillow 12.3.0")
    try:
        ImageFont.truetype("arial.ttf", 16)
    except OSError:
        pass
    else:
        raise ValueError("The reference profile requires the Pillow default font")
    source = definitions(root / "comfy_extras/nodes_rtdetr.py", "d7aa0fcf5aa244b00fc85dfa66d281db3d3aa15bc3fe1babe8d46a064cb32918")
    labels = definitions(root / "comfy/ldm/rt_detr/rtdetr_v4.py", "2bcb7202cb77a417f822842cfbeb7acf59d618e218177e365531b067899f7a58")
    classes = next(ast.literal_eval(item.value) for item in labels if isinstance(item, ast.Assign) and getattr(item.targets[0], "id", "") == "COCO_CLASSES")
    node = next(item for item in source if isinstance(item, ast.ClassDef) and item.name == "DrawBBoxes")
    node.bases = []
    scope = dict(globals(), COCO_CLASSES=classes, io=SimpleNamespace(NodeOutput=lambda image: image),
                 comfy=SimpleNamespace(model_management=SimpleNamespace(intermediate_device=lambda: "cpu")))
    exec(compile(ast.Module(body=[node], type_ignores=[]), "nodes_rtdetr.py", "exec"), scope)
    cases = []
    boxes = [
        dict(x=3, y=6, width=89, height=32, label="bicycle", score=0.77),
        dict(x=18, y=16, width=63, height=42, label="cat", score=0.125),
        dict(x=-12, y=-18, width=100, height=28, label="unsupported"),
    ]
    for shape, frames in [
        (None, []),
        (None, [[dict(x=12, y=10, width=124, height=160), dict(x=156, y=46, width=140, height=100)]]),
        (None, [[boxes[0]], [boxes[1]]]),
        ([2, 48, 96, 3], [boxes]),
        ([3, 56, 112, 3], [[boxes[0]], [boxes[1]]]),
        ([1, 48, 96, 4], [boxes]),
        ([1, 48, 96, 3], [[dict(x=3.75, y=1.5, width=47.5, height=36.5, label="person"), dict(x=90, y=24, width=1, height=0)]]),
        ([2, 24, 36, 4], []),
        ([1, 192, 320, 3], [[dict(x=12, y=10, width=124, height=160), dict(x=156, y=46, width=140, height=100)]]),
    ]:
        image = None if shape is None else ((torch.arange(math.prod(shape)).reshape(shape) * 37 + 13) % 256).float() / 255.
        result = scope["DrawBBoxes"].execute(frames, image)
        raw = (result * 255).round().byte().numpy().tobytes()
        cases.append(dict(source=shape, frames=frames, shape=list(result.shape), digest=hashlib.sha256(raw).hexdigest()))
    return cases


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("source", type=Path)
    parser.add_argument("--write", action="store_true")
    args = parser.parse_args()
    path = Path(__file__).with_name("detections.json")
    encoded = json.dumps(capture(args.source), sort_keys=True, indent=2) + "\n"
    if args.write:
        path.write_text(encoded)
    elif path.read_text() != encoded:
        raise ValueError("Reference changed")
    print(hashlib.sha256(encoded.encode()).hexdigest())
