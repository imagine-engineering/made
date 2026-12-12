from __future__ import annotations

import argparse
import ast
import hashlib
import json
import math
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import PIL
from PIL import Image
import torch


def definitions(path, digest):
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != digest:
        raise ValueError(f"Source changed: {path.name}")
    return ast.parse(data).body


def capture(root):
    if PIL.__version__ != "12.3.0" or torch.__version__.split("+")[0] != "2.10.0":
        raise ValueError("Expected Pillow 12.3.0 and torch 2.10.0")
    nodes = definitions(root / "nodes.py", "b8dfdde1de8975be762b085048143cc2dda8fc9202695e460ecc2c8dfe44bc4b")
    images = definitions(root / "comfy_extras/nodes_images.py", "a57638bf58f93698b8b5ed44e53d31ac3d4ac608cc5c49d38c3768fdf722e448")
    processing = definitions(root / "comfy_extras/nodes_post_processing.py", "96ec39e8d0e9fe9a70b332f97f994d507e1fa223a26699a3c9c9fbeedacf6575")
    utils = definitions(root / "comfy/utils.py", "8b8805ca837e20c922a846854156d10e214654f69df96be90969522f9def2bdb")
    functions = [item for item in utils if isinstance(item, ast.FunctionDef) and item.name in {"common_upscale", "lanczos"}]
    progress = []
    output = SimpleNamespace(NodeOutput=lambda *args: args)
    server = SimpleNamespace(send_progress_text=lambda text, node: progress.append([node, text]))
    scope = dict(globals(), IO=output, io=output, PromptServer=SimpleNamespace(instance=server))
    exec(compile(ast.Module(body=functions, type_ignores=[]), "utils.py", "exec"), scope)
    scope["comfy"] = SimpleNamespace(
        utils=SimpleNamespace(common_upscale=scope["common_upscale"]),
        model_management=SimpleNamespace(intermediate_dtype=lambda: torch.float32, intermediate_device=lambda: "cpu")
    )
    receiver = SimpleNamespace(hidden=SimpleNamespace(unique_id="size"))

    def method(name, operation="execute"):
        node = next(item for item in nodes + images + processing if isinstance(item, ast.ClassDef) and item.name == name)
        function = next(item for item in node.body if isinstance(item, ast.FunctionDef) and item.name == operation)
        function.decorator_list = []
        exec(compile(ast.Module(body=[function], type_ignores=[]), name, "exec"), scope)
        return scope[operation]

    empty = method("EmptyImage", "generate")
    size = method("GetImageSize")
    scale = {
        "ImageScaleBy": method("ImageScaleBy", "upscale"),
        "ImageScaleToMaxDimension": method("ImageScaleToMaxDimension"),
        "ImageScaleToTotalPixels": method("ImageScaleToTotalPixels"),
    }
    creation = []
    for width, height, batch_size, color in [(1, 1, 1, 0), (3, 5, 2, 0x20a9ed), (7, 2, 3, 0xffffff), (1, 1, 4096, 0xff0020), (16384, 1, 1, 0x123456)]:
        inputs = dict(width=width, height=height, batch_size=batch_size, color=color)
        image, = empty(receiver, **inputs)
        dimensions = size(receiver, image)
        creation.append(dict(inputs=inputs, shape=list(image.shape), dimensions=dimensions,
                             progress=progress.pop(), digest=hashlib.sha256(image.numpy().astype("<f4").tobytes()).hexdigest()))
    scaling = []
    for name, shape, parameters in [
        ("ImageScaleBy", [2, 3, 5, 3], dict(scale_by=1.5)),
        ("ImageScaleBy", [1, 7, 5, 4], dict(scale_by=0.5)),
        ("ImageScaleToMaxDimension", [1, 6, 3, 3], dict(largest_size=5)),
        ("ImageScaleToMaxDimension", [1, 3, 6, 3], dict(largest_size=7)),
        ("ImageScaleToMaxDimension", [1, 4, 4, 3], dict(largest_size=3)),
        ("ImageScaleToTotalPixels", [1, 7, 11, 3], dict(megapixels=0.01, resolution_steps=32)),
        ("ImageScaleToTotalPixels", [1, 3, 2, 3], dict(megapixels=0.01, resolution_steps=1)),
    ]:
        image = ((torch.arange(math.prod(shape)).reshape(shape) * 37 + 13) % 256).float() / 255.
        for mode in ("nearest-exact", "area", "bicubic", "bilinear", "lanczos"):
            inputs = dict(upscale_method=mode, **parameters)
            result, = scale[name](receiver, image, **inputs)
            flat = result.flatten()
            stride = max(1, len(flat) // 256)
            scaling.append(dict(name=name, source=shape, inputs=inputs, shape=list(result.shape),
                                stride=stride, samples=flat[::stride].tolist()))
    return creation, scaling


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("source", type=Path)
    parser.add_argument("--write", action="store_true")
    args = parser.parse_args()
    directory = Path(__file__).parent
    for path, cases in zip([directory / "creation.json", directory.parent / "image-upscaling-comfy-node-0262/scaling.json"], capture(args.source), strict=True):
        encoded = json.dumps(cases, sort_keys=True, separators=(",", ":"), allow_nan=False) + "\n"
        if args.write:
            path.write_text(encoded)
        elif path.read_text() != encoded:
            raise ValueError(f"Reference changed: {path}")
        print(path.name, len(cases), hashlib.sha256(encoded.encode()).hexdigest())
