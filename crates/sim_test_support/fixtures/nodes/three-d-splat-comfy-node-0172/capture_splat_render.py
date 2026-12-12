from __future__ import annotations

import argparse
import ast
import hashlib
import io
import json
import math
from collections import namedtuple
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from PIL import Image


def load_reference(root):
    path = root / "comfy_extras/nodes_gaussian_splat.py"
    source = path.read_bytes()
    if hashlib.sha256(source).hexdigest() != "260ebe04393ab2b58c167acc1fe31d829b8b5df34050fb26230f755a7557dd43":
        raise ValueError("Pinned Gaussian splat source changed")
    utils = (root / "comfy/utils.py").read_bytes()
    if hashlib.sha256(utils).hexdigest() != "8b8805ca837e20c922a846854156d10e214654f69df96be90969522f9def2bdb":
        raise ValueError("Pinned image upscaler changed")
    definitions = []
    for item in ast.parse(source).body:
        if isinstance(item, ast.Assign) and getattr(item.targets[0], "id", "") == "_C0":
            definitions.append(item)
        if getattr(item, "name", "") in (
            "_real_len", "_quat_to_mat", "_mat_to_quat", "_quat_mul", "_euler_to_quat",
            "_lookat_quat_wxyz", "_lookat_camera_info", "_orbit_camera_info_yaw", "_orbit_camera_info",
            "_view_matrix_t", "_camera_basis", "_gauss_blur", "_render_gaussian", "_gaussian_item",
            "_srgb_to_linear", "_linear_to_srgb", "_hex_to_rgb", "_quantile", "RenderSplat",
        ):
            if isinstance(item, ast.ClassDef):
                item.bases = []
            definitions.append(item)
    definitions.extend(item for item in ast.parse(utils).body if getattr(item, "name", "") == "common_upscale")
    device = SimpleNamespace(get_torch_device=lambda: torch.device("cpu"), intermediate_device=lambda: torch.device("cpu"),
                             intermediate_dtype=lambda: torch.float32)
    scope = dict(math=math, np=np, torch=torch, comfy=SimpleNamespace(model_management=device),
                 IO=SimpleNamespace(NodeOutput=lambda *values: values))
    exec(compile(ast.Module(body=definitions, type_ignores=[]), str(path), "exec"), scope)
    scope["comfy"].utils = SimpleNamespace(common_upscale=scope["common_upscale"],
                                           ProgressBar=lambda total: SimpleNamespace(update=lambda amount: None))
    return scope


def capture(root):
    reference = load_reference(root)
    splat = namedtuple("Splat", "positions scales rotations opacities sh counts")
    camera = reference["_lookat_camera_info"]
    rotations = torch.stack([reference["_euler_to_quat"](*angles) for angles in
                             [(0, 0, 25), (25, 20, -15), (55, 5, 0), (0, 0, 0)]])
    model = splat(torch.tensor([[-0.3, 0.05, -0.25], [0.1, -0.1, 0.45], [0.3, 0.28, 0.1], [0., 0., 0.]]),
                  torch.tensor([[0.28, 0.14, 0.09], [0.2, 0.3, 0.12], [0.15, 0.18, 0.08], [0.3, 0.3, 0.2]]),
                  rotations, torch.tensor([[0.95], [0.89], [0.8], [0.15]]),
                  torch.tensor([[[1.5, -1.0, 0.1]], [[-1.0, 0.7, 1.4]], [[1.1, 0.8, -1.2]], [[0., 0., 0.]]]), None)
    model = splat(*(value.unsqueeze(0) for value in model[:5]), None)
    plate = torch.arange(2 * 2 * 3 * 3, dtype=torch.float32).reshape(2, 2, 3, 3) / 35
    renders, frames = [], []
    for style, projection, count, threshold, headlight, sharpen, background_image in [
        ("color", "auto", 0, 0, 0, 2, False),
        ("color", "orthographic", -3, 0.2, 0.8, 1, True),
        ("clay", "perspective", 1, 0.2, 0, 2, False),
        ("depth", "perspective", -1, 0.2, 0, 1, False),
        ("normal", "orthographic", 1, 0, 0, 1, False),
        ("color", "perspective", 2, 1, 0, 2, True),
        ("clay", "perspective", 1, 1, 0, 2, False),
    ]:
        view = None if projection == "auto" else camera([0, 0, 3], [0, 0, 0], 40, "cpu", 1.1, projection)
        options = dict(width=72, height=64, frames=count, splat_scale=1.15, sharpen=sharpen,
                       headlight_shading=headlight, opacity_threshold=threshold, render_style=style, background="#134061")
        image, mask = reference["RenderSplat"].execute(model, **options, camera_info=view,
                                                      bg_image=plate if background_image else None)
        combined = torch.cat([image, mask[..., None]], -1)
        frames.extend(combined)
        renders.append(dict(inputs=options, projection=projection, use_plate=background_image,
                            probes=combined[:, 8::13, 6::11, :].flatten().tolist()))
    atlas = io.BytesIO()
    Image.fromarray((torch.cat(frames) * 255).round().byte().numpy()).save(atlas, format="PNG")
    data = dict(source=dict(batch=1, width=4, coefficients=1, counts=None,
                            fields=[value.flatten().tolist() for value in model[:5]]),
                plate=plate.flatten().tolist(), cases=renders)
    return {"json": (json.dumps(data, separators=(",", ":"), allow_nan=False) + "\n").encode(), "png": atlas.getvalue()}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("--write", action="store_true")
    args = parser.parse_args()
    for extension, data in capture(args.root).items():
        output = Path(__file__).with_name("splat-render." + extension)
        if args.write:
            output.write_bytes(data)
        elif output.read_bytes() != data:
            raise ValueError("Splat render reference differs")
    print("7 pinned splat render cases")
