from __future__ import annotations

import argparse
import ast
import hashlib
import json
from collections import namedtuple
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch


def capture(root):
    path = root / "comfy_extras/nodes_gaussian_splat.py"
    source = path.read_bytes()
    if hashlib.sha256(source).hexdigest() != "260ebe04393ab2b58c167acc1fe31d829b8b5df34050fb26230f755a7557dd43":
        raise ValueError("Pinned Gaussian splat source changed")
    definitions = []
    for item in ast.parse(source).body:
        if getattr(item, "name", "") in (
            "_real_len", "_pad_stack", "_merge_gaussians", "MergeSplat", "_quat_to_mat", "_mat_to_quat",
            "_quat_mul", "_euler_to_quat", "TransformSplat",
        ):
            if isinstance(item, ast.ClassDef):
                item.bases = []
            definitions.append(item)
    splat = namedtuple("Splat", "positions scales rotations opacities sh counts", defaults=[None])
    scope = dict(np=np, torch=torch, Types=SimpleNamespace(SPLAT=splat), IO=SimpleNamespace(NodeOutput=lambda value: value))
    exec(compile(ast.Module(body=definitions, type_ignores=[]), str(path), "exec"), scope)

    def source_batch(base, coefficients, counts):
        batch, padded = len(counts), max(1, max(counts))
        indices = torch.arange(batch * padded, dtype=torch.float32).reshape(batch, padded, 1) + base
        active = torch.arange(padded)[None, :] < torch.tensor(counts)[:, None]
        def field(width):
            return (indices + torch.arange(width) * 0.125) * active[:, :, None]
        return splat(field(3), field(3) / 8, active[:, :, None] * torch.tensor([1., 0., 0., 0.]),
                     field(1) / 128, field(3 * coefficients).reshape(batch, padded, coefficients, 3), torch.tensor(counts))

    def describe(model):
        return dict(batch=model.positions.shape[0], width=model.positions.shape[1], coefficients=model.sh.shape[2],
                    counts=model.counts.tolist() if model.counts is not None else None,
                    fields=[field.flatten().tolist() for field in model[:5]])

    cases = []
    for specs in [[(0, 1, [2, 0]), (1, 4, [1, 2]), (10, 1, [0, 1]), (31, 1, [1, 0])],
                  [(0, 4, [1, 0]), (1, 1, [0, 1])],
                  [(0, 1, [0, 0]), (1, 1, [0, 0])],
                  [(0, 1, [1]), (1, 1, [1, 1])]]:
        inputs = {f"splat{index}": source_batch(index + 1, coefficients, counts) for index, coefficients, counts in specs}
        try:
            output = describe(scope["MergeSplat"].execute(inputs))
        except ValueError as error:
            if "batch size mismatch" not in str(error):
                raise
            output = None
        cases.append(dict(inputs={f"splats.{name}": describe(value) for name, value in inputs.items()}, output=output))
    transforms = []
    for counts, translate, rotate, scale in [
        (None, [0, 0, 0], [0, 0, 0], [1, 1, 1]),
        ([2, 1], [2.5, -1, 5], [135, 45, -90], [1.5, 1.5, 1.5]),
        ([1, 2], [100, -100, 0], [-360, 360, 180], [0.01, 0.01, 0.01]),
        ([2, 0], [-0.25, 0.25, 0], [27, 113, -14], [0.75, 0.5, 2]),
        (None, [0, 0, 0], [0, 0, 0], [0.5, 2, 1]),
        ([2, 2], [0, 0, 0], [90, -90, 270], [100, 0.01, 1]),
        ([0, 0], [1, 2, 3], [45, 45, 45], [2, 3, 1]),
    ]:
        inputs = source_batch(1, 4, counts or [2])
        if counts is None:
            inputs = inputs._replace(counts=None)
        if counts != [2, 2]:
            inputs.rotations[0, 0] = scope["_euler_to_quat"](27, -58, 11) if counts != [0, 0] else 0.
        result = scope["TransformSplat"].execute(inputs, *translate, *rotate, *scale)
        axes = scope["_quat_to_mat"](result.rotations.reshape(-1, 4))
        covariance = (axes * result.scales.reshape(-1, 1, 3).square()) @ axes.transpose(-1, -2)
        if counts is not None:
            inactive = torch.arange(result.positions.shape[1])[None, :] >= result.counts[:, None]
            result.positions[inactive] = 0
            result.rotations[inactive] = 0
        transforms.append(dict(source=describe(inputs), translate=translate, rotate=rotate, scale=scale,
                               output=describe(result), covariance=covariance.flatten().tolist()))
    return {"merge": cases, "transform": transforms}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("--write", action="store_true")
    args = parser.parse_args()
    for operation, cases in capture(args.root).items():
        output = Path(__file__).with_name(f"splat-{operation}.json")
        data = json.dumps(cases, separators=(",", ":"), allow_nan=False) + "\n"
        if args.write:
            output.write_text(data)
        elif output.read_text() != data:
            raise ValueError(f"Splat {operation} reference differs")
        print(f"{len(cases)} pinned splat {operation} cases")
