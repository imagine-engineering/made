from __future__ import annotations

import argparse
import ast
import hashlib
import json
from collections import namedtuple
from pathlib import Path
from types import SimpleNamespace

import torch


def capture(root):
    path = root / "comfy_extras/nodes_gaussian_splat.py"
    source = path.read_bytes()
    if hashlib.sha256(source).hexdigest() != "260ebe04393ab2b58c167acc1fe31d829b8b5df34050fb26230f755a7557dd43":
        raise ValueError("Pinned Gaussian splat source changed")
    definitions = []
    for item in ast.parse(source).body:
        if getattr(item, "name", "") in ("_real_len", "_pad_stack", "_merge_gaussians", "MergeSplat"):
            if isinstance(item, ast.ClassDef):
                item.bases = []
            definitions.append(item)
    splat = namedtuple("Splat", "positions scales rotations opacities sh counts", defaults=[None])
    scope = dict(torch=torch, Types=SimpleNamespace(SPLAT=splat), IO=SimpleNamespace(NodeOutput=lambda value: value))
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
    return cases


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("--write", action="store_true")
    args = parser.parse_args()
    output = Path(__file__).with_name("splat-merge.json")
    data = json.dumps(capture(args.root), separators=(",", ":")) + "\n"
    if args.write:
        output.write_text(data)
    elif output.read_text() != data:
        raise ValueError("Splat merge reference differs")
    print("4 pinned splat merge cases")
