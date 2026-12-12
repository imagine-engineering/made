from __future__ import annotations

import argparse
import ast
import gzip
import hashlib
import json
import logging
import math
import struct
from collections import namedtuple
from io import BytesIO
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
        if item.lineno < 409 and isinstance(item, (ast.Assign, ast.FunctionDef)):
            definitions.append(item)
        if isinstance(item, ast.ClassDef) and item.name in ("File3DToSplat", "SplatToFile3D"):
            item.bases = []
            definitions.append(item)
    splat = namedtuple("Splat", "positions scales rotations opacities sh counts", defaults=[None])
    file = lambda buffer, file_format: SimpleNamespace(get_bytes=buffer.getvalue, format=file_format)
    scope = dict(globals(), Types=SimpleNamespace(SPLAT=splat, File3D=file), IO=SimpleNamespace(NodeOutput=lambda value: value))
    exec(compile(ast.Module(body=definitions, type_ignores=[]), str(path), "exec"), scope)
    model = splat(torch.tensor([[[0.5 / 4096, -2.5 / 4096, 0.25], [1., -2., 3.]]]),
                  torch.tensor([[[1., 0.5, 0.25], [0.25, 1., 0.5]]]),
                  torch.tensor([[[1., 0., 0., 0.], [-0.5, 0.5, 0.5, 0.5]]]),
                  torch.tensor([[[2.5 / 255], [0.75]]]),
                  torch.arange(24, dtype=torch.float32).reshape(1, 2, 4, 3) / 16 - 0.5)
    def fields(value):
        return [field.flatten().tolist() for field in value[:5]]
    cases = []
    for fmt in ["ply", "ksplat", "spz", "splat"]:
        if fmt == "splat":
            # This valid x coordinate starts with the KSPLAT signature.
            data = struct.pack("<I5f8B", 0x3f800100, 2., 3., 0.25, 0.5, 1., 255, 0, 128, 42, 255, 128, 128, 128)
        else:
            data = scope["SplatToFile3D"].execute(model, fmt).get_bytes()
        if fmt == "spz":
            data = gzip.compress(gzip.decompress(data), mtime=0)
        result = scope["File3DToSplat"].execute(file(BytesIO(data), fmt))
        cases.append(dict(format=fmt, length=len(data), chunks=[(offset, data[offset:offset+64].hex()) for offset in range(0, len(data), 64) if any(data[offset:offset+64])],
                          decoded=fields(result)))
    return dict(source=fields(model), cases=cases)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("--write", action="store_true")
    args = parser.parse_args()
    output = Path(__file__).with_name("splat-codecs.json")
    data = json.dumps(capture(args.root), indent=2) + "\n"
    if args.write:
        output.write_text(data)
    elif output.read_text() != data:
        raise ValueError("Splat codec reference differs")
    print("4 pinned splat readers and 3 writers")
