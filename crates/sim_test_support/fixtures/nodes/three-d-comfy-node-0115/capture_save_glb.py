from __future__ import annotations

import argparse
import ast
import hashlib
import json
import struct
import tempfile
from io import BytesIO
from pathlib import Path

import numpy as np
import torch
from PIL import Image


def capture(root):
    path = root / "comfy_extras/nodes_save_3d.py"
    source = path.read_bytes()
    if hashlib.sha256(source).hexdigest() != "73a7f2cfcc32abac5bffad0ada05790915e0f8b5d3010be7fee3c5eee1103f8f":
        raise ValueError("Pinned GLB source changed")
    definitions = [item for item in ast.parse(source).body if getattr(item, "name", "") == "save_glb"]
    scope = dict(json=json, np=np, torch=torch, struct=struct, BytesIO=BytesIO)
    exec(compile(ast.Module(body=definitions, type_ignores=[]), str(path), "exec"), scope)
    vertices = torch.tensor([[-0.01, 0., 1.], [1., 0.5, 0.1], [0., 1., -0.00001], [-1., 0.5, -0.25]])
    faces = torch.tensor([[0, 1, 2], [0, 2, 3]])
    colors = torch.tensor([[-0.1, 0.01, 1.1, 1.], [1., 0.25, 0., 0.1], [0., 0.31, 0.7, 1.], [0., 0.4, 0.3, 0.]])
    uvs = torch.tensor([[0., 0.], [0., 1.], [1., 1.], [1., 0.]])
    pixels = torch.tensor([[[0., 1., 0.5], [0.26, 0.32, 0.4]], [[1.2, -1., 0.5], [0., 0., 0.]]])
    texture = Image.fromarray((pixels.clamp(0., 1.).numpy() * 255).astype(np.uint8))
    metadata = {"prompt": json.dumps({"test": "雪 🚲"}), "workflow": json.dumps({"nodes": []})}
    cases = []
    with tempfile.TemporaryDirectory() as directory:
        output = Path(directory) / "mesh.glb"
        for channels, with_uvs, textured, unlit, extras in [
            (0, False, False, False, None), (3, False, False, True, metadata),
            (4, True, False, False, metadata), (3, True, True, True, None),
            (0, False, True, True, None),
        ]:
            scope["save_glb"](vertices, faces, output, extras, uvs=uvs if with_uvs else None,
                              vertex_colors=colors[:, :channels] if channels else None,
                              texture_image=texture if textured else None, unlit=unlit)
            data = output.read_bytes()
            cases.append(dict(channels=channels, uvs=with_uvs, texture=textured, unlit=unlit, extras=extras,
                              glb=data.hex()))
    return dict(vertices=vertices.flatten().tolist(), faces=faces.flatten().tolist(),
                colors=colors.tolist(), uvs=uvs.flatten().tolist(), pixels=pixels.flatten().tolist(), cases=cases)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("--write", action="store_true")
    args = parser.parse_args()
    output = Path(__file__).with_name("save-glb.json")
    data = (json.dumps(capture(args.root), separators=(",", ":"), allow_nan=False) + "\n").encode()
    if args.write:
        output.write_bytes(data)
    elif output.read_bytes() != data:
        raise ValueError("GLB reference differs")
    print("5 pinned GLB cases")
