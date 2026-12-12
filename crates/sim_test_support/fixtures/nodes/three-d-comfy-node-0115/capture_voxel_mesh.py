from __future__ import annotations

import argparse
import ast
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import torch


def load_reference(root):
    definitions = []
    for filename, digest, names in [
        ("nodes_hunyuan3d.py", "2294d13e70e634e33be9fc91249260bc25a371df06e282bf00dedde4df7bb7d1",
         ["voxel_to_mesh", "voxel_to_mesh_surfnet", "VoxelToMesh", "VoxelToMeshBasic"]),
        ("nodes_save_3d.py", "73a7f2cfcc32abac5bffad0ada05790915e0f8b5d3010be7fee3c5eee1103f8f",
         ["pack_variable_mesh_batch", "get_mesh_batch_item"]),
    ]:
        source = (root / "comfy_extras" / filename).read_bytes()
        if hashlib.sha256(source).hexdigest() != digest:
            raise ValueError("Pinned voxel source changed")
        for item in ast.parse(source).body:
            if getattr(item, "name", "") in names:
                if isinstance(item, ast.ClassDef):
                    item.bases = []
                definitions.append(item)
    utils = SimpleNamespace(ProgressBar=lambda total: SimpleNamespace(update=lambda amount: None))
    types = SimpleNamespace(MESH=lambda vertices, faces, **kw: SimpleNamespace(vertices=vertices, faces=faces, **kw))
    scope = dict(torch=torch, comfy=SimpleNamespace(utils=utils), Types=types, IO=SimpleNamespace(NodeOutput=lambda *args: args))
    exec(compile(ast.Module(body=definitions, type_ignores=[]), "voxel_mesh", "exec"), scope)
    return scope


def capture(root):
    reference = load_reference(root)
    density = torch.linspace(-1., 1., 4 * 5 * 6).reshape(4, 5, 6)
    block = torch.zeros_like(density)
    block[1:3, 1:4, 1:5] = 1.
    hole = block.clone()
    hole[:, 2:3, 3] = 0.5
    mixed = torch.stack([density, block, hole])
    cases = []
    for algorithm, threshold, data in [
        ("basic", 0.5, mixed), ("basic", -1., density[None]), ("basic", 1., block[None]),
        ("deprecated", 0.5, mixed), ("surface net", 0.5, mixed), ("surface net", 1., block[None]),
        ("surface net", -0.3, density[None]), ("surface net", 0.6, torch.ones(1, 1, 1, 32)),
        ("surface net", 0.6, torch.ones(1, 2, 2, 2)),
    ]:
        options = dict(threshold=threshold)
        if algorithm != "deprecated":
            options["algorithm"] = algorithm
        class_type = "VoxelToMeshBasic" if algorithm == "deprecated" else "VoxelToMesh"
        case = dict(class_type=class_type, inputs=options, shape=list(data.shape), values=data.flatten().tolist())
        try:
            mesh, = reference[class_type].execute(SimpleNamespace(data=data), **options)
        except ZeroDivisionError:
            case["error"] = "ZeroDivisionError"
        else:
            case["batches"] = []
            for index in range(len(data)):
                vertices, faces, _, _ = reference["get_mesh_batch_item"](mesh, index)
                case["batches"].append(dict(vertices=vertices.float().tolist(), faces=faces.long().tolist()))
        cases.append(case)
    return cases


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("--write", action="store_true")
    args = parser.parse_args()
    cases = capture(args.root)
    data = (json.dumps(cases, separators=(",", ":"), allow_nan=False) + "\n").encode()
    output = Path(__file__).with_name("voxel-mesh.json")
    if args.write:
        output.write_bytes(data)
    elif output.read_bytes() != data:
        raise ValueError("Voxel mesh reference differs")
    print(len(cases), "pinned voxel mesh cases")
