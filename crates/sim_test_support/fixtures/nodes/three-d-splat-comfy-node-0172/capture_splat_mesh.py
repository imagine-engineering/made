from __future__ import annotations

import argparse
import ast
import hashlib
import json
import logging
from collections import namedtuple
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from scipy.ndimage import map_coordinates, minimum, maximum
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components


def load_reference(root):
    definitions = []
    for filename, digest, names in [
        ("nodes_gaussian_splat.py", "260ebe04393ab2b58c167acc1fe31d829b8b5df34050fb26230f755a7557dd43",
         ["_real_len", "_inverse_covariance", "_splat_density", "_clean_components", "_surface_nets",
          "_otsu_level", "_taubin_smooth", "_gaussian_to_mesh", "SplatToMesh"]),
        ("nodes_save_3d.py", "73a7f2cfcc32abac5bffad0ada05790915e0f8b5d3010be7fee3c5eee1103f8f",
         ["pack_variable_mesh_batch", "get_mesh_batch_item"]),
    ]:
        path = root / "comfy_extras" / filename
        source = path.read_bytes()
        if hashlib.sha256(source).hexdigest() != digest:
            raise ValueError("Pinned mesh source changed")
        for item in ast.parse(source).body:
            if isinstance(item, ast.Assign) and getattr(item.targets[0], "id", "") == "_C0":
                definitions.append(item)
            if getattr(item, "name", "") in names:
                if isinstance(item, ast.ClassDef):
                    item.bases = []
                definitions.append(item)
    device = SimpleNamespace(get_torch_device=lambda: torch.device("cpu"), is_device_cpu=lambda device: True)
    utils = SimpleNamespace(ProgressBar=lambda total: SimpleNamespace(update_absolute=lambda amount: None))
    types = SimpleNamespace(MESH=lambda vertices, faces, **kw: SimpleNamespace(vertices=vertices, faces=faces, **kw))
    scope = dict(logging=logging, np=np, torch=torch, comfy=SimpleNamespace(model_management=device, utils=utils),
                 Types=types, IO=SimpleNamespace(NodeOutput=lambda *values: values), coo_matrix=coo_matrix,
                 _ndi_minimum=minimum, _ndi_maximum=maximum, connected_components=connected_components,
                 map_coordinates=map_coordinates)
    exec(compile(ast.Module(body=definitions, type_ignores=[]), "splat_mesh", "exec"), scope)
    return scope


def capture(root):
    reference = load_reference(root)
    splat = namedtuple("Splat", "positions scales rotations opacities sh counts")
    model = splat(torch.tensor([[-0.5, 0., -0.15], [-0.48, 0.01, -0.15], [0.38, 0.2, 0.1], [0., 0., 0.]]),
                  torch.tensor([[0.075, 0.031, 0.052], [0.04, 0.06, 0.03], [0.025, 0.02, 0.01], [0.1, 0.1, 0.1]]),
                  torch.tensor([[1., 0., 0.4, 0.1], [0.95, 0.4, 0., -0.3], [1., 0.1, 0.3, 0.], [1., 0., 0., 0.]]),
                  torch.tensor([[0.95], [0.89], [0.8], [0.015]]),
                  torch.tensor([[[1.5, -1.0, 0.1]], [[-1.0, 0.7, 1.4]], [[1.1, 0.8, -1.2]], [[0., 0., 0.]]]), None)
    model = splat(*(torch.stack([value] * 3) for value in model[:5]), torch.tensor([4, 1, 0]))
    model.rotations[:] = torch.nn.functional.normalize(model.rotations, dim=-1)
    for field in model[:5]:
        field[1, 1:] = 0
        field[2] = 0
    cases = []
    for resolution, kernel, smooth, level, minimum_size, opacity, sharpen in [
        (64, 3, 0, 0.4, 0, 0.02, 2.), (64, 5, 3, 1., 160, 0., 1.),
        (64, 1, 1, 0., 1, 0.02, 8.), (80, 4, 0, 2., 0, 0.8, 1.5),
        (64, 8, 60, 0.4, 100000, 0., 1.), (768, 1, 0, 1., 0, 1., 1.),
    ]:
        options = dict(resolution=resolution, kernel=kernel, smooth=smooth, level=level, min_component=minimum_size,
                       min_opacity=opacity, color_sharpen=sharpen)
        mesh, = reference["SplatToMesh"].execute(model, **options)
        assert mesh.unlit
        batches = []
        for index in range(3):
            vertices, faces, colors, _ = reference["get_mesh_batch_item"](mesh, index)
            batches.append(dict(vertices=vertices.tolist(), colors=colors.tolist(), face_count=len(faces),
                                faces=hashlib.sha256(faces.numpy().astype("<i8").tobytes()).hexdigest()))
        cases.append(dict(inputs=options, batches=batches))
    return dict(source=dict(batch=3, width=4, coefficients=1, counts=model.counts.tolist(),
                            fields=[value.flatten().tolist() for value in model[:5]]), cases=cases)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("--write", action="store_true")
    args = parser.parse_args()
    data = (json.dumps(capture(args.root), separators=(",", ":"), allow_nan=False) + "\n").encode()
    output = Path(__file__).with_name("splat-mesh.json")
    if args.write:
        output.write_bytes(data)
    elif output.read_bytes() != data:
        raise ValueError("Splat mesh reference differs")
    print("6 pinned splat mesh cases")
