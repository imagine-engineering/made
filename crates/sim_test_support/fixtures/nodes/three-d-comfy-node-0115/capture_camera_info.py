from __future__ import annotations

import argparse
import ast
import hashlib
import json
import math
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
        if getattr(item, "name", "") in (
            "_quat_to_mat", "_mat_to_quat", "_quat_mul", "_lookat_quat_wxyz",
            "_lookat_camera_info", "_quat_camera_info", "CreateCameraInfo",
        ):
            if isinstance(item, ast.ClassDef):
                item.bases = []
            definitions.append(item)
    device = SimpleNamespace(get_torch_device=lambda: torch.device("cpu"))
    scope = dict(math=math, torch=torch, comfy=SimpleNamespace(model_management=device),
                 IO=SimpleNamespace(NodeOutput=lambda value: value))
    exec(compile(ast.Module(body=definitions, type_ignores=[]), str(path), "exec"), scope)
    cases = []
    for mode, target, roll, fov, zoom, projection in [
        (dict(mode="quaternion", position_x=1, position_y=2, position_z=3,
              quat_x=0, quat_y=0, quat_z=0, quat_w=1), [0, 0, 0], 0, 47.25, 1.125, "orthographic"),
        (dict(mode="orbit", yaw=35, pitch=30, distance=4), [0, 0, 0], 0, 35, 1, "perspective"),
        (dict(mode="orbit", yaw=-360, pitch=89, distance=1000), [-10, 2, 30], 180, 120, 0.01, "orthographic"),
        (dict(mode="orbit", yaw=360, pitch=-89, distance=0.01), [0, 0, 0], -180, 1, 100, "perspective"),
        (dict(mode="look_at", position_x=3, position_y=4, position_z=-7), [1, 2, 3], 21, 55, 3.5, "orthographic"),
        (dict(mode="look_at", position_x=0, position_y=-4, position_z=0), [0, 0, 0], 0, 35, 1, "perspective"),
        (dict(mode="quaternion", position_x=4, position_y=-2, position_z=1,
              quat_x=0.25, quat_y=-1, quat_z=0.5, quat_w=-0.5), [0, 10, 2], 70, 28, 0.5, "perspective"),
    ]:
        inputs = dict(mode=mode, target_x=target[0], target_y=target[1], target_z=target[2],
                      roll=roll, fov=fov, zoom=zoom, camera_type=projection)
        result = scope["CreateCameraInfo"].execute(**inputs)
        cases.append(dict(preview=json.dumps(result, indent=4) if not cases else None, inputs=inputs, position=list(result["position"].values()), target=list(result["target"].values()),
                          quaternion=[result["quaternion"][key] for key in "wxyz"],
                          fov=result["fov"], zoom=result["zoom"], projection=result["cameraType"]))
    return cases


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("--write", action="store_true")
    args = parser.parse_args()
    output = Path(__file__).with_name("camera-info.json")
    data = json.dumps(capture(args.root), separators=(",", ":"), allow_nan=False) + "\n"
    if args.write:
        output.write_text(data)
    elif output.read_text() != data:
        raise ValueError("Camera reference differs")
    print("7 pinned camera cases")
