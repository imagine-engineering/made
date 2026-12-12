import argparse
import ast
import hashlib
import json
import os
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from PIL import Image


def source(path, digest):
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != digest:
        raise ValueError(f"Pinned source changed for {path.name}")
    return ast.parse(raw).body


def capture(root):
    saved = []
    previews = {}
    names = ["Preview3D", "Preview3DAdvanced", "PreviewGaussianSplat", "PreviewPointCloud"]

    class File3D:
        def __init__(self, extension):
            self.format = extension

        def save_to(self, path):
            saved.append(path)

    def save(image, path, **settings):
        saved.append(path)
        previews[path] = list(image.tobytes())

    def node_output(*args, ui):
        return dict(outputs=[item.format if isinstance(item, File3D) else item for item in args],
                    ui=ui.as_dict(), files=list(saved))

    folders = SimpleNamespace(get_temp_directory=lambda: "temp", get_output_directory=lambda: "output")
    scope = dict(os=os, np=np, Types=SimpleNamespace(File3D=File3D), IO=SimpleNamespace(NodeOutput=node_output),
                 uuid=SimpleNamespace(uuid4=lambda: SimpleNamespace(hex="fixture")), folder_paths=folders,
                 PILImage=SimpleNamespace(fromarray=lambda array: SimpleNamespace(
                     save=lambda *args, **settings: save(Image.fromarray(array), *args, **settings))))
    definitions = []
    ui = source(root / "comfy_api/latest/_ui.py", "842ac7eeb8484fbd1746436daf4368b002e2268ff4aafd4d4682a5b24c6ba794")
    for item in ui:
        if isinstance(item, ast.ClassDef) and item.name in ("PreviewUI3D", "PreviewUI3DAdvanced"):
            item.bases = []
            definitions.append(item)
    nodes = source(root / "comfy_extras/nodes_load_3d.py", "b4d29c32d853f42df48a54080accbbab05bf6777f66e41874de8156ac245a4dc")
    for item in nodes:
        if isinstance(item, ast.ClassDef) and item.name in names:
            item.bases = []
            item.body = [method for method in item.body if getattr(method, "name", "") == "execute"]
            definitions.append(item)
    exec(compile(ast.Module(definitions, type_ignores=[]), "3d_previews", "exec"), scope)
    scope["UI"] = SimpleNamespace(**scope)
    scenes = json.loads(Path(__file__).with_name("load-3d.json").read_text())
    view = scenes[0]["inputs"]["viewport_state"]
    alternate = scenes[2]["inputs"]["viewport_state"]
    cases = []
    for name, extension in zip(names, ["obj", "obj", "splat", "ply"]):
        for override in (False, True):
            saved.clear()
            if name == "Preview3D":
                inputs = dict(model_file="3d/nested/surface.OBJ" if override else File3D(extension))
                if override:
                    inputs.update(camera_info=view["camera_info"], bg_image=torch.tensor(
                        [[[[1., .5, 0.]]], [[[0., 0., 1.]]]]))
            else:
                inputs = dict(model_3d=File3D(extension), viewport_state=alternate if override else view,
                              width=384, height=256)
                if override:
                    inputs.update(camera_info=view["camera_info"], model_3d_info=view["model_3d_info"])
            cases.append(dict(name=name, extension=extension, override=override, **scope[name].execute(**inputs)))
    return dict(cases=cases, backgrounds=previews)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("--write", action="store_true")
    args = parser.parse_args()
    output = Path(__file__).with_name("3d-previews.json")
    data = json.dumps(capture(args.root), separators=(",", ":"), allow_nan=False) + "\n"
    if args.write:
        output.write_text(data)
    elif output.read_text() != data:
        raise ValueError("3D preview reference differs")
    print("8 pinned preview cases with logical file destinations")
