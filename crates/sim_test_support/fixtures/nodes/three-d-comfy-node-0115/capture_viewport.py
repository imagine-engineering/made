import argparse
import ast
import hashlib
import io
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from PIL import Image
import torch


def source_method(path, digest, name, method, scope):
    source = path.read_bytes()
    if hashlib.sha256(source).hexdigest() != digest:
        raise ValueError(f"Pinned source changed for {name}")
    item = next(item for item in ast.parse(source).body if isinstance(item, ast.ClassDef) and item.name == name)
    item.bases = []
    item.body = [child for child in item.body if getattr(child, "name", "") == method]
    exec(compile(ast.Module([item], type_ignores=[]), str(path), "exec"), scope)
    return scope[name]


def capture(root):
    images = {
        "threed/view.png [temp]": [(255, 0, 64), (0, 255, 128)],
        "threed/mask.png [temp]": [(0, 0, 0, 51), (255, 255, 255, 255)],
        "threed/view.png [input]": [(128, 128, 255), (64, 128, 255)],
    }
    assets = {}
    for name, pixels in images.items():
        image = Image.new("RGBA" if len(pixels[0]) == 4 else "RGB", (2, 1))
        image.putdata(pixels)
        stream = io.BytesIO()
        image.save(stream, format="PNG")
        assets[name] = list(stream.getvalue())

    def components(name):
        with Image.open(io.BytesIO(bytes(assets[name]))) as image:
            tensor = torch.from_numpy(np.asarray(image).astype(np.float32) / 255.)[None]
            return SimpleNamespace(images=tensor[..., :3], alpha=tensor[..., 3:] if tensor.shape[-1] == 4 else None)

    model = SimpleNamespace(intermediate_dtype=lambda: torch.float32, intermediate_device=lambda: "cpu")
    scope = dict(IO=SimpleNamespace(NodeOutput=lambda *outputs: outputs),
                 Types=SimpleNamespace(File3D=lambda name: name), torch=torch,
                 comfy=SimpleNamespace(model_management=model),
                 InputImpl=SimpleNamespace(VideoFromFile=lambda name: SimpleNamespace(get_components=lambda: components(name))),
                 folder_paths=SimpleNamespace(get_annotated_filepath=lambda name: name))
    scope["nodes"] = SimpleNamespace(LoadImage=source_method(
        root / "nodes.py", "b8dfdde1de8975be762b085048143cc2dda8fc9202695e460ecc2c8dfe44bc4b", "LoadImage", "load_image", scope))
    load = source_method(root / "comfy_extras/nodes_load_3d.py",
                         "b4d29c32d853f42df48a54080accbbab05bf6777f66e41874de8156ac245a4dc",
                         "Load3D", "execute", scope)
    camera = dict(position=dict(x=0, y=0, z=3), target=dict(x=0, y=0, z=0),
                  zoom=1, cameraType="perspective", fov=45)
    scene = dict(image="threed/view.png [temp]", mask="threed/mask.png [temp]",
                 normal="threed/view.png [input]", camera_info=camera, recording="")
    cases = []
    for model_file in ("none", "3d/samples.splat"):
        inputs = dict(model_file=model_file, image=scene, width=384, height=256)
        result = load.execute(**inputs)
        cases.append(dict(inputs=inputs, outputs=[str(item) if isinstance(item, torch.Tensor) else item for item in result]))
    return dict(assets=assets, cases=cases)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("--write", action="store_true")
    args = parser.parse_args()
    output = Path(__file__).with_name("viewport.json")
    data = json.dumps(capture(args.root), separators=(",", ":"), allow_nan=False) + "\n"
    if args.write:
        output.write_text(data)
    elif output.read_text() != data:
        raise ValueError("Viewport reference differs")
    print("2 pinned Load3D cases with in-memory PNG components")
