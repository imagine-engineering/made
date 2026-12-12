import argparse
import ast
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace


def capture(root):
    path = root / "comfy_extras/nodes_load_3d.py"
    source = path.read_bytes()
    if hashlib.sha256(source).hexdigest() != "b4d29c32d853f42df48a54080accbbab05bf6777f66e41874de8156ac245a4dc":
        raise ValueError("Pinned 3D source changed")
    identity = lambda value: value
    scope = dict(IO=SimpleNamespace(NodeOutput=lambda *outputs: outputs),
                 Types=SimpleNamespace(File3D=identity),
                 folder_paths=SimpleNamespace(get_annotated_filepath=identity))
    for item in ast.parse(source).body:
        if isinstance(item, ast.ClassDef) and item.name == "Load3DAdvanced":
            item.bases = []
            item.body = [method for method in item.body if getattr(method, "name", "") == "execute"]
            exec(compile(ast.Module([item], type_ignores=[]), str(path), "exec"), scope)
    position = dict(x=1.125, y=2, z=3.75)
    target = dict(x=0, y=0, z=0)
    quaternion = dict(x=0, y=0, z=0, w=1)
    models = [dict(position=position, quaternion=quaternion, scale=dict(x=2, y=1, z=0.5))]
    camera = dict(position=position, target=target, zoom=1.125, cameraType="perspective",
                  quaternion=quaternion, fov=47.25, aspect=1.5, near=0.125, far=1200)
    scene = dict(image="", mask="", normal="", camera_info=camera, recording="", model_3d_info=models)
    cases = []
    for name, state, width, height in [
        ("3d/nested/surface.OBJ", scene, 384, 256),
        ("none", dict(camera_info=None), 1, 4096),
        ("", dict(camera_info=dict(position=position, target=target, zoom=2, cameraType="orthographic",
                                   frustum=dict(left=-2, right=2, top=1, bottom=-1))), 4096, 1),
    ]:
        inputs = dict(model_file=name, viewport_state=state, width=width, height=height)
        result = scope["Load3DAdvanced"].execute(**inputs)
        cases.append(dict(inputs=inputs, outputs=result))
    return cases


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("--write", action="store_true")
    args = parser.parse_args()
    output = Path(__file__).with_name("load-3d.json")
    data = json.dumps(capture(args.root), separators=(",", ":"), allow_nan=False) + "\n"
    if args.write:
        output.write_text(data)
    elif output.read_text() != data:
        raise ValueError("3D load reference differs")
    print("3 pinned Load3DAdvanced cases")
