from __future__ import annotations

import argparse
import ast
import hashlib
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np

PINS = {
    "comfy_extras/nodes_curve.py": "1732f5601abeb48715fb408bcc7bfca804440deca32de9ce0b9c682f1f56ec0c",
    "comfy_api/latest/_input/curve_types.py": "0d7476b1c461ce1481075ae952e7acf53b7362c9142b668b07fe88a62f0acedf",
}


class Image:
    def __init__(self, data):
        self.data = data

    def __getitem__(self, index):
        return Image(self.data[index])

    def cpu(self):
        return self

    def numpy(self):
        return self.data


def load_nodes(root):
    implementation, curves = PINS
    sources = {name: (root / name).read_bytes() for name in PINS}
    for name, source in sources.items():
        if hashlib.sha256(source).hexdigest() != PINS[name]:
            raise ValueError(f"Unexpected source for {name}")

    def output(*values, ui=None):
        return values, ui

    scope = {"io": SimpleNamespace(NodeOutput=output)}
    exec(compile(sources[curves], curves, "exec"), scope)
    tree = ast.parse(sources[implementation], filename=implementation)
    classes = []
    for node in tree.body:
        if isinstance(node, ast.ClassDef) and node.name in ("CurveEditor", "ImageHistogram"):
            node.bases = []
            node.body = [item for item in node.body if isinstance(item, ast.FunctionDef) and item.name == "execute"]
            classes.append(node)
    exec(compile(ast.Module(body=classes, type_ignores=[]), implementation, "exec"), scope)
    return scope["ImageHistogram"].execute, scope["CurveEditor"].execute


def capture(root):
    histogram, editor = load_nodes(root)
    images = [
        np.array([[[[-0.5, 0, 1.5], [0.25, 0.5, 0.75], [1, 0.3, 0.1]],
                   [[0.8, 0.5, 0.6], [1, 1, 1], [0, 0, 0]]]], dtype=np.float32),
        np.array([[[[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 1]]],
                  [[[0, 0, 0, 1], [0, 0, 0, 1], [0, 0, 0, 1]]]], dtype=np.float32),
        np.arange(256, dtype=np.float32).repeat(3).reshape(1, 16, 16, 3) / 255,
    ]
    histograms = []
    for pixels in images:
        channels, ui = histogram(Image(pixels))
        assert ui is None
        histograms.append({
            "shape": pixels.shape,
            "pixels": pixels.ravel().tolist(),
            "bins": [{index: count for index, count in enumerate(channel) if count} for channel in channels],
        })
    curves = []
    for raw in [[], [[0.7, 0.3]], [[1, 1], [0.45, 0.1], [0, 0]],
                {"points": [[1, 0], [0, 1], [0.5, 0.2]], "interpolation": "linear"},
                {"points": [[0.2, 0.1], [0.2, 0.9], [0.8, 0.4]], "interpolation": "unknown"}]:
        (curve,), ui = editor(raw)
        assert ui is None
        curves.append({"input": raw, "points": curve.points, "class": type(curve).__name__,
                       "lut": curve.to_lut().astype(np.float32).tolist()})
    return {"python": sys.version.split()[0], "numpy": np.__version__, "sha256": PINS,
            "histograms": histograms, "curves": curves}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    print(json.dumps(capture(parser.parse_args().root), allow_nan=False, separators=(",", ":")))
