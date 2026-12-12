from __future__ import annotations

import argparse
import ast
import hashlib
import json
import math
import sys
from pathlib import Path
from types import SimpleNamespace

PINS = {
    "nodes_resolution.py": "2c6ca2d3d91a7f2945642729233ab015983a574d53a50a91caff60aa9b950090",
    "nodes_number_convert.py": "3249f74c2687a27f65c65f8cc3c30af23c25a01d4678ca607c246ed0ed620a19",
}


def load_execute(root, filename, symbol):
    source = (root / "comfy_extras" / filename).read_bytes()
    if hashlib.sha256(source).hexdigest() != PINS[filename]:
        raise ValueError(f"Source digest changed for {filename}")
    tree = ast.parse(source, filename=filename)
    node = next(item for item in tree.body if isinstance(item, ast.ClassDef) and item.name == symbol)
    node.bases = []
    node.body = [next(item for item in node.body if isinstance(item, ast.FunctionDef) and item.name == "execute")]
    definitions = [item for item in tree.body if isinstance(item, (ast.ImportFrom, ast.ClassDef, ast.AnnAssign))
                   and (isinstance(item, ast.ImportFrom) and item.module == "enum"
                        or isinstance(item, ast.ClassDef) and item.name == "AspectRatio"
                        or isinstance(item, ast.AnnAssign) and item.target.id == "ASPECT_RATIOS")]
    scope = {"io": SimpleNamespace(NodeOutput=lambda *values: list(values)), "math": math}
    exec(compile(ast.Module(body=definitions + [node], type_ignores=[]), filename, "exec"), scope)
    return scope[symbol].execute, scope.get("ASPECT_RATIOS")


def capture(root):
    convert, _ = load_execute(root, "nodes_number_convert.py", "NumberConvertNode")
    resolve, ratios = load_execute(root, "nodes_resolution.py", "ResolutionSelector")
    conversions = []
    for value in [True, False, 0, -1, 9007199254740993, 2**63, -4.75, 0.0, "-0.0", " +3.1e2 ",
                  "9007199254740993", "1_000.0_5", "１２.５", "١٢٣", " -5 ", ".5", "2.",
                  "-9223372036854775808", "18446744073709551615", "", "\t ", "1__0", "_3",
                  "1_e0", "1e_2", "1_.0", "0x20", "1,23", "foo's", "inf", "-Infinity", "NaN", "1e999"]:
        try:
            conversions.append({"value": value, "outputs": convert(value)})
        except ValueError as error:
            conversions.append({"value": value, "error": str(error)})
    resolutions = []
    for ratio in ratios:
        for megapixels, multiple in [(0.1, 8), (1.0, 8), (16.0, 128), (2.5, 12), (0.390625, 16),
                                     ((5.5 / 8)**2, 128), ((6.5 / 8)**2, 128)]:
            resolutions.append({"aspect_ratio": ratio.value, "megapixels": megapixels, "multiple": multiple,
                                "outputs": resolve(ratio.value, megapixels, multiple)})
    return {"source_sha256": PINS, "python_version": sys.version.split()[0],
            "ComfyNumberConvert": conversions, "ResolutionSelector": resolutions}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("source_root", type=Path)
    print(json.dumps(capture(parser.parse_args().source_root), indent=2, allow_nan=False))
