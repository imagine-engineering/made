from __future__ import annotations

import argparse
import ast
import hashlib
import json
import sys
from pathlib import Path
from types import SimpleNamespace

SOURCE_PINS = {
    "comfy_extras/nodes_color.py": "61e37fc0e1c8481993315fa69bcff427f6542265fdab4c15f6fd525dca47d8de",
    "comfy_extras/color_util.py": "37d0395fad834def499b97e17ced4301ba21c6c7bed7192210d088634ecc4109",
}

CASES = (
    "#000000",
    "#ffffff",
    "#FFFFFF",
    "#01aBcF",
    "#8000FF",
    "#123456",
    "#0a1B2c",
    "#12345",
    "#1234567",
    " 123456",
    "1234567",
    "##23456",
    "#gg2233",
    "#1234g0",
    "#-12345",
    "#+A2345",
    "#0x1234",
    "#0X_1eF",
    "#1_2345",
    "#_12345",
    "#1__234",
    "#12345_",
    "# 12345",
    "#12345 ",
    "#\t12345",
    "#\v12345",
    "#\u001c12345",
    "#\u00a012345",
    "#１２Ａb３４",
    "#１２Ab３４",
    "#١٢Ab٣٤",
    "#\U0001D7CE\U0001D7CF2345",
    "#¹23456",
    "#\x0012345",
)

def capture(source_root: Path) -> dict:
    modules = {}
    for relative_path, expected_digest in SOURCE_PINS.items():
        source = (source_root / relative_path).read_bytes()
        if hashlib.sha256(source).hexdigest() != expected_digest:
            raise ValueError(f"Source digest changed for {relative_path}")
        modules[relative_path] = ast.parse(source, filename=relative_path)
    color_node = next(
        node for node in modules["comfy_extras/nodes_color.py"].body
        if isinstance(node, ast.ClassDef) and node.name == "ColorToRGBInt"
    )
    original_execute = next(
        member for member in color_node.body
        if isinstance(member, ast.FunctionDef) and member.name == "execute"
    )
    color_node.bases = []
    color_node.body = [original_execute]
    hex_to_rgb = next(
        node for node in modules["comfy_extras/color_util.py"].body
        if isinstance(node, ast.FunctionDef) and node.name == "hex_to_rgb"
    )
    environment = {"io": SimpleNamespace(NodeOutput=lambda *values: list(values))}
    isolated = ast.Module(body=[hex_to_rgb, color_node], type_ignores=[])
    exec(compile(isolated, "pinned-color-picker", "exec", flags=0, dont_inherit=False), environment)
    execute = environment["ColorToRGBInt"].execute
    observations = []
    for color in CASES:
        try:
            observations.append({"input": color, "outputs": execute(color)})
        except ValueError as error:
            observations.append({"input": color, "error": str(error)})
    return {
        "format": "sim.source.color-picker.v1",
        "source_sha256": SOURCE_PINS,
        "python_version": ".".join(str(part) for part in sys.version_info[:3]),
        "cases": observations,
    }

def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("source_root", type=Path)
    arguments = parser.parse_args()
    sys.stdout.write(json.dumps(capture(arguments.source_root), indent=2, ensure_ascii=True) + "\n")

if __name__ == "__main__":
    main()
