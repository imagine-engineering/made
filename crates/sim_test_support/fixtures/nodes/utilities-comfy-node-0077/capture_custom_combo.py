from __future__ import annotations

import argparse
import ast
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace


def capture(root):
    source = (root / "comfy_extras/nodes_logic.py").read_bytes()
    if hashlib.sha256(source).hexdigest() != "2cb1ce149ce616c0b12a67962ed7b799eb398fbcdeb20dcec4c5210eb6af6df1":
        raise ValueError("CustomCombo source changed")
    node = next(item for item in ast.parse(source).body if getattr(item, "name", None) == "CustomComboNode")
    functions = [item for item in node.body if getattr(item, "name", None) in ("validate_inputs", "execute")]
    for function in functions:
        function.decorator_list = []
    scope = {"io": SimpleNamespace(NodeOutput=lambda *args: args)}
    exec(compile(ast.Module(body=functions, type_ignores=[]), "nodes_logic.py", "exec"), scope)
    cases = []
    for inputs in [
        {"choice": "default"},
        {"choice": "blue", "index": 1, "option1": "red", "option2": "blue", "option3": ""},
        {"choice": "", "index": 0, "option1": ""},
        {"choice": "unlisted", "index": -1, "option1": "red"},
        {"choice": "雪", "index": 2, "option1": "red", "option2": "", "option3": "雪"},
        {"choice": "same", "index": 0, "option1": "same", "option2": "same"},
    ]:
        if not scope["validate_inputs"](None, **inputs):
            raise ValueError("Source rejected fixture")
        cases.append({"inputs": inputs, "result": scope["execute"](None, **inputs)})
    return cases


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("source_root", type=Path)
    print(json.dumps(capture(parser.parse_args().source_root), indent=2, allow_nan=False))
