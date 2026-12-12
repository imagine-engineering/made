from __future__ import annotations

import argparse
import ast
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace


def parse(path, expected):
    source = path.read_bytes()
    if hashlib.sha256(source).hexdigest() != expected:
        raise ValueError(f"Source digest changed for {path.name}")
    return ast.parse(source, filename=path.name)


def member(body, name):
    return next(item for item in body if getattr(item, "name", None) == name)


def capture(root):
    toolkit = parse(root / "comfy_extras/nodes_toolkit.py",
                    "d27a538173a7b75a120aad35047b5b1b36108a927241baa268a3e5938d97edbb")
    api = parse(root / "comfy_api/latest/_io.py",
                "ac986092cace7600461b8547e21f770126958d8c15eef59d79d6709cca4b7717")
    template = member(member(api.body, "Autogrow").body, "TemplatePrefix")
    minimum, maximum = map(ast.literal_eval, member(template.body, "__init__").args.defaults)
    names = next(item.value for item in member(template.body, "__init__").body
                 if isinstance(item, ast.Assign) and isinstance(item.value, ast.ListComp))
    ports = eval(compile(ast.Expression(names), "_io.py", "eval"),
                 {"self": SimpleNamespace(prefix="input", max=maximum)})
    execute = member(member(toolkit.body, "CreateList").body, "execute")
    execute.decorator_list = []
    scope = {"io": SimpleNamespace(NodeOutput=lambda values: values)}
    definitions = [member(api.body, "handle_prefix"), member(api.body, "finalize_prefix"), execute]
    exec(compile(ast.Module(body=definitions, type_ignores=[]), "nodes_toolkit.py", "exec"), scope)
    prefix = scope["handle_prefix"](None, "inputs")
    return {
        "ports": [scope["finalize_prefix"](prefix, port) for port in ports],
        "minimum": minimum,
        "cases": [
            {"inputs": inputs, "result": scope["execute"](None, inputs)}
            for inputs in [
                {"input0": []},
                {"input0": [42]},
                {"input0": ["a", "b"], "input1": [], "input9": ["a", "d"]},
                {name: [index, index] for index, name in enumerate(ports)},
            ]
        ],
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("source_root", type=Path)
    print(json.dumps(capture(parser.parse_args().source_root), indent=2, allow_nan=False))
