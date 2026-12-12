from __future__ import annotations

import argparse
import ast
import hashlib
import json
import math
from pathlib import Path
import sys
from types import SimpleNamespace


def checked(path, expected):
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != expected:
        raise ValueError(f"Source digest changed for {path.name}")
    return data


def capture(root, wheel):
    checked(wheel, "c9c4ff42879ebf0c05f6562cb81031869948916be343bcc950b81fcc081fe9ce")
    sys.path.insert(0, str(wheel))
    from simpleeval import simple_eval

    source = checked(root / "comfy_extras/nodes_math.py",
                     "b117db3e5eadf7e1689a7a2edaad9436bb6282ab3d57865ec2cd78004de9fb88")
    body = ast.parse(source).body
    node = next(item for item in body if getattr(item, "name", None) == "MathExpressionNode")
    execute = next(item for item in node.body if getattr(item, "name", None) == "execute")
    execute.decorator_list = []
    definitions = [item for item in body if isinstance(item, (ast.Assign, ast.FunctionDef))]
    scope = {"math": math, "simple_eval": simple_eval, "io": SimpleNamespace(NodeOutput=lambda *args: args)}
    exec(compile(ast.Module(body=definitions + [execute], type_ignores=[]), "nodes_math.py", "exec"), scope)
    inputs = {"a": -7, "b": 2, "c": True, "z": 0.125}
    cases = []
    for expression in [
        "a + b", "-a ** b", "2 ** 3 ** 2", "a / b", "a // b", "a % b", "b % a",
        "a / -b", "a * (b + c) - z", "a < b <= b", "a != b", "not c", "c and z",
        "a or 1/0", "a if c else 1 / 0", "b in values", "a not in values",
        "sum(values)", "sum(a,b,c,z)", "sum()", "min(values)", "max(a,b,c)",
        "values[0] + values[-1]", "abs(a)", "round(2.5)", "round(3.5)", "round(2.675, 2)",
        "round(150, -2)", "pow(b,-3)", "sqrt(9)", "ceil(z)", "floor(-z)", "log(8, b)",
        "log2(8)", "log10(1000)", "sin(0)+cos(0)+tan(0)", "int(-2.9)", "float(c)",
        "a & b", "a | b", "a ^ b", "~b", "b << 3", "a >> 2", "0x10 + 1_000",
        "1e-3 + .5", "True", "False", "a == -7 and b != 3", "pow(1,4000)",
        "1 ** 4000000", " ( b + 3 ) ", "a +\n b", "(a +\n b)", "missing", "1 / 0", "a // 0",
        "b % 0", "sqrt(a)", "log(0)", "pow(2,4001)", "2 ** 4000001", "1e500",
        "-0.0 == 0", "-0.0 == 0.0", "9007199254740993 > 9007199254740992.0",
        "9007199254740992.0 < 9007199254740993", "-1.125 < -1", "2.5 > 2",
        "1.0 // 0.1", "a % -2", "2 << 3", "round(1.25, 1)",
        "values", "values[4]", "sum(b)", "min()", "  ", "a +", "unknown(b)",
    ]:
        case = {"expression": expression}
        try:
            case["result"] = scope["execute"](None, expression, inputs)
        except Exception as error:
            case["error"] = type(error).__name__
        cases.append(case)
    return {"inputs": inputs, "cases": cases}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("source_root", type=Path)
    parser.add_argument("simpleeval_wheel", type=Path)
    arguments = parser.parse_args()
    print(json.dumps(capture(arguments.source_root, arguments.simpleeval_wheel), indent=2, allow_nan=False))
