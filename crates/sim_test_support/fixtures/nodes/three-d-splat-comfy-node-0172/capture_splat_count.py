from __future__ import annotations

import argparse
import ast
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import torch


def capture(root):
    path = root / "comfy_extras/nodes_gaussian_splat.py"
    source = path.read_bytes()
    if hashlib.sha256(source).hexdigest() != "260ebe04393ab2b58c167acc1fe31d829b8b5df34050fb26230f755a7557dd43":
        raise ValueError("Pinned Gaussian splat source changed")
    definitions = ast.parse(source).body
    length = next(item for item in definitions if getattr(item, "name", "") == "_real_len")
    node = next(item for item in definitions if getattr(item, "name", "") == "GetSplatCount")
    node.bases = []
    messages = []
    server = SimpleNamespace(send_progress_text=lambda text, node_id: messages.append((text, node_id)))
    scope = dict(PromptServer=SimpleNamespace(instance=server), IO=SimpleNamespace(NodeOutput=lambda *args: args))
    exec(compile(ast.Module(body=[length, node], type_ignores=[]), str(path), "exec"), scope)
    implementation = scope["GetSplatCount"]
    implementation.hidden = SimpleNamespace(unique_id="group:206")
    cases = []
    for batch, padded, counts in [(1, 1, None), (4, 3, None), (2, 7, [7, 7]), (3, 5, [5, 2, 0]),
                                  (2, 2, [0, 0]), (3, 500, [350, 12, 490]), (3, 412, None)]:
        splat = SimpleNamespace(positions=torch.zeros(batch, padded, 3),
                                counts=None if counts is None else torch.tensor(counts))
        original, count = implementation.execute(splat)
        [(text, node_id)] = messages
        if original is not splat or node_id != implementation.hidden.unique_id:
            raise ValueError("Source no longer forwards the input and hidden identifier")
        cases.append(dict(batch=batch, padded=padded, counts=counts, count=count, text=text, node_id=node_id))
        messages.clear()
    return cases


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("--write", action="store_true")
    args = parser.parse_args()
    output = Path(__file__).with_name("splat-count.json")
    data = json.dumps(capture(args.root), indent=2) + "\n"
    if args.write:
        output.write_text(data)
    elif output.read_text() != data:
        raise ValueError("Splat count reference differs")
    print(f"{len(json.loads(data))} pinned splat count cases")
