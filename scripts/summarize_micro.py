"""Read per-step Micro benchmark logs, excluding initialization and warmup."""

import ast
import re
import sys
from pathlib import Path


def summarize(path):
    text = path.read_text(errors="replace")
    rows = [
        ast.literal_eval(line)
        for line in text.splitlines()
        if line.startswith("{'loss':")
    ]
    if "OutOfMemoryError:" in text:
        return ("OOM",)
    if len(rows) < 3 or "training peak GiB" not in text:
        return ("incomplete", len(rows))
    first, last = rows[1], rows[-1]
    step_tokens = rows[0]["num_input_tokens_seen"]
    assert all(
        r["num_input_tokens_seen"] == step_tokens * i for i, r in enumerate(rows, 1)
    )
    seconds = last["train_runtime"] - first["train_runtime"]
    peak = max(map(float, re.findall(r"allocated=([0-9.]+)", text)))
    reserved = max(map(float, re.findall(r"reserved=([0-9.]+)", text)))
    return (
        step_tokens,
        len(rows),
        round(seconds / (len(rows) - 2), 3),
        round(
            (last["num_input_tokens_seen"] - first["num_input_tokens_seen"]) / seconds
        ),
        peak,
        reserved,
        rows[0]["loss"],
        round(rows[0]["grad_norm"], 5),
    )


if __name__ == "__main__":
    print(
        "trial tokens/update steps s/update tokens/s allocated_GiB reserved_GiB initial_loss initial_grad_norm"
    )
    for path in sorted(Path(sys.argv[1]).glob("[23]-*.log")):
        print(path.stem, *summarize(path))
