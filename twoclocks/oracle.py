"""Independent oracle: each request alone, 128-token prefill chunks, greedy argmax, full budget.

  python -m twoclocks.oracle --device cpu --out results/oracle_cpu.json
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from .kit import read_kit_text

from . import CHUNK
from .practice import load_target
from .runner import Runner


def run_alone(runner: Runner, prompt: list[int], budget: int) -> list[int]:
    cache = runner.new_cache()
    tok = None
    for s in range(0, len(prompt), CHUNK):
        tok = runner.prefill_chunk(cache, prompt[s:s + CHUNK])
    out = [int(tok.item())]
    while len(out) < budget:
        out.append(runner.decode_one(cache, out[-1]))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--inputs", type=Path, default=Path("data/public-inputs.json"))
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--dtype", default="float16")
    a = ap.parse_args()
    inputs = json.loads(read_kit_text(a.inputs))
    ctx = load_target(a.device, a.dtype)
    runner = Runner(ctx.target, ctx.device)
    res = {}
    for wl, reqs in inputs.items():
        res[wl] = {r["request_id"]: run_alone(runner, r["prompt_ids"], r["output_tokens"]) for r in reqs}
        print(wl, "done", flush=True)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(dict(device=a.device, dtype=a.dtype, oracle=res)) + "\n")


if __name__ == "__main__":
    main()
