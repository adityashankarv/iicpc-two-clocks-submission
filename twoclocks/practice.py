"""Practice driver: replays the public traces and writes results/practice.json.

Follows "Run your practice experiment" in the participant brief:
- warmup (32 x token 17 and 160 x token 21, 3 tokens each) before timing each variant on each workload
- a fresh engine per trial, host monotonic clock, due arrivals passed before each step in (time, fixture) order
- every commit timestamped inside the emit callback
- Pressure: non-steady requests are held back until the first 4th-token commit of a steady stream, then
  released at trigger + offset
- 3 trials x {baseline, optimized, ablation} x {burst, pressure}

  python -m twoclocks.practice --out results/practice.json                 # Colab T4 (official setup)
  python -m twoclocks.practice --device cpu --out results/practice.json    # CPU debug run (not official)

Extra per-step counters and traces go to <out stem>_counters.json, so practice.json keeps the official schema.
"""
from __future__ import annotations

import argparse
import json
import platform
import time
from pathlib import Path

from .kit import read_kit_text
from types import SimpleNamespace

import torch

from . import TARGET, TARGET_REVISION
from .engine import ReferenceEngine
from .runner import Runner

DEADLINE_MS = 90_000


class CallbackViolation(RuntimeError):
    pass


def load_target(device: str, dtype: str):
    from transformers import AutoModelForCausalLM, AutoTokenizer

    dt = getattr(torch, dtype)
    model = AutoModelForCausalLM.from_pretrained(TARGET, revision=TARGET_REVISION, dtype=dt,
                                                 attn_implementation="sdpa").to(device).eval()
    tok = AutoTokenizer.from_pretrained(TARGET, revision=TARGET_REVISION)
    return SimpleNamespace(target=model, device=device, eos_id=int(tok.eos_token_id), max_active=8)


def make(context, variant: str):
    if variant == "baseline":
        return ReferenceEngine(Runner(context.target, context.device), max_active=context.max_active)
    import submission  # repo root is on sys.path when run as `python -m twoclocks.practice`

    return submission.make_engine(context, variant)


def replay(engine, requests: list[dict], pressure: bool, device: str) -> dict:
    """Run one timed replay. `requests` are fixture rows (with `steady`). Returns one trial record."""
    by_id = {r["request_id"]: r for r in requests}
    order = {r["request_id"]: i for i, r in enumerate(requests)}
    steady = {r["request_id"] for r in requests if r.get("steady")} if pressure else set()
    sched: dict[str, float] = {}
    pending: list[str] = []  # known release time, not yet delivered
    held: list[str] = []  # pressure requests waiting for the trigger
    for r in requests:
        if pressure and not r.get("steady"):
            held.append(r["request_id"])
        else:
            sched[r["request_id"]] = float(r["arrival_ms"])
            pending.append(r["request_id"])
    tokens = {rid: [] for rid in by_id}
    commits = {rid: [] for rid in by_id}
    released: set[str] = set()
    state = dict(trigger=None, per_step={})
    t0 = time.perf_counter()

    def now_ms() -> float:
        return (time.perf_counter() - t0) * 1e3

    def emit(rid, tok):
        t = now_ms()
        if not isinstance(rid, str) or rid not in released:
            raise CallbackViolation(f"emit for unknown or unreleased request {rid!r}")
        if type(tok) is not int:
            raise CallbackViolation(f"token for {rid} is {type(tok).__name__}, not int")
        if len(tokens[rid]) >= by_id[rid]["output_tokens"]:
            raise CallbackViolation(f"{rid} emitted more than its budget")
        state["per_step"][rid] = state["per_step"].get(rid, 0) + 1
        if state["per_step"][rid] > 8:
            raise CallbackViolation(f"{rid} committed more than 8 tokens in one step")
        tokens[rid].append(tok)
        commits[rid].append(t)
        if rid in steady and len(tokens[rid]) == 4 and state["trigger"] is None:
            state["trigger"] = t
            for h in held:
                sched[h] = t + float(by_id[h]["arrival_ms"])
                pending.append(h)
            held.clear()

    def complete(rid):
        return len(tokens[rid]) >= by_id[rid]["output_tokens"]

    steps = 0
    while not all(complete(rid) for rid in by_id):
        t = now_ms()
        due = sorted((rid for rid in pending if sched[rid] <= t), key=lambda x: (sched[x], order[x]))
        work_left = any(not complete(rid) for rid in released)
        if not due and not work_left:
            if not pending:
                raise RuntimeError("deadlock: no released work and nothing scheduled")
            time.sleep(max(0.0, (min(sched[x] for x in pending) - now_ms()) / 1e3))
            continue
        for rid in due:
            pending.remove(rid)
            released.add(rid)
        arrivals = [dict(request_id=rid, arrival_ms=sched[rid], prompt_ids=list(by_id[rid]["prompt_ids"]),
                         output_tokens=by_id[rid]["output_tokens"]) for rid in due]
        state["per_step"] = {}
        engine.step(arrivals, emit)
        steps += 1
        if steps > 100_000:
            raise RuntimeError("no progress")
    if device == "cuda":
        torch.cuda.synchronize()
    end = now_ms()
    return dict(token_ids=tokens, scheduled_arrival_ms=sched, commit_ms=commits,
                _meta=dict(trigger_ms=state["trigger"], replay_ms=end, deadline_exceeded=end > DEADLINE_MS,
                           steps=steps))


def warmup(context, variant):
    eng = make(context, variant)
    reqs = [dict(request_id="w0", arrival_ms=0, prompt_ids=[17] * 32, output_tokens=3),
            dict(request_id="w1", arrival_ms=0, prompt_ids=[21] * 160, output_tokens=3)]
    replay(eng, reqs, pressure=False, device=context.device)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--inputs", type=Path, default=Path("data/public-inputs.json"))
    ap.add_argument("--out", type=Path, default=Path("results/practice.json"))
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--dtype", default="float16")
    ap.add_argument("--trials", type=int, default=3)
    ap.add_argument("--variants", default="baseline,optimized,ablation")
    ap.add_argument("--workloads", default="burst,pressure")
    ap.add_argument("--threads", type=int, default=0, help="CPU only: torch threads (0 = default)")
    a = ap.parse_args()
    if a.threads:
        torch.set_num_threads(a.threads)
    inputs = json.loads(read_kit_text(a.inputs))
    ctx = load_target(a.device, a.dtype)
    gpu = torch.cuda.get_device_name(0) if a.device == "cuda" else None
    import transformers

    env = dict(gpu=gpu if gpu else "NONE (CPU run, NOT the official Colab T4)", torch=torch.__version__,
               transformers=transformers.__version__, target_revision=TARGET_REVISION, target=TARGET,
               device=a.device, dtype=a.dtype, attn_implementation="sdpa", host=platform.node(),
               cpu=platform.processor() or platform.machine(), torch_threads=torch.get_num_threads(),
               official=bool(gpu and gpu.split()[-1] == "T4"),
               measured_at=time.strftime("%Y-%m-%dT%H:%M:%S%z"))
    out = dict(environment=env, workloads={})
    counters = dict(environment=env, workloads={})
    for wl in a.workloads.split(","):
        out["workloads"][wl] = {}
        counters["workloads"][wl] = {}
        for variant in a.variants.split(","):
            warmup(ctx, variant)
            trials, ctrs = [], []
            for i in range(a.trials):
                eng = make(ctx, variant)
                if a.device == "cuda":
                    torch.cuda.synchronize()
                    torch.cuda.reset_peak_memory_stats()
                rec = replay(eng, inputs[wl], pressure=(wl == "pressure"), device=a.device)
                meta = rec.pop("_meta")
                peak = torch.cuda.max_memory_allocated() / 2**20 if a.device == "cuda" else None
                trials.append(dict(peak_allocated_mib=peak, **rec))
                t_first = eng.trace[0]["t"] if eng.trace else 0.0
                ctrs.append(dict(meta, counters=eng.counters,
                                 trace=[dict(s, t=(s["t"] - t_first) * 1e3) for s in eng.trace]))
                print(f"[{time.strftime('%H:%M:%S')}] {wl:8s} {variant:9s} trial {i + 1}: "
                      f"{meta['replay_ms'] / 1e3:.1f}s steps={meta['steps']} {eng.counters}", flush=True)
            out["workloads"][wl][variant] = dict(trials=trials)
            counters["workloads"][wl][variant] = dict(trials=ctrs)
            a.out.parent.mkdir(parents=True, exist_ok=True)
            a.out.write_text(json.dumps(out) + "\n")
            a.out.with_name(a.out.stem + "_counters.json").write_text(json.dumps(counters) + "\n")
    print("wrote", a.out)


if __name__ == "__main__":
    main()
