"""Run the frozen eval set through one or more configs and write raw per-request results.

Usage (from repo root):
  PYTHONPATH=src python3 -m specbench.bench --configs configs/baseline.json configs/spec_draft.json \
      --out results/<run_id>
"""
from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import os
import platform
import subprocess
import sys
from pathlib import Path

from .server import LlamaServer

ROOT = Path(__file__).resolve().parents[2]
WARMUP_PROMPT = "Say hello in one short sentence."


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def hardware_info() -> dict:
    info = {"platform": platform.platform(), "python": sys.version.split()[0], "nproc": os.cpu_count()}
    try:
        for line in Path("/proc/cpuinfo").read_text().splitlines():
            if line.startswith("model name"):
                info["cpu"] = line.split(":", 1)[1].strip()
                break
        mem_kb = int(Path("/proc/meminfo").read_text().split()[1])
        info["mem_gib"] = round(mem_kb / 1024 / 1024, 1)
    except OSError:
        pass
    try:
        gpu = subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader"],
                             capture_output=True, text=True, timeout=10)
        info["gpu"] = gpu.stdout.strip() if gpu.returncode == 0 else None
    except (OSError, subprocess.TimeoutExpired):
        info["gpu"] = None
    return info


def git_rev(path: Path) -> str | None:
    try:
        return subprocess.run(["git", "-C", str(path), "rev-parse", "HEAD"], capture_output=True,
                              text=True, check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def load_eval(path: Path, limit: int | None) -> list[dict]:
    rows = [json.loads(l) for l in path.read_text().splitlines() if l.strip()]
    return rows[:limit] if limit else rows


def run_config(cfg: dict, rows: list[dict], args, out_dir: Path) -> Path:
    raw_path = out_dir / f"raw_{cfg['name']}.jsonl"
    srv = LlamaServer(args.llama_server, args.models_dir, cfg, threads=args.threads, port=args.port,
                      extra_args=args.extra_server_args, log_path=out_dir / "logs" / f"server_{cfg['name']}.log")
    print(f"[{cfg['name']}] starting: {' '.join(srv.command())}", flush=True)
    with srv, raw_path.open("w") as f:
        for _ in range(args.warmup):
            srv.chat(WARMUP_PROMPT, max_tokens=32, seed=args.seed)
        for i, row in enumerate(rows):
            resp, wall = srv.chat(row["prompt"], max_tokens=args.max_tokens, seed=args.seed)
            rec = make_record(cfg, row, resp, wall)
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            f.flush()
            log_progress(cfg, i, len(rows), row, rec)
    return raw_path


def make_record(cfg: dict, row: dict, resp: dict, wall: float) -> dict:
    t = resp.get("timings", {})
    return {
        "config": cfg["name"],
        "id": row["id"],
        "subset": row["subset"],
        "gold": row.get("gold"),
        "text": resp["choices"][0]["message"]["content"],
        "finish_reason": resp["choices"][0].get("finish_reason"),
        "prompt_tokens": resp.get("usage", {}).get("prompt_tokens"),
        "completion_tokens": resp.get("usage", {}).get("completion_tokens"),
        "wall_s": wall,
        "prompt_ms": t.get("prompt_ms"),
        "predicted_ms": t.get("predicted_ms"),
        "predicted_n": t.get("predicted_n"),
        "draft_n": t.get("draft_n"),
        "draft_n_accepted": t.get("draft_n_accepted"),
    }


def log_progress(cfg: dict, i: int, n: int, row: dict, rec: dict) -> None:
    tps = (rec["predicted_n"] or 0) / ((rec["predicted_ms"] or 1) / 1000)
    print(f"[{cfg['name']}] {i + 1}/{n} {row['id']}: {rec['completion_tokens']} tok, "
          f"{rec['wall_s']:.2f}s, {tps:.1f} tok/s", flush=True)


def run_interleaved(configs: list[dict], rows: list[dict], args, out_dir: Path) -> None:
    """Keep one server per config alive and alternate configs per prompt (rotating order),
    so slow drift in machine load hits every config equally."""
    from contextlib import ExitStack
    servers = [LlamaServer(args.llama_server, args.models_dir, cfg, threads=args.threads, port=args.port + k,
                           extra_args=args.extra_server_args, log_path=out_dir / "logs" / f"server_{cfg['name']}.log")
               for k, cfg in enumerate(configs)]
    with ExitStack() as stack:
        for srv in servers:
            print(f"[{srv.config['name']}] starting: {' '.join(srv.command())}", flush=True)
            stack.enter_context(srv)
        files = [stack.enter_context((out_dir / f"raw_{c['name']}.jsonl").open("w")) for c in configs]
        for srv in servers:
            for _ in range(args.warmup):
                srv.chat(WARMUP_PROMPT, max_tokens=32, seed=args.seed)
        k = len(servers)
        for i, row in enumerate(rows):
            for j in range(k):
                idx = (i + j) % k
                srv, f = servers[idx], files[idx]
                resp, wall = srv.chat(row["prompt"], max_tokens=args.max_tokens, seed=args.seed)
                rec = make_record(srv.config, row, resp, wall)
                rec["order_in_round"] = j
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                f.flush()
                log_progress(srv.config, i, len(rows), row, rec)


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--configs", nargs="+", required=True, type=Path)
    ap.add_argument("--eval", type=Path, default=ROOT / "data" / "eval_set.jsonl")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--models-dir", type=Path, default=Path(os.environ.get("MODELS_DIR", ROOT / "models")))
    ap.add_argument("--llama-server", type=Path, default=Path(os.environ.get(
        "LLAMA_SERVER", Path(os.environ.get("LLAMA_CPP_DIR", ROOT / "third_party" / "llama.cpp")) / "build" / "bin" / "llama-server")))
    ap.add_argument("--threads", type=int, default=os.cpu_count())
    ap.add_argument("--port", type=int, default=18080)
    ap.add_argument("--max-tokens", type=int, default=256)
    ap.add_argument("--seed", type=int, default=1234)
    ap.add_argument("--warmup", type=int, default=2)
    ap.add_argument("--limit", type=int, default=None, help="only the first N prompts (smoke runs)")
    ap.add_argument("--interleave", action="store_true",
                    help="run all configs side by side, alternating per prompt (recommended on shared machines)")
    ap.add_argument("--no-hash", action="store_true", help="skip hashing model files in meta.json")
    ap.add_argument("--extra-server-args", nargs=argparse.REMAINDER, default=[],
                    help="passed verbatim to llama-server, e.g. -ngl 99 on GPU (must be last)")
    args = ap.parse_args(argv)

    if not args.llama_server.is_file():
        raise SystemExit(f"llama-server not found at {args.llama_server}; run scripts/build_llamacpp.sh")
    rows = load_eval(args.eval, args.limit)
    configs = [json.loads(p.read_text()) for p in args.configs]
    args.out.mkdir(parents=True, exist_ok=True)

    models = sorted({c["target"] for c in configs} | {c["draft"] for c in configs if c.get("draft")})
    meta = {
        "started_utc": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
        "hardware": hardware_info(),
        "load_avg_before": os.getloadavg(),
        "llama_cpp_commit": git_rev(args.llama_server.parents[2]),
        "eval_file": str(args.eval.relative_to(ROOT) if args.eval.is_relative_to(ROOT) else args.eval),
        "eval_sha256": sha256_file(args.eval),
        "n_prompts": len(rows),
        "max_tokens": args.max_tokens,
        "seed": args.seed,
        "threads": args.threads,
        "warmup_requests": args.warmup,
        "extra_server_args": args.extra_server_args,
        "configs": configs,
        "models": {m: (None if args.no_hash else sha256_file(args.models_dir / m)) for m in models},
        "run_order": [c["name"] for c in configs],
        "mode": "interleaved" if args.interleave else "sequential",
    }
    if args.interleave:
        run_interleaved(configs, rows, args, args.out)
    else:
        for cfg in configs:
            run_config(cfg, rows, args, args.out)
    meta["load_avg_after"] = os.getloadavg()
    meta["finished_utc"] = dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds")
    (args.out / "meta.json").write_text(json.dumps(meta, indent=2) + "\n")
    print(f"raw results in {args.out}")


if __name__ == "__main__":
    main()
