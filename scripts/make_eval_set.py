#!/usr/bin/env python3
"""Build the frozen eval set (data/eval_set.jsonl).

Downloads the public GSM8K test split and HumanEval, verifies their SHA-256, samples a
fixed subset with a fixed seed, and writes one JSON object per line. The output is
committed to the repo; benchmarks only ever read the committed file.
"""
from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import random
import re
import urllib.request
from pathlib import Path

GSM8K_URL = "https://raw.githubusercontent.com/openai/grade-school-math/master/grade_school_math/data/test.jsonl"
GSM8K_SHA = "3730d312f6e3440559ace48831e51066acaca737f6eabec99bccb9e4b3c39d14"
HUMANEVAL_URL = "https://github.com/openai/human-eval/raw/master/data/HumanEval.jsonl.gz"
HUMANEVAL_SHA = "b796127e635a67f93fb35c04f4cb03cf06f38c8072ee7cee8833d7bee06979ef"

GSM8K_TEMPLATE = (
    "Solve the following math problem step by step. "
    "Finish with a final line of the form 'Answer: <number>'.\n\n{question}"
)
HUMANEVAL_TEMPLATE = (
    "Complete the following Python function. Reply with only the full function in a "
    "Python code block.\n\n```python\n{prompt}```"
)


def fetch(url: str, sha: str) -> bytes:
    with urllib.request.urlopen(url, timeout=60) as r:
        data = r.read()
    got = hashlib.sha256(data).hexdigest()
    if got != sha:
        raise SystemExit(f"checksum mismatch for {url}: {got} != {sha}")
    return data


def gold_number(answer: str) -> str:
    final = answer.split("####")[-1].strip().replace(",", "")
    if not re.fullmatch(r"-?\d+(\.\d+)?", final):
        raise ValueError(f"unexpected GSM8K answer: {final!r}")
    return final


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data/eval_set.jsonl")
    ap.add_argument("--seed", type=int, default=1234)
    ap.add_argument("--n-gsm8k", type=int, default=40)
    ap.add_argument("--n-humaneval", type=int, default=20)
    ap.add_argument("--dev-out", default="data/dev_set.jsonl",
                    help="small disjoint tuning set (never used for reported results)")
    ap.add_argument("--n-dev-gsm8k", type=int, default=6)
    ap.add_argument("--n-dev-humaneval", type=int, default=4)
    args = ap.parse_args()

    rng = random.Random(args.seed)
    gsm = [json.loads(l) for l in fetch(GSM8K_URL, GSM8K_SHA).decode().splitlines() if l.strip()]
    he = [json.loads(l) for l in gzip.decompress(fetch(HUMANEVAL_URL, HUMANEVAL_SHA)).decode().splitlines() if l.strip()]

    rows = []
    gsm_idx = sorted(rng.sample(range(len(gsm)), args.n_gsm8k))
    for i in gsm_idx:
        rows.append({
            "id": f"gsm8k-{i:04d}",
            "subset": "gsm8k",
            "prompt": GSM8K_TEMPLATE.format(question=gsm[i]["question"]),
            "gold": gold_number(gsm[i]["answer"]),
        })
    he_idx = sorted(rng.sample(range(len(he)), args.n_humaneval))
    for i in he_idx:
        rows.append({
            "id": he[i]["task_id"].replace("/", "-").lower(),
            "subset": "humaneval",
            "prompt": HUMANEVAL_TEMPLATE.format(prompt=he[i]["prompt"]),
            "gold": None,
        })

    # Disjoint dev set for tuning (drawn after the eval sample, so the eval set is unchanged).
    dev = []
    gsm_rest = [i for i in range(len(gsm)) if i not in set(gsm_idx)]
    he_rest = [i for i in range(len(he)) if i not in set(he_idx)]
    for i in sorted(rng.sample(gsm_rest, args.n_dev_gsm8k)):
        dev.append({"id": f"dev-gsm8k-{i:04d}", "subset": "gsm8k",
                    "prompt": GSM8K_TEMPLATE.format(question=gsm[i]["question"]), "gold": gold_number(gsm[i]["answer"])})
    for i in sorted(rng.sample(he_rest, args.n_dev_humaneval)):
        dev.append({"id": "dev-" + he[i]["task_id"].replace("/", "-").lower(), "subset": "humaneval",
                    "prompt": HUMANEVAL_TEMPLATE.format(prompt=he[i]["prompt"]), "gold": None})

    for path, data in [(Path(args.out), rows), (Path(args.dev_out), dev)]:
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w") as f:
            for r in data:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        print(f"wrote {len(data)} rows to {path} sha256={hashlib.sha256(path.read_bytes()).hexdigest()}")


if __name__ == "__main__":
    main()
