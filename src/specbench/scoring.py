"""Quality and latency statistics. Pure functions, stdlib only (unit-tested)."""
from __future__ import annotations

import math
import re

_NUM = r"-?\$?\d[\d,]*(?:\.\d+)?"


def _norm_number(s: str) -> str | None:
    s = s.replace(",", "").replace("$", "").strip().rstrip(".")
    try:
        v = float(s)
    except ValueError:
        return None
    if math.isfinite(v) and v == int(v):
        return str(int(v))
    return repr(v)


def extract_gsm8k_answer(text: str) -> str | None:
    """Prefer an explicit 'Answer: <n>' line, else \\boxed{n}, else the last number."""
    m = re.findall(r"[Aa]nswer\s*[:：]?\s*\**\s*(" + _NUM + ")", text)
    if m:
        return _norm_number(m[-1])
    m = re.findall(r"\\boxed\{\s*(" + _NUM + r")\s*\}", text)
    if m:
        return _norm_number(m[-1])
    m = re.findall(_NUM, text)
    return _norm_number(m[-1]) if m else None


def gsm8k_correct(text: str, gold: str) -> bool:
    got = extract_gsm8k_answer(text)
    return got is not None and got == _norm_number(gold)


def percentile(values: list[float], q: float) -> float:
    """Linear-interpolated percentile (same as numpy's default 'linear'), q in [0, 100]."""
    if not values:
        return float("nan")
    xs = sorted(values)
    if len(xs) == 1:
        return xs[0]
    pos = (len(xs) - 1) * q / 100.0
    lo, hi = math.floor(pos), math.ceil(pos)
    return xs[lo] + (xs[hi] - xs[lo]) * (pos - lo)


def common_prefix_ratio(a: str, b: str) -> float:
    """Length of the shared prefix divided by the longer string's length (1.0 = identical)."""
    if a == b:
        return 1.0
    n = 0
    for x, y in zip(a, b):
        if x != y:
            break
        n += 1
    return n / max(len(a), len(b))
