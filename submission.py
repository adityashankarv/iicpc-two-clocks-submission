"""Judge adapter for "Drafts on Two Clocks".

make_engine(context, "optimized") -> TwoClockEngine with batched decode + chunk-aligned prefix cache.
make_engine(context, "ablation")  -> the same engine with batched decode turned off (one forward per
                                     decoding request, as in the reference). Everything else is unchanged.
"""
from __future__ import annotations

import os
import sys
from pathlib import Path
from typing import TYPE_CHECKING, Callable, Literal, Protocol, TypedDict

sys.path.insert(0, str(Path(__file__).resolve().parent))

from twoclocks.engine import TwoClockEngine  # noqa: E402
from twoclocks.runner import Runner  # noqa: E402

if TYPE_CHECKING:
    from transformers import Qwen2ForCausalLM


class Request(TypedDict):
    request_id: str
    arrival_ms: float
    prompt_ids: list[int]
    output_tokens: int


class Engine(Protocol):
    def step(self, arrivals: list[Request], emit: Callable[[str, int], None]) -> None: ...


class Context(Protocol):
    target: Qwen2ForCausalLM
    device: str
    eos_id: int
    max_active: int


# The one switch the ablation flips. Everything else is shared by both variants.
# lean_decode: same kernels as the HF forward with less Python (bitwise-checked on CPU; set False to get the
#   exact engine that was measured on the T4 at commit cbd4308).
# overlap_prefill: run the prefill chunk on a second CUDA stream during decode. Off until tested on a T4.
# hedge: near-tie guard for batched decode. "auto" (default) = "rebuild" (exact re-derivation of a token whose
#   top-2 margin is within the measured batched-vs-oracle deviation) unless a one-time calibration shows that
#   batched decode is bitwise identical to one-request decode on this GPU, in which case no guard is needed.
# Experiment overrides (Colab recipes only):
#   TWOCLOCKS_LEAN=0/1, TWOCLOCKS_OVERLAP=0/1,
#   TWOCLOCKS_HEDGE=auto|rebuild|recompute|none, TWOCLOCKS_HEDGE_TAU=<logit margin>,
#   TWOCLOCKS_ROLLING_CHECKPOINT=0/1, TWOCLOCKS_REBUILD_BUDGET=<int>,
#   TWOCLOCKS_DEFER_PREFILL_ON_REBUILD=0/1, TWOCLOCKS_EXACT_STREAMS=<int>,
#   TWOCLOCKS_ADAPTIVE_EXACT_STREAMS=0/1, TWOCLOCKS_INTERLEAVE_BATCH_PREFILL=0/1.
# Defaults (no TWOCLOCKS_* env vars) = G3_interleave, the winning exact config of the guard-v3 T4 comparison
# (results/t4_guard_v3/, commit f7b3008 on guard-v2): hedge=auto, rolling_checkpoint=1, rebuild_budget=2,
# defer_prefill_on_rebuild=1, exact_streams=4, adaptive_exact_streams=1, interleave_batch_prefill=1.
# The env overrides still select any other config (e.g. A_auto = all six new flags at 0).
_HEDGE = os.environ.get("TWOCLOCKS_HEDGE", "auto")
COMMON = dict(prefix_cache=True,
              hedge=None if _HEDGE == "none" else _HEDGE,
              hedge_tau=float(os.environ.get("TWOCLOCKS_HEDGE_TAU", "0.04")),
              rolling_checkpoint=os.environ.get("TWOCLOCKS_ROLLING_CHECKPOINT", "1") == "1",
              rebuild_budget=int(os.environ.get("TWOCLOCKS_REBUILD_BUDGET", "2")),
              defer_prefill_on_rebuild=os.environ.get("TWOCLOCKS_DEFER_PREFILL_ON_REBUILD", "1") == "1",
              exact_streams=int(os.environ.get("TWOCLOCKS_EXACT_STREAMS", "4")),
              adaptive_exact_streams=os.environ.get("TWOCLOCKS_ADAPTIVE_EXACT_STREAMS", "1") == "1",
              interleave_batch_prefill=os.environ.get("TWOCLOCKS_INTERLEAVE_BATCH_PREFILL", "1") == "1",
              lean_decode=os.environ.get("TWOCLOCKS_LEAN", "1") == "1",
              overlap_prefill=os.environ.get("TWOCLOCKS_OVERLAP", "0") == "1")
VARIANTS = {
    "optimized": dict(COMMON, batched_decode=True),
    "ablation": dict(COMMON, batched_decode=False),
}


def make_engine(context: Context, variant: Literal["optimized", "ablation"]) -> Engine:
    """Use context.target, context.device, context.eos_id and context.max_active."""
    if variant not in VARIANTS:
        raise ValueError(f"unknown variant {variant!r}")
    # EOS is an ordinary token in this benchmark: every request emits its full budget.
    runner = Runner(context.target, context.device)
    return TwoClockEngine(runner, max_active=int(getattr(context, "max_active", 8)), **VARIANTS[variant])
