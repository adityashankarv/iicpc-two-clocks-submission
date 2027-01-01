"""submission.py defaults with NO TWOCLOCKS_* env vars must be exactly G3_interleave (optimized), and the
ablation must be the same config with only batched_decode=False (callback rule unchanged).

Checked in a fresh interpreter so no earlier test's environment or module state can leak in.
"""
import json
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

G3_INTERLEAVE = dict(prefix_cache=True, hedge="auto", hedge_tau=0.04, rolling_checkpoint=True,
                     rebuild_budget=2, defer_prefill_on_rebuild=True, exact_streams=4,
                     adaptive_exact_streams=True, interleave_batch_prefill=True,
                     lean_decode=True, overlap_prefill=False)

CODE = r'''
import json, sys
sys.path.insert(0, sys.argv[1])
import submission
from twoclocks.engine import TwoClockEngine

from transformers import Qwen2Config, Qwen2ForCausalLM


class Ctx:
    target = Qwen2ForCausalLM(Qwen2Config(vocab_size=512, hidden_size=64, intermediate_size=128,
        num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=2048,
        attn_implementation="sdpa")).eval()
    device = "cpu"
    eos_id = 0
    max_active = 8

KEYS = ["batched_decode", "prefix_cache", "hedge", "hedge_tau", "rolling_checkpoint", "rebuild_budget",
        "defer_prefill_on_rebuild", "exact_streams", "adaptive_exact_streams", "interleave_batch_prefill",
        "lean_decode", "overlap_prefill"]
out = {}
for variant in ("optimized", "ablation"):
    eng = submission.make_engine(Ctx(), variant)
    assert isinstance(eng, TwoClockEngine)
    out[variant] = {k: getattr(eng, k) for k in KEYS}
out["variants"] = submission.VARIANTS
print(json.dumps(out))
'''


def _run(extra_env=None):
    env = {k: v for k, v in os.environ.items() if not k.startswith("TWOCLOCKS_")}
    env.update(extra_env or {})
    res = subprocess.run([sys.executable, "-c", CODE, str(ROOT)], env=env, capture_output=True, text=True,
                         cwd=ROOT, check=True)
    return json.loads(res.stdout)


def test_defaults_without_env_are_g3_interleave():
    out = _run()
    # "auto" is resolved once at construction: "rebuild" unless batched decode is bitwise on this device.
    resolved = dict(G3_INTERLEAVE, hedge=out["optimized"]["hedge"])
    assert out["optimized"]["hedge"] in ("rebuild", None)
    assert out["variants"]["optimized"]["hedge"] == "auto"
    assert out["variants"]["ablation"]["hedge"] == "auto"
    opt = out["optimized"]
    assert opt.pop("batched_decode") is True
    assert opt == resolved
    abl = out["ablation"]
    assert abl.pop("batched_decode") is False
    # ablation never batches, so "auto" resolves to no guard there (engine.py: hedge auto + not batched)
    assert abl.pop("hedge") is None
    assert abl == {k: v for k, v in resolved.items() if k != "hedge"}
    # ablation differs from optimized only in batched_decode
    o, a = dict(out["variants"]["optimized"]), dict(out["variants"]["ablation"])
    assert o.pop("batched_decode") is True and a.pop("batched_decode") is False
    assert o == a


def test_env_overrides_can_still_select_a_auto():
    out = _run({"TWOCLOCKS_ROLLING_CHECKPOINT": "0", "TWOCLOCKS_REBUILD_BUDGET": "0",
                "TWOCLOCKS_DEFER_PREFILL_ON_REBUILD": "0", "TWOCLOCKS_EXACT_STREAMS": "0",
                "TWOCLOCKS_ADAPTIVE_EXACT_STREAMS": "0", "TWOCLOCKS_INTERLEAVE_BATCH_PREFILL": "0"})
    opt = out["optimized"]
    assert (opt["rolling_checkpoint"], opt["rebuild_budget"], opt["defer_prefill_on_rebuild"],
            opt["exact_streams"], opt["adaptive_exact_streams"], opt["interleave_batch_prefill"]) == \
        (False, 0, False, 0, False, False)
    assert out["variants"]["optimized"]["hedge"] == "auto"
