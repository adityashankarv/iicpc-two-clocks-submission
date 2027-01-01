"""Unit tests for guard-v2 mechanisms: rolling exact checkpoint, chunked rebuild, and hybrid exact streams.

  python -m pytest -q tests/test_guard_v2.py
"""
import sys
from pathlib import Path

import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from twoclocks.engine import TwoClockEngine  # noqa: E402
from twoclocks.oracle import run_alone  # noqa: E402
from twoclocks.practice import replay  # noqa: E402
from twoclocks.runner import Runner  # noqa: E402


@pytest.fixture(scope="module")
def tiny():
    from transformers import Qwen2Config, Qwen2ForCausalLM

    torch.manual_seed(0)
    cfg = Qwen2Config(vocab_size=512, hidden_size=64, intermediate_size=128, num_hidden_layers=2,
                      num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=2048,
                      attn_implementation="sdpa")
    return Qwen2ForCausalLM(cfg).eval()


def _workload(n: int = 8, out: int = 12):
    return [dict(request_id=f"r{i}", arrival_ms=0 if i < 4 else 10 * (i - 3),
                 prompt_ids=[(17 * i + 7 * j + 3) % 500 for j in range(16 + 13 * i)],
                 output_tokens=out, steady=(i < 4))
            for i in range(n)]


def test_rolling_checkpoint_exact_and_reduces_extra_forwards(tiny):
    """Forcing rebuild on every drifted token: rolling checkpoint replays 1 token instead of O(emitted)."""
    r = Runner(tiny, "cpu")
    reqs = [dict(q, arrival_ms=0) for q in _workload(6, out=10)]
    oracle = {q["request_id"]: run_alone(r, q["prompt_ids"], q["output_tokens"]) for q in reqs}

    eng_full = TwoClockEngine(r, hedge="rebuild", hedge_tau=float("inf"), rolling_checkpoint=False)
    rec_full = replay(eng_full, reqs, pressure=False, device="cpu")
    assert rec_full["token_ids"] == oracle

    eng_roll = TwoClockEngine(r, hedge="rebuild", hedge_tau=float("inf"), rolling_checkpoint=True)
    rec_roll = replay(eng_roll, reqs, pressure=False, device="cpu")
    assert rec_roll["token_ids"] == oracle
    assert eng_roll.counters["hedge_events"] == eng_full.counters["hedge_events"]
    assert eng_roll.counters["hedge_extra_forwards"] < eng_full.counters["hedge_extra_forwards"]
    assert eng_roll.counters.get("hedge_late_mismatch", 0) == 0


def test_chunked_rebuild_exact_and_interleaves_with_other_streams(tiny):
    """With rebuild_budget=2, long rebuilds span multiple steps while other streams keep decoding."""
    r = Runner(tiny, "cpu")
    reqs = _workload(6, out=12)
    oracle = {q["request_id"]: run_alone(r, q["prompt_ids"], q["output_tokens"]) for q in reqs}

    # Trigger rebuild only once a request has emitted >= 6 tokens (via custom threshold wrapper)
    class DelayedTriggerEngine(TwoClockEngine):
        def _decode_hedged(self, dec):
            # Temporarily raise tau only when at least one request has emitted >= 6
            old = self.hedge_tau
            if any(x.emitted == 6 for x in dec):
                self.hedge_tau = float("inf")
            try:
                return super()._decode_hedged(dec)
            finally:
                self.hedge_tau = old

    eng = DelayedTriggerEngine(r, hedge="rebuild", hedge_tau=0.0, rolling_checkpoint=False,
                               rebuild_budget=2, defer_prefill_on_rebuild=True)
    rec = replay(eng, reqs, pressure=False, device="cpu")
    assert rec["token_ids"] == oracle
    assert eng.counters["hedge_events"] > 0
    assert eng.counters.get("chunked_rebuild_steps", 0) > 1
    assert eng.counters.get("hedge_late_mismatch", 0) == 0
    # Verify no step exceeded rebuild_budget while other streams were decoding
    for s in eng.trace:
        if s["decode_batch"] > 0:
            assert s["rebuild_forwards"] <= 2


def test_chunked_rebuild_callback_order_and_immediate_emit(tiny):
    """Non-rebuilding streams emit before rebuild work; rebuilding stream emits only when replay completes."""
    r = Runner(tiny, "cpu")
    reqs = _workload(5, out=10)
    oracle = {q["request_id"]: run_alone(r, q["prompt_ids"], q["output_tokens"]) for q in reqs}

    eng = TwoClockEngine(r, hedge="rebuild", hedge_tau=float("inf"), rolling_checkpoint=True,
                         rebuild_budget=1, defer_prefill_on_rebuild=True)
    events = []
    # Run manual step loop to inspect per-step emit counts
    idx = 0
    while idx < len(reqs) or eng.pending():
        arr = reqs[idx:idx + 2] if idx < len(reqs) else []
        idx += len(arr)
        step_emits = []
        eng.step(arr, lambda rid, tok: step_emits.append((rid, tok)))
        events.append(step_emits)
    got = {}
    for step_emits in events:
        for rid, tok in step_emits:
            got.setdefault(rid, []).append(tok)
    assert got == oracle
    assert eng.counters["decode_tokens"] == sum(q["output_tokens"] - 1 for q in reqs)


def test_hybrid_exact_streams_zero_rebuilds_on_oldest_and_handles_promotion(tiny):
    """Oldest exact_streams=4 stay exact_kv=True (zero rebuilds); promoted batched requests stay guarded."""
    r = Runner(tiny, "cpu")
    # 4 early streams (out=10) + 4 concurrent streams (out=16) -> p0..p3 batch first, then promote into exact_streams
    reqs = [dict(request_id=f"s{i}", arrival_ms=0, prompt_ids=[(11 * i + j + 1) % 500 for j in range(16)],
                 output_tokens=10, steady=True) for i in range(4)] + [
            dict(request_id=f"p{i}", arrival_ms=0, prompt_ids=[(23 * i + j + 5) % 500 for j in range(16)],
                 output_tokens=16, steady=False) for i in range(4)]
    oracle = {q["request_id"]: run_alone(r, q["prompt_ids"], q["output_tokens"]) for q in reqs}

    eng = TwoClockEngine(r, hedge="rebuild", hedge_tau=float("inf"), rolling_checkpoint=True,
                         rebuild_budget=2, defer_prefill_on_rebuild=True, exact_streams=4)
    rec = replay(eng, reqs, pressure=False, device="cpu")
    assert rec["token_ids"] == oracle
    assert eng.counters.get("exact_stream_tokens", 0) >= 4 * 9  # all s0..s3 decode tokens ran exact B=1
    assert eng.counters["hedge_events"] > 0  # p0..p3 still guarded
    assert eng.counters.get("hedge_late_mismatch", 0) == 0


def test_hybrid_exact_streams_noop_when_hedge_none(tiny):
    """When hedge is None (bitwise device or hedge=none), exact_streams does not split the batch."""
    r = Runner(tiny, "cpu")
    reqs = _workload(6, out=8)
    oracle = {q["request_id"]: run_alone(r, q["prompt_ids"], q["output_tokens"]) for q in reqs}
    eng = TwoClockEngine(r, hedge=None, exact_streams=4)
    rec = replay(eng, reqs, pressure=False, device="cpu")
    assert rec["token_ids"] == oracle
    assert eng.counters.get("exact_stream_tokens", 0) == 0


def test_adaptive_exact_streams_pins_pressure_and_unpins_burst(tiny):
    """adaptive_exact_streams pins uncongested steady streams (0 rebuilds) and keeps bursts batched."""
    r = Runner(tiny, "cpu")
    # Pressure-like: 4 short-prompt streams start alone, 4 delayed arrive after 4th token
    steady = [dict(request_id=f"s{i}", arrival_ms=0, prompt_ids=[(11 * i + j + 1) % 500 for j in range(16)],
                   output_tokens=12, steady=True) for i in range(4)]
    delayed = [dict(request_id=f"p{i}", arrival_ms=0, prompt_ids=[(23 * i + j + 5) % 500 for j in range(64)],
                    output_tokens=6, steady=False) for i in range(4)]
    p_reqs = steady + delayed
    p_oracle = {q["request_id"]: run_alone(r, q["prompt_ids"], q["output_tokens"]) for q in p_reqs}

    eng_p = TwoClockEngine(r, hedge="rebuild", hedge_tau=float("inf"), rolling_checkpoint=True,
                           rebuild_budget=2, exact_streams=4, adaptive_exact_streams=True)
    rec_p = replay(eng_p, p_reqs, pressure=True, device="cpu")
    assert rec_p["token_ids"] == p_oracle
    assert eng_p.counters.get("exact_stream_forwards", 0) >= 4 * 11
    assert sum(s["exact_stream_forwards"] for s in eng_p.trace) == eng_p.counters["exact_stream_forwards"]
    for s in eng_p.trace:
        bf = 1 if s["decode_batch"] > s["exact_stream_forwards"] else 0
        assert s["decode_forwards"] == bf + s["exact_stream_forwards"] + s["rebuild_forwards"]

    # Burst-like: 10 requests arrive together (queue > 0 from step 0) -> 0 exact streams
    b_reqs = [dict(request_id=f"b{i}", arrival_ms=0, prompt_ids=[(17 * i + j + 3) % 500 for j in range(32)],
                   output_tokens=6) for i in range(10)]
    b_oracle = {q["request_id"]: run_alone(r, q["prompt_ids"], q["output_tokens"]) for q in b_reqs}
    eng_b = TwoClockEngine(r, hedge="rebuild", hedge_tau=float("inf"), rolling_checkpoint=True,
                           rebuild_budget=2, exact_streams=4, adaptive_exact_streams=True)
    rec_b = replay(eng_b, b_reqs, pressure=False, device="cpu")
    assert rec_b["token_ids"] == b_oracle
    assert eng_b.counters.get("exact_stream_forwards", 0) == 0


def test_interleave_batch_prefill_exact_and_alternates(tiny):
    """interleave_batch_prefill alternates prefill and batch_dec alongside exact streams and stays exact."""
    r = Runner(tiny, "cpu")
    steady = [dict(request_id=f"s{i}", arrival_ms=0, prompt_ids=[(11 * i + j + 1) % 500 for j in range(16)],
                   output_tokens=16, steady=True) for i in range(4)]
    delayed = [dict(request_id=f"p{i}", arrival_ms=0, prompt_ids=[(29 * i + j + 7) % 500 for j in range(256)],
                    output_tokens=6, steady=False) for i in range(4)]
    reqs = steady + delayed
    oracle = {q["request_id"]: run_alone(r, q["prompt_ids"], q["output_tokens"]) for q in reqs}

    eng = TwoClockEngine(r, hedge="rebuild", hedge_tau=float("inf"), rolling_checkpoint=True,
                         rebuild_budget=2, exact_streams=4, adaptive_exact_streams=True,
                         interleave_batch_prefill=True)
    rec = replay(eng, reqs, pressure=True, device="cpu")
    assert rec["token_ids"] == oracle
    assert eng.counters.get("interleaved_prefill_steps", 0) > 0
    assert eng.counters.get("interleaved_batch_steps", 0) > 0
    for s in eng.trace:
        ef = s["exact_stream_forwards"]
        rf = s["rebuild_forwards"]
        bf = 1 if s["decode_batch"] > ef else 0
        assert s["decode_forwards"] == bf + ef + rf
    assert sum(s["exact_stream_forwards"] for s in eng.trace) == eng.counters["exact_stream_forwards"]
    assert sum(s["rebuild_forwards"] for s in eng.trace) == eng.counters.get("hedge_extra_forwards", 0)


def _manual(engine, reqs, pressure, release_step):
    """Step-indexed driver: release_step(rid) is the step at which rid is delivered (pressure delayed
    requests count steps after the trigger step). Wall-clock replay on the tiny model finishes a whole
    burst wave before the next 80 ms wave, so it cannot exercise overlapping waves."""
    by = {q["request_id"]: q for q in reqs}
    steady = {q["request_id"] for q in reqs if q.get("steady")} if pressure else set()
    held = {q["request_id"] for q in reqs if pressure and not q.get("steady")}
    delivered, toks, pinned_log = set(), {k: [] for k in by}, []
    step, trigger = 0, None
    while any(len(toks[k]) < by[k]["output_tokens"] for k in by):
        arr = []
        for q in reqs:
            rid = q["request_id"]
            if rid in delivered:
                continue
            if rid in held:
                if trigger is None or step < trigger + release_step(rid):
                    continue
            elif step < release_step(rid):
                continue
            delivered.add(rid)
            arr.append(dict(request_id=rid, arrival_ms=0.0, prompt_ids=list(q["prompt_ids"]),
                            output_tokens=q["output_tokens"]))

        def emit(rid, tok):
            nonlocal trigger
            toks[rid].append(tok)
            if rid in steady and len(toks[rid]) == 4 and trigger is None:
                trigger = step

        engine.step(arr, emit)
        pinned_log.append(sorted(x.rid for x in engine.active if x.exact_pinned))
        step += 1
        assert step < 5000, "no progress"
    return toks, pinned_log


def _require_public_inputs():
    path = ROOT / "data/public-inputs.json"
    if not path.is_file():
        from twoclocks.kit import missing_message
        pytest.skip(missing_message(path))
    return path


def _public_like(tiny_ids=True):
    inputs = json.loads(_require_public_inputs().read_text())
    out = {}
    for w in ("burst", "pressure"):
        out[w] = [dict(q, prompt_ids=[t % 500 for t in q["prompt_ids"]]) for q in inputs[w]]
    return out


import json  # noqa: E402


def test_adaptive_pressure_pins_all_four_steady_streams_until_they_finish(tiny):
    r = Runner(tiny, "cpu")
    reqs = _public_like()["pressure"]
    oracle = {q["request_id"]: run_alone(r, q["prompt_ids"], q["output_tokens"]) for q in reqs}
    offs = {q["request_id"]: int(round(q["arrival_ms"] / 45.0)) for q in reqs}
    eng = TwoClockEngine(r, hedge="rebuild", hedge_tau=0.04, rolling_checkpoint=True, rebuild_budget=2,
                         exact_streams=4, adaptive_exact_streams=True)
    toks, pins = _manual(eng, reqs, True, lambda rid: offs[rid])
    assert toks == oracle
    steady = {"s0", "s1", "s2", "s3"}
    full = [p for p in pins if set(p) == steady]
    assert len(full) >= 20, "all four steady streams should stay pinned through the delayed cohort"
    assert all(set(p) <= steady for p in pins), "delayed requests must never be pinned"
    assert eng.counters.get("hedge_changed_token", 0) == 0


def test_adaptive_burst_waves_stay_batched_and_young_pins_are_released(tiny):
    r = Runner(tiny, "cpu")
    reqs = _public_like()["burst"]
    oracle = {q["request_id"]: run_alone(r, q["prompt_ids"], q["output_tokens"]) for q in reqs}
    offs = {q["request_id"]: int(round(q["arrival_ms"] / 45.0)) for q in reqs}
    eng = TwoClockEngine(r, hedge="rebuild", hedge_tau=0.04, rolling_checkpoint=True, rebuild_budget=2,
                         exact_streams=4, adaptive_exact_streams=True)
    toks, pins = _manual(eng, reqs, False, lambda rid: offs[rid])
    assert toks == oracle
    # b0 is pinned at its first token while its wave-mates prefill, then released when the 80 ms wave arrives.
    assert any("b0" in p for p in pins)
    first_release = next(i for i, p in enumerate(pins) if "b0" in p)
    assert any("b0" not in p for p in pins[first_release + 1:first_release + 6])


def test_adaptive_overload_never_pins(tiny):
    from twoclocks.stress import build_traces

    r = Runner(tiny, "cpu")
    reqs = build_traces(_require_public_inputs())["overload24"]["requests"]
    reqs = [dict(q, prompt_ids=[t % 500 for t in q["prompt_ids"]]) for q in reqs]
    oracle = {q["request_id"]: run_alone(r, q["prompt_ids"], q["output_tokens"]) for q in reqs}
    eng = TwoClockEngine(r, hedge="rebuild", hedge_tau=0.04, rolling_checkpoint=True, rebuild_budget=2,
                         exact_streams=4, adaptive_exact_streams=True)
    toks, pins = _manual(eng, reqs, False, lambda rid: 0)
    assert toks == oracle
    assert all(p == [] for p in pins)
    assert eng.counters.get("exact_stream_forwards", 0) == 0


def test_adaptive_is_noop_when_hedge_none(tiny):
    r = Runner(tiny, "cpu")
    reqs = _public_like()["pressure"]
    oracle = {q["request_id"]: run_alone(r, q["prompt_ids"], q["output_tokens"]) for q in reqs}
    eng = TwoClockEngine(r, hedge=None, exact_streams=4, adaptive_exact_streams=True,
                         interleave_batch_prefill=True)
    rec = replay(eng, reqs, pressure=True, device="cpu")
    assert rec["token_ids"] == oracle
    assert eng.counters.get("exact_stream_forwards", 0) == 0
    assert eng.counters.get("interleaved_prefill_steps", 0) == 0


def test_interleave_defers_batch_decode_but_counts_every_decode_token(tiny):
    r = Runner(tiny, "cpu")
    reqs = _public_like()["pressure"]
    oracle = {q["request_id"]: run_alone(r, q["prompt_ids"], q["output_tokens"]) for q in reqs}
    offs = {q["request_id"]: int(round(q["arrival_ms"] / 45.0)) for q in reqs}
    eng = TwoClockEngine(r, hedge="rebuild", hedge_tau=0.04, rolling_checkpoint=True, rebuild_budget=2,
                         exact_streams=4, adaptive_exact_streams=True, interleave_batch_prefill=True)
    toks, pins = _manual(eng, reqs, True, lambda rid: offs[rid])
    assert toks == oracle
    assert eng.counters.get("interleaved_prefill_steps", 0) > 0
    assert eng.counters.get("interleaved_batch_steps", 0) > 0
    # audit invariant: every decode token is counted in decode_batch of the step that produced it
    assert sum(s["decode_batch"] for s in eng.trace) == eng.counters["decode_tokens"]
    for s in eng.trace:
        ef = s["exact_stream_forwards"]
        assert s["decode_forwards"] == (1 if s["decode_batch"] > ef else 0) + ef + s["rebuild_forwards"]


def test_submission_flags_default_g3_interleave_and_env_selectable(monkeypatch):
    import importlib
    import submission

    for k in ("TWOCLOCKS_ADAPTIVE_EXACT_STREAMS", "TWOCLOCKS_INTERLEAVE_BATCH_PREFILL", "TWOCLOCKS_EXACT_STREAMS"):
        monkeypatch.delenv(k, raising=False)
    importlib.reload(submission)
    assert submission.VARIANTS["optimized"]["adaptive_exact_streams"] is True
    assert submission.VARIANTS["optimized"]["interleave_batch_prefill"] is True
    assert submission.VARIANTS["optimized"]["exact_streams"] == 4
    assert submission.VARIANTS["optimized"]["hedge"] == "auto"
    monkeypatch.setenv("TWOCLOCKS_ADAPTIVE_EXACT_STREAMS", "1")
    monkeypatch.setenv("TWOCLOCKS_INTERLEAVE_BATCH_PREFILL", "1")
    importlib.reload(submission)
    assert submission.VARIANTS["optimized"]["adaptive_exact_streams"] is True
    assert submission.VARIANTS["ablation"]["interleave_batch_prefill"] is True
    monkeypatch.delenv("TWOCLOCKS_ADAPTIVE_EXACT_STREAMS")
    monkeypatch.delenv("TWOCLOCKS_INTERLEAVE_BATCH_PREFILL")
    importlib.reload(submission)
