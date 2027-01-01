"""Host-ready callback timing (problem-statement.md:46: emit "as soon as a committed token is host-ready").

Adapted from the earlier callback fix (5fcb86f) to the hardened engine, whose _decode
dispatches to lean, stock-HF and hedged paths. Model-free: a fake runner records the order of forwards and emits.

  python -m pytest -q tests/test_stream_callbacks.py
"""
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from twoclocks.engine import ReferenceEngine, TwoClockEngine  # noqa: E402


class Token:
    def __init__(self, v):
        self.v = v

    def item(self):
        return self.v


class Cache(dict):
    """dict with attribute access, so engine code that reads cache.layers works on the fake."""
    __getattr__ = dict.__getitem__
    __setattr__ = dict.__setitem__


class FakeRunner:
    """Records 'fwd <kind> <rids>' events. can_batch is configurable to reach the stock-HF fallback."""

    def __init__(self, events, can_batch=True):
        self.events = events
        self.can_batch = can_batch
        self.device = "cpu"

    def new_cache(self):
        return Cache(rid=None, layers=[])

    def prefill_chunk(self, cache, ids):
        cache["rid"] = str(ids[0])
        self.events.append("prefill")
        return Token(7)

    def decode_one(self, cache, token):
        self.events.append("fwd one " + cache["rid"])
        return 9

    def decode_lean(self, caches, tokens):
        self.events.append("fwd lean " + ",".join(c["rid"] for c in caches))
        return [9] * len(caches)

    def decode_batch(self, caches, tokens):
        self.events.append("fwd batch " + ",".join(c["rid"] for c in caches))
        return [9] * len(caches)


def run_decode_step(engine, events, n=3):
    """Prefill n one-token prompts (first token each), then one decode step. Returns that step's events."""
    emit = lambda rid, tok: events.append("emit " + rid)
    requests = [dict(request_id=str(i), prompt_ids=[i], output_tokens=12, arrival_ms=0.) for i in range(n)]
    engine.step(requests, emit)
    for _ in range(n):  # one prefill chunk per step: get every request past its first token
        engine.step([], emit)
    events.clear()
    engine.step([], emit)
    return list(events)


def per_request(kind, n=3):
    out = []
    for i in range(n):
        out += [f"fwd {kind} {i}", f"emit {i}"]
    return out


def test_ablation_lean_commits_each_host_ready_token_immediately():
    events = []
    eng = TwoClockEngine(FakeRunner(events), batched_decode=False, prefix_cache=False, lean_decode=True)
    assert run_decode_step(eng, events) == per_request("lean")


def test_ablation_stock_hf_commits_each_host_ready_token_immediately():
    events = []
    eng = TwoClockEngine(FakeRunner(events), batched_decode=False, prefix_cache=False, lean_decode=False)
    assert run_decode_step(eng, events) == per_request("one")


def test_fallback_without_batching_commits_each_token_immediately():
    events = []
    eng = TwoClockEngine(FakeRunner(events, can_batch=False), batched_decode=True, prefix_cache=False)
    assert run_decode_step(eng, events) == per_request("one")


def test_reference_commits_each_token_immediately():
    events = []
    assert run_decode_step(ReferenceEngine(FakeRunner(events)), events) == per_request("one")


@pytest.mark.parametrize("lean", [True, False])
def test_batched_decode_commits_after_its_single_forward(lean):
    events = []
    eng = TwoClockEngine(FakeRunner(events), batched_decode=True, prefix_cache=False, lean_decode=lean)
    got = run_decode_step(eng, events)
    assert got[-3:] == ["emit 0", "emit 1", "emit 2"]
    assert sum(e.startswith("fwd") for e in got) == 1


class _Layer:
    def __init__(self):
        import torch
        self.keys = torch.zeros(1, 1, 2, 4)
        self.values = torch.zeros(1, 1, 2, 4)


class HedgeRunner(FakeRunner):
    """Batched logits with a near-tie (margin 0) for request 0 only, so only request 0 is re-derived."""

    def __init__(self, events):
        super().__init__(events)
        self.device = "cpu"

    def new_cache(self):
        return Cache(rid=None, layers=[_Layer()])

    def decode_lean_logits(self, caches, tokens):
        import torch
        rids = [c["rid"] for c in caches]
        self.events.append("fwd logits " + ",".join(rids))
        rows = []
        for rid in rids:
            row = torch.zeros(16)
            row[9] = 5.0
            row[3] = 5.0 if rid == "0" else 1.0  # request 0: tie -> margin 0 -> hedge
            rows.append(row)
        return torch.stack(rows)

    def snapshot(self, cache):
        return [(lay.keys, lay.values) for lay in cache["layers"]] + [cache["rid"]]

    def cache_from_snapshot(self, snap):
        c = self.new_cache()
        c["rid"] = snap[-1]
        return c

    def decode_lean(self, caches, tokens):
        self.events.append("fwd lean " + ",".join(str(c["rid"]) for c in caches))
        return [9] * len(caches)


@pytest.mark.parametrize("mode", ["rebuild", "recompute"])
def test_hedged_decode_commits_ready_tokens_before_rebuilds(mode):
    pytest.importorskip("torch")
    events = []
    eng = TwoClockEngine(HedgeRunner(events), batched_decode=True, prefix_cache=False, hedge=mode, hedge_tau=0.04)
    got = run_decode_step(eng, events)
    # requests 1 and 2 are final after the batched forward: emitted before request 0's re-derivation
    assert got[:3] == ["fwd logits 0,1,2", "emit 1", "emit 2"], got
    assert got[-1] == "emit 0" and all(e.startswith("fwd lean 0") for e in got[3:-1]) and len(got) > 4, got
    assert eng.counters["hedge_events"] > 0
