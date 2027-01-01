"""Fast CPU tests for the Two Clocks engines (tiny random Qwen2 model, no downloads).

  python -m pytest -q tests/test_twoclocks.py
"""
import json
import random
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from twoclocks.engine import ReferenceEngine, TwoClockEngine  # noqa: E402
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


def test_decode_batch_of_one_is_bitwise_hf(tiny):
    r = Runner(tiny, "cpu")
    c1, c2 = r.new_cache(), r.new_cache()
    prompt = list(range(5, 205))
    for s in range(0, len(prompt), 128):
        r.prefill_chunk(c1, prompt[s:s + 128])
        r.prefill_chunk(c2, prompt[s:s + 128])
    x = torch.tensor([[7]])
    with torch.inference_mode():
        ref = tiny(input_ids=x, past_key_values=c1, use_cache=True).logits[0, -1]
    got = r.decode_batch_logits([c2], [7])[0]
    assert torch.equal(ref, got)
    for (k1, v1), (k2, v2) in zip(Runner.snapshot(c1), Runner.snapshot(c2)):
        assert torch.equal(k1, k2) and torch.equal(v1, v2)


def test_decode_batch_close_to_single(tiny):
    r = Runner(tiny, "cpu")
    caches, toks, refs = [], [], []
    for n in (3, 130, 257, 40):
        a, b = r.new_cache(), r.new_cache()
        p = [(i * 7 + n) % 500 for i in range(n)]
        for s in range(0, n, 128):
            r.prefill_chunk(a, p[s:s + 128])
            r.prefill_chunk(b, p[s:s + 128])
        with torch.inference_mode():
            refs.append(tiny(input_ids=torch.tensor([[n % 500]]), past_key_values=a, use_cache=True).logits[0, -1])
        caches.append(b)
        toks.append(n % 500)
    got = r.decode_batch_logits(caches, toks)
    for i, ref in enumerate(refs):
        assert torch.allclose(ref, got[i], atol=1e-4, rtol=1e-4)


def _workload(seed=1):
    rnd = random.Random(seed)
    base = [rnd.randrange(500) for _ in range(700)]
    reqs = []
    lens = [1, 5, 128, 129, 256, 300, 700, 128, 256, 255, 700, 64]
    for i, n in enumerate(lens):
        prompt = base[:n] if i % 3 else [rnd.randrange(500) for _ in range(n)]
        reqs.append(dict(request_id=f"r{i}", arrival_ms=rnd.choice([0, 0, 5, 20]), prompt_ids=prompt,
                         output_tokens=rnd.choice([1, 2, 9, 12])))
    return reqs


@pytest.mark.parametrize("kind", ["reference", "ablation", "optimized"])
def test_engines_match_oracle_on_mixed_workload(tiny, kind):
    """More than 8 requests, irregular arrivals, non-aligned prompts, repeated/shared prefixes, budget 1."""
    r = Runner(tiny, "cpu")
    reqs = _workload()
    oracle = {q["request_id"]: run_alone(r, q["prompt_ids"], q["output_tokens"]) for q in reqs}
    if kind == "reference":
        eng = ReferenceEngine(r)
    else:
        eng = TwoClockEngine(r, batched_decode=(kind == "optimized"))
    rec = replay(eng, reqs, pressure=False, device="cpu")
    assert rec["token_ids"] == oracle
    if kind != "reference":
        assert eng.counters["prefix_hit_tokens"] > 0
        assert eng.counters["full_prompt_hits"] > 0
    if kind == "optimized":
        assert eng.counters["decode_forwards"] < eng.counters["decode_tokens"]


def test_pressure_trigger_and_active_limit(tiny):
    r = Runner(tiny, "cpu")
    reqs = [dict(request_id=f"s{i}", arrival_ms=0, prompt_ids=[i + 1] * 20, output_tokens=12, steady=True)
            for i in range(4)]
    reqs += [dict(request_id=f"p{i}", arrival_ms=[0, 0, 3, 3, 9, 9, 15, 15][i], prompt_ids=[i + 9] * 300,
                  output_tokens=4) for i in range(8)]
    eng = TwoClockEngine(r)
    active_max = []
    orig = eng.step

    def step(arr, emit):
        orig(arr, emit)
        active_max.append(len(eng.active))

    eng.step = step
    rec = replay(eng, reqs, pressure=True, device="cpu")
    trig = rec["_meta"]["trigger_ms"]
    fourth = min(rec["commit_ms"][f"s{i}"][3] for i in range(4))
    assert trig == fourth
    assert rec["scheduled_arrival_ms"]["p4"] == pytest.approx(trig + 9)
    assert max(active_max) <= 8
    assert all(len(rec["token_ids"][q["request_id"]]) == q["output_tokens"] for q in reqs)


class CanaryRunner:
    """Feeds the synthetic logits from adapter-canary.json: row i = logits after i committed tokens."""

    def __init__(self, rows):
        self.rows = [torch.tensor(r, dtype=torch.float32) for r in rows]
        self.n = 0

    def new_cache(self):
        return SimpleNamespace()

    def prefill_chunk(self, cache, ids):
        return self.rows[0].argmax()

    def decode_one(self, cache, token):
        self.n += 1
        return int(self.rows[self.n].argmax())

    def decode_batch(self, caches, tokens):
        return [self.decode_one(c, t) for c, t in zip(caches, tokens)]


@pytest.mark.parametrize("kind", ["reference", "optimized"])
def test_adapter_canary(kind):
    path = ROOT / "data" / "adapter-canary.json"
    if not path.is_file():
        from twoclocks.kit import missing_message
        pytest.skip(missing_message(path))
    can = json.loads(path.read_text())
    runner = CanaryRunner(can["next_token_logits"])
    eng = ReferenceEngine(runner) if kind == "reference" else TwoClockEngine(runner, prefix_cache=False)
    rec = replay(eng, [can["request"]], pressure=False, device="cpu")
    # tie between 2 and 6 -> lowest id; EOS (0) does not end the request
    assert rec["token_ids"]["adapter-canary"] == can["expected_token_ids"]


def test_decode_lean_is_bitwise_hf_and_batch(tiny):
    r = Runner(tiny, "cpu")
    assert r.can_batch
    prompts = [list(range(5, 205)), [3] * 7, [(i * 13) % 500 for i in range(300)], [1]]
    def fresh():
        cs = []
        for p in prompts:
            c = r.new_cache()
            for s in range(0, len(p), 128):
                r.prefill_chunk(c, p[s:s + 128])
            cs.append(c)
        return cs
    toks = [7, 8, 9, 10]
    # B = 1: lean == stock HF forward, logits and cache
    a, b = fresh(), fresh()
    with torch.inference_mode():
        ref = tiny(input_ids=torch.tensor([[7]]), past_key_values=a[0], use_cache=True).logits[0, -1]
    got = r.decode_lean_logits([b[0]], [7])[0]
    assert torch.equal(ref, got)
    for (k1, v1), (k2, v2) in zip(Runner.snapshot(a[0]), Runner.snapshot(b[0])):
        assert torch.equal(k1, k2) and torch.equal(v1, v2)
    # B > 1: lean == decode_batch_logits, over several steps
    a, b = fresh(), fresh()
    for _ in range(3):
        la = r.decode_batch_logits(a, toks)
        lb = r.decode_lean_logits(b, toks)
        assert torch.equal(la, lb)
        toks = [int(t) for t in la.argmax(-1)]


def test_engine_falls_back_without_sdpa(tiny):
    r = Runner(tiny, "cpu")
    r.can_batch = False  # e.g. a judge model loaded with eager attention
    reqs = _workload(3)
    oracle = {q["request_id"]: run_alone(r, q["prompt_ids"], q["output_tokens"]) for q in reqs}
    eng = TwoClockEngine(r)
    rec = replay(eng, reqs, pressure=False, device="cpu")
    assert rec["token_ids"] == oracle
    assert eng.counters["decode_forwards"] == eng.counters["decode_tokens"]


class EosRunner(CanaryRunner):
    """Always predicts EOS (id 0): the engine must still emit the full budget."""

    def __init__(self):
        super().__init__([[1, 0]])

    def prefill_chunk(self, cache, ids):
        return torch.tensor(0)

    def decode_one(self, cache, token):
        return 0

    can_batch = True

    def decode_lean(self, caches, tokens):
        return [0] * len(caches)


@pytest.mark.parametrize("kind", ["reference", "optimized", "ablation"])
def test_eos_never_ends_a_request(kind):
    r = EosRunner()
    reqs = [dict(request_id=f"e{i}", arrival_ms=0, prompt_ids=[5] * (i * 50 + 1), output_tokens=b)
            for i, b in enumerate([1, 64, 13, 2, 40, 64, 7, 9, 33, 64])]
    eng = ReferenceEngine(r) if kind == "reference" else TwoClockEngine(r, batched_decode=(kind == "optimized"),
                                                                       prefix_cache=False)
    rec = replay(eng, reqs, pressure=False, device="cpu")
    assert all(rec["token_ids"][q["request_id"]] == [0] * q["output_tokens"] for q in reqs)


@pytest.mark.parametrize("flags", [dict(lean_decode=False), dict(lean_decode=True), dict(overlap_prefill=True)])
def test_engine_flags_stay_exact(tiny, flags):
    """overlap_prefill is CUDA-only; on CPU it must be a no-op, not a behaviour change."""
    r = Runner(tiny, "cpu")
    reqs = _workload(5)
    oracle = {q["request_id"]: run_alone(r, q["prompt_ids"], q["output_tokens"]) for q in reqs}
    rec = replay(TwoClockEngine(r, **flags), reqs, pressure=False, device="cpu")
    assert rec["token_ids"] == oracle


def test_fuzz_many_small_traces(tiny):
    """Random valid traces: lengths 1-300, budgets 1-20, up to 20 requests, irregular arrivals, shared prefixes."""
    r = Runner(tiny, "cpu")
    rnd = random.Random(7)
    for t in range(12):
        base = [rnd.randrange(500) for _ in range(300)]
        reqs = []
        for i in range(rnd.randint(1, 20)):
            n = rnd.randint(1, 300)
            p = base[:n] if rnd.random() < 0.5 else [rnd.randrange(500) for _ in range(n)]
            if rnd.random() < 0.2 and n > 1:
                p = p[:-1] + [(p[-1] + 1) % 500]
            reqs.append(dict(request_id=f"t{t}r{i}", arrival_ms=rnd.choice([0, 0, 1, 2, 7]), prompt_ids=p,
                             output_tokens=rnd.randint(1, 20)))
        oracle = {q["request_id"]: run_alone(r, q["prompt_ids"], q["output_tokens"]) for q in reqs}
        for eng in (TwoClockEngine(r), TwoClockEngine(r, batched_decode=False), ReferenceEngine(r)):
            assert replay(eng, reqs, pressure=False, device="cpu")["token_ids"] == oracle


@pytest.mark.parametrize("mode", ["rebuild", "recompute"])
def test_hedge_paths_exact_when_always_triggered(tiny, mode):
    """hedge_tau=inf forces the near-tie path on every drifted token: exercises rebuild/recompute bookkeeping."""
    r = Runner(tiny, "cpu")
    reqs = _workload(9)
    oracle = {q["request_id"]: run_alone(r, q["prompt_ids"], q["output_tokens"]) for q in reqs}
    eng = TwoClockEngine(r, hedge=mode, hedge_tau=float("inf"))
    rec = replay(eng, reqs, pressure=False, device="cpu")
    assert rec["token_ids"] == oracle
    assert eng.counters["hedge_events"] > 0
    assert eng.counters.get("hedge_late_mismatch", 0) == 0


def test_auto_hedge_calibration(tiny):
    r = Runner(tiny, "cpu")
    eng = TwoClockEngine(r, hedge="auto")
    assert eng.counters["batch_bitwise"] in (0, 1)
    assert (eng.hedge is None) == bool(eng.counters["batch_bitwise"])
    reqs = _workload(11)
    oracle = {q["request_id"]: run_alone(r, q["prompt_ids"], q["output_tokens"]) for q in reqs}
    assert replay(eng, reqs, pressure=False, device="cpu")["token_ids"] == oracle
