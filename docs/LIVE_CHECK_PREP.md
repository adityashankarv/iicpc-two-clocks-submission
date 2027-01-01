# Live technical check: study notes (not report prose), refreshed 26 Dec 2026 for G3_interleave

The live check (10 pts, evaluation.md) has two parts:
1. **Fresh run (5 pts).** Judges run a fixed mini-trace through the optimized adapter: 4 short burst requests,
   then 4 steady streams followed by 2 long prompts. Show that both outputs are exact and show the timestamp records.
2. **Code walkthrough (5 pts).** Point at one inference decision in the code (2.5), then explain one timestamp or
   counter that shows its effect (2.5).

Line numbers below are for branch `hardening-2026-12-17` at `71dae92` (engine identical to the submitted `a8a6a23`).
Re-check with `grep -n` if code moves.

Submitted default is **G3_interleave**. Final T4 reproduce of submitted commit a8a6a23 (26 Dec 2026, README command):
Burst 8266 -> 3645 ms (2.27x, 20.00/20), Pressure gap 386 -> 237 ms (1.63x, 16.32/20), total 36.32/40 practice,
exact 1.000, strict audit rc 0. See `results/practice_summary.md` and `results/practice_counters.json`.
Numbers marked cbd4308 are the 12 Dec run and are historical.

## The decision to present: batched decode, with exact streams and the near-tie guard

**Q: Where is the decision made?**
- The variant switch is `submission.py:70` `VARIANTS`. `optimized` sets `batched_decode=True`; `ablation` is the same
  G3_interleave config with only `batched_decode=False` (`submission.py:71-72`).
- Each step, `step` collects decoding requests that are not mid-rebuild (`engine.py:515`).
- With the guard active and `exact_streams > 0`, `_split_decode` (`engine.py:289`) splits those requests into
  exact streams and batched streams. `_decode` (`engine.py:299`) then sends that split to `_decode_hybrid`
  (`engine.py:331`) when any exact stream is present, otherwise to `_decode_hedged` (`engine.py:368`).
- Exact streams run one request per lean forward (`engine.py:342`). Batched streams share one lean forward, then
  re-derive a token whose top-2 margin is too small (`engine.py:373`, `engine.py:387`).
- The ablation (`batched_decode=False`) loops one request per forward (`engine.py:322-325`).

**Q: How is a batched forward built without padding or masks?**
- `runner.py:162-201` `decode_lean_logits`. Embedding, RMSNorms, Q/K/V, O, MLP and LM head run on a (B, 1, hidden)
  tensor: each weight matrix is read once per step.
- Attention is per request (`runner.py:186-193`): the new K/V is appended to that request's own cache with torch.cat,
  then SDPA runs with HF's 1-token arguments (no mask, enable_gqa=True, is_causal=False).
- Positions are per request: each cache's own length (`runner.py:166`).
- Lean decode skips Python wrappers but uses the same tensor ops; tests check it is bitwise equal to HF (B=1) and
  decode_batch (B>1) on CPU.

**Q: Which counter or timestamp shows the effect?**
- `decode_forwards` vs `decode_tokens` (`results/practice_counters.json`, final T4 reproduce). Burst: 276 decode
  tokens took 276 forwards in baseline and ablation, and 111 in optimized. That 111 includes guard rebuilds
  (7 hedge events, 52 extra forwards) and 1 exact-stream forward. Pressure: 308 tokens took 308 forwards in
  baseline and ablation, and 240 in optimized, of which 188 were exact-stream forwards and 0 were hedge rebuilds.
- The older cbd4308 counters (Burst optimized 56, Pressure optimized 62, in
  `docs/report_materials_t4/tables/counters.csv`) are historical. They are not the submitted config.
- Pressure also records `interleaved_prefill_steps` 21 and `interleaved_batch_steps` 20 on the final run.
- Timestamps: `results/practice.json` -> `workloads.pressure.<variant>.trials[i].commit_ms["s0"]`; the largest
  consecutive difference is that stream's worst gap. Final T4 medians: baseline 386 ms, ablation 281 ms,
  optimized 237 ms.

**Q: How does the ablation compare with the baseline on Pressure now?**
- On the final T4 reproduce, the ablation Pressure gap median is 281 ms, better than the baseline 386 ms, and
  optimized is 237 ms. The cbd4308 result, where ablation (399 ms) was worse than baseline (314 ms), is historical:
  that ablation committed tokens only after all per-request decodes. The current ablation emits each token right
  after its own forward (`engine.py:322-325`).

**Q: When is each token emitted?**
- Rule: emit "as soon as a committed token is host-ready" (problem-statement.md:46).
- Batched forward: tokens whose margin is safe are committed before any later rebuild (`engine.py:392`).
- A re-derived token is committed after its own re-derivation (`engine.py:425`), or when a chunked rebuild finishes.
- Exact-stream tokens are committed right after their own B=1 forward (`engine.py:344`).
- Per-request loops (lean ablation, stock-HF fallback): commit right after each forward (`engine.py:322-328`).
- Tests: `tests/test_stream_callbacks.py`.

**Q: How do you guarantee exact output?**
- Prefill is never batched: each 128-token chunk is the stock HF forward on one request (`runner.py:100-107`),
  same boundaries as the oracle.
- argmax returns the lowest index on ties (`runner.py:14`; test_adapter_canary checks the tie).
- EOS is never special-cased; each request emits exactly output_tokens (`submission.py:80`).
- Batched decode is not guaranteed bitwise equal to one-request decode. On the final T4 run, optimized recorded
  `batch_bitwise` 0, so the guard was on. Ablation recorded `batch_bitwise` 1 because batched decode is off.
- Guard (`hedge="auto"`): `runner.py:49-76` `batch_is_bitwise()` runs once per process. If bitwise, the guard is off
  (`engine.py:190-194`). Otherwise `_decode_hedged` re-derives tokens whose top-2 margin is
  <= max(0.04, 4 ulp), replaying from the latest exact checkpoint when rolling checkpoints are on
  (`engine.py:363-366`).
- G3_interleave also pins some requests to the exact B=1 path, so those requests keep exact K/V and do not need a
  rebuild (`engine.py:331-348`). On the final Pressure run, optimized had 188 exact-stream forwards and 0 hedge
  extra forwards.
- Final T4 reproduce: exact 1.000 on all 18 practice trials, and the earlier stress run was 10/10 exact.
  Hidden-trace exactness is not measurable by participants.

**Q: Why keep 128-token chunks?**
- Smaller chunks shorten the worst gap but change the oracle's chunk boundaries, so prefill numerics differ and
  chunk-aligned prefix reuse would no longer be exact.

**Q: What is the prefix cache and why is it exact?**
- `engine.py:233` `_remember` stores a K/V snapshot at every chunk boundary, keyed by the exact token prefix.
- `engine.py:215` `_lookup` checks only the new request's own boundaries (full length, then multiples of 128).
  Reused K/V and first-token argmax are what the oracle computes. A fully cached prompt commits its first token
  at admission (`engine.py:228-230`).
- Final T4 Burst, optimized: 1024 prefix-hit tokens, 4 full-prompt hits; prefill chunks 30 -> 22.
- Cache is fresh per make_engine call; reuse only within one replay.

**Q: Does anything depend on request IDs, future arrivals or the steady label?**
- No. The engine only sees prompt_ids, output_tokens and arrival order (`engine.py:116-118`). The steady flag is
  read only by the practice driver (`practice.py:60-65`). The adaptive pin uses admission, queue and progress
  state, not trace IDs or workload names.

**Q: How many commits per request per step?**
- A full-prompt hit commits its first token at admission, then it may decode in a later step. The limit is 8.
  `practice.py:87-89` raises CallbackViolation above 8.

**Q: What is different in the submitted default versus the old guard-on run?**
- G3_interleave adds a rolling exact checkpoint, chunked rebuilds (budget 2), deferred prefill on rebuild steps,
  adaptive exact streams, and interleaved prefill. See `submission.py:54-67`.
- Overlapped prefill stays off.

## Mini-trace dry run (before the call)
    python -m pytest -q tests                                   # full suite
    python -m twoclocks.practice --device cpu --trials 1 --variants optimized --workloads burst --out /tmp/mini.json
Open /tmp/mini.json -> workloads.burst.optimized.trials[0].commit_ms and compute one TTFT by hand:
commit_ms[rid][0] - scheduled_arrival_ms[rid].

## Say honestly if asked
- Code written with an AI coding agent (Grok Bot) under my direction; disclosed as the kit requires.
- Final T4 practice and the stored stress run were exact for G3_interleave. Hidden-trace exactness is not
  measurable by participants.
