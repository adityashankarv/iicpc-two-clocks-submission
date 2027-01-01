"""Engines that implement the `step(arrivals, emit)` contract.

* `ReferenceEngine` is the target-only baseline from the problem statement. It admits FIFO up to
  max_active. Each step it decodes one token per decoding request in admission order, one request per
  forward, then runs one 128-token prefill chunk for the oldest request still in prefill.
* `TwoClockEngine` uses the same step shape and the same 128-token chunk boundaries, so the numerics
  match the oracle. It adds two switchable mechanisms:
    - `batched_decode`: every decoding request advances in ONE forward (`Runner.decode_batch`), instead
      of one forward per request. The step time, and so every stream's inter-token gap, stops growing
      with the number of active streams. This is the identified mechanism the ablation turns off.
    - `prefix_cache`: KV snapshots at each chunk boundary of prompts already seen in this replay,
      keyed by the exact token prefix. A new request whose prompt starts with a cached chunk-aligned
      prefix skips those chunks. If the whole prompt is cached, its first token commits at admission.
      Reuse happens only at the oracle's own chunk boundaries, so cached K/V and logits are bitwise
      what the oracle computes.

Guard v2 options (all default to the `hardening-2026-12-17` behavior when unset):
    - `rolling_checkpoint`: refresh `exact_snap` whenever `r.exact_kv` is True (first commit, B=1
      decode, or rebuild completion), so subsequent rebuilds replay only tokens since the last exact
      checkpoint rather than from token 0. Provably equivalent to full rebuild.
    - `rebuild_budget`: when > 0, cap rebuild replay forwards per step (shortest-remaining-first) so
      long rebuilds interleave with decode steps of other active streams instead of stalling them.
      Provably equivalent to synchronous rebuild; `emit` still fires only when the rebuilt token is
      host-ready.
    - `defer_prefill_on_rebuild`: when True, skip the prefill chunk in a step that ran rebuild
      forwards while decoding streams are active, bounding step time on Pressure workloads.
    - `exact_streams`: when > 0 and the near-tie guard is active (non-bitwise device), run the oldest
      `exact_streams` decoding requests on the exact B=1 lean path (provably bitwise identical to the
      oracle, zero drift, zero rebuilds) while batching any remaining decoding requests behind the
      rebuild guard.
    - `adaptive_exact_streams`: when True with `exact_streams > 0`, pin a decoding request to the exact B=1
      path only if it was admitted as part of a small cohort (admission queue empty and at most
      `exact_streams` active right after admission) and, at its first commit or a later step start, the queue
      is empty and at most `exact_streams` requests are active. When work is waiting for a first token and
      more than `exact_streams` requests are active or queued, pins are released back to the batched guarded
      path unless some pinned request has already emitted 4 tokens (Pressure releases its delayed cohort
      only when a steady stream commits its 4th token). Bursts therefore stay batched; Pressure steady
      streams stay exact.
    - `interleave_batch_prefill`: when True and exact streams, batched decoders, and prefill are
      all active in the same step, alternate prefill-only and batch-decode-only turns alongside the
      exact streams so steady-stream step latency stays bounded.

Both keep counters (`self.counters`) and a per-step trace (`self.trace`) for the report.
"""
from __future__ import annotations

import math
import time
from collections import deque
from dataclasses import dataclass, field
from typing import Callable

from . import CHUNK

# adaptive_exact_streams: a pin that has emitted at least this many tokens is kept when new prefill work arrives.
ADAPTIVE_ESTABLISHED_TOKENS = 4


@dataclass
class Req:
    rid: str
    prompt: list[int]
    budget: int
    arrival_ms: float
    cache: object = None
    prefilled: int = 0  # prompt tokens already in the KV cache
    emitted: int = 0
    last: int | None = None  # last committed token (fed to the next decode)
    tokens: list = field(default_factory=list)  # committed tokens, in order
    prompt_snap: object = None  # exact K/V right after the prompt (taken at the first commit)
    exact_snap: object = None  # latest exact K/V snapshot (holds prompt + tokens[:exact_emitted])
    exact_emitted: int = 0  # number of generated tokens already in exact_snap
    exact_kv: bool = True  # False once a batched (B>1) decode wrote this request's K/V
    rebuild_cache: object = None  # in-progress exact replay cache when rebuild_budget > 0
    rebuild_idx: int = 0  # next index in self.tokens to feed into rebuild_cache
    rebuild_orig_tok: int | None = None  # batched argmax that triggered this rebuild
    exact_pinned: bool = False  # adaptive_exact_streams: pinned to exact B=1 lean decode
    admitted_small_cohort: bool = False  # admitted while queue empty and active <= exact_streams

    @property
    def decoding(self) -> bool:
        return self.emitted > 0 and self.emitted < self.budget

    @property
    def rebuilding(self) -> bool:
        return self.rebuild_cache is not None

    @property
    def done(self) -> bool:
        return self.emitted >= self.budget


class _Base:
    def __init__(self, runner, max_active: int = 8, chunk: int = CHUNK):
        self.runner = runner
        self.max_active = max_active
        self.chunk = chunk
        self.queue: deque[Req] = deque()
        self.active: list[Req] = []  # admission order
        self.counters = dict(steps=0, decode_forwards=0, decode_tokens=0, prefill_chunks=0,
                             prefill_tokens=0, prefix_hit_tokens=0, full_prompt_hits=0)
        self.trace: list[dict] = []
        self._emit: Callable[[str, int], None] | None = None

    # ---- shared helpers ------------------------------------------------------------------------
    def _commit(self, r: Req, tok: int) -> None:
        if r.emitted == 0 and r.cache is not None and hasattr(self.runner, "snapshot"):
            r.prompt_snap = self.runner.snapshot(r.cache)  # cache holds exactly the prompt here
            r.exact_snap = r.prompt_snap
            r.exact_emitted = 0
        r.last = tok
        r.tokens.append(tok)
        r.emitted += 1
        self._emit(r.rid, tok)

    def _intake(self, arrivals) -> None:
        for a in arrivals:
            self.queue.append(Req(a["request_id"], list(a["prompt_ids"]), int(a["output_tokens"]),
                                  float(a["arrival_ms"])))

    def _admit(self) -> list[Req]:
        new = []
        while self.queue and len(self.active) < self.max_active:
            r = self.queue.popleft()
            r.cache = self.runner.new_cache()
            self.active.append(r)
            new.append(r)
        return new

    def _retire(self) -> None:
        for r in self.active:
            if r.done:
                r.cache = None
                r.prompt_snap = None
                r.exact_snap = None
                r.rebuild_cache = None
        self.active = [r for r in self.active if not r.done]

    def _prefill_one_chunk(self, r: Req):
        end = min(r.prefilled + self.chunk, len(r.prompt))
        ids = r.prompt[r.prefilled:end]
        tok = self.runner.prefill_chunk(r.cache, ids)
        r.prefilled = end
        self.counters["prefill_chunks"] += 1
        self.counters["prefill_tokens"] += len(ids)
        return tok, end

    def pending(self) -> bool:
        return bool(self.queue or self.active)


class ReferenceEngine(_Base):
    """Target-only baseline exactly as specified in the participant brief."""

    def step(self, arrivals, emit) -> None:
        self._emit = emit
        t0 = time.perf_counter()
        self._intake(arrivals)
        self._admit()
        n_dec = 0
        for r in list(self.active):
            if r.decoding:
                self._commit(r, self.runner.decode_one(r.cache, r.last))
                self.counters["decode_forwards"] += 1
                self.counters["decode_tokens"] += 1
                n_dec += 1
        chunk_rid = None
        for r in self.active:
            if r.emitted == 0:
                tok, end = self._prefill_one_chunk(r)
                chunk_rid = r.rid
                if end == len(r.prompt):
                    self._commit(r, int(tok.item()))
                break
        self._retire()
        self.counters["steps"] += 1
        self.trace.append(dict(t=t0, dur_ms=(time.perf_counter() - t0) * 1e3, decode_batch=n_dec,
                               decode_forwards=n_dec, chunk_rid=chunk_rid))


class TwoClockEngine(_Base):
    def __init__(self, runner, max_active: int = 8, chunk: int = CHUNK, *, batched_decode: bool = True,
                 prefix_cache: bool = True, prefill_chunks_per_step: int = 1, lean_decode: bool = True,
                 overlap_prefill: bool = False, hedge: str | None = None, hedge_tau: float = 0.04,
                 rolling_checkpoint: bool = False, rebuild_budget: int = 0,
                 defer_prefill_on_rebuild: bool = False, exact_streams: int = 0,
                 adaptive_exact_streams: bool = False, interleave_batch_prefill: bool = False):
        super().__init__(runner, max_active, chunk)
        # hedge="auto": guard only if batched decode is not bitwise equal to one-request decode on this device
        if hedge == "auto":
            bitwise = runner.batch_is_bitwise() if (batched_decode and getattr(runner, "can_batch", False)) else True
            self.counters["batch_bitwise"] = int(bitwise)
            hedge = None if bitwise else "rebuild"
        self.hedge = hedge
        self.hedge_tau = hedge_tau
        self.rolling_checkpoint = bool(rolling_checkpoint)
        self.rebuild_budget = int(rebuild_budget)
        self.defer_prefill_on_rebuild = bool(defer_prefill_on_rebuild)
        self.exact_streams = int(exact_streams)
        self.adaptive_exact_streams = bool(adaptive_exact_streams)
        self.interleave_batch_prefill = bool(interleave_batch_prefill)
        self._interleave_prefill_turn = False
        self.lean_decode = lean_decode
        self.overlap_prefill = overlap_prefill
        self._side = None
        self.batched_decode = batched_decode
        self.prefix_cache = prefix_cache
        self.prefill_chunks_per_step = prefill_chunks_per_step
        # tuple(prefix tokens) -> (holder, length, greedy next token after that prefix as 0-d tensor).
        # holder["snap"] is the owner's latest boundary snapshot; slicing it to `length` gives the
        # same K/V values the owner had at that boundary (positions before it never change).
        self._prefixes: dict[tuple, tuple] = {}

    # ---- prefix cache --------------------------------------------------------------------------
    def _lookup(self, r: Req) -> None:
        """Seed r.cache from the longest cached prefix that falls on one of r's own chunk boundaries."""
        n = len(r.prompt)
        cands = [n] + list(range((n - 1) // self.chunk * self.chunk, 0, -self.chunk))
        for length in cands:
            hit = self._prefixes.get(tuple(r.prompt[:length]))
            if hit is None:
                continue
            holder, _, tok = hit
            snap = [(k[..., :length, :], v[..., :length, :]) for k, v in holder["snap"]]
            r.cache = self.runner.cache_from_snapshot(snap)
            r.prefilled = length
            self.counters["prefix_hit_tokens"] += length
            if length == n:
                self.counters["full_prompt_hits"] += 1
                self._commit(r, int(tok.item()))
            return

    def _remember(self, r: Req, end: int, tok) -> None:
        holder = r.__dict__.setdefault("_holder", {})
        holder["snap"] = self.runner.snapshot(r.cache)
        key = tuple(r.prompt[:end])
        if key not in self._prefixes:
            self._prefixes[key] = (holder, end, tok)

    def _commit(self, r: Req, tok: int) -> None:
        first_commit = (r.emitted == 0)
        super()._commit(r, tok)
        # adaptive_exact_streams: a cohort member may commit its first token at the end of the step that
        # finishes its prefill, after which the delayed cohort can be released before the next step starts.
        # Decide its pin now, while the cohort is still alone.
        if (first_commit and self.adaptive_exact_streams and self.exact_streams > 0 and self.hedge
                and self.batched_decode and r.admitted_small_cohort and r.exact_kv and r.budget > 1
                and not self.queue and len(self.active) <= self.exact_streams):
            if sum(1 for x in self.active if x.exact_pinned and not x.done) < self.exact_streams:
                r.exact_pinned = True

    def _save_exact_checkpoint(self, r: Req) -> None:
        if self.rolling_checkpoint and r.exact_kv and hasattr(self.runner, "snapshot"):
            r.exact_snap = self.runner.snapshot(r.cache)
            r.exact_emitted = len(r.tokens)

    def _update_adaptive_pins(self) -> None:
        """adaptive_exact_streams: pin / unpin requests for the exact B=1 path.

        Pin: a decoding request that was admitted as part of a small cohort (admission queue empty and at most
        `exact_streams` active right after admission), still has exact K/V, and is decoding while the queue is
        empty and at most `exact_streams` requests are active. Pressure steady streams qualify (4 streams alone
        until the delayed cohort is released after their 4th token). A burst qualifies only while no later wave
        has been admitted.
        Unpin: when work is waiting for a first token (queued or still in prefill) and more than
        `exact_streams` requests are active or queued, pinned requests go back to the batched guarded path
        unless some pinned request has already emitted `ADAPTIVE_ESTABLISHED_TOKENS` tokens. Pressure releases
        its delayed cohort only when a steady stream commits its 4th token, so the steady pins are kept
        (including younger steady streams that started decoding later).
        """
        backlog = len(self.queue) + sum(1 for x in self.active if x.emitted == 0)
        established = any(x.exact_pinned and not x.done and x.emitted >= ADAPTIVE_ESTABLISHED_TOKENS
                          for x in self.active)
        if backlog and not established and len(self.active) + len(self.queue) > self.exact_streams:
            for r in self.active:
                if r.exact_pinned and r.emitted < ADAPTIVE_ESTABLISHED_TOKENS:
                    r.exact_pinned = False
        if self.queue or len(self.active) > self.exact_streams:
            return
        n_pinned = sum(1 for x in self.active if x.exact_pinned and not x.done)
        for r in self.active:
            if n_pinned >= self.exact_streams:
                break
            if (r.decoding and not r.rebuilding and not r.exact_pinned and r.admitted_small_cohort
                    and r.exact_kv and r.budget > 1):
                r.exact_pinned = True
                n_pinned += 1

    def _split_decode(self, dec: list[Req]) -> tuple[list[Req], list[Req]]:
        """Partition decoding requests into (exact_dec, batch_dec) when exact_streams > 0 and hedge is active."""
        if not self.adaptive_exact_streams:
            return dec[:self.exact_streams], dec[self.exact_streams:]
        exact_dec = [r for r in dec if r.exact_pinned][:self.exact_streams]
        exact_ids = {id(r) for r in exact_dec}
        batch_dec = [r for r in dec if id(r) not in exact_ids]
        return exact_dec, batch_dec

    # ---- decode ------------------------------------------------------------------------------
    def _decode(self, dec: list[Req], exact_dec: list[Req] | None = None,
                batch_dec: list[Req] | None = None) -> tuple[int, int, int, int]:
        """Advance every scheduled decoding request by one token and commit when host-ready.

        Returns (target_forwards, committed_tokens, rebuild_forwards_in_decode, exact_stream_forwards).
        """
        lean = self.lean_decode and getattr(self.runner, "can_batch", False)
        if self.batched_decode and lean:
            if self.hedge:
                if self.exact_streams > 0:
                    if exact_dec is None or batch_dec is None:
                        exact_dec, batch_dec = self._split_decode(dec)
                    if exact_dec:
                        return self._decode_hybrid(exact_dec, batch_dec)
                f, c, rf = self._decode_hedged(dec)
                return f, c, rf, 0
            for r, t in zip(dec, self.runner.decode_lean([r.cache for r in dec], [r.last for r in dec])):
                self._commit(r, t)
            return 1, len(dec), 0, 0
        if self.batched_decode and getattr(self.runner, "can_batch", False) and len(dec) > 1:
            for r, t in zip(dec, self.runner.decode_batch([r.cache for r in dec], [r.last for r in dec])):
                self._commit(r, t)  # T4-validated path
            return 1, len(dec), 0, 0
        if lean:  # ablation: same lean kernel path, one request per forward
            for r in dec:
                self._commit(r, self.runner.decode_lean([r.cache], [r.last])[0])
            return len(dec), len(dec), 0, 0
        # stock HF forward per request (also the fallback if the model is not on the SDPA path)
        for r in dec:
            self._commit(r, self.runner.decode_one(r.cache, r.last))
        return len(dec), len(dec), 0, 0

    def _decode_hybrid(self, exact_dec: list[Req], batch_dec: list[Req]) -> tuple[int, int, int, int]:
        """Run `exact_dec` requests on the exact B=1 lean path; batch `batch_dec` behind the guard.

        Requests that start in `exact_dec` keep `exact_kv=True` for their entire lifetime, so they
        are provably bitwise identical to the oracle and never trigger a rebuild stall. Any request that
        was previously batched (`exact_kv=False`) and promotes into `exact_dec` is still guarded via
        `_decode_hedged([r])` until a rebuild resets `exact_kv=True`.
        """
        fwd, committed, reb_fwd, exact_fwd = 0, 0, 0, 0
        for r in exact_dec:
            if r.exact_kv:
                tok = self.runner.decode_lean([r.cache], [r.last])[0]
                self._save_exact_checkpoint(r)
                self._commit(r, tok)
                fwd += 1
                exact_fwd += 1
                committed += 1
                self.counters["exact_stream_tokens"] = self.counters.get("exact_stream_tokens", 0) + 1
            else:
                f, c, rf = self._decode_hedged([r])
                fwd += f
                exact_fwd += 1
                committed += c
                reb_fwd += rf
        if batch_dec:
            f, c, rf = self._decode_hedged(batch_dec)
            fwd += f
            committed += c
            reb_fwd += rf
        return fwd, committed, reb_fwd, exact_fwd

    # ---- near-tie guard for batched decode -----------------------------------------------------
    def _rebuild_base(self, r: Req):
        if self.rolling_checkpoint and r.exact_snap is not None:
            return r.exact_snap, r.exact_emitted
        return r.prompt_snap, 0

    def _decode_hedged(self, dec: list[Req]) -> tuple[int, int, int]:
        """Batched decode, then re-derive any token whose top-2 logit margin is too small to trust."""
        import torch

        b = len(dec)
        logits = self.runner.decode_lean_logits([r.cache for r in dec], [r.last for r in dec])
        top = torch.topk(logits.float(), 2, dim=-1).values
        toks = [int(t) for t in logits.argmax(dim=-1).tolist()]
        top1 = top[:, 0].tolist()
        margins = (top[:, 0] - top[:, 1]).tolist()
        fwd = 1
        committed = 0
        reb_fwd = 0
        todo = []  # (i, r): tokens that still need an exact re-derivation before they can be committed
        for i, r in enumerate(dec):
            if b > 1:
                r.exact_kv = False
            if not r.exact_kv:  # else: one-request forward on exact K/V, already the oracle's computation
                ulp = 2.0 ** (math.floor(math.log2(max(abs(top1[i]), 1e-30))) - 10) if logits.dtype == torch.float16 else 0.0
                if margins[i] <= max(self.hedge_tau, 4 * ulp):
                    todo.append((i, r))
                    continue
            else:
                self._save_exact_checkpoint(r)
            self._commit(r, toks[i])  # final token, host-ready now: commit before any later rebuild
            committed += 1
        for i, r in todo:
            self.counters["hedge_events"] = self.counters.get("hedge_events", 0) + 1
            snap, start_idx = self._rebuild_base(r)
            if self.hedge == "rebuild" and snap is not None:
                if self.rebuild_budget > 0:
                    # Enqueue for chunked off-critical-path replay (advanced immediately in _advance_rebuilds).
                    r.rebuild_cache = self.runner.cache_from_snapshot(snap)
                    r.rebuild_idx = start_idx
                    r.rebuild_orig_tok = toks[i]
                    continue
                cache = self.runner.cache_from_snapshot(snap)
                for k in range(start_idx, len(r.tokens) - 1):
                    redo = self.runner.decode_lean([cache], [r.tokens[k]])[0]
                    if redo != r.tokens[k + 1]:
                        self.counters["hedge_late_mismatch"] = self.counters.get("hedge_late_mismatch", 0) + 1
                new = self.runner.decode_lean([cache], [r.tokens[-1]])[0]
                r.cache = cache
                r.exact_kv = True
                self._save_exact_checkpoint(r)
                n_replay = len(r.tokens) - start_idx
                fwd += n_replay
                reb_fwd += n_replay
            else:
                for lay in r.cache.layers:
                    lay.keys = lay.keys[..., :-1, :]
                    lay.values = lay.values[..., :-1, :]
                new = self.runner.decode_lean([r.cache], [r.last])[0]
                fwd += 1
                reb_fwd += 1
            if new != toks[i]:
                self.counters["hedge_changed_token"] = self.counters.get("hedge_changed_token", 0) + 1
            self._commit(r, new)  # host-ready only after its own re-derivation
            committed += 1
        self.counters["hedge_extra_forwards"] = self.counters.get("hedge_extra_forwards", 0) + reb_fwd
        return fwd, committed, reb_fwd

    def _advance_rebuilds(self, has_other_decoders: bool) -> tuple[int, int]:
        """Advance in-progress chunked rebuilds, shortest-remaining-first, up to `rebuild_budget` forwards.

        If no other streams are decoding in this step, finish all remaining rebuild work without throttling.
        Returns (rebuild_forwards, committed_tokens).
        """
        rebuilding = [r for r in self.active if r.rebuilding]
        if not rebuilding:
            return 0, 0
        budget = self.rebuild_budget if (self.rebuild_budget > 0 and has_other_decoders) else 10**9
        fwd = 0
        committed = 0
        while budget > 0:
            rebuilding = [r for r in self.active if r.rebuilding]
            if not rebuilding:
                break
            r = min(rebuilding, key=lambda x: len(x.tokens) - x.rebuild_idx)
            tok_in = r.tokens[r.rebuild_idx]
            out_tok = self.runner.decode_lean([r.rebuild_cache], [tok_in])[0]
            r.rebuild_idx += 1
            fwd += 1
            budget -= 1
            if r.rebuild_idx < len(r.tokens):
                if out_tok != r.tokens[r.rebuild_idx]:
                    self.counters["hedge_late_mismatch"] = self.counters.get("hedge_late_mismatch", 0) + 1
            else:
                r.cache = r.rebuild_cache
                r.exact_kv = True
                self._save_exact_checkpoint(r)
                if out_tok != r.rebuild_orig_tok:
                    self.counters["hedge_changed_token"] = self.counters.get("hedge_changed_token", 0) + 1
                r.rebuild_cache = None
                r.rebuild_orig_tok = None
                self._commit(r, out_tok)  # host-ready right now
                committed += 1
        if fwd:
            self.counters["hedge_extra_forwards"] = self.counters.get("hedge_extra_forwards", 0) + fwd
            self.counters["chunked_rebuild_steps"] = self.counters.get("chunked_rebuild_steps", 0) + 1
        return fwd, committed

    # ---- overlapped prefill (CUDA only, off by default, NOT RUN on a T4) ------------------------
    def _launch_chunk_on_side_stream(self, r: Req):
        """Queue r's next prefill chunk on a second CUDA stream so its GPU time overlaps the decode launches.

        Same kernels and shapes as the serial path, so numerics are unchanged. Stream safety: wait for prior
        work, and record_stream() the cache tensors that cross streams so the caching allocator cannot reuse
        their memory while the other stream may still read them.
        """
        import torch

        if self._side is None:
            self._side = torch.cuda.Stream()
        main = torch.cuda.current_stream()
        self._side.wait_stream(main)
        for lay in getattr(r.cache, "layers", []):
            if getattr(lay, "is_initialized", False):
                lay.keys.record_stream(self._side)
                lay.values.record_stream(self._side)
        with torch.cuda.stream(self._side):
            tok, end = self._prefill_one_chunk(r)
        return tok, end

    def _join_side_stream(self, r: Req) -> None:
        import torch

        main = torch.cuda.current_stream()
        main.wait_stream(self._side)
        for lay in getattr(r.cache, "layers", []):
            if getattr(lay, "is_initialized", False):
                lay.keys.record_stream(main)
                lay.values.record_stream(main)

    # ---- step ----------------------------------------------------------------------------------
    def step(self, arrivals, emit) -> None:
        self._emit = emit
        t0 = time.perf_counter()
        self._intake(arrivals)
        for r in self._admit():
            if not self.queue and len(self.active) <= self.exact_streams:
                r.admitted_small_cohort = True
            if self.prefix_cache:
                self._lookup(r)
        if (self.adaptive_exact_streams and self.exact_streams > 0 and self.hedge
                and self.batched_decode and self.lean_decode and getattr(self.runner, "can_batch", False)):
            self._update_adaptive_pins()
        all_dec = [r for r in self.active if r.decoding and not r.rebuilding]
        has_rebuilding_before = any(r.rebuilding for r in self.active)
        pre = next((r for r in self.active if r.emitted == 0), None)  # oldest request still in prefill
        chunk_rids = []
        budget = self.prefill_chunks_per_step
        lean = self.lean_decode and getattr(self.runner, "can_batch", False)
        exact_dec: list[Req] | None = None
        batch_dec: list[Req] | None = None
        dec = all_dec
        if all_dec and self.batched_decode and lean and self.hedge and self.exact_streams > 0:
            exact_dec, batch_dec = self._split_decode(all_dec)
            if self.interleave_batch_prefill and exact_dec and batch_dec and pre is not None and budget > 0:
                self._interleave_prefill_turn = not self._interleave_prefill_turn
                if self._interleave_prefill_turn:
                    # Prefill turn: advance exact streams + 1 prefill chunk; defer batch_dec to next step.
                    dec = exact_dec
                    batch_dec = []
                    self.counters["interleaved_prefill_steps"] = self.counters.get("interleaved_prefill_steps", 0) + 1
                else:
                    # Batch-decode turn: advance exact streams + batch_dec; defer prefill to next step.
                    budget = 0
                    self.counters["interleaved_batch_steps"] = self.counters.get("interleaved_batch_steps", 0) + 1
        pending = None
        if (self.overlap_prefill and dec and pre is not None and budget > 0
                and not (self.defer_prefill_on_rebuild and has_rebuilding_before)
                and str(self.runner.device).startswith("cuda")):
            pending = (pre, *self._launch_chunk_on_side_stream(pre))
        # 1) decode clock: scheduled running streams advance one token
        n_fwd = 0
        n_tok = 0
        n_reb_fwd = 0
        n_exact_fwd = 0
        if dec:
            n_fwd, n_tok, n_reb_fwd, n_exact_fwd = self._decode(dec, exact_dec, batch_dec)
        # 1b) advance any chunked rebuilds (off-critical-path replay)
        r_fwd, r_tok = self._advance_rebuilds(has_other_decoders=bool(dec))
        n_fwd += r_fwd
        n_tok += r_tok
        n_reb_fwd += r_fwd
        if n_fwd:
            self.counters["decode_forwards"] += n_fwd
            self.counters["decode_tokens"] += n_tok
        if n_exact_fwd:
            self.counters["exact_stream_forwards"] = self.counters.get("exact_stream_forwards", 0) + n_exact_fwd
        # 2) first-token clock: prefill chunks for the oldest request(s) still in prefill
        if pending is not None:
            r, tok, end = pending
            self._join_side_stream(r)
            chunk_rids.append(r.rid)
            budget -= 1
            self.counters["overlapped_chunks"] = self.counters.get("overlapped_chunks", 0) + 1
            if self.prefix_cache:
                self._remember(r, end, tok)
            if end == len(r.prompt):
                self._commit(r, int(tok.item()))
        if self.defer_prefill_on_rebuild and n_reb_fwd > 0 and any(r.decoding for r in self.active):
            budget = 0
            self.counters["deferred_prefill_steps"] = self.counters.get("deferred_prefill_steps", 0) + 1
        for r in self.active:
            if budget == 0:
                break
            while r.emitted == 0 and budget > 0:
                tok, end = self._prefill_one_chunk(r)
                chunk_rids.append(r.rid)
                budget -= 1
                if self.prefix_cache:
                    self._remember(r, end, tok)
                if end == len(r.prompt):
                    self._commit(r, int(tok.item()))
        self._retire()
        self.counters["steps"] += 1
        self.trace.append(dict(t=t0, dur_ms=(time.perf_counter() - t0) * 1e3, decode_batch=len(dec),
                               decode_forwards=n_fwd, exact_stream_forwards=n_exact_fwd,
                               rebuild_forwards=n_reb_fwd,
                               chunk_rid=chunk_rids[0] if chunk_rids else None,
                               n_chunks=len(chunk_rids), overlapped=pending is not None))
