"""Model execution for the engines.

All target-model forwards go through `Runner`. There are three entry points:

* `prefill_chunk`: one request, one prefill chunk, through the stock HF forward. This is the same call the
  reference and the oracle make, so the KV cache and logits match them exactly.
* `decode_one`: one request, one token, through the stock HF forward (reference path).
* `decode_batch`: one forward for several decoding requests. Each request keeps its own KV cache.
  The linear layers (QKV, O, MLP, LM head) run batched, so the weights are read once per step.
  Attention runs per request against that request's own cache, so there is no padding and no mask.
  This is the optimized engine's main mechanism. With one request it is bitwise identical to `decode_one`
  (checked in tests/test_twoclocks.py).

Greedy choice is `argmax`, which returns the lowest index on ties, as the oracle requires.
"""
from __future__ import annotations

import torch
import torch.nn.functional as F
from transformers import DynamicCache
from transformers.integrations.sdpa_attention import sdpa_attention_forward
from transformers.models.qwen2.modeling_qwen2 import apply_rotary_pos_emb


_BITWISE_CACHE: dict = {}  # (device name, dtype) -> bool; hardware/kernel property, not prompt-derived


class Runner:
    def __init__(self, target, device: str):
        self.model = target
        self.device = device
        self.config = target.config
        inner = target.model
        self.embed = inner.embed_tokens
        self.layers = inner.layers
        self.norm = inner.norm
        self.rotary = inner.rotary_emb
        self.lm_head = target.lm_head
        self.head_dim = getattr(self.config, "head_dim", None) or self.config.hidden_size // self.config.num_attention_heads
        # decode_batch replicates the SDPA, full-attention path of the HF forward. If the judge's model were
        # loaded differently, fall back to the stock HF forward (one request per forward) instead of crashing.
        layer_types = getattr(self.config, "layer_types", None) or ["full_attention"]
        self.can_batch = (self.config._attn_implementation == "sdpa"
                          and all(t == "full_attention" for t in layer_types)
                          and self.head_dim <= 256)

    # ---- calibration -----------------------------------------------------------------------------
    @torch.inference_mode()
    def batch_is_bitwise(self) -> bool:
        """Is a B-request lean decode bitwise equal to B one-request decodes on this device, for B = 2..8?

        GEMM kernel choice depends only on shapes (M=B, N, K), and attention already runs per request, so a
        bitwise match on synthetic inputs for every B means batching cannot change any token here. The check
        runs once per process (first make_engine, i.e. warmup) on fixed synthetic token IDs.
        """
        if not self.can_batch:
            return True
        dev = torch.cuda.get_device_name(0) if str(self.device).startswith("cuda") else "cpu"
        key = (dev, str(self.model.dtype))
        if key not in _BITWISE_CACHE:
            caches, toks = [], []
            v = min(30000, int(self.config.vocab_size) - 1)
            for i in range(8):
                c = self.new_cache()
                self.prefill_chunk(c, [(97 * i + 31 * j) % v for j in range(5 + 7 * i)])
                caches.append(c)
                toks.append((1000 + i) % v)
            ok = True
            for b in range(2, 9):
                single = [self.decode_lean_logits([self.cache_from_snapshot(self.snapshot(c))], [t])[0]
                          for c, t in zip(caches[:b], toks[:b])]
                batched = self.decode_lean_logits([self.cache_from_snapshot(self.snapshot(c)) for c in caches[:b]],
                                                  toks[:b])
                ok &= all(torch.equal(batched[i], single[i]) for i in range(b))
            _BITWISE_CACHE[key] = bool(ok)
        return _BITWISE_CACHE[key]

    # ---- cache helpers -------------------------------------------------------------------------
    def new_cache(self) -> DynamicCache:
        return DynamicCache(config=self.config)

    @staticmethod
    def snapshot(cache: DynamicCache):
        """Return references to the current per-layer K/V tensors.

        DynamicLayer.update always builds new tensors with torch.cat, so these references stay valid
        and unchanged after the owner keeps decoding.
        """
        return [(layer.keys, layer.values) for layer in cache.layers]

    @torch.inference_mode()
    def cache_from_snapshot(self, snap) -> DynamicCache:
        cache = self.new_cache()
        for i, (k, v) in enumerate(snap):
            cache.update(k, v, i)
        return cache

    # ---- forwards ------------------------------------------------------------------------------
    @torch.inference_mode()
    def prefill_chunk(self, cache: DynamicCache, ids: list[int]) -> torch.Tensor:
        """Run one chunk and return the greedy next token as a 0-d device tensor (not yet synced).

        Logits are computed for every chunk position, as in the default HF forward the reference uses.
        """
        x = torch.tensor([ids], dtype=torch.long, device=self.device)
        out = self.model(input_ids=x, past_key_values=cache, use_cache=True)
        return out.logits[0, -1].argmax()

    @torch.inference_mode()
    def decode_one(self, cache: DynamicCache, token: int) -> int:
        x = torch.tensor([[token]], dtype=torch.long, device=self.device)
        out = self.model(input_ids=x, past_key_values=cache, use_cache=True)
        return int(out.logits[0, -1].argmax().item())

    @torch.inference_mode()
    def decode_batch(self, caches: list[DynamicCache], tokens: list[int]) -> list[int]:
        logits = self.decode_batch_logits(caches, tokens)
        return [int(t) for t in logits.argmax(dim=-1).tolist()]

    @torch.inference_mode()
    def decode_batch_logits(self, caches: list[DynamicCache], tokens: list[int]) -> torch.Tensor:
        b = len(caches)
        hd = self.head_dim
        ids = torch.tensor([[t] for t in tokens], dtype=torch.long, device=self.device)
        pos = torch.tensor([[c.get_seq_length()] for c in caches], dtype=torch.long, device=self.device)
        h = self.embed(ids)  # (B, 1, H)
        cos, sin = self.rotary(h, pos)  # (B, 1, hd): per-request positions
        for li, layer in enumerate(self.layers):
            attn = layer.self_attn
            residual = h
            x = layer.input_layernorm(h)
            q = attn.q_proj(x).view(b, 1, -1, hd).transpose(1, 2)
            k = attn.k_proj(x).view(b, 1, -1, hd).transpose(1, 2)
            v = attn.v_proj(x).view(b, 1, -1, hd).transpose(1, 2)
            q, k = apply_rotary_pos_emb(q, k, cos, sin)
            outs = []
            for i, cache in enumerate(caches):
                kk, vv = cache.update(k[i:i + 1], v[i:i + 1], li)
                o, _ = sdpa_attention_forward(attn, q[i:i + 1], kk, vv, None, dropout=0.0, scaling=attn.scaling)
                outs.append(o)
            o = torch.cat(outs, dim=0).reshape(b, 1, -1).contiguous()
            h = residual + attn.o_proj(o)
            residual = h
            h = residual + layer.mlp(layer.post_attention_layernorm(h))
        h = self.norm(h)
        return self.lm_head(h)[:, -1]

    @torch.inference_mode()
    def decode_lean(self, caches: list[DynamicCache], tokens: list[int]) -> list[int]:
        """Same arithmetic as `decode_batch_logits`, with less Python per layer.

        Every tensor op is the one the HF forward runs: nn.Linear.forward is F.linear, DynamicLayer.update is
        torch.cat on dim -2, and HF's sdpa_attention_forward with no mask, q_len 1 and head_dim <= 256 calls
        F.scaled_dot_product_attention(q, k, v, attn_mask=None, dropout_p=0.0, scale=..., is_causal=False,
        enable_gqa=True). Only the Python wrappers are skipped. tests/test_twoclocks.py checks the logits
        are bitwise equal to the HF forward (B=1) and to decode_batch_logits (B>1).
        """
        logits = self.decode_lean_logits(caches, tokens)
        return [int(t) for t in logits.argmax(dim=-1).tolist()]

    @torch.inference_mode()
    def decode_lean_logits(self, caches: list[DynamicCache], tokens: list[int]) -> torch.Tensor:
        b = len(caches)
        hd = self.head_dim
        ids = torch.tensor([[t] for t in tokens], dtype=torch.long, device=self.device)
        pos = torch.tensor([[c.get_seq_length()] for c in caches], dtype=torch.long, device=self.device)
        h = self.embed(ids)
        cos, sin = self.rotary(h, pos)
        sdpa = F.scaled_dot_product_attention
        for li, layer in enumerate(self.layers):
            attn = layer.self_attn
            mlp = layer.mlp
            residual = h
            x = layer.input_layernorm(h)
            q = F.linear(x, attn.q_proj.weight, attn.q_proj.bias).view(b, 1, -1, hd).transpose(1, 2)
            k = F.linear(x, attn.k_proj.weight, attn.k_proj.bias).view(b, 1, -1, hd).transpose(1, 2)
            v = F.linear(x, attn.v_proj.weight, attn.v_proj.bias).view(b, 1, -1, hd).transpose(1, 2)
            q, k = apply_rotary_pos_emb(q, k, cos, sin)
            scale = attn.scaling
            if b == 1:
                lay = caches[0].layers[li]
                kk = lay.keys = torch.cat([lay.keys, k], dim=-2)
                vv = lay.values = torch.cat([lay.values, v], dim=-2)
                o = sdpa(q, kk, vv, attn_mask=None, dropout_p=0.0, scale=scale, is_causal=False, enable_gqa=True)
            else:
                outs = []
                for i, cache in enumerate(caches):
                    lay = cache.layers[li]
                    kk = lay.keys = torch.cat([lay.keys, k[i:i + 1]], dim=-2)
                    vv = lay.values = torch.cat([lay.values, v[i:i + 1]], dim=-2)
                    outs.append(sdpa(q[i:i + 1], kk, vv, attn_mask=None, dropout_p=0.0, scale=scale,
                                     is_causal=False, enable_gqa=True))
                o = torch.cat(outs, dim=0)
            o = o.transpose(1, 2).reshape(b, 1, -1)
            h = residual + F.linear(o, attn.o_proj.weight, attn.o_proj.bias)
            residual = h
            x = layer.post_attention_layernorm(h)
            x = mlp.act_fn(F.linear(x, mlp.gate_proj.weight)) * F.linear(x, mlp.up_proj.weight)
            h = residual + F.linear(x, mlp.down_proj.weight)
        h = self.norm(h)
        return F.linear(h, self.lm_head.weight, self.lm_head.bias)[:, -1]
