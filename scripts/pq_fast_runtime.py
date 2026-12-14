"""Incremental KV quantization for the PrismQuant reference runtime.

The reference hooks (nar/e14_w4a4kv4.py, RuntimeHooks.attention) receive the full-precision
keys and values of the whole context at every decoding step and quantize all of them again.
What they compute is fixed once a token is old enough:

  keys    KIVI-style: a completed 32-token chunk is quantized per channel over the chunk;
          the chunk the current token is in stays full precision;
  values  quantized per token and head; the most recent 32 stay full precision.

A completed chunk never changes, so this class keeps the quantized prefix per layer and
quantizes only what has become old since the last step. The attention it evaluates is the
same expression, q.K_eff and w.V_eff with K_eff/V_eff the quantized prefix followed by the
full-precision tail; only the order of floating-point operations differs (the reference adds
a correction term to a product over fully quantized tensors). Calls with more than one query
position (prompt pass, teacher forcing) go to the reference implementation unchanged.

`kind="token"` is the ablation quantizer (pq_pipeline: w4a4kv4_kvtoken): every key and value,
the current token's included, quantized per token and head, no full-precision window.

scripts/test_fast_runtime.py compares both kinds with their reference step by step.
"""
from __future__ import annotations

import torch


def build(e14, base, kind: str = "kivi", hooks_base=None):
    """hooks_base: the reference hooks class to extend (default e14.RuntimeHooks). scripts/pq_vround.py passes its
    V-rounding reference class and overrides _value_qdq; nothing changes for the default."""
    chunk = e14.KV_RESIDUAL_LENGTH
    assert e14.K_TOKEN_GROUP == chunk, "chunk-aligned key groups are what makes a finished chunk final"

    class IncrementalKV(hooks_base or e14.RuntimeHooks):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            self.side: dict[int, dict] = {}

        # -- kept in step with the generation loop's batch compaction --------------------
        def select(self, index: torch.Tensor) -> None:
            for state in self.side.values():
                for name in ("kq", "vq"):
                    state[name] = state[name].index_select(0, index.to(state[name].device))

        def reset(self) -> None:
            self.side.clear()

        # -- reference behaviour for multi-position calls -------------------------------
        def _reference(self, module, query, key, value, attention_mask, **kwargs):
            if kind == "kivi":
                return super().attention(module, query, key, value, attention_mask, **kwargs)
            from transformers.models.llama.modeling_llama import repeat_kv
            head_dim = self.rotations.head_dim
            scaling = kwargs.get("scaling", getattr(module, "scaling", head_dim ** -0.5))
            key, _, _, _ = base.dynamic_asym_int4(key, head_dim)
            value, _, _, _ = base.dynamic_asym_int4(value, head_dim)
            key = repeat_kv(key.to(query.dtype), module.num_key_value_groups)
            value = repeat_kv(value.to(query.dtype), module.num_key_value_groups)
            weights = torch.matmul(query, key.transpose(-1, -2)).mul_(scaling)
            causal = torch.arange(key.shape[-2], device=query.device).unsqueeze(0) <= torch.arange(
                key.shape[-2] - query.shape[-2], key.shape[-2], device=query.device).unsqueeze(1)
            weights.masked_fill_(~causal.unsqueeze(0).unsqueeze(0), torch.finfo(weights.dtype).min)
            if attention_mask is not None:
                weights.add_(attention_mask[..., : key.shape[-2]])
            weights = torch.nn.functional.softmax(weights, dim=-1, dtype=torch.float32).to(query.dtype)
            return torch.matmul(weights, value).transpose(1, 2).contiguous(), None

        # -- quantizers on a slice -------------------------------------------------------
        def _quantize_key_chunks(self, key, valid, start: int, stop: int):
            """Reference _kivi_key_qdq restricted to the completed chunks [start, stop)."""
            source = key
            if valid is not None and not bool(valid[:, start:stop].all()):
                source = e14._fill_padded_tokens(key, valid)
            piece = source[..., start:stop, :].transpose(-1, -2).contiguous()
            quantized, _, _, _ = base.dynamic_asym_int4(piece, e14.K_TOKEN_GROUP)
            return quantized.transpose(-1, -2).contiguous()

        def _per_token(self, tensor):
            return base.dynamic_asym_int4(tensor, self.rotations.head_dim)[0]

        def _value_qdq(self, module, tensor):
            """Quantizer of the values (per token and head). A subclass may replace the rounding of V only."""
            return self._per_token(tensor)

        def attention(self, module, query, key, value, attention_mask, **kwargs):
            if attention_mask is not None and attention_mask.dtype == torch.bool:
                attention_mask = torch.zeros(attention_mask.shape, dtype=query.dtype, device=query.device
                                             ).masked_fill_(~attention_mask, torch.finfo(query.dtype).min)
            slot = id(module)
            if query.shape[-2] != 1:
                self.side.pop(slot, None)
                return self._reference(module, query, key, value, attention_mask, **kwargs)

            batch, kv_heads, length, head_dim = key.shape
            groups = module.num_key_value_groups
            scaling = kwargs.get("scaling", getattr(module, "scaling", head_dim ** -0.5))
            if kind == "kivi":
                key_bound = (max(0, length - 1) // chunk) * chunk         # keys before it are quantized
                value_bound = max(length - chunk, 0)                      # values before it are quantized
                key_target, value_target = key_bound, (value_bound // chunk) * chunk
            else:
                key_bound = value_bound = length
                key_target = value_target = (length // chunk) * chunk     # cached in blocks; the rest on the fly

            state = self.side.get(slot)
            if (state is None or state["kq"].shape[0] != batch or state["kq"].shape[-2] > key_target
                    or state["vq"].shape[-2] > value_target):
                empty = key.new_zeros((batch, kv_heads, 0, head_dim))
                state = self.side[slot] = {"kq": empty, "vq": empty.clone()}
            done = state["kq"].shape[-2]
            if done < key_target:
                if kind == "kivi":
                    valid = e14._key_validity(attention_mask, batch, length)
                    fresh = self._quantize_key_chunks(key, valid, done, key_target)
                else:
                    fresh = self._per_token(key[..., done:key_target, :])
                state["kq"] = torch.cat([state["kq"], fresh.to(key.dtype)], dim=-2)
            done = state["vq"].shape[-2]
            if done < value_target:
                fresh = self._value_qdq(module, value[..., done:value_target, :])
                state["vq"] = torch.cat([state["vq"], fresh.to(value.dtype)], dim=-2)

            # [batch, kv_heads, groups, head_dim]: head h = kv_head * groups + g, as repeat_kv orders them
            q = query.reshape(batch, kv_heads, groups, head_dim)
            parts = [torch.matmul(q, state["kq"].transpose(-1, -2))]
            if key_target < key_bound:                                    # "token" kind: tail of the last block
                parts.append(torch.matmul(q, self._per_token(key[..., key_target:key_bound, :]).transpose(-1, -2)))
            if key_bound < length:                                        # full-precision keys
                parts.append(torch.matmul(q, key[..., key_bound:, :].transpose(-1, -2)))
            weights = torch.cat(parts, dim=-1).mul_(scaling)
            if attention_mask is not None:
                weights.add_(attention_mask[:, :, -1:, :length])           # [batch, 1, 1, length]
            weights = torch.nn.functional.softmax(weights, dim=-1, dtype=torch.float32).to(query.dtype)

            output = torch.matmul(weights[..., :value_target], state["vq"])
            if value_target < value_bound:
                output = output + torch.matmul(weights[..., value_target:value_bound],
                                               self._value_qdq(module, value[..., value_target:value_bound, :]))
            if value_bound < length:
                output = output + torch.matmul(weights[..., value_bound:], value[..., value_bound:, :])
            return output.reshape(batch, 1, kv_heads * groups, head_dim), None

    return IncrementalKV
