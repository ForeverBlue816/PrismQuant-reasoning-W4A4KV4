"""Incremental KV runtime without the full-precision copy of old tokens (gen_eval.py --lean-kv).

scripts/pq_fast_runtime.py keeps the quantized prefix of K and V per layer, next to the ordinary cache, which holds
every key and value in full precision. A decoding step reads only the newest tokens of that cache. Here the tokens
already in both quantized prefixes are dropped from it, so that a row needs about half the memory. The attention is
the expression of pq_fast_runtime with the indices of the kept tail; the tensors that enter every product are the same,
and scripts/test_gq_runtime.py checks that the generated tokens are the same. The A4 of an input shared by several
linears is computed once."""
from __future__ import annotations

import torch
from transformers.cache_utils import DynamicCache, DynamicLayer


class TailLayer(DynamicLayer):
    dropped = 0

    def get_seq_length(self) -> int:
        return self.dropped + super().get_seq_length()

    def drop(self, count: int) -> None:
        self.keys, self.values = self.keys[..., count:, :].clone(), self.values[..., count:, :].clone()
        self.dropped += count


def wrap(hooks_class, e14):
    """hooks_class: a class of pq_fast_runtime.build(kind="kivi"), or a subclass that changes only the A4 inputs."""
    chunk = e14.KV_RESIDUAL_LENGTH

    class Lean(hooks_class):
        tail_cache = last_in = last_out = None

        def quantize_input(self, module, inputs):
            """q, k and v read one tensor, gate and up another: its A4 codes are computed once."""
            if self.tail_cache is None:
                return super().quantize_input(module, inputs)
            if inputs[0] is not self.last_in:
                self.last_in, self.last_out = inputs[0], super().quantize_input(module, inputs)[0]
            return (self.last_out,) + inputs[1:]

        def new_cache(self):
            self.reset()
            self.tail_cache = DynamicCache()
            self.tail_cache.layer_class_to_replicate = TailLayer
            return self.tail_cache

        def attention(self, module, query, key, value, attention_mask, **kwargs):
            if self.tail_cache is None:                     # new_cache not in use: the runtime of the parent class
                return super().attention(module, query, key, value, attention_mask, **kwargs)
            layer = self.tail_cache.layers[module.layer_idx]
            assert layer.keys is key, "the cache of this call was not made by new_cache"
            offset = layer.dropped
            if query.shape[-2] != 1:
                assert offset == 0, "several positions after decoding has begun"
                return super().attention(module, query, key, value, attention_mask, **kwargs)
            if attention_mask is not None and attention_mask.dtype == torch.bool:
                attention_mask = torch.zeros(attention_mask.shape, dtype=query.dtype, device=query.device
                                             ).masked_fill_(~attention_mask, torch.finfo(query.dtype).min)
            batch, kv_heads, kept, head_dim = key.shape
            length, groups = offset + kept, module.num_key_value_groups
            scaling = kwargs.get("scaling", getattr(module, "scaling", head_dim ** -0.5))
            key_bound = (max(0, length - 1) // chunk) * chunk
            value_bound = max(length - chunk, 0)
            value_target = (value_bound // chunk) * chunk
            state = self.side.get(id(module))
            if state is None:
                assert offset == 0
                empty = key.new_zeros((batch, kv_heads, 0, head_dim))
                state = self.side[id(module)] = {"kq": empty, "vq": empty.clone()}
            assert state["kq"].shape[0] == batch and state["kq"].shape[-2] <= key_bound and state["vq"].shape[-2] <= value_target
            done = state["kq"].shape[-2]
            if done < key_bound:
                valid = e14._key_validity(attention_mask, batch, length)
                if valid is not None:
                    valid = valid[:, offset:]               # left padding: no valid token lies before a padded one
                fresh = self._quantize_key_chunks(key, valid, done - offset, key_bound - offset)
                state["kq"] = torch.cat([state["kq"], fresh.to(key.dtype)], dim=-2)
            done = state["vq"].shape[-2]
            if done < value_target:
                fresh = self._value_qdq(module, value[..., done - offset:value_target - offset, :])
                state["vq"] = torch.cat([state["vq"], fresh.to(value.dtype)], dim=-2)

            q = query.reshape(batch, kv_heads, groups, head_dim)
            parts = [torch.matmul(q, state["kq"].transpose(-1, -2))]
            if key_bound < length:
                parts.append(torch.matmul(q, key[..., key_bound - offset:, :].transpose(-1, -2)))
            weights = torch.cat(parts, dim=-1).mul_(scaling)
            if attention_mask is not None:
                weights.add_(attention_mask[:, :, -1:, :length])
            weights = torch.nn.functional.softmax(weights, dim=-1, dtype=torch.float32).to(query.dtype)
            output = torch.matmul(weights[..., :value_target], state["vq"])
            if value_target < value_bound:
                output = output + torch.matmul(weights[..., value_target:value_bound],
                                               self._value_qdq(module, value[..., value_target - offset:value_bound - offset, :]))
            if value_bound < length:
                output = output + torch.matmul(weights[..., value_bound:], value[..., value_bound - offset:, :])
            if value_target > offset:                       # both prefixes hold these tokens now
                layer.drop(value_target - offset)
            return output.reshape(batch, 1, kv_heads * groups, head_dim), None

    return Lean


def attach(rq, hooks) -> dict:
    """generate_batch of rq_common takes its caches from the hooks; the memory guard acts later, rows end before it."""
    rq._new_cache = hooks.new_cache
    rq.GUARD_HIGH, rq.GUARD_LOW = 0.92, 0.75
    return {"runtime": "scripts/pq_lean_runtime.py", "guard": [rq.GUARD_HIGH, rq.GUARD_LOW]}
