"""First-position study (configs/dar/amendment_8.json): mixed-precision variants of the W4A4KV4 runtime that treat one
absolute position of every sequence differently. Everything else (weights, rotations, groups, the 32-token window, the
quantizers of all other positions) is the parent runtime's.

  first_a    the A4 quantizer at the input shared by q_proj / k_proj / v_proj is skipped for that position, every layer
  first_kv   that position's K and V are read as they were before cache quantization. K: the codes and scales of its
             32-token chunk are computed from the whole chunk as always; only that position is restored when read.
             V is per token, so only that token's V changes.
  protect    the absolute position (0 = the first valid token of the sequence; 1 = the equal-cost control)

The position is found from position_ids and the padding mask of every call of the decoder (left-padded batches: the
first valid token of a row). It is an absolute position: not a token id, not a layer, not the first row of a chunk, a
page or a 4096-token window. The K and V kept are the run's own projections, never a teacher's.

Groups of the amendment:  A = neither   B = first_a   C = first_kv   D = both
"""
from __future__ import annotations

import torch

MODES = {"A": (False, False), "B": (True, False), "C": (False, True), "D": (True, True)}
_STATE = {"hooks": None, "patched": False}


def _patch_masks(e14) -> None:
    """The reference attention adds a correction for the positions it reads in full precision (its two masks). The
    protected position is added to both masks, per row; nothing else of the function changes."""
    if _STATE["patched"]:
        return
    original = e14._residual_masks

    def masks(q_length, kv_length, device):
        key_full, value_full = original(q_length, kv_length, device)
        hooks = _STATE["hooks"]
        if hooks is None or not hooks.first_kv or hooks.protect_index is None:
            return key_full, value_full
        index = hooks.protect_index.to(device)
        column = (torch.arange(kv_length, device=device).unsqueeze(0) == index.unsqueeze(1))[:, None, None, :]
        return key_full | column, value_full | column

    e14._residual_masks = masks
    _STATE["patched"] = True


def wrap(hooks_class, e14):
    _patch_masks(e14)

    class First(hooks_class):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            self.first_a = self.first_kv = False
            self.protect = 0
            self.protect_index = None        # [batch] index of the protected position in the context, -1 = not seen
            self.call_first = None           # [batch, T] of the current call: the protected position
            self.qkv_ids: set[int] = set()
            self.first_stats = {"a_bypassed": 0, "k_restored": 0, "v_restored": 0}

        def set_first(self, mode: str = "A", protect: int = 0) -> None:
            self.first_a, self.first_kv = MODES[mode]
            self.protect = protect
            self.protect_index = self.call_first = None
            if hasattr(self, "reset"):
                self.reset()

        def install(self) -> None:
            super().install()
            for block in self.model.model.layers:
                for module in (block.self_attn.q_proj, block.self_attn.k_proj, block.self_attn.v_proj):
                    self.qkv_ids.add(id(module))
            self.handles.append(self.model.model.register_forward_pre_hook(self.note_call, with_kwargs=True))

        # ---- which position of this call is the protected one -------------------------------------------------
        def note_call(self, _module, args, kwargs) -> None:
            _STATE["hooks"] = self
            input_ids, position_ids = kwargs.get("input_ids"), kwargs.get("position_ids")
            if input_ids is None and args:
                input_ids = args[0]
            cache = kwargs.get("past_key_values")
            before = int(cache.get_seq_length()) if cache is not None else 0
            self.note_positions(input_ids.shape[0], input_ids.shape[1], before, position_ids, kwargs.get("attention_mask"))

        def note_positions(self, batch: int, length: int, before: int, position_ids, attention_mask) -> None:
            if position_ids is None:
                position_ids = torch.arange(before, before + length).unsqueeze(0).expand(batch, -1)
            flag = position_ids == self.protect
            if attention_mask is not None and attention_mask.dim() == 2:
                flag = flag & attention_mask[:, before:before + length].to(flag.device).bool()
            if before == 0 or self.protect_index is None or self.protect_index.shape[0] != batch:
                self.protect_index = torch.full((batch,), -1, dtype=torch.long, device=flag.device)
            rows = flag.any(dim=1)
            if bool(rows.any()):
                self.protect_index = torch.where(rows, before + flag.to(torch.int8).argmax(dim=1), self.protect_index.to(flag.device))
            self.call_first = flag if bool(rows.any()) else None

        def select(self, index: torch.Tensor) -> None:
            if hasattr(super(), "select"):
                super().select(index)
            if self.protect_index is not None:
                self.protect_index = self.protect_index.index_select(0, index.to(self.protect_index.device))

        # ---- A4 of the q/k/v input ----------------------------------------------------------------------------
        def quantize_input(self, module, inputs):
            out = super().quantize_input(module, inputs)
            if not self.first_a or self.call_first is None or id(module) not in self.qkv_ids:
                return out
            value = inputs[0]
            flag = self.call_first.to(value.device).unsqueeze(-1)
            self.first_stats["a_bypassed"] += int(flag.sum())
            return (torch.where(flag, value, out[0]),) + tuple(out[1:])

        # ---- K and V of the incremental path (one query position a call) ----------------------------------------
        def _rows_in(self, start: int, stop: int, device):
            if not self.first_kv or self.protect_index is None:
                return None, None
            index = self.protect_index.to(device)
            rows = torch.nonzero((index >= start) & (index < stop)).squeeze(1)
            return (rows, index[rows]) if rows.numel() else (None, None)

        def _quantize_key_chunks(self, key, valid, start: int, stop: int):
            fresh = super()._quantize_key_chunks(key, valid, start, stop)
            rows, index = self._rows_in(start, stop, key.device)
            if rows is not None:
                fresh[rows, :, index - start, :] = key[rows, :, index, :].to(fresh.dtype)
                self.first_stats["k_restored"] += int(rows.numel())
            return fresh

        def _value_qdq(self, module, tensor):
            fresh = super()._value_qdq(module, tensor)
            offset = self.side[id(module)]["vq"].shape[-2]
            rows, index = self._rows_in(offset, offset + tensor.shape[-2], tensor.device)
            if rows is not None:
                fresh = fresh.clone() if fresh is tensor else fresh
                fresh[rows, :, index - offset, :] = tensor[rows, :, index - offset, :].to(fresh.dtype)
                self.first_stats["v_restored"] += int(rows.numel())
            return fresh

    return First


def extra_bytes(layers: int, kv_heads: int, head_dim: int) -> dict:
    """Storage of one protected position against C0's cache, per sequence: its K and V in 16-bit instead of 4-bit codes
    (the scales of its K chunk and its V token are still stored, as its chunk-mates need the K grid)."""
    values = 2 * layers * kv_heads * head_dim
    return {"values": values, "bytes_16bit": values * 2, "bytes_4bit": values // 2, "extra_bytes": values * 2 - values // 2}
