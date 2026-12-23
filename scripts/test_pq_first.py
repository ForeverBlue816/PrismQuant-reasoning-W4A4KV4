#!/usr/bin/env python3
"""CPU test of scripts/pq_first.py (configs/dar/amendment_8.json, checks before any score). Random tensors, no model.

An explicit per-query oracle (K: completed 32-token chunks quantized per channel from the whole chunk, the query's own
chunk in full precision; V: per token, the most recent 32 in full precision; the protected position read in full
precision) against the reference path (all queries at once) and the incremental path (one query a call):
lengths 31 / 32 / 33 / 64 / 65 / 100 and 4095 / 4096 / 4097, protected position 0 and 1, a left-padded batch, batch
compaction, the A4 bypass of the q/k/v input, and that no other position's quantized K or V changes.
"""
import sys
from pathlib import Path
from types import SimpleNamespace

import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import pq_pipeline  # noqa: E402,F401  (path of the research code)
from nar import e14_w4a4kv4 as e14  # noqa: E402
from nar import experiment as base  # noqa: E402
import pq_fast_runtime  # noqa: E402
import pq_first  # noqa: E402

CHUNK = e14.KV_RESIDUAL_LENGTH


def hooks_of(cls, head_dim):
    model = SimpleNamespace(config=SimpleNamespace(_attn_implementation="eager"), model=SimpleNamespace(layers=[]))
    return cls(model, SimpleNamespace(head_dim=head_dim, method="none"), activation_kind="asymmetric_g128", quantize_kv=True)


def oracle(query, key, value, groups, scaling, protect, valid=None):
    """query [B, H, T, hd] at absolute indices 0..T-1; key, value [B, KV, T, hd]; protect [B] index or -1; valid [B, T]."""
    batch, heads, length, hd = query.shape
    out = torch.zeros_like(query)
    for b in range(batch):
        filled = key[b:b + 1] if valid is None else e14._fill_padded_tokens(key[b:b + 1], valid[b:b + 1])
        for t in range(length):
            done = t // CHUNK * CHUNK
            k_eff = key[b, :, :t + 1].clone()
            if done:
                piece = filled[0, :, :done].transpose(-1, -2).contiguous()
                k_eff[:, :done] = base.dynamic_asym_int4(piece, e14.K_TOKEN_GROUP)[0].transpose(-1, -2)
            v_eff = value[b, :, :t + 1].clone()
            old = max(t + 1 - CHUNK, 0)
            if old:
                v_eff[:, :old] = base.dynamic_asym_int4(value[b, :, :old], hd)[0]
            p = int(protect[b])
            if 0 <= p <= t:
                k_eff[:, p], v_eff[:, p] = key[b, :, p], value[b, :, p]
            k_rep, v_rep = k_eff.repeat_interleave(groups, dim=0), v_eff.repeat_interleave(groups, dim=0)
            scores = torch.einsum("hd,htd->ht", query[b, :, t], k_rep) * scaling
            if valid is not None:
                scores = scores.masked_fill(~valid[b, :t + 1].unsqueeze(0), float("-inf"))
            out[b, :, t] = torch.einsum("ht,htd->hd", torch.softmax(scores, dim=-1), v_rep)
    return out


def additive(valid, queries, length):
    causal = torch.arange(length).unsqueeze(0) <= torch.arange(length - queries, length).unsqueeze(1)
    allowed = causal.unsqueeze(0) & valid[:, None, :length]
    return torch.zeros(allowed.shape).masked_fill(~allowed, torch.finfo(torch.float32).min).unsqueeze(1)


def main():
    torch.manual_seed(0)
    Reference = pq_first.wrap(e14.RuntimeHooks, e14)
    Incremental = pq_first.wrap(pq_fast_runtime.build(e14, base, "kivi"), e14)
    report, worst = {}, 0.0

    def close(a, b, what):
        nonlocal worst
        error = float((a - b).abs().max() / b.abs().max().clamp_min(1e-9))
        worst = max(worst, error)
        assert error < 2e-4, (what, error)

    # 1. and 2.: single row, short lengths, both paths, protect 0 and 1, modes A and C
    hd, kv, groups = 16, 2, 3
    module = SimpleNamespace(num_key_value_groups=groups, scaling=hd ** -0.5)
    for length in (31, 32, 33, 64, 65, 100):
        query, key, value = torch.randn(1, kv * groups, length, hd), torch.randn(1, kv, length, hd) * 3, torch.randn(1, kv, length, hd)
        key[:, :, 0] *= 20                      # the first token is an outlier, as in a real model
        plain = hooks_of(e14.RuntimeHooks, hd).attention(module, query, key, value, None)[0].transpose(1, 2)
        for mode in ("A", "C"):
            for protect in (0, 1):
                index = torch.tensor([protect if mode == "C" else -1])
                expected = oracle(query, key, value, groups, module.scaling, index)
                reference = hooks_of(Reference, hd)
                reference.set_first(mode, protect)
                pq_first._STATE["hooks"] = reference
                reference.note_positions(1, length, 0, None, None)
                got = reference.attention(module, query, key, value, None)[0].transpose(1, 2)
                close(got, expected, ("reference", length, mode, protect))
                if mode == "A":
                    assert torch.equal(got, plain), "mode A is not the parent runtime"
                incremental = hooks_of(Incremental, hd)
                incremental.set_first(mode, protect)
                pq_first._STATE["hooks"] = incremental
                incremental.note_positions(1, 1, 0, None, None)
                for t in range(length):
                    if t:
                        incremental.note_positions(1, 1, t, None, None)
                    step = incremental.attention(module, query[:, :, t:t + 1], key[:, :, :t + 1], value[:, :, :t + 1], None)[0]
                    close(step.reshape(1, -1, hd), expected[:, :, t], ("incremental", length, mode, protect, t))
                if mode == "C":          # no other position's quantized K or V changed
                    base_run = hooks_of(Incremental, hd)
                    base_run.set_first("A")
                    pq_first._STATE["hooks"] = base_run
                    for t in range(length):
                        base_run.note_positions(1, 1, t, None, None)
                        base_run.attention(module, query[:, :, t:t + 1], key[:, :, :t + 1], value[:, :, :t + 1], None)
                    for name, source in (("kq", key), ("vq", value)):
                        mine, theirs = incremental.side[id(module)][name], base_run.side[id(module)][name]
                        keep = torch.ones(mine.shape[-2], dtype=torch.bool)
                        if protect < mine.shape[-2]:
                            keep[protect] = False
                            assert torch.equal(mine[:, :, protect], source[:, :, protect]), "the protected position is not the run's own value"
                        assert torch.equal(mine[:, :, keep], theirs[:, :, keep]), "another position changed"
    report["short_lengths"] = "31, 32, 33, 64, 65, 100: reference and incremental paths equal the oracle; mode A bitwise equal to the parent"
    # 3. the 4096 boundary: the last queries of a 4098-token context
    hd, kv, groups, length = 8, 1, 2, 4098
    module = SimpleNamespace(num_key_value_groups=groups, scaling=hd ** -0.5)
    query, key, value = torch.randn(1, kv * groups, length, hd), torch.randn(1, kv, length, hd) * 3, torch.randn(1, kv, length, hd)
    key[:, :, 0] *= 20
    for mode, protect in (("C", 0), ("C", 1), ("A", 0)):
        index = torch.tensor([protect if mode == "C" else -1])
        tail = slice(4090, length)
        expected = torch.stack([oracle(query[:, :, :t + 1], key[:, :, :t + 1], value[:, :, :t + 1], groups, module.scaling, index)[:, :, t]
                                for t in range(4090, length)], dim=2) if False else None
        # oracle rows one at a time (the full loop over 4098 queries is not needed)
        rows = []
        for t in range(4090, length):
            done = t // CHUNK * CHUNK
            k_eff = key[0, :, :t + 1].clone()
            k_eff[:, :done] = base.dynamic_asym_int4(key[0, :, :done].transpose(-1, -2).contiguous(), e14.K_TOKEN_GROUP)[0].transpose(-1, -2)
            v_eff = value[0, :, :t + 1].clone()
            v_eff[:, :t + 1 - CHUNK] = base.dynamic_asym_int4(value[0, :, :t + 1 - CHUNK], hd)[0]
            if mode == "C":
                k_eff[:, protect], v_eff[:, protect] = key[0, :, protect], value[0, :, protect]
            scores = torch.einsum("hd,htd->ht", query[0, :, t], k_eff.repeat_interleave(groups, dim=0)) * module.scaling
            rows.append(torch.einsum("ht,htd->hd", torch.softmax(scores, dim=-1), v_eff.repeat_interleave(groups, dim=0)))
        expected = torch.stack(rows, dim=1).unsqueeze(0)
        reference = hooks_of(Reference, hd)
        reference.set_first(mode, protect)
        pq_first._STATE["hooks"] = reference
        reference.note_positions(1, length, 0, None, None)
        got = reference.attention(module, query[:, :, tail], key, value, None)[0].transpose(1, 2)      # queries 4090.. with the whole context
        close(got, expected, ("reference 4096", mode, protect))
        incremental = hooks_of(Incremental, hd)
        incremental.set_first(mode, protect)
        pq_first._STATE["hooks"] = incremental
        incremental.note_positions(1, 4090, 0, None, None)                 # prefill of 4090 tokens, then token by token
        for number, t in enumerate(range(4090, length)):
            incremental.note_positions(1, 1, t, None, None)
            step = incremental.attention(module, query[:, :, t:t + 1], key[:, :, :t + 1], value[:, :, :t + 1], None)[0]
            close(step.reshape(1, -1, hd), expected[:, :, number], ("incremental 4096", mode, protect, t))
    report["window_4096"] = "queries 4090..4097 (context 4091..4098): both paths equal the oracle"
    # 4. left-padded batch: the protected position is each row's first valid token; compaction
    hd, kv, groups, length, pads = 16, 2, 2, 70, 5
    module = SimpleNamespace(num_key_value_groups=groups, scaling=hd ** -0.5)
    query, key, value = torch.randn(2, kv * groups, length, hd), torch.randn(2, kv, length, hd) * 3, torch.randn(2, kv, length, hd)
    valid = torch.ones(2, length, dtype=torch.bool)
    valid[0, :pads] = False
    key[0, :, pads] *= 20
    key[1, :, 0] *= 20
    positions = (valid.long().cumsum(-1) - 1).clamp_(min=0)
    for protect in (0, 1):
        expected = oracle(query, key, value, groups, module.scaling, torch.tensor([pads + protect, protect]), valid)
        reference = hooks_of(Reference, hd)
        reference.set_first("C", protect)
        pq_first._STATE["hooks"] = reference
        reference.note_positions(2, length, 0, positions, valid.long())
        assert reference.protect_index.tolist() == [pads + protect, protect]
        got = reference.attention(module, query, key, value, additive(valid, length, length))[0].transpose(1, 2)
        close(got[0, :, pads:], expected[0, :, pads:], ("padded row", protect))
        close(got[1], expected[1], ("full row", protect))
        incremental = hooks_of(Incremental, hd)
        incremental.set_first("C", protect)
        pq_first._STATE["hooks"] = incremental
        incremental.note_positions(2, 40, 0, positions[:, :40], valid.long())
        for t in range(40, length):
            incremental.note_positions(2, 1, t, positions[:, t:t + 1], valid.long())
            step = incremental.attention(module, query[:, :, t:t + 1], key[:, :, :t + 1], value[:, :, :t + 1], additive(valid, 1, t + 1))[0]
            close(step.reshape(2, -1, hd), expected[:, :, t], ("incremental padded", protect, t))
            if t == 50:                                  # the first row ends: the batch is compacted to the second row
                break
        incremental.select(torch.tensor([1]))
        assert incremental.protect_index.tolist() == [protect]
        for t in range(51, length):
            incremental.note_positions(1, 1, t, positions[1:, t:t + 1], valid[1:].long())
            step = incremental.attention(module, query[1:, :, t:t + 1], key[1:, :, :t + 1], value[1:, :, :t + 1], None)[0]
            close(step.reshape(1, -1, hd), expected[1:, :, t], ("after compaction", protect, t))
    report["padding_and_compaction"] = "left-padded batch of 2 and compaction to 1 row: equal to the oracle"
    # 5. the position is absolute: a later call never sets it; a new sequence resets it
    hooks = hooks_of(Reference, 16)
    hooks.set_first("D", 0)
    hooks.note_positions(1, 10, 0, None, None)
    assert hooks.protect_index.tolist() == [0] and hooks.call_first is not None and hooks.call_first[0].tolist() == [True] + [False] * 9
    hooks.note_positions(1, 1, 10, torch.tensor([[10]]), None)
    assert hooks.call_first is None and hooks.protect_index.tolist() == [0]
    hooks.note_positions(1, 512, 4096, None, None)                # a later 512-token chunk, a 4096-token window boundary
    assert hooks.call_first is None and hooks.protect_index.tolist() == [0]
    report["absolute_position"] = "later calls, chunks and the 4096 boundary do not set the position"
    # 6. the A4 bypass of the q/k/v input
    hooks = hooks_of(Reference, 16)
    qkv, other = torch.nn.Linear(256, 4), torch.nn.Linear(256, 4)
    hooks.qkv_ids = {id(qkv)}
    x = torch.randn(2, 12, 256)
    hooks.set_first("A")
    hooks.note_positions(2, 12, 0, positions[:, :12], valid.long())
    quantized = hooks.quantize_input(qkv, (x,))[0]
    for mode, protect in (("B", 0), ("B", 1), ("D", 0)):
        hooks.set_first(mode, protect)
        hooks.note_positions(2, 12, 0, positions[:, :12], valid.long())
        mixed = hooks.quantize_input(qkv, (x,))[0]
        keep = torch.ones(2, 12, dtype=torch.bool)
        keep[0, pads + protect] = keep[1, protect] = False
        assert torch.equal(mixed[keep], quantized[keep]) and torch.equal(mixed[~keep], x[~keep]) and not torch.equal(quantized[~keep], x[~keep])
        assert torch.equal(hooks.quantize_input(other, (x,))[0], quantized), "another entry was bypassed"
    hooks.set_first("C")
    hooks.note_positions(2, 12, 0, positions[:, :12], valid.long())
    assert torch.equal(hooks.quantize_input(qkv, (x,))[0], quantized)
    report["a4_bypass"] = "only the protected position of the q/k/v input is left unquantized; o / gate / up / down inputs unchanged"
    report["worst_relative_difference_to_the_oracle"] = worst
    print(report)
    print("PASS")


if __name__ == "__main__":
    main()
