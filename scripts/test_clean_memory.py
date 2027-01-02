"""CPU, seconds: the second reading of a block in scripts/pq_second_look.py on random K, V, Q with left padding and a row that
leaves. (1) The block pass against a plain loop over its positions; (2) every later step bitwise equal to pq_fast_runtime on
the full cache with the same replaced keys and values. test_clean_memory.py"""
import sys
import types
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parents[1] / "research")]
from nar import e14_w4a4kv4 as e14, experiment as base  # noqa: E402
from transformers import DynamicCache  # noqa: E402
import pq_fast_runtime  # noqa: E402
import pq_lean_runtime  # noqa: E402
import pq_second_look  # noqa: E402

torch.set_num_threads(2)
Fast = pq_fast_runtime.build(e14, base, "kivi")
LOW = torch.finfo(torch.float32).min


def make(cls):
    h = cls.__new__(cls)
    h.side, h.rotations = {}, types.SimpleNamespace(head_dim=16)
    return h


for width, pads, size in ((60, [0, 5, 37, 50], 32), (96, [0, 20, 64, 90], 32), (95, [0, 0, 0, 0], 32), (60, [0, 5, 37, 50], 8), (95, [0, 20, 64, 90], 8), (70, [0, 0, 9, 1], 16)):
    torch.manual_seed(width)
    a, b = make(Fast), make(pq_second_look.wrap(pq_lean_runtime.wrap(Fast, e14)))
    module = types.SimpleNamespace(layer_idx=0, num_key_value_groups=2, scaling=0.25)
    ca, cb, rows, pad, same, worst, since, blocks = DynamicCache(), b.new_cache(), 4, torch.tensor(pads), True, 0.0, 0, 0
    for t in range(200):
        n, length = (width if t == 0 else 1), width + t
        k, v, q = torch.randn(rows, 2, n, 16), torch.randn(rows, 2, n, 16), torch.randn(rows, 4, n, 16)
        seen = torch.arange(length)[None] >= pad[:, None]
        mask = torch.zeros(rows, 1, n, length).masked_fill(~seen[:, None, None, :], LOW)
        if n > 1:
            mask = mask.masked_fill(torch.arange(length)[None] > torch.arange(n)[:, None], LOW)
        x, y = a.attention(module, q, *ca.update(k, v, 0), mask)[0], b.attention(module, q, *cb.update(k, v, 0), mask)[0]
        same &= bool(torch.equal(x[:, -1], y[:, -1]))
        since += t > 0
        if t and length % size == 0:
            m, since = since, 0
            k, v, q = torch.randn(rows, 2, m, 16), torch.randn(rows, 2, m, 16), torch.randn(rows, 4, m, 16)
            la, lb = ca.layers[0], cb.layers[0]
            la.keys, la.values = torch.cat([la.keys[..., :-m, :], k], -2), torch.cat([la.values[..., :-m, :], v], -2)
            lb.keys, lb.values = lb.keys[..., :-m, :], lb.values[..., :-m, :]
            b.rewriting = True
            block = torch.zeros(rows, 1, m, length).masked_fill(~seen[:, None, None, :], LOW)
            got = b.attention(module, q, *cb.update(k, v, 0), block)[0]                         # [rows, m, heads, 16]
            b.rewriting = False
            low, kq, vq = max(length - 32, 0), a.side[id(module)]["kq"], a.side[id(module)]["vq"]
            ready, held = b.side[id(module)]["kq"].shape[-2], min(vq.shape[-2], low)
            assert ready <= length - m and kq.shape[-2] >= ready
            K = torch.cat([kq[..., :ready, :], la.keys[..., ready:, :]], -2)
            V = torch.cat([vq[..., :held, :], a._value_qdq(module, la.values[..., held:low, :]), la.values[..., low:, :]], -2)
            for s in range(m):
                at = length - m + s
                for h in range(4):
                    w = torch.einsum("rd,rld->rl", q[:, h, s], K[:, h // 2]) * 0.25
                    w = w.masked_fill(~seen | (torch.arange(length)[None] > at), LOW).softmax(-1)
                    want, ok = torch.einsum("rl,rld->rd", w, V[:, h // 2]), pad <= at
                    worst = max(worst, float((got[:, s, h] - want)[ok].abs().max()))
            blocks += 1
        assert ca.get_seq_length() == cb.get_seq_length() == length
        if t == 77:
            keep = torch.tensor([0, 2, 3])
            for thing in (ca, cb):
                thing.batch_select_indices(keep)
            a.select(keep), b.select(keep)
            rows, pad = 3, pad[keep]
    print("width", width, "block", size, "| blocks written again", blocks, "| largest difference from the loop", f"{worst:.1e}", "| all single steps identical:", same)
    assert same and worst < 1e-5 and blocks >= 5
print("PASSED")
