"""CPU, seconds: the attention of pq_lean_runtime against pq_fast_runtime on random K, V, Q with left padding and a row
that leaves the batch; outputs have to be bitwise equal at every step. test_lean_kv.py"""
import os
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

torch.set_num_threads(2)
Fast = pq_fast_runtime.build(e14, base, "kivi")


def make(cls):
    h = cls.__new__(cls)
    h.side, h.rotations = {}, types.SimpleNamespace(head_dim=16)
    return h


for width, pads in ((60, [0, 5, 37, 50]), (180, [0, 20, 64, 131]), (97, [0, 0, 0, 0])):
    torch.manual_seed(width)
    a, b = make(Fast), make(pq_lean_runtime.wrap(Fast, e14))
    module = types.SimpleNamespace(layer_idx=0, num_key_value_groups=2, scaling=0.25)
    ca, cb, rows, pad, same = DynamicCache(), b.new_cache(), 4, torch.tensor(pads), True
    for t in range(260):
        n, length = (width if t == 0 else 1), width + t
        k, v, q = torch.randn(rows, 2, n, 16), torch.randn(rows, 2, n, 16), torch.randn(rows, 4, n, 16)
        seen = torch.arange(length)[None] >= pad[:, None]
        mask = torch.zeros(rows, 1, n, length).masked_fill(~seen[:, None, None, :], torch.finfo(torch.float32).min)
        x = a.attention(module, q, *ca.update(k, v, 0), mask)[0]
        y = b.attention(module, q, *cb.update(k, v, 0), mask)[0]
        # positions of the prompt pass that are padding see nothing and are not compared
        same &= bool(torch.equal(x[:, -1], y[:, -1])) and bool(x[:, -1].isfinite().all())
        assert ca.get_seq_length() == cb.get_seq_length() == length
        if t == 130:
            keep = torch.tensor([0, 2, 3])
            for thing in (ca, cb):
                thing.batch_select_indices(keep)
            a.select(keep), b.select(keep)
            rows, pad = 3, pad[keep]
    print("width", width, "identical at 260 steps:", same, "| full-precision tokens kept", cb.layers[0].keys.shape[-2], "of", length)
    assert same and cb.layers[0].keys.shape[-2] <= 64
print("PASSED")
