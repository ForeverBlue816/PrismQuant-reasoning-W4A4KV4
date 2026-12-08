#!/usr/bin/env python3
"""Decode-step cost against context length (ms/step and peak GPU memory), to size the eval jobs.

Prefills a batch with the first L tokens of a long saved trace, then times single-token steps.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import rq_common as rq  # noqa: E402
from gen_eval import load_backend  # noqa: E402


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--backend", required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--checkpoint")
    parser.add_argument("--quant-config", default="w4a4kv4")
    parser.add_argument("--traces", required=True)
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--lengths", default="2048,8192,16384,32000")
    parser.add_argument("--steps", type=int, default=20)
    args = parser.parse_args()
    traces = str(Path(args.traces).resolve())
    model, tokenizer, _info = load_backend(args)
    longest = max((json.loads(line) for line in open(traces) if line.strip()), key=lambda row: row["n_tokens"])
    ids = tokenizer(longest["prompt"], add_special_tokens=False)["input_ids"] + longest["output_ids"]
    device = model.model.embed_tokens.weight.device
    for length in (int(part) for part in args.lengths.split(",")):
        length = min(length, len(ids) - args.steps - 1)
        torch.cuda.reset_peak_memory_stats()
        cache = rq._new_cache()
        for start in range(0, length, 1024):   # prefill in chunks
            piece = torch.tensor(ids[start:min(start + 1024, length)], device=device).repeat(args.batch, 1)
            positions = torch.arange(start, start + piece.shape[1], device=device).repeat(args.batch, 1)
            mask = torch.ones((args.batch, start + piece.shape[1]), dtype=torch.long, device=device)
            _logits, cache = rq._backbone_step(model, piece, mask, positions, cache)
        torch.cuda.synchronize()
        started = time.time()
        for step in range(args.steps):
            now = length + step
            token = torch.tensor(ids[now:now + 1], device=device).repeat(args.batch, 1)
            positions = torch.full((args.batch, 1), now, device=device)
            mask = torch.ones((args.batch, now + 1), dtype=torch.long, device=device)
            _logits, cache = rq._backbone_step(model, token, mask, positions, cache)
        torch.cuda.synchronize()
        print(json.dumps({"backend": args.backend, "batch": args.batch, "context": length,
                          "ms_per_step": round((time.time() - started) / args.steps * 1000, 1),
                          "peak_gb": round(torch.cuda.max_memory_allocated() / 2 ** 30, 2)}), flush=True)
        del cache
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
