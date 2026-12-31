#!/usr/bin/env python3
"""Generate MATH-500 traces with one of the three backends.

  --backend bf16        the base model in bfloat16
  --backend flatquant   FlatQuant fake-quant model rebuilt from saved matrices
  --backend prismquant  PrismQuant reference runtime on a calibrated checkpoint

Each run writes <out>/traces[.shardI-N].jsonl plus a meta file with the exact
command, versions and settings.
"""
from __future__ import annotations

import argparse
import json
import os
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import rq_common as rq  # noqa: E402


def subset_indices(model_key: str, exp_root: Path, everything: bool = False) -> list[int]:
    """M1, M3: all 500. M2: a fixed 200-problem subset, seed 0, indices saved (round 1); all 500 with --all-problems."""
    if model_key != "m2" or everything:
        return list(range(500))
    path = exp_root / "configs" / "m2_subset_seed0_200.json"
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        picks = sorted(random.Random(0).sample(range(500), 200))
        path.write_text(json.dumps({"seed": 0, "rule": "sorted(random.Random(0).sample(range(500), 200))",
                                    "indices": picks}))
    return json.loads(path.read_text())["indices"]


def load_backend(args):
    from transformers import AutoModelForCausalLM, AutoTokenizer
    model_path = rq.snapshot_path(rq.MODELS[args.model]["id"])
    tokenizer = AutoTokenizer.from_pretrained(model_path)
    info = {"model_id": rq.MODELS[args.model]["id"], "model_path": model_path}
    if args.backend == "bf16":
        extra = {"attn_implementation": args.bf16_attention} if args.bf16_attention else {}
        model = AutoModelForCausalLM.from_pretrained(model_path, torch_dtype=torch.bfloat16, **extra).cuda().eval()
        info["attention"] = args.bf16_attention or "default"
    elif args.backend == "flatquant":
        import fq_backend
        model, extra = fq_backend.load(args, model_path)
        info.update(extra)
    elif args.backend == "prismquant":
        import pq_backend
        model, extra = pq_backend.load(args, model_path)
        info.update(extra)
    else:
        raise ValueError(args.backend)
    return model, tokenizer, info


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--backend", required=True, choices=["bf16", "flatquant", "prismquant"])
    parser.add_argument("--model", required=True, choices=list(rq.MODELS))
    parser.add_argument("--out", required=True)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--max-new-tokens", type=int, required=True)
    parser.add_argument("--shard", default="0/1")
    parser.add_argument("--limit", type=int, help="smoke test: first N problems of the shard")
    parser.add_argument("--data", default="math500", help="math500, or a JSONL of {idx, problem, answer}")
    parser.add_argument("--checkpoint", help="flatquant: matrix dir; prismquant: run tag")
    parser.add_argument("--quant-config", default="w4a4kv4",
                        help="prismquant: w4a4kv4 | w4a4kv16 | w4a16kv4 | w4a4kv4_acttoken | w4a4kv4_kvtoken")
    parser.add_argument("--fq-variant", choices=["kv16", "k16v4", "k4v16", "a16", "fp32"],
                        help="flatquant only: quantizers switched off at run time, or float32 arithmetic (round 2, P2)")
    parser.add_argument("--bf16-attention", choices=["eager"],
                        help="bf16 only: transformers' eager attention instead of the default (round 2 control)")
    parser.add_argument("--intervention", help="round 2, parts B and C: JSON read by scripts/r2_intervene.py")
    parser.add_argument("--subset-file", help="math500 only: JSON with an 'indices' list to restrict to")
    parser.add_argument("--all-problems", action="store_true",
                        help="M2: all of MATH-500 instead of the round-1 subset of 200 (generalization phase 1)")
    parser.add_argument("--swap", choices=["U", "V"],
                        help="round 2 swap test: BF16 runs next to the quantized backend on the same prefix. U: sample "
                             "from the quantized model at steps where BF16 is uncertain, from BF16 otherwise; V: the reverse")
    parser.add_argument("--lean-kv", action="store_true",
                        help="prismquant: no full-precision copy of old K and V (scripts/pq_lean_runtime.py); same tokens, larger batches")
    parser.add_argument("--swap-threshold", help="JSON with 'threshold' (scripts/r2_swap.py threshold)")
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    random.seed(args.seed)
    exp_root = Path(__file__).resolve().parent.parent
    out_dir = Path(args.out).resolve()   # the FlatQuant backend changes the working directory
    out_dir.mkdir(parents=True, exist_ok=True)
    shard, shards = (int(part) for part in args.shard.split("/"))
    if args.data == "math500":
        rows = rq.load_math500()
        wanted = set(subset_indices(args.model, exp_root, args.all_problems))
        if args.subset_file:
            wanted &= set(json.loads(Path(args.subset_file).read_text())["indices"])
        items = [row for row in rows if row["idx"] in wanted]
    else:
        items = [json.loads(line) for line in open(args.data) if line.strip()]
    items = [item for position, item in enumerate(items) if position % shards == shard]
    if args.limit:
        items = items[:args.limit]
    if args.lean_kv:
        os.environ["RQ_LEAN_KV"] = "1"
    model, tokenizer, info = load_backend(args)
    if args.lean_kv:
        import pq_lean_runtime
        info["lean_kv"] = pq_lean_runtime.attach(rq, model._rq_hooks)
    sampling = dict(rq.MODELS[args.model]["sampling"])
    if args.intervention:
        import r2_intervene
        info["intervention"] = r2_intervene.apply(model, str((exp_root / args.intervention).resolve()), args.seed)
        if "temperature" in info["intervention"]:
            sampling["temperature"] = info["intervention"]["temperature"]
    if args.swap:
        import r2_swap
        threshold = json.loads((exp_root / args.swap_threshold).read_text())["threshold"]
        model = r2_swap.SwapModel(r2_swap.load_bf16(args.model), model, args.swap, threshold)
        info["swap"] = {"mode": args.swap, "threshold": threshold, "threshold_file": args.swap_threshold,
                        "reference": "BF16, default attention"}
    tag = f".shard{shard}-{shards}" if shards > 1 else ""
    meta = {"command": " ".join(sys.argv), "args": vars(args), "sampling": sampling, "backend_info": info,
            "prompt_suffix": rq.MATH_SUFFIX, "n_items": len(items), "started": time.strftime("%F %T"),
            **rq.environment_record()}
    (out_dir / f"meta{tag}.json").write_text(json.dumps(meta, indent=2, default=str))
    rq.run_generation(model, tokenizer, items, out_dir / f"traces{tag}.jsonl", seed=args.seed,
                      batch_size=args.batch_size, max_new_tokens=args.max_new_tokens, **sampling)
    meta["finished"] = time.strftime("%F %T")
    (out_dir / f"meta{tag}.json").write_text(json.dumps(meta, indent=2, default=str))
    (out_dir / f"DONE{tag}").write_text(meta["finished"])


if __name__ == "__main__":
    main()
