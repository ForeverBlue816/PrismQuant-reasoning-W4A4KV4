#!/usr/bin/env python3
"""E2: KL(p_BF16 || p_quant) per position under teacher forcing.

For each trace, the same tokens (chat prompt + generated trace) are fed to the
BF16 model and to the PrismQuant W4A4KV4 runtime; both run in chunks with a KV
cache, so the quantized model sees exactly the cache it would see when decoding.
KL is taken over the full vocabulary at temperature 1 for every generated
position t (the distribution that predicts generated token t; t = 0 is the first
token after the prompt), then averaged per position bucket over all tokens of
all traces.

  --traces NAME=path ...   one or more trace sets (e.g. a=BF16 traces, b=own traces)
"""
from __future__ import annotations

import argparse
import json
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import rq_common as rq  # noqa: E402
from gen_eval import subset_indices  # noqa: E402

BUCKETS = [(0, 512, "0-512"), (512, 1024, "512-1K"), (1024, 2048, "1K-2K"), (2048, 4096, "2K-4K"),
           (4096, 10 ** 9, "4K+")]


def e2_indices(model_key: str, exp_root: Path, count: int = 50) -> list[int]:
    path = exp_root / "configs" / f"{model_key}_e2_subset_seed0_{count}.json"
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        picks = sorted(random.Random(0).sample(subset_indices(model_key, exp_root), count))
        path.write_text(json.dumps({"seed": 0, "rule": f"sorted(random.Random(0).sample(eval_indices, {count}))",
                                    "indices": picks}))
    return json.loads(path.read_text())["indices"]


@torch.inference_mode()
def forced_kl(reference, quantized, ids: list[int], n_prompt: int, chunk: int) -> dict[str, np.ndarray]:
    from transformers import DynamicCache
    ref_device = reference.model.embed_tokens.weight.device
    q_device = quantized.model.embed_tokens.weight.device
    ref_cache, q_cache = DynamicCache(), DynamicCache()
    kl, nll_ref, nll_q, agree = [], [], [], []
    total = len(ids)
    tensor = torch.tensor(ids, dtype=torch.long)
    for start in range(0, total, chunk):
        piece = tensor[start:start + chunk].unsqueeze(0)
        positions = torch.arange(start, start + piece.shape[1]).unsqueeze(0)
        out = reference.model(input_ids=piece.to(ref_device), position_ids=positions.to(ref_device),
                              past_key_values=ref_cache, use_cache=True)
        ref_cache = out.past_key_values
        log_ref = torch.log_softmax(reference.lm_head(out.last_hidden_state[0]).float(), dim=-1)
        out = quantized.model(input_ids=piece.to(q_device), position_ids=positions.to(q_device),
                              past_key_values=q_cache, use_cache=True)
        q_cache = out.past_key_values
        log_q = torch.log_softmax(quantized.lm_head(out.last_hidden_state[0]).float(), dim=-1).to(log_ref.device)
        del out
        # logits at input position j predict token j + 1
        first = max(n_prompt - 1 - start, 0)
        last = min(piece.shape[1], total - 1 - start)
        if last > first:
            a, b = log_ref[first:last], log_q[first:last]
            kl.append((a.exp() * (a - b)).sum(-1).double().cpu())
            target = tensor[start + first + 1:start + last + 1].to(a.device).unsqueeze(1)
            nll_ref.append(-a.gather(1, target).squeeze(1).double().cpu())
            nll_q.append(-b.gather(1, target).squeeze(1).double().cpu())
            agree.append((a.argmax(-1) == b.argmax(-1)).cpu())
        del log_ref, log_q
    del ref_cache, q_cache
    torch.cuda.empty_cache()
    return {"kl": torch.cat(kl).numpy(), "nll_bf16": torch.cat(nll_ref).numpy(),
            "nll_quant": torch.cat(nll_q).numpy(), "top1_agree": torch.cat(agree).numpy()}


def summarize(per_trace: dict[int, dict[str, np.ndarray]]) -> list[dict]:
    rows = []
    for low, high, label in BUCKETS:
        kls, agrees, n_traces, trace_means = [], [], 0, []
        for arrays in per_trace.values():
            part = arrays["kl"][low:high]
            if part.size:
                kls.append(part)
                agrees.append(arrays["top1_agree"][low:high])
                trace_means.append(float(part.mean()))
                n_traces += 1
        if kls:
            pooled = np.concatenate(kls)
            rows.append({"bucket": label, "mean_kl": float(pooled.mean()), "median_kl": float(np.median(pooled)),
                         "mean_of_trace_means": float(np.mean(trace_means)), "tokens": int(pooled.size),
                         "traces": n_traces, "top1_agreement": float(np.concatenate(agrees).mean())})
        else:
            rows.append({"bucket": label, "mean_kl": None, "median_kl": None, "mean_of_trace_means": None,
                         "tokens": 0, "traces": 0, "top1_agreement": None})
    return rows


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True, choices=list(rq.MODELS))
    parser.add_argument("--checkpoint", required=True, help="PrismQuant calibration tag, e.g. c0")
    parser.add_argument("--traces", nargs="+", required=True, help="NAME=trace.jsonl[,more.jsonl]")
    parser.add_argument("--out", required=True)
    parser.add_argument("--count", type=int, default=50)
    parser.add_argument("--chunk", type=int, default=512)
    args = parser.parse_args()
    exp_root = Path(__file__).resolve().parent.parent
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    picks = e2_indices(args.model, exp_root, args.count)

    from transformers import AutoModelForCausalLM, AutoTokenizer
    import pq_pipeline
    model_path = rq.snapshot_path(rq.MODELS[args.model]["id"])
    tokenizer = AutoTokenizer.from_pretrained(model_path)
    reference = AutoModelForCausalLM.from_pretrained(model_path, torch_dtype=torch.bfloat16).cuda().eval()
    quantized, hooks, info = pq_pipeline.load_runtime(args.model, args.checkpoint, "w4a4kv4")
    meta = {"command": " ".join(sys.argv), "problems": picks, "chunk": args.chunk, "quantized": info,
            "buckets": [label for _, _, label in BUCKETS], **rq.environment_record()}
    for spec in args.traces:
        name, paths = spec.split("=", 1)
        rows = {}
        for path in paths.split(","):
            for line in open(path):
                if line.strip():
                    row = json.loads(line)
                    rows[row["idx"]] = row
        per_trace = {}
        started = time.time()
        for count, idx in enumerate(picks):
            row = rows[idx]
            prompt_ids = tokenizer(row["prompt"], add_special_tokens=False)["input_ids"]
            ids = prompt_ids + list(row["output_ids"])
            per_trace[idx] = forced_kl(reference, quantized, ids, len(prompt_ids), args.chunk)
            print(f"[e2:{name}] {count + 1}/{len(picks)} idx {idx} tokens {len(row['output_ids'])} "
                  f"mean KL {per_trace[idx]['kl'].mean():.4f} {(time.time() - started) / 60:.1f} min", flush=True)
        np.savez_compressed(out_dir / f"per_position_{name}.npz",
                            **{f"{key}_{idx}": value for idx, arrays in per_trace.items() for key, value in arrays.items()})
        summary = {"set": name, "traces": paths, "n_traces": len(per_trace),
                   "trace_lengths": {str(idx): int(arrays["kl"].size) for idx, arrays in per_trace.items()},
                   "overall_mean_kl": float(np.concatenate([a["kl"] for a in per_trace.values()]).mean()),
                   "buckets": summarize(per_trace)}
        (out_dir / f"summary_{name}.json").write_text(json.dumps(summary, indent=2))
        print(json.dumps(summary["buckets"], indent=1), flush=True)
    (out_dir / "meta.json").write_text(json.dumps(meta, indent=2, default=str))
    hooks.close()


if __name__ == "__main__":
    main()
