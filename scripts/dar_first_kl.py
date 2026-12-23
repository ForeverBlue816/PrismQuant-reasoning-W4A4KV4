#!/usr/bin/env python3
"""Two-by-two of the first position (configs/dar/amendment_8.json): fixed-prefix KL to BF16 of the complete W4A4KV4
runtime with a real continuous cache, for the groups of scripts/pq_first.py.

  A   A4 at the shared q/k/v input, C0's K4 V4 (the complete baseline)
  B   no A4 at the q/k/v input of the protected position, every layer
  C   the protected position keeps its K and V as they were before cache quantization
  D   B and C
  B1, C1, D1   the same protection at absolute position 1 (equal-cost control)
  A_repeat     A again (the runtime must be deterministic on one device)

One sequence at a time through the reference (non-incremental) runtime in 512-token chunks, as scripts/dar_wak.py; the
targets are all positions (prompt and generated part are separated by measure_start in the report). One file per
sequence: <out>/<id>.npz with kl_<pass>, agree_<pass>, nll_<pass> over the targets j = 0 .. len - 2 (token j + 1).
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
EXP = HERE.parent
sys.path.insert(0, str(HERE))
import r2_measure as rm  # noqa: E402
import rq_common as rq  # noqa: E402
from dar_wak import forward  # noqa: E402

PASSES = {"A": ("A", 0), "B": ("B", 0), "C": ("C", 0), "D": ("D", 0), "B1": ("B", 1), "C1": ("C", 1), "D1": ("D", 1), "A_repeat": ("A", 0)}


@torch.inference_mode()
def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="m2")
    parser.add_argument("--tag", default="zall")
    parser.add_argument("--passes", nargs="+", default=list(PASSES), choices=list(PASSES))
    parser.add_argument("--sequences", help="jsonl with id, ids, measure_start (default: the model's selection set)")
    parser.add_argument("--rows", type=int)
    parser.add_argument("--chunk", type=int, default=512)
    parser.add_argument("--out", required=True)
    cli = parser.parse_args()
    out = EXP / cli.out
    out.mkdir(parents=True, exist_ok=True)
    os.environ["RQ_FAST_RUNTIME"] = "0"
    import pq_first
    import pq_pipeline
    model, hooks, info = pq_pipeline.load_runtime(cli.model, cli.tag, "w4a4kv4_firstA")
    reference = rm.load_reference(argparse.Namespace(model=cli.model), "default")
    rows = [json.loads(line) for line in open(EXP / (cli.sequences or f"data/dar/{cli.model}_selection.jsonl"))][:cli.rows]
    config = model.config
    cost = pq_first.extra_bytes(config.num_hidden_layers, config.num_key_value_heads, config.hidden_size // config.num_attention_heads)
    meta = {"command": " ".join(sys.argv), "args": vars(cli), "quantized": info, "passes": {name: PASSES[name] for name in cli.passes},
            "reference": "BF16, default attention", "sequences": [row["id"] for row in rows], "extra_cache_bytes_per_sequence": cost,
            "started": time.strftime("%F %T"), **rq.environment_record()}
    (out / "meta.json").write_text(json.dumps(meta, indent=1, default=str))
    saved = EXP / f"runs/dar/wak/{cli.model}_zero_{cli.tag}"
    started, checks = time.time(), []
    for count, row in enumerate(rows):
        target = out / f"{row['id']}.npz"
        if target.exists():
            continue
        ids, first = row["ids"], row["measure_start"]
        tensor = torch.tensor(ids, dtype=torch.long)
        nxt = tensor[1:].to("cuda").unsqueeze(1)
        log_ref = torch.empty((len(ids) - 1, reference.lm_head.out_features), dtype=torch.float32, device="cuda")
        for low, hidden in forward(reference, tensor, cli.chunk, 1):
            log_ref[low:low + hidden.shape[0]] = torch.log_softmax(reference.lm_head(hidden).float(), dim=-1)
        store = {"nll_bf16": -log_ref.gather(1, nxt).squeeze(1)}
        stats = {}
        for name in cli.passes:
            hooks.set_first(*PASSES[name])
            hooks.first_stats = {key: 0 for key in hooks.first_stats}
            kl, agree, nll = [], [], []
            for low, hidden in forward(model, tensor, cli.chunk, 1):
                a = log_ref[low:low + hidden.shape[0]]
                c = torch.log_softmax(model.lm_head(hidden).float().to("cuda"), dim=-1)
                kl.append((a.exp() * (a - c)).sum(-1))
                agree.append(a.argmax(-1) == c.argmax(-1))
                nll.append(-c.gather(1, nxt[low:low + hidden.shape[0]]).squeeze(1))
            store[f"kl_{name}"], store[f"agree_{name}"], store[f"nll_{name}"] = torch.cat(kl), torch.cat(agree), torch.cat(nll)
            stats[name] = dict(hooks.first_stats)
        hooks.set_first("A", 0)
        arrays = {key: value.double().cpu().numpy().astype(np.float32) for key, value in store.items()}
        check = {"id": row["id"], "tokens": len(ids), "measure_start": first, "stats": stats}
        if "A_repeat" in cli.passes and "A" in cli.passes:
            check["repeat_bitwise_equal"] = bool(np.array_equal(arrays["kl_A"], arrays["kl_A_repeat"]))
        for name in ("B", "D"):      # the bypass must have happened once per q/k/v projection and layer, and change the output
            if name in cli.passes:
                check[f"{name}_bypassed_values"] = stats[name]["a_bypassed"]
        for name in cli.passes:
            if name not in ("A", "A_repeat") and "A" in cli.passes:
                check[f"{name}_differs_from_A"] = bool(not np.array_equal(arrays["kl_A"], arrays[f"kl_{name}"]))
        if "A" in cli.passes and (saved / f"{row['id']}.npz").exists():      # the same checkpoint in scripts/dar_wak.py (measured part)
            before = np.load(saved / f"{row['id']}.npz")["kl_W4A4K4"].astype(np.float64)
            mine = arrays["kl_A"][first - 1:].astype(np.float64)
            if before.shape == mine.shape:
                check["existing_full_kl"] = float(before.mean())
                check["A_generated_kl"] = float(mine.mean())
        checks.append(check)
        np.savez_compressed(target, measure_start=first, **arrays)
        with open(out / "checks.jsonl", "a") as handle:
            handle.write(json.dumps(check) + "\n")
        line = " ".join(f"{name} {arrays['kl_' + name][first - 1:].mean():.4f}" for name in cli.passes)
        print(f"[dar_first_kl] {count + 1}/{len(rows)} {row['id']} {len(ids)} tokens KL (generated part) {line} "
              f"{(time.time() - started) / 60:.1f} min", flush=True)
        del log_ref, store
        torch.cuda.empty_cache()
    if not cli.rows:
        (out / "DONE").write_text(time.strftime("%F %T"))


if __name__ == "__main__":
    main()
