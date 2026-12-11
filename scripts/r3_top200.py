#!/usr/bin/env python3
"""Round 3 W0(c) and Addendum T1: per-position logit statistics of a quantized checkpoint against BF16.

The A3 pass stored per-position summaries, not logits, so this pass runs both models again over the same sequences
(teacher forcing) and stores, for every measured position, on the 200 tokens BF16 ranks highest:

  delta = z_quant - z_BF16, p = BF16 distribution renormalized over the 200 tokens
  v     = Var_{i~p}(delta_i)        b = max(delta) - min(delta)        var200 = plain variance of delta over the 200
  kl200 = KL(p || q), q the quantized distribution renormalized over the same tokens

and over the whole vocabulary: kl (BF16 || quantized), p_max and p_next (BF16 probability of its top token and of the
token that follows in the sequence), hes_bf16 and hes_quant (probability mass of the hesitation-word tokens),
agree (same top token).
One file per sequence: <out>/<set>/<id>.t200.npz
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import r2_measure as rm  # noqa: E402
import rq_common as rq  # noqa: E402

TOP = 200


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True, choices=list(rq.MODELS))
    parser.add_argument("--backend", default="prismquant", choices=["prismquant"])
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--variant")
    parser.add_argument("--inputs", required=True, nargs="+")
    parser.add_argument("--chunk", type=int, default=512)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--out", required=True)
    cli = parser.parse_args()
    exp_root = Path(__file__).resolve().parent.parent
    out_root = exp_root / cli.out
    out_root.mkdir(parents=True, exist_ok=True)
    tokenizer, quantized, info, _ = rm.load_quantized(cli)
    reference = rm.load_reference(cli, "default")
    hesitation = torch.tensor(rm.hesitation_ids(tokenizer), device="cuda")
    meta = {"command": " ".join(sys.argv), "args": vars(cli), "quantized": info, "top": TOP,
            "reference": "BF16, default attention", "started": time.strftime("%F %T"), **rq.environment_record()}
    (out_root / "meta.json").write_text(json.dumps(meta, indent=1, default=str))
    started = time.time()
    for path in cli.inputs:
        rows = [json.loads(line) for line in open(exp_root / path) if line.strip()][:cli.limit]
        out_dir = out_root / Path(path).stem
        out_dir.mkdir(exist_ok=True)
        for count, row in enumerate(rows):
            target = out_dir / f"{row['id']}.t200.npz"
            if target.exists():
                continue
            ids, first = row["ids"], row["measure_start"]
            tensor = torch.tensor(ids, dtype=torch.long)
            ref_step, q_step = rm.Stepper(reference), rm.Stepper(quantized)
            store = {key: [] for key in ("kl", "kl200", "v", "b", "var200", "p_max", "p_next", "hes_bf16", "hes_quant", "agree")}
            for start in range(0, len(ids), cli.chunk):
                piece = tensor[start:start + cli.chunk].unsqueeze(0)
                hidden_ref, hidden_q = ref_step(piece, start), q_step(piece, start)
                low = max(first - 1 - start, 0)                    # logits at input position j predict token j + 1
                high = min(piece.shape[1], len(ids) - 1 - start)
                if high <= low:
                    continue
                z_ref = reference.lm_head(hidden_ref[low:high]).float()
                z_q = quantized.lm_head(hidden_q[low:high]).float().to("cuda")
                a, c = torch.log_softmax(z_ref, dim=-1), torch.log_softmax(z_q, dim=-1)
                p_full = a.exp()
                nxt = tensor[start + low + 1:start + high + 1].to("cuda").unsqueeze(1)
                store["kl"].append((p_full * (a - c)).sum(-1))
                store["agree"].append(a.argmax(-1) == c.argmax(-1))
                store["p_max"].append(p_full.max(-1).values)
                store["p_next"].append(p_full.gather(1, nxt).squeeze(1))
                store["hes_bf16"].append(p_full[:, hesitation].sum(-1))
                store["hes_quant"].append(c.exp()[:, hesitation].sum(-1))
                index = z_ref.topk(TOP, dim=-1).indices
                top_ref, top_q = z_ref.gather(1, index).double(), z_q.gather(1, index).double()
                log_p, log_q = torch.log_softmax(top_ref, dim=-1), torch.log_softmax(top_q, dim=-1)
                p = log_p.exp()
                delta = top_q - top_ref
                mean = (p * delta).sum(-1, keepdim=True)
                store["v"].append((p * (delta - mean) ** 2).sum(-1))
                store["b"].append(delta.max(-1).values - delta.min(-1).values)
                store["var200"].append(delta.var(dim=-1, unbiased=False))
                store["kl200"].append((p * (log_p - log_q)).sum(-1))
                del z_ref, z_q, a, c, p_full
            arrays = {key: torch.cat(parts).double().cpu().numpy() for key, parts in store.items()}
            assert arrays["kl"].shape[0] == len(ids) - first
            np.savez_compressed(target, **arrays)
            del ref_step, q_step
            torch.cuda.empty_cache()
            print(f"[top200] {Path(path).stem} {count + 1}/{len(rows)} {row['id']} mean KL {arrays['kl'].mean():.4f} "
                  f"mean V {arrays['v'].mean():.4f} {(time.time() - started) / 60:.1f} min", flush=True)
    (out_root / "DONE").write_text(time.strftime("%F %T"))


if __name__ == "__main__":
    main()
