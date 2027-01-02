#!/usr/bin/env python3
"""GPU check of gen_resume.py: 15 development prompts, 420 tokens in one go; then the cache is rebuilt from the first 260
tokens and the remaining 160 are teacher forced. The rebuilt model has to be as far from BF16 as the one that never
stopped (within 15%), with the saved random stream unchanged. test_gen_resume.py --tag gqC --quant-config w4a4kv4 --out <json>"""
import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
EXP = HERE.parent
sys.path.insert(0, str(HERE))
os.environ["RQ_LEAN_KV"] = "1"
import gen_resume as gr  # noqa: E402
import r2_measure as rm  # noqa: E402
import rq_common as rq  # noqa: E402

cli = argparse.ArgumentParser()
cli.add_argument("--model", default="m2")
cli.add_argument("--tag", required=True)
cli.add_argument("--quant-config", required=True)
cli.add_argument("--out", required=True)
cli = cli.parse_args()
from transformers import AutoTokenizer, DynamicCache  # noqa: E402
import pq_lean_runtime  # noqa: E402
import pq_pipeline  # noqa: E402

TOTAL, CUT = 420, 260
tok = AutoTokenizer.from_pretrained(rq.snapshot_path(rq.MODELS[cli.model]["id"]))
net, hooks, info = pq_pipeline.load_runtime(cli.model, cli.tag, cli.quant_config)
net._rq_hooks = hooks
pq_lean_runtime.attach(rq, hooks)
rows = [json.loads(x) for x in open(EXP / "data/dar/m2_free_generation_dev.jsonl")][:15]
for r in rows:
    r["prompt_ids"], r["out"], r["key"] = tok(rq.build_prompt(tok, r["problem"]), add_special_tokens=False)["input_ids"], [], (0, r["idx"])
sample, seen = rq._sample, []


def spy(logits, u, *a, **k):
    seen.append((logits.clone(), u.clone()))
    return sample(logits, u, *a, **k)


rq._sample = spy
gr.generate(net, rows, limit=TOTAL, stop=set(), sampling=dict(rq.MODELS[cli.model]["sampling"]), on_done=lambda *_: None, on_save=lambda: None, stop_now=lambda: False,
            rows_wanted=15, waiting=lambda: False, reference_attention=True, log=print)
rq._sample = sample
whole = torch.stack([x[0].cpu() for x in seen[CUT:]]).float()          # [step, row, vocabulary], the steps after the cut
draws = torch.stack([x[1] for x in seen]).cpu().numpy()
seen.clear()                                                          # a 24 GB card has to hold the reference as well
same_draws = True
for k, r in enumerate(rows):
    g = np.random.default_rng(list(r["key"]))
    g.random(CUT)
    same_draws &= bool(np.array_equal(g.random(TOTAL - CUT), draws[CUT:, k]))
print("random stream", same_draws, flush=True)


@torch.inference_mode()
def continued(model, quantized):
    logits, cache, mask, position, width = gr.prefill(model, [r["prompt_ids"] + r["out"][:CUT] for r in rows], TOTAL, quantized)
    got = [logits]
    for t in range(CUT, TOTAL - 1):
        logits, cache = rq._backbone_step(model, torch.tensor([[r["out"][t]] for r in rows], device="cuda"), mask[:, :width + t - CUT + 1], position.unsqueeze(1), cache)
        position = position + 1
        got.append(logits)
    return torch.stack([x.cpu() for x in got]).float()


again = continued(net, True)
reference = rm.load_reference(argparse.Namespace(model=cli.model), "default")
rq._new_cache = DynamicCache
torch.cuda.empty_cache()
bf16, a, b = continued(reference, False), whole, again


def kl(p, q):                                                          # per row, one step on the GPU at a time
    parts = []
    for x, y in zip(p, q):
        x, y = torch.log_softmax(x.cuda(), -1), torch.log_softmax(y.cuda(), -1)
        parts.append((x.exp() * (x - y)).sum(-1).cpu())
    return torch.stack(parts).mean(0)


x, y = kl(bf16, a), kl(bf16, b)
report = {"command": " ".join(sys.argv), "gpu": torch.cuda.get_device_name(0), "positions": int(a.shape[0] * a.shape[1]), "bf16_uninterrupted": round(float(x.mean()), 5),
          "bf16_continued": round(float(y.mean()), 5), "difference": round(float((y - x).mean()), 5), "standard_error": round(float((y - x).std() / len(x) ** 0.5), 5),
          "uninterrupted_continued": round(float(kl(a, b).mean()), 5), "top1_same": round(100 * float((a.argmax(-1) == b.argmax(-1)).float().mean()), 2), "same_random_stream": same_draws}
report["passed"] = bool(same_draws and abs(report["bf16_continued"] / report["bf16_uninterrupted"] - 1) < 0.15)
out = EXP / cli.out
out.write_text(json.dumps(report, indent=1))
print(json.dumps(report), "PASSED" if report["passed"] else "NOT PASSED", flush=True)
sys.exit(0 if report["passed"] else 1)
