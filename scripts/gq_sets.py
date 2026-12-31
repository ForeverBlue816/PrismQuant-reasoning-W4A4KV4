#!/usr/bin/env python3
"""Token sets of the refit study on M2, from the stored BF16 trajectories of MATH-train questions (runs/closed_form/traces;
never MATH-500 or AIME-120). One trajectory per question, order sha256('gq-20261231-' + id).
  data/gq/m2_calib_32x8192.pt    first 8,192 tokens (chat template, question, reasoning) of 32 questions, main set
  data/gq/m2_kl16.jsonl          first 12,288 tokens of 16 questions of the reserve set: development KL, never calibrated on"""
import glob
import hashlib
import json
from pathlib import Path

import torch
from transformers import AutoTokenizer

import rq_common as rq

EXP = Path(__file__).resolve().parents[1]
tok = AutoTokenizer.from_pretrained(rq.snapshot_path(rq.MODELS["m2"]["id"]))


def pick(folder, length, count):
    best = {}
    for path in sorted(glob.glob(str(EXP / f"runs/closed_form/traces/{folder}/traces.shard*.jsonl"))):
        for line in open(path):
            r = json.loads(line)
            head = r["prompt"] if isinstance(r["prompt"], list) else tok(r["prompt"], add_special_tokens=False)["input_ids"]
            assert len(head) == r["n_prompt_tokens"], (len(head), r["n_prompt_tokens"])
            ids = head + r["output_ids"]
            if len(ids) >= length and (r["unique_id"] not in best or r["idx"] < best[r["unique_id"]][0]):
                best[r["unique_id"]] = (r["idx"], ids[:length], len(head))
    order = sorted(best, key=lambda u: hashlib.sha256(f"gq-20261231-{u}".encode()).hexdigest())[:count]
    assert len(order) == count, len(order)
    return [(u, *best[u]) for u in order]


(EXP / "data/gq").mkdir(exist_ok=True)
calib = pick("m2_main_x4", 8192, 32)
torch.save(torch.tensor([c[2] for c in calib]), EXP / "data/gq/m2_calib_32x8192.pt")
held = pick("m2_reserve_x4", 12288, 16)
assert not {c[0] for c in calib} & {h[0] for h in held}
with open(EXP / "data/gq/m2_kl16.jsonl", "w") as f:
    for u, idx, ids, first in held:
        f.write(json.dumps({"id": u.replace("/", "_"), "ids": ids, "first": first}) + "\n")
print("calibration", len(calib), "held out", len(held))
