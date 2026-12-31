#!/usr/bin/env python3
"""GPU checks before a refit goes to generation: test_gq_runtime.py --tag gqD --quant-config w4a4kv4_fit --out <json>

1. scripts/pq_lean_runtime.py against scripts/pq_fast_runtime.py: 15 development prompts, left padded, rows end at
   different steps; the sampled tokens and the last logits have to be the same.
2. The A4 function runs on the input of every linear at every step.
3. The generation runtime against the runtime of the development tables (gq_kl.py), teacher forced on one generated
   sequence: KL to the pass with the same A4 mode and to the pass with the other mode.
4. Milliseconds per step with the range of C0 and with the fitted range."""
import argparse
import json
import os
import sys
import time
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
EXP = HERE.parent
sys.path.insert(0, str(HERE))
os.environ["RQ_LEAN_KV"] = "1"
import rq_common as rq  # noqa: E402

cli = argparse.ArgumentParser()
cli.add_argument("--model", default="m2")
cli.add_argument("--tag", required=True)
cli.add_argument("--quant-config", required=True)
cli.add_argument("--steps", type=int, default=320)
cli.add_argument("--out", required=True)
cli = cli.parse_args()
from transformers import AutoTokenizer, DynamicCache  # noqa: E402
import gq_core  # noqa: E402
import pq_lean_runtime  # noqa: E402
import pq_pipeline  # noqa: E402

fit = cli.quant_config == "w4a4kv4_fit"
tokenizer = AutoTokenizer.from_pretrained(rq.snapshot_path(rq.MODELS[cli.model]["id"]))
net, hooks, info = pq_pipeline.load_runtime(cli.model, cli.tag, cli.quant_config)
net._rq_hooks = hooks
report = {"command": " ".join(sys.argv), "gpu": torch.cuda.get_device_name(0), "runtime": info["kv_runtime"], "quant_config": info["quant_config"]}
rows = [json.loads(line) for line in open(EXP / "data/dar/m2_free_generation_dev.jsonl")][:15]
prompts = [tokenizer(rq.build_prompt(tokenizer, r["problem"]), add_special_tokens=False)["input_ids"] for r in rows]
stop, sampling = rq.eos_ids(net, tokenizer), rq.MODELS[cli.model]["sampling"]
sample, seen = rq._sample, []


def spy(logits, *a):
    seen.append(logits.clone() if spy.keep else logits)
    if not spy.keep:
        del seen[:-1]
    return sample(logits, *a)


spy.keep, rq._sample = False, spy


def run(lean, extra=(), steps=cli.steps, keep=False):
    if lean:
        pq_lean_runtime.attach(rq, hooks)
    else:
        hooks.tail_cache = None                                     # attention of the parent class
        rq._new_cache = lambda: (hooks.reset(), DynamicCache())[1]
    got = {}
    seen.clear()
    spy.keep = keep
    hooks.reset()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    base, begin = torch.cuda.memory_allocated(), time.time()
    rq.generate_batch(net, tokenizer, prompts, [(0, r["idx"]) for r in rows], max_new_tokens=steps, stop=set(stop) | set(extra),
                      on_done=lambda row, ids, hit: got.__setitem__(row, list(ids)), **sampling)
    torch.cuda.synchronize()
    return got, list(seen), 1000 * (time.time() - begin) / max(map(len, got.values())), (torch.cuda.max_memory_allocated() - base) / 2**30


free, logits, _, _ = run(False, keep=True)
row = max(range(len(prompts)), key=lambda i: len(prompts[i]))       # no padding: the same 32-token chunks as in teacher forcing
line = torch.stack([x[row] for x in logits]).float()
first = {}
for r, seq in free.items():
    for t, tok in enumerate(seq):
        first.setdefault(tok, {}).setdefault(r, t)
ends = {tok: [w.get(r, cli.steps) for r in free] for tok, w in first.items()}
extra = max(ends, key=lambda tok: (min(sum(t > 0.6 * cli.steps for t in ends[tok]), 4), len({t for t in ends[tok] if 40 < t < cli.steps})))
old, l_old, ms_old, gb_old = run(False, (extra,))
new, l_new, ms_new, gb_new = run(True, (extra,))
report["lean"] = {"rows": len(rows), "lengths": sorted(map(len, old.values())), "same_tokens": old == new, "same_last_logits": bool(torch.equal(l_old[-1], l_new[-1])),
                  "ms_per_step": [round(ms_old, 1), round(ms_new, 1)], "peak_gib": [round(gb_old, 2), round(gb_new, 2)]}
print(report["lean"], flush=True)

a4, calls = gq_core.a4, [0]


def counted(x, *a, **k):
    calls[0] += 1
    return a4(x, *a, **k)


gq_core.a4 = counted
run(False, steps=30)
report["a4"] = {"calls_per_forward": calls[0] / 30, "linears": 7 * len(net.model.layers)}
calls[0] = 0
report["a4"].update(ms_per_step=round(run(True, steps=100)[2], 1), calls_per_forward_shared=calls[0] / 100)
gq_core.a4 = lambda x, *a, **k: a4(x, mode="min")
report["a4"]["ms_per_step_range_of_c0"] = round(run(True, steps=100)[2], 1)
gq_core.a4 = a4
print(report["a4"], flush=True)

out = EXP / cli.out
out.parent.mkdir(parents=True, exist_ok=True)
(out.parent / f"lean_{out.name}").write_text(json.dumps({**report, "passed": report["lean"]["same_tokens"] and report["lean"]["same_last_logits"]}, indent=1))
del os.environ["RQ_LEAN_KV"]                                          # the runtime of the tables keeps its own attention
import dar_runtime  # noqa: E402
import r2_measure as rm  # noqa: E402
import rm_measure  # noqa: E402
hooks.close() if hasattr(hooks, "close") else None
del net, hooks, l_old, l_new, logits
torch.cuda.empty_cache()
other, h, _ = dar_runtime.load(cli.model, cli.tag, float_weights=False, wrap=gq_core.wrap(rm_measure.tail_attention))
ids = torch.tensor(prompts[row] + free[row])[:-1].unsqueeze(0)
p = torch.log_softmax(line.cuda(), -1)
report["against_table_runtime"] = {}
with torch.inference_mode():
    for mode in ("fit", "min"):
        h.a_float, h.mx_cache = {f"mode:{mode}"}, {}
        q = torch.log_softmax(other.lm_head(rm.Stepper(other)(ids, 0)[len(prompts[row]) - 1:]).float(), -1)
        report["against_table_runtime"][mode] = {"positions": len(q), "kl": round(float((p.exp() * (p - q)).sum(-1).mean()), 5),
                                                 "top1_agreement": round(100 * float((p.argmax(-1) == q.argmax(-1)).float().mean()), 2)}
print(report["against_table_runtime"], flush=True)
t, mine = report["against_table_runtime"], "fit" if fit else "min"
report["passed"] = bool(report["lean"]["same_tokens"] and len(set(report["lean"]["lengths"])) > 2 and t[mine]["kl"] < t["min" if fit else "fit"]["kl"]
                        and (not fit or report["a4"]["calls_per_forward"] >= report["a4"]["linears"]))
out.write_text(json.dumps(report, indent=1))
print("PASSED" if report["passed"] else "NOT PASSED", flush=True)
sys.exit(0 if report["passed"] else 1)
