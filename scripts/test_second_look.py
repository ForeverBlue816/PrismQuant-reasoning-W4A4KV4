#!/usr/bin/env python3
"""GPU check of scripts/pq_second_look.py before it writes results: bf16_run.py scripts/test_second_look.py --tag gqC --out <json>

15 development prompts, 300 tokens each, the sampler and random numbers of the generations.
1. A threshold that is never reached gives the tokens of the runtime without second look.
2. Rows that are not chosen get bitwise the same logits in the second pass.
3. On its own text, KL to BF16: none, entropy:0.57, a random share of the same size, all.
4. A continued row (prefix read again with its mask) is as near to BF16 as the uninterrupted one."""
import argparse
import json
import os
import sys
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
EXP = HERE.parent
sys.path.insert(0, str(HERE))
os.environ["RQ_LEAN_KV"] = os.environ["RQ_SECOND_LOOK"] = "1"
import gen_resume as gr  # noqa: E402
import pq_second_look  # noqa: E402
import r2_measure as rm  # noqa: E402
import rq_common as rq  # noqa: E402

cli = argparse.ArgumentParser()
cli.add_argument("--model", default="m2")
cli.add_argument("--tag", required=True)
cli.add_argument("--quant-config", default="w4a4kv4")
cli.add_argument("--threshold", type=float, default=0.57)
cli.add_argument("--steps", type=int, default=300)
cli.add_argument("--out", required=True)
cli = cli.parse_args()
from transformers import AutoTokenizer, DynamicCache  # noqa: E402
import pq_lean_runtime  # noqa: E402
import pq_pipeline  # noqa: E402

tok = AutoTokenizer.from_pretrained(rq.snapshot_path(rq.MODELS[cli.model]["id"]))
net, hooks, info = pq_pipeline.load_runtime(cli.model, cli.tag, cli.quant_config)
net._rq_hooks = hooks
pq_lean_runtime.attach(rq, hooks)
source = [json.loads(x) for x in open(EXP / "data/dar/m2_free_generation_dev.jsonl")][:15]
prompts = [tok(rq.build_prompt(tok, r["problem"]), add_special_tokens=False)["input_ids"] for r in source]
sampling, CUT = dict(rq.MODELS[cli.model]["sampling"]), 200


def write(spec):
    """Tokens, looks and logits [step, row, vocabulary] (CPU) of a generation with the rule `spec`."""
    if hasattr(net, "rq_step"):
        del net.rq_step, hooks.look_stats
    if spec:
        pq_second_look.attach(net, hooks, spec)
    rows = [{"prompt_ids": list(p), "out": [], "key": (0, r["idx"])} for p, r in zip(prompts, source)]
    seen, sample = [], rq._sample
    rq._sample = lambda logits, *a, **k: (seen.append(logits.half().cpu()), sample(logits, *a, **k))[1]
    gr.generate(net, rows, limit=cli.steps, stop=set(), sampling=sampling, on_done=lambda *_: None, on_save=lambda: None, stop_now=lambda: False, rows_wanted=15, waiting=lambda: False,
                reference_attention=True, log=print)
    rq._sample = sample
    share = hooks.look_stats["looked"] / hooks.look_stats["tokens"] if spec else 0.0
    return rows, seen, share


@torch.inference_mode()
def forced(model, rows, start, quantized, looks=None):
    """Logits of a model that reads the rows' text, from output token `start` on."""
    logits, cache, mask, position, width = gr.prefill(model, [r["prompt_ids"] + r["out"][:start] for r in rows], cli.steps, quantized, looks)
    got = [logits.half().cpu()]
    for t in range(start, cli.steps - 1):
        logits, cache = rq._backbone_step(model, torch.tensor([[r["out"][t]] for r in rows], device="cuda"), mask[:, :width + t - start + 1], position.unsqueeze(1), cache)
        position = position + 1
        got.append(logits.half().cpu())
    return got


def kl(p, q):
    parts = []
    for x, y in zip(p, q):
        x, y = torch.log_softmax(x.cuda().float(), -1), torch.log_softmax(y.cuda().float(), -1)
        parts.append((x.exp() * (x - y)).sum(-1).cpu())
    return torch.stack(parts)                                             # [step, row]


plain, plain_logits, _ = write(None)
never, _, share = write("entropy:99")
report = {"command": " ".join(sys.argv), "gpu": torch.cuda.get_device_name(0), "compute": info["compute_dtype"], "same_tokens_when_never": [r["out"] for r in plain] == [r["out"] for r in never], "share_never": share}
print(report, flush=True)

runs = {"none": (plain, plain_logits, 0.0), f"entropy:{cli.threshold}": write(f"entropy:{cli.threshold}")}
share = runs[f"entropy:{cli.threshold}"][2]
runs[f"rand:{share:.3f}"] = write(f"rand:{share:.3f}")
runs["all"] = write("all")
half = runs[f"entropy:{cli.threshold}"][0]
looks = torch.zeros((15, max(len(p) for p in prompts) + CUT), dtype=torch.bool)
for k, r in enumerate(half):
    looks[k, -CUT:] = torch.tensor((r["look"] + [0] * CUT)[:CUT], dtype=torch.bool)
del net.rq_step, hooks.look_stats
pq_second_look.attach(net, hooks, f"entropy:{cli.threshold}")
again = forced(net, half, CUT, True, looks)
ids = torch.tensor([[r["out"][CUT]] for r in half], device="cuda")       # 2: one step, twice
logits, cache, mask, position, width = gr.prefill(net, [r["prompt_ids"] + r["out"][:CUT] for r in half], cli.steps, True, looks)
saved = [(x.keys, x.values, x.dropped) for x in cache.layers], {k: dict(v) for k, v in hooks.side.items()}
got = []
for rows in (torch.zeros(15, dtype=torch.bool), torch.arange(15) % 3 == 0):
    for layer, (a, b, c) in zip(cache.layers, saved[0]):
        layer.keys, layer.values, layer.dropped = a, b, c
    hooks.side.clear()
    hooks.side.update({k: dict(v) for k, v in saved[1].items()})
    hooks.look_at(rows.cuda().unsqueeze(1))
    with torch.inference_mode():
        out = net.model(input_ids=ids, attention_mask=mask[:, :width + 1], position_ids=position.unsqueeze(1), past_key_values=cache, use_cache=True)
        got.append(net.lm_head(out.last_hidden_state[:, -1]).float())
    hooks.look_at(None)
chosen = (torch.arange(15) % 3 == 0).cuda()
report["rows_not_chosen_identical"] = bool(torch.equal(got[0][~chosen], got[1][~chosen]))
report["rows_chosen_changed"] = bool((got[0][chosen] != got[1][chosen]).any(1).all())
print({k: report[k] for k in ("rows_not_chosen_identical", "rows_chosen_changed")}, flush=True)
del net.rq_step, cache, saved, got
reference = rm.load_reference(argparse.Namespace(model=cli.model), "default")
rq._new_cache = DynamicCache
torch.cuda.empty_cache()
report["kl_to_bf16_on_own_text"] = {}
for name, (rows, logits, share) in runs.items():
    k = kl(forced(reference, rows, 0, False), logits)
    report["kl_to_bf16_on_own_text"][name] = {"kl": round(float(k.mean()), 5), "standard_error": round(float(k.mean(0).std() / 15 ** 0.5), 5), "looked_at_percent": round(100 * share, 1)}
    print(name, report["kl_to_bf16_on_own_text"][name], flush=True)
truth = forced(reference, half, CUT, False)
x, y = kl(truth, runs[f"entropy:{cli.threshold}"][1][CUT:]).mean(0), kl(truth, again).mean(0)
report["continued"] = {"uninterrupted": round(float(x.mean()), 5), "continued": round(float(y.mean()), 5), "standard_error": round(float((y - x).std() / 15 ** 0.5), 5)}
values = report["kl_to_bf16_on_own_text"]
report["passed"] = bool(report["same_tokens_when_never"] and report["rows_not_chosen_identical"] and report["rows_chosen_changed"] and values["all"]["kl"] < values["none"]["kl"]
                        and abs(float((y - x).mean())) < max(0.15 * float(x.mean()), 2 * report["continued"]["standard_error"]))
out = EXP / cli.out
out.parent.mkdir(parents=True, exist_ok=True)
out.write_text(json.dumps(report, indent=1))
print(json.dumps(report), "PASSED" if report["passed"] else "NOT PASSED", flush=True)
sys.exit(0 if report["passed"] else 1)
