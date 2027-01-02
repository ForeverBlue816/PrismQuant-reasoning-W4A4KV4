#!/usr/bin/env python3
"""GPU check of clean memory in generation (scripts/pq_second_look.py, rules clean, again and now) before it writes results:
bf16_run.py scripts/test_clean_generation.py --tag gqC --out <json>

15 development prompts, about 300 tokens each, the sampler and random numbers of the generations.
1. Keys and values of the last block against those of one pass over the same text with a second look at every token: after
   `clean` they are much nearer than after `again`, the same second reading with plain A4, or after `now`.
2. On its own text, KL to BF16: none, again, clean, now, all. `again` must not differ from none; clean and now lie below it,
   all lies below both.
3. A continued row (prefix read again) is as near to BF16 as the uninterrupted one."""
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
cli.add_argument("--block", type=int, default=32)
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
sampling, CUT, width = dict(rq.MODELS[cli.model]["sampling"]), 200, max(map(len, prompts))
STEPS = 300 + (1 - width - 300) % 32                                      # the last token that is read closes a block
assert (width + STEPS - 1) % 32 == 0


def rule(spec):
    if hasattr(net, "rq_step"):
        del net.rq_step, hooks.look_stats
    if spec:
        pq_second_look.attach(net, hooks, spec)


def write(spec):
    """Rows, logits [step][row, vocabulary] (CPU) and the last 32 keys and values of every layer (CPU)."""
    rule(spec)
    rows = [{"prompt_ids": list(p), "out": [], "key": (0, r["idx"])} for p, r in zip(prompts, source)]
    seen, sample = [], rq._sample
    rq._sample = lambda logits, *a, **k: (seen.append(logits.half().cpu()), sample(logits, *a, **k))[1]
    gr.generate(net, rows, limit=STEPS, stop=set(), sampling=sampling, on_done=lambda *_: None, on_save=lambda: None, stop_now=lambda: False, rows_wanted=15, waiting=lambda: False,
                reference_attention=True, log=print)
    rq._sample = sample
    return rows, seen, [(x.keys[..., -32:, :].float().cpu(), x.values[..., -32:, :].float().cpu()) for x in hooks.tail_cache.layers]


@torch.inference_mode()
def forced(model, rows, start, quantized, looks=None):
    """Logits of a model that reads the rows' text, from output token `start` on."""
    logits, cache, mask, position, wide = gr.prefill(model, [r["prompt_ids"] + r["out"][:start] for r in rows], STEPS, quantized, looks)
    got = [logits.half().cpu()]
    for t in range(start, STEPS - 1):
        logits, cache = rq._backbone_step(model, torch.tensor([[r["out"][t]] for r in rows], device="cuda"), mask[:, :wide + t - start + 1], position.unsqueeze(1), cache)
        position = position + 1
        got.append(logits.half().cpu())
    return got


def kl(p, q):
    parts = []
    for x, y in zip(p, q):
        x, y = torch.log_softmax(x.cuda().float(), -1), torch.log_softmax(y.cuda().float(), -1)
        parts.append((x.exp() * (x - y)).sum(-1).cpu())
    return torch.stack(parts)                                             # [step, row]


report = {"command": " ".join(sys.argv), "block": cli.block, "gpu": torch.cuda.get_device_name(0), "compute": info["compute_dtype"], "steps": STEPS, "memory_error_against_one_precise_pass": {}}
runs = {name: write(spec) for name, spec in (("none", None), ("again", f"again:{cli.block}"), ("clean", f"clean:{cli.block}"), ("now", "now"), ("all", "all"))}
for name, (rows, _, last) in runs.items():
    rule("all")
    _, cache, *_ = gr.prefill(net, [r["prompt_ids"] + r["out"][:-1] for r in rows], 1, True, torch.ones((15, width + STEPS - 1), dtype=torch.bool))
    error = [[float((a - b[..., -32:, :].float().cpu()).norm() / b[..., -32:, :].float().cpu().norm()) for a, b in zip(mine, (x.keys, x.values))] for mine, x in zip(last, cache.layers)]
    report["memory_error_against_one_precise_pass"][name] = {"keys": round(sum(e[0] for e in error) / len(error), 4), "values": round(sum(e[1] for e in error) / len(error), 4)}
    del cache
    print(name, report["memory_error_against_one_precise_pass"][name], flush=True)
rule(f"clean:{cli.block}")
again = forced(net, runs["clean"][0], CUT, True, torch.ones((15, width + CUT), dtype=torch.bool))
rule(None)
hooks.tail_cache = None
reference = rm.load_reference(argparse.Namespace(model=cli.model), "default")
rq._new_cache = DynamicCache
torch.cuda.empty_cache()
report["kl_to_bf16_on_own_text"], k = {}, {}
for name, (rows, logits, _) in runs.items():
    k[name] = kl(forced(reference, rows, 0, False), logits)
    report["kl_to_bf16_on_own_text"][name] = {"kl": round(float(k[name].mean()), 5), "standard_error": round(float(k[name].mean(0).std() / 15 ** 0.5), 5)}
    print(name, report["kl_to_bf16_on_own_text"][name], flush=True)
x, y = k["clean"][CUT:].mean(0), kl(forced(reference, runs["clean"][0], CUT, False), again).mean(0)
report["continued"] = {"uninterrupted": round(float(x.mean()), 5), "continued": round(float(y.mean()), 5), "standard_error": round(float((y - x).std() / 15 ** 0.5), 5)}
memory, own = report["memory_error_against_one_precise_pass"], report["kl_to_bf16_on_own_text"]
noise = (k["again"].mean(0) - k["none"].mean(0)).std() / 15 ** 0.5
report["passed"] = bool(all(memory["clean"][x] < 0.5 * min(memory["again"][x], memory["now"][x]) for x in ("keys", "values")) and own["all"]["kl"] < min(own["clean"]["kl"], own["now"]["kl"]) and max(own["clean"]["kl"], own["now"]["kl"]) < own["again"]["kl"]
                        and abs(own["again"]["kl"] - own["none"]["kl"]) < max(0.15 * own["none"]["kl"], 2 * float(noise))
                        and abs(float((y - x).mean())) < max(0.25 * float(x.mean()), 2 * report["continued"]["standard_error"]))   # 0.15 before configs/gq/clean_memory_2.json
out = EXP / cli.out
out.parent.mkdir(parents=True, exist_ok=True)
out.write_text(json.dumps(report, indent=1))
print(json.dumps(report), "PASSED" if report["passed"] else "NOT PASSED", flush=True)
sys.exit(0 if report["passed"] else 1)
