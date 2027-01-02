#!/usr/bin/env python3
"""GPU check of the rule layers:<list> of scripts/pq_second_look.py: bf16_run.py scripts/test_layer_look.py --tag gqC --layers 12-23 --out <json>

15 development prompts, 250 tokens each, the sampler and random numbers of the generations.
1. layers:<all layers> writes the tokens of the rule `all`, which passed scripts/test_second_look.py.
2. On its own text, KL to BF16: all layers < chosen layers < none.
3. Continued rows, on a text that neither path has written (that of `none`): logits after reading the first 150 tokens in one
   pass are as near to BF16 as the logits of a run that read them one by one."""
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
cli.add_argument("--layers", required=True)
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
sampling, CUT, STEPS = dict(rq.MODELS[cli.model]["sampling"]), 150, 250


def rule(spec):
    if hasattr(net, "rq_step"):
        del net.rq_step, hooks.look_stats
    hooks.look_modules, hooks.look_prefill = None, False
    if spec:
        pq_second_look.attach(net, hooks, spec)


def write(spec):
    """Rows and logits [step][row, vocabulary] (CPU) of a generation with the rule `spec`."""
    rule(spec)
    rows = [{"prompt_ids": list(p), "out": [], "key": (0, r["idx"])} for p, r in zip(prompts, source)]
    seen, sample = [], rq._sample
    rq._sample = lambda logits, *a, **k: (seen.append(logits.half().cpu()), sample(logits, *a, **k))[1]
    gr.generate(net, rows, limit=STEPS, stop=set(), sampling=sampling, on_done=lambda *_: None, on_save=lambda: None, stop_now=lambda: False, rows_wanted=15, waiting=lambda: False,
                reference_attention=True, log=print)
    rq._sample = sample
    return rows, seen


@torch.inference_mode()
def forced(model, rows, start, quantized, precise=False):
    """Logits of a model that reads the rows' text, from output token `start` on."""
    texts = [r["prompt_ids"] + r["out"][:start] for r in rows]
    looks = torch.ones((15, max(map(len, texts))), dtype=torch.bool) if precise else None
    logits, cache, mask, position, width = gr.prefill(model, texts, STEPS, quantized, looks)
    got = [logits.half().cpu()]
    for t in range(start, STEPS - 1):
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


every, chosen = f"layers:0-{len(net.model.layers) - 1}", f"layers:{cli.layers}"
runs = {name: write(spec) for name, spec in (("none", None), ("all", "all"), (every, every), (chosen, chosen))}
report = {"command": " ".join(sys.argv), "gpu": torch.cuda.get_device_name(0), "compute": info["compute_dtype"],
          "every_layer_writes_the_tokens_of_all": [r["out"] for r in runs[every][0]] == [r["out"] for r in runs["all"][0]]}
print(report, flush=True)
text = runs["none"][0]
rule(chosen)
one_by_one, continued = forced(net, text, 0, True, True)[CUT:], forced(net, text, CUT, True, True)
rule(None)
hooks.tail_cache = None
reference = rm.load_reference(argparse.Namespace(model=cli.model), "default")
rq._new_cache = DynamicCache
torch.cuda.empty_cache()
report["kl_to_bf16_on_own_text"] = {}
for name, (rows, logits) in runs.items():
    k = kl(forced(reference, rows, 0, False), logits)
    report["kl_to_bf16_on_own_text"][name] = {"kl": round(float(k.mean()), 5), "standard_error": round(float(k.mean(0).std() / 15 ** 0.5), 5)}
    print(name, report["kl_to_bf16_on_own_text"][name], flush=True)
truth = forced(reference, text, 0, False)[CUT:]
x, y = kl(truth, one_by_one).mean(0), kl(truth, continued).mean(0)
report["continued"] = {"one_by_one": round(float(x.mean()), 5), "continued": round(float(y.mean()), 5), "standard_error": round(float((y - x).std() / 15 ** 0.5), 5)}
own = report["kl_to_bf16_on_own_text"]
report["passed"] = bool(report["every_layer_writes_the_tokens_of_all"] and own[every]["kl"] < own[chosen]["kl"] < own["none"]["kl"]
                        and abs(float((y - x).mean())) < max(0.1 * float(x.mean()), 2 * report["continued"]["standard_error"]))
out = EXP / cli.out
out.parent.mkdir(parents=True, exist_ok=True)
out.write_text(json.dumps(report, indent=1))
print(json.dumps(report), "PASSED" if report["passed"] else "NOT PASSED", flush=True)
sys.exit(0 if report["passed"] else 1)
