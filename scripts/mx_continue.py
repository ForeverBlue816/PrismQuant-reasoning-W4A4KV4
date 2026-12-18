#!/usr/bin/env python3
"""Layer-9 direction experiment, paired continuation (task of 2026-12-18, section 4). Run only if the gate of
configs/mx_v/freeze.json is passed on the test questions (runs/mx_v/report/layer9.json).

Questions: the continuation ids (never scored before). For every method (the frozen tables: task, RNE, fixed random,
LM, constant direction, duplicates once; plus C0 with INT4 V) and the two seeds, from the same 1,024-token BF16 prefix:
  now     prefix + answer template, at most 24 tokens of answer
  think   at most 512 more tokens from the prefix; if the trace ends by itself its last \\boxed{} is the answer,
          otherwise the answer template is appended and at most 24 tokens of answer are sampled
Sampling: temperature 0.6, top-p 0.95, the harness's loop (scripts/rq_common.generate_batch) on the incremental
runtime; the random numbers of a row depend on (seed, question, branch, phase) only, so the methods are paired.
The incremental path under MX is first compared with the reference path on one prefix (logits after 40 single-token
steps against one multi-token call), next to the same comparison for INT4.
Writes <out>/continuation.json and, through the grader environment, <out>/continuation_graded.json.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE / "mx_ref"))
import mx_wrong  # noqa: E402
import pq_mxv  # noqa: E402
import rq_common as rq  # noqa: E402

LAYER, SEEDS, THINK, ANSWER = 9, (0, 1), 512, 24
TEMPERATURE, TOP_P = 0.6, 0.95


@torch.inference_mode()
def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--frozen", default="runs/mx_v/layer9/policy.json")
    parser.add_argument("--gate", default="runs/mx_v/report/layer9.json")
    parser.add_argument("--out", default="runs/mx_v/layer9")
    parser.add_argument("--batch", type=int, default=32)
    parser.add_argument("--force", action="store_true", help="run although the gate is not passed (not used in this round)")
    cli = parser.parse_args()
    exp_root = HERE.parent
    out = exp_root / cli.out
    gate = json.loads((exp_root / cli.gate).read_text())["test"]["gate"]
    if not gate["continuation"] and not cli.force:
        raise SystemExit(f"gate not passed: {gate}")
    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(rq.snapshot_path(rq.MODELS["m1"]["id"]))
    template = tokenizer(mx_wrong.TEMPLATE, add_special_tokens=False)["input_ids"]
    frozen = json.loads((exp_root / cli.frozen).read_text())
    tables = frozen["catalog"]
    questions = [q for q in json.loads((exp_root / "configs/mx_v/candidates.json").read_text())["sets"]["continuation"]["questions"] if q["conforming"]]
    traces = mx_wrong.load_traces(exp_root)
    prefixes = {q["pool_idx"]: mx_wrong.prefix_ids(tokenizer, traces[q["pool_idx"]], 1024) for q in questions}
    model, hooks, info = pq_mxv.load_runtime(incremental=True)
    model._rq_hooks = hooks
    methods = {"INT4": {}}
    for label, index in frozen["index"].items():
        methods.setdefault(f"T{index}", {"tables": {LAYER: tables[index]}, "labels": []})["labels"].append(label)
    stop = {tokenizer.eos_token_id}

    def generate(prompts, keys, limit):
        results = [None] * len(prompts)
        for start in range(0, len(prompts), cli.batch):
            part = slice(start, start + cli.batch)

            def on_done(row, token_ids, hit_max, offset=start):
                results[offset + row] = (list(token_ids), bool(hit_max))
            pending = list(range(len(prompts[part])))
            while pending:                                  # rows abandoned by the memory guard are run again
                abandoned, _ = rq.generate_batch(model, tokenizer, [prompts[part][i] for i in pending], [keys[part][i] for i in pending],
                                                 max_new_tokens=limit, temperature=TEMPERATURE, top_p=TOP_P, top_k=0, stop=stop,
                                                 on_done=lambda row, ids, hit, p=tuple(pending): on_done(p[row], ids, hit))
                pending = [pending[i] for i in abandoned]
        return results

    # the incremental path under MX against one multi-token call
    check = {}
    probe = prefixes[questions[0]["pool_idx"]]
    for name in ("INT4", f"T{frozen['index']['task']}"):
        hooks.set_policy(**{k: v for k, v in methods[name].items() if k != "labels"})
        ids = torch.tensor(probe).unsqueeze(0).cuda()
        mask = torch.ones_like(ids)
        position = torch.arange(ids.shape[1], device=ids.device).unsqueeze(0)
        whole, _ = rq._backbone_step(model, ids, mask, position, rq._new_cache())
        hooks.reset()
        cut = ids.shape[1] - 40
        logits, cache = rq._backbone_step(model, ids[:, :cut], mask[:, :cut], position[:, :cut], rq._new_cache())
        for step in range(cut, ids.shape[1]):
            logits, cache = rq._backbone_step(model, ids[:, step:step + 1], mask[:, :step + 1], position[:, step:step + 1], cache)
        hooks.reset()
        check[name] = {"largest_abs_logit_difference": float((whole - logits).abs().max()), "largest_abs_logit": float(whole.abs().max()),
                       "same_top1": bool(whole.argmax() == logits.argmax())}
    print(json.dumps(check), flush=True)

    rows, started = [], time.time()
    for name, spec in methods.items():
        hooks.set_policy(**{k: v for k, v in spec.items() if k != "labels"})
        units = [(q, seed) for q in questions for seed in SEEDS]
        now = generate([prefixes[q["pool_idx"]] + template for q, _ in units], [[seed, q["pool_idx"], 0, 0] for q, seed in units], ANSWER)
        think = generate([prefixes[q["pool_idx"]] for q, _ in units], [[seed, q["pool_idx"], 1, 0] for q, seed in units], THINK)
        open_rows = [i for i, (_, hit) in enumerate(think) if hit]
        late = generate([prefixes[units[i][0]["pool_idx"]] + think[i][0] + template for i in open_rows],
                        [[units[i][1], units[i][0]["pool_idx"], 1, 1] for i in open_rows], ANSWER)
        late = dict(zip(open_rows, late))
        for i, (q, seed) in enumerate(units):
            now_text = tokenizer.decode(now[i][0])
            rows.append({"pool_idx": q["pool_idx"], "method": name, "labels": spec.get("labels", []), "seed": seed, "branch": "now",
                         "generated_tokens": len(now[i][0]), "answer": mx_wrong.closed_content(now_text), "text": now_text, "gold": q["correct"]})
            think_text = tokenizer.decode(think[i][0])
            row = {"pool_idx": q["pool_idx"], "method": name, "labels": spec.get("labels", []), "seed": seed, "branch": "think",
                   "thinking_tokens": len(think[i][0]), "ended_by_itself": not think[i][1], "gold": q["correct"]}
            if i in late:
                late_text = tokenizer.decode(late[i][0])
                row.update(generated_tokens=len(think[i][0]) + len(late[i][0]), answer=mx_wrong.closed_content(late_text), text=think_text + mx_wrong.TEMPLATE + late_text)
            else:
                row.update(generated_tokens=len(think[i][0]), answer=None, boxed_from_text=True, text=think_text)
            rows.append(row)
        print(f"[mx_continue] {name} {spec.get('labels', [])} done, {(time.time() - started) / 60:.1f} min", flush=True)
    hooks.set_policy()
    (out / "continuation.json").write_text(json.dumps({
        "command": " ".join(sys.argv), "checkpoint": info, "frozen": frozen, "gate": gate, "seeds": SEEDS, "think_tokens": THINK, "answer_tokens": ANSWER,
        "temperature": TEMPERATURE, "top_p": TOP_P, "template": mx_wrong.TEMPLATE, "two_path_check": check, "methods": methods,
        "rng": "numpy default_rng([seed, pool_idx, branch, phase]), one uniform a token", "rows": rows, **rq.environment_record()}, indent=1, default=str))
    subprocess.run([mx_wrong.GRADER_PYTHON, str(HERE / "mx_sets.py"), "--grade", str(out / "continuation.json")], check=True, cwd=exp_root)
    (out / "continuation.DONE").write_text(time.strftime("%F %T"))


if __name__ == "__main__":
    main()
