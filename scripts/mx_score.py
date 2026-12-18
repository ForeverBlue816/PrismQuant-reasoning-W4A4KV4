#!/usr/bin/env python3
"""Layer-9 direction experiment: answer margin and next-token score per fixed MXFP4 table (2026-12-18, section 4).

For every question of a set: the prompt and the first 1,024 tokens of its BF16 trace (stored ids), then
  lm   log p of the next token of the BF16 trace, read after the prefix (no template);
  m    mean log p of the tokens of the correct answer minus mean log p of the tokens of the wrong answer, each read
       after prefix + template "\\n\\n**Final Answer**\\n\\boxed{" (answer content tokens only, "}" not scored).
Every number comes from a forward pass of the C0 model (W4, A4, K4, R2, INT4 V, real dynamic A4, all later layers) in
which only the V cache of layer 9 follows the policy:
  Vstar           layer 9 not quantized (reference of m_ref and lm_ref)
  T0 .. T9        MXFP4 with table k of fit_replay.catalog() (0 = RNE, 1 = constant direction, 2..9 Walsh, seed 901)
plus, for context: INT4 (C0 as it is), Vfloat_all (V of every layer in floating point), MX_RNE_all (MXFP4 RNE at every
layer) and the BF16 model. Each policy builds its own KV cache: the prefix is fed in 512-token chunks, then the cache
is copied and the two answer tails are fed from the same prefix state.
Also per question: the squared error of the layer-9 attention output through the real A4 and o_proj against V*, for
INT4 and every table (the layer-9 inputs are the same for all of them, see runs/mx_v/tests/mx.json).

Outputs: <out>/<set>.json (every question, every policy), <out>/<set>.npz in the format of scripts/mx_ref/fit_replay.py
(paired questions only: qid, m_ref, lm_ref, m, lm [, policy_ids]). With --frozen only the frozen tables are run on the
set. --fit runs fit_replay.py --fit on the result and writes <out>/policy.json. --selfcheck N: the first N questions,
with checks of the implementation, into <out>/check<N>.json (.PASSED).
"""
from __future__ import annotations

import argparse
import copy
import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE / "mx_ref"))
import mx_local  # noqa: E402
import mx_wrong  # noqa: E402
import pq_mxv  # noqa: E402
import r2_measure as rm  # noqa: E402
import rq_common as rq  # noqa: E402

LAYER, CHUNK = 9, 512
NULL_OF = ("Vstar", "T0", "INT4")      # policies repeated with another chunking of the prefix (added control, amendment 1)


def tail_scores(model, hidden_last: torch.Tensor, hidden_tail: torch.Tensor, tail: list[int], begin: int, end: int) -> list[float]:
    """log p of tail[begin:end]; tail token j is predicted from the position before it."""
    states = torch.cat([hidden_last.unsqueeze(0), hidden_tail[:-1]], dim=0)[begin:end]
    logp = torch.log_softmax(model.lm_head(states).float(), dim=-1)
    return logp.gather(1, torch.tensor(tail[begin:end], device=logp.device).unsqueeze(1)).squeeze(1).double().tolist()


@torch.inference_mode()
def score(model, prefix: list[int], next_token: int, tails: dict, straight: bool = False, chunk: int = CHUNK) -> dict:
    """tails: name -> (token ids, begin, end of the answer content). Returns lm and the per-token log p of each answer."""
    stepper = rm.Stepper(model)
    for start in range(0, len(prefix), chunk):
        hidden = stepper(torch.tensor(prefix[start:start + chunk]).unsqueeze(0), start)
    last = hidden[-1]
    out = {"lm": float(torch.log_softmax(model.lm_head(last.unsqueeze(0)).float(), dim=-1)[0, next_token])}
    names = list(tails)
    for index, name in enumerate(names):
        ids, begin, end = tails[name]
        if straight and index:                         # check: a pass of its own instead of the copied prefix cache
            stepper = rm.Stepper(model)
            for start in range(0, len(prefix), CHUNK):
                stepper(torch.tensor(prefix[start:start + CHUNK]).unsqueeze(0), start)
        elif index < len(names) - 1:
            keep = copy.deepcopy(stepper.cache)
        hidden_tail = stepper(torch.tensor(ids).unsqueeze(0), len(prefix))
        out[name] = tail_scores(model, last, hidden_tail, ids, begin, end)
        if not straight and index < len(names) - 1:
            stepper.cache = keep
    return out


@torch.inference_mode()
def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--set", required=True, choices=["calibration", "test"])
    parser.add_argument("--candidates", default="configs/mx_v/candidates.json")
    parser.add_argument("--freeze", default="configs/mx_v/freeze.json")
    parser.add_argument("--frozen", help="policy.json of fit_replay.py --fit: run only its tables (required for the test set)")
    parser.add_argument("--fit", action="store_true", help="after scoring, run fit_replay.py --fit and write <out>/policy.json")
    parser.add_argument("--selfcheck", type=int)
    parser.add_argument("--out", default="runs/mx_v/layer9")
    cli = parser.parse_args()
    exp_root = HERE.parent
    out = exp_root / cli.out
    out.mkdir(parents=True, exist_ok=True)
    freeze = json.loads((exp_root / cli.freeze).read_text())          # the conventions must exist before anything is scored
    if cli.set == "test" and not cli.frozen:
        raise SystemExit("the test set is scored with frozen tables only")
    from fit_replay import catalog
    import pq_vround
    import pq_pipeline  # noqa: F401  (puts the research code on the import path)
    from nar import experiment as base
    from transformers import AutoTokenizer
    tables = catalog().tolist()
    assert tables == freeze["section4"]["catalog"], "catalog differs from the frozen one"
    tokenizer = AutoTokenizer.from_pretrained(rq.snapshot_path(rq.MODELS["m1"]["id"]))
    template = tokenizer(mx_wrong.TEMPLATE, add_special_tokens=False)["input_ids"]
    close = tokenizer(mx_wrong.CLOSE, add_special_tokens=False)["input_ids"]
    assert mx_wrong.TEMPLATE == freeze["section4"]["template"]
    candidates = json.loads((exp_root / cli.candidates).read_text())["sets"][cli.set]["questions"]
    questions = [row for row in candidates if row["conforming"]]
    if cli.selfcheck:
        questions = questions[:cli.selfcheck]
    traces = mx_wrong.load_traces(exp_root)
    table_ids = list(range(len(tables)))
    frozen = None
    if cli.frozen:
        frozen = json.loads((exp_root / cli.frozen).read_text())
        assert frozen["catalog"] == tables
        table_ids = sorted(set(frozen["index"].values()))
    model, hooks, info = pq_mxv.load_runtime()
    reference = rm.load_reference(argparse.Namespace(model="m1"), "default")
    layers_total = len(model.model.layers)
    policies = {"Vstar": {"float_layers": [LAYER]}, **{f"T{k}": {"tables": {LAYER: tables[k]}} for k in table_ids},
                "INT4": {}, "Vfloat_all": {"float_layers": list(range(layers_total))},
                "MX_RNE_all": {"tables": {layer: tables[0] for layer in range(layers_total)}}}

    class Observer:
        layers, sink = {LAYER}, None

        def __call__(self, layer, module, first_query, weights, value, output):
            if self.sink is not None:
                self.sink.chunk(layer, module, first_query, weights, value)
    target = hooks.mx_observer = Observer()

    name = cli.set if not cli.selfcheck else f"check{cli.selfcheck}"
    meta = {"command": " ".join(sys.argv), "args": vars(cli), "checkpoint": info, "layer": LAYER, "chunk": CHUNK, "eps": 0.01,
            "template": mx_wrong.TEMPLATE, "template_ids": template, "close_ids": close, "policies": policies, "tables_run": table_ids,
            "frozen": frozen, "started": time.strftime("%F %T"), **rq.environment_record()}
    rows, checks, started = [], [], time.time()
    for count, question in enumerate(questions):
        idx = question["pool_idx"]
        trace = traces[idx]
        prefix = mx_wrong.prefix_ids(tokenizer, trace, 1024)
        next_token = trace["output_ids"][1024]
        tails, answers = {}, {"correct": question["correct"], "wrong": question["wrong"]}
        for label, text in answers.items():
            if text is None:
                continue
            content = tokenizer(text, add_special_tokens=False)["input_ids"]
            tails[label] = (template + content + close, len(template), len(template) + len(content))
        row = {"pool_idx": idx, "unique_id": question["unique_id"], "paired": question["wrong"] is not None,
               "correct": question["correct"], "wrong": question["wrong"], "wrong_source": question["wrong_source"],
               "correct_answer_in_prefix": question["correct_answer_in_prefix"], "prefix_tokens": len(prefix),
               "answer_tokens": {label: tails[label][2] - tails[label][1] for label in tails}, "policies": {}}
        for policy, spec in policies.items():
            hooks.set_policy(**spec)
            row["policies"][policy] = score(model, prefix, next_token, tails)
        # null controls: the same policy, the prefix fed in 256-token chunks. Nothing is changed but the order of the
        # floating-point sums; what comes out differently is the part of any difference that later A4 rounding makes by itself
        for policy in NULL_OF:
            hooks.set_policy(**policies[policy])
            row["policies"][f"{policy}_chunk256"] = score(model, prefix, next_token, tails, chunk=256)
        hooks.set_policy()
        row["policies"]["BF16"] = score(reference, prefix, next_token, tails)
        # layer-9 projected error through the real A4, every table against V* (one INT4 pass over prefix + correct tail)
        sink = target.sink = mx_local.Sink(trace["n_prompt_tokens"], base, pq_vround,
                                              {"INT4": None, **{f"T{k}": tables[k] for k in table_ids}}, tables[2], layers=(LAYER,))
        stepper = rm.Stepper(model)
        sequence = prefix + tails["correct"][0]
        for start in range(0, len(prefix), CHUNK):
            stepper(torch.tensor(sequence[start:min(start + CHUNK, len(prefix))]).unsqueeze(0), start)
        stepper(torch.tensor(sequence[len(prefix):]).unsqueeze(0), len(prefix))
        target.sink = None
        local = sink.finalize()[str(LAYER)]
        row["layer9"] = {"reference": local["reference"], "out": local["out"],
                         "v": {key: {"sse": sum(value["sse_by_kv_head"]), **{k: v for k, v in value.items() if not k.endswith("by_kv_head")}}
                               for key, value in local["v"].items()}, "v_energy": sum(local["v_energy_by_kv_head"])}
        del sink, stepper
        if cli.selfcheck:
            check = {"pool_idx": idx}
            hooks.set_policy(**policies["T1"])
            again = score(model, prefix, next_token, tails, straight=True)
            first = row["policies"]["T1"]
            check["copied_cache_against_own_pass_max_abs"] = max(
                [abs(a - b) for label in tails for a, b in zip(first[label], again[label])] + [abs(first["lm"] - again["lm"])])
            hooks.set_policy(**policies["Vstar"])
            repeat = score(model, prefix, next_token, tails)
            check["vstar_repeat_identical"] = repeat == row["policies"]["Vstar"]
            hooks.set_policy()
            check["policies_differ"] = len({json.dumps(row["policies"][p]) for p in policies}) == len(policies)
            check["finite"] = all(np.isfinite(v).all() for p in row["policies"].values() for v in p.values())
            check["int4_a4_error_positive"] = row["layer9"]["out"]["INT4"]["a4"] > 0
            checks.append(check)
        rows.append(row)
        show = row["policies"]
        margin = lambda p: (np.mean(show[p]["correct"]) - np.mean(show[p]["wrong"])) if row["paired"] else float("nan")      # noqa: E731
        print(f"[mx_score] {name} {count + 1}/{len(questions)} pool {idx} paired {row['paired']} m: BF16 {margin('BF16'):.3f} Vstar {margin('Vstar'):.3f} "
              f"INT4 {margin('INT4'):.3f} T{table_ids[0]} {margin(f'T{table_ids[0]}'):.3f} Vfloat_all {margin('Vfloat_all'):.3f}; lm Vstar {show['Vstar']['lm']:.3f} "
              f"INT4 {show['INT4']['lm']:.3f} {(time.time() - started) / 60:.1f} min", flush=True)
        torch.cuda.empty_cache()
    meta["finished"] = time.strftime("%F %T")
    (out / f"{name}.json").write_text(json.dumps({"meta": meta, "questions": rows, "checks": checks}, indent=1, default=str))
    paired = [row for row in rows if row["paired"]]
    mean = lambda row, policy, label: float(np.mean(row["policies"][policy][label]))      # noqa: E731
    arrays = {"qid": np.array([row["pool_idx"] for row in paired], dtype=np.int64),
              "m_ref": np.array([mean(row, "Vstar", "correct") - mean(row, "Vstar", "wrong") for row in paired]),
              "lm_ref": np.array([row["policies"]["Vstar"]["lm"] for row in paired]),
              "m": np.array([[mean(row, f"T{k}", "correct") - mean(row, f"T{k}", "wrong") for k in table_ids] for row in paired]),
              "lm": np.array([[row["policies"][f"T{k}"]["lm"] for k in table_ids] for row in paired])}
    if cli.frozen:
        arrays["policy_ids"] = np.array(table_ids, dtype=np.int64)
    np.savez(out / f"{name}.npz", **arrays)
    if cli.selfcheck:
        ok = all(c["copied_cache_against_own_pass_max_abs"] < 1e-4 and c["vstar_repeat_identical"] and c["policies_differ"] and c["finite"]
                 and c["int4_a4_error_positive"] for c in checks)
        print(json.dumps(checks, indent=1))
        if ok:
            (out / f"{name}.PASSED").write_text(time.strftime("%F %T"))
        else:
            sys.exit(1)
    elif cli.fit:
        result = subprocess.run([sys.executable, str(HERE / "mx_ref/fit_replay.py"), "--fit", str(out / f"{name}.npz")],
                                check=True, capture_output=True, text=True, cwd=HERE / "mx_ref")
        (out / "policy.json").write_text(result.stdout)
        print(result.stdout)
    elif cli.frozen:
        result = subprocess.run([sys.executable, str(HERE / "mx_ref/fit_replay.py"), "--score", str(out / f"{name}.npz"), "--frozen",
                                 str(exp_root / cli.frozen)], check=True, capture_output=True, text=True, cwd=HERE / "mx_ref")
        (out / "score.json").write_text(result.stdout)
        print(result.stdout)
    (out / f"{name}.DONE").write_text(time.strftime("%F %T"))


if __name__ == "__main__":
    main()
