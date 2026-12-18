#!/usr/bin/env python3
"""Tables of the V-only MXFP4 study: runs/mx_v/report/{local,tf,layer9}.{md,json}.

    python scripts/analysis/mx_report.py local | tf | layer9

Sums per sequence (or question) first, ratios afterwards; paired bootstrap over sequences / questions, 20,000 resamples,
numpy default_rng(20261218), 95% percentile intervals.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

EXP = Path(__file__).resolve().parents[2]
OUT = EXP / "runs/mx_v/report"
BOOT, SEED = 20000, 20261218
LAYERS = (0, 9, 18, 27)


def fmt(x, digits=4):
    if isinstance(x, str):
        return x
    if x is None or x != x:
        return "n/a"
    return f"{x:.{digits}f}" if abs(x) < 1e4 and (abs(x) >= 1e-3 or x == 0) else f"{x:.3e}"


def table(header, rows):
    out = ["| " + " | ".join(header) + " |", "|" + "|".join("---" for _ in header) + "|"]
    out += ["| " + " | ".join(fmt(c) for c in row) + " |" for row in rows]
    return "\n".join(out) + "\n"


def draws(n):
    return np.random.default_rng(SEED).integers(0, n, size=(BOOT, n))


def ratio_ci(num, den, index=None):
    """Ratio of sums with a paired bootstrap over units."""
    num, den = np.asarray(num, float), np.asarray(den, float)
    index = draws(len(num)) if index is None else index
    boot = num[index].sum(1) / den[index].sum(1)
    return float(num.sum() / den.sum()), *np.quantile(boot, [0.025, 0.975]).tolist()


def mean_ci(diff, index=None):
    diff = np.asarray(diff, float)
    index = draws(len(diff)) if index is None else index
    return float(diff.mean()), *np.quantile(diff[index].mean(1), [0.025, 0.975]).tolist()


def ci(triple, digits=4):
    return f"{fmt(triple[0], digits)} [{fmt(triple[1], digits)}, {fmt(triple[2], digits)}]"


def local() -> None:
    root = EXP / "runs/mx_v/local/development"
    meta = json.loads((root / "meta.json").read_text())
    rows = [json.loads(path.read_text()) for path in sorted(root.glob("dev*.json"), key=lambda p: int(p.stem[3:]))]
    index = draws(len(rows))
    names = ("INT4", "MX_RNE", "MX_DC", "MX_W")
    text = [f"# MXFP4 V cache, local replay (development, {len(rows)} sequences of 8,192 tokens)\n",
            f"Source: `{meta['command']}`. Tables: {json.dumps(meta['policies'])}. Logical payload per KV head and token: "
            f"MXFP4 {meta['payload']['mxfp4']['bytes_per_head']} bytes, INT4 with FP16 scale and offset {meta['payload']['int4_g128']['bytes_per_head']} bytes.\n"]
    result = {"sequences": [row["id"] for row in rows], "layers": {}}
    for layer in LAYERS:
        get = lambda f: np.array([f(row["layers"][str(layer)]) for row in rows], float)      # noqa: E731
        res = result["layers"][str(layer)] = {}
        text.append(f"\n## Layer {layer}\n")
        energy = get(lambda s: sum(s["v_energy_by_kv_head"]))
        body = []
        for name in names:
            sse = get(lambda s: sum(s["v"][name]["sse_by_kv_head"]))
            row = [name, ci(ratio_ci(sse, energy, index), 5)]
            for key in ("block_mean_sse_by_kv_head", "head_mean_sse_by_kv_head", "walsh_table2_sse_by_kv_head"):
                row.append(float(get(lambda s: sum(s["v"][name][key])).sum() / get(lambda s: sum(s["v"]["MX_RNE"][key])).sum()))
            row.append(ci(ratio_ci(sse, get(lambda s: sum(s["v"]["INT4"]["sse_by_kv_head"])), index)))
            row.append(ci(ratio_ci(sse, get(lambda s: sum(s["v"]["MX_RNE"]["sse_by_kv_head"])), index)))
            extra = rows[0]["layers"][str(layer)]["v"][name]
            if "codes_changed_share" in extra:
                row += [float(get(lambda s: s["v"][name]["codes_changed_share"]).mean()), float(get(lambda s: s["v"][name]["largest_block_sse_over_rne"]).max()),
                        int(get(lambda s: s["v"][name]["blocks_over_cap"]).sum())]
            else:
                row += ["", "", ""]
            body.append(row)
        res["v"] = {row[0]: row[1:] for row in body}
        text.append("### V error (all tokens)\n\n" + table(
            ["variant", "SSE / V energy", "block-mean error / RNE", "head-mean error / RNE", "error along table-2 Walsh rows / RNE", "SSE / INT4", "SSE / MX RNE",
             "codes changed vs RNE", "largest block SSE / RNE", "blocks over the 1% cap"], body))
        by_head = []
        for name in names:
            for kv in range(2):
                by_head.append([name, kv, float(get(lambda s: s["v"][name]["sse_by_kv_head"][kv]).sum() / get(lambda s: s["v_energy_by_kv_head"][kv]).sum()),
                                float(get(lambda s: s["out"][name]["linear_by_kv_head"][kv]).sum() / get(lambda s: s["out"]["INT4"]["linear_by_kv_head"][kv]).sum())])
        res["by_kv_head"] = by_head
        text.append("### By KV head\n\n" + table(["variant", "KV head", "SSE / V energy", "linear projected error / INT4"], by_head))
        body = []
        ref = get(lambda s: s["reference"]["linear"])
        for name in names:
            row = [name]
            for stage in ("attention", "linear", "a4"):
                num = get(lambda s: s["out"][name][stage])
                row.append(ci(ratio_ci(num, get(lambda s: s["out"]["INT4"][stage]), index)))
            for stage in ("linear", "a4"):
                row.append(ci(ratio_ci(get(lambda s: s["out"][name][stage]), get(lambda s: s["out"]["MX_RNE"][stage]), index)))
            row.append(float(get(lambda s: s["out"][name]["a4"]).sum() / ref.sum()))
            row.append(float(get(lambda s: s["out"][name]["a4"]).sum() / get(lambda s: s["out"][name]["linear"]).sum()))
            body.append(row)
        res["out"] = {row[0]: row[1:] for row in body}
        res["a4_of_reference_over_reference"] = float(get(lambda s: s["reference"]["a4_of_reference"]).sum() / ref.sum())
        text.append("### Output error against V* (queries after the prompt, sources outside the 32-token window)\n\n" + table(
            ["variant", "attention output / INT4", "through o_proj (linear) / INT4", "through real A4 and o_proj / INT4", "linear / MX RNE", "real A4 / MX RNE",
             "real-A4 error / energy of the V* output", "real A4 / linear"], body)
            + f"\nA4 error of the V* output itself (A4(x*) - x*) through o_proj, relative to the energy of the V* output: {fmt(res['a4_of_reference_over_reference'])}.\n")
    text.append("\n## Geometric mean over the four layers (real A4 projected error)\n")
    body = []
    for name in names[1:]:
        for den in ("INT4", "MX_RNE"):
            if den == name:
                continue
            per = np.array([[row["layers"][str(layer)]["out"][name]["a4"] for layer in LAYERS] for row in rows])
            base = np.array([[row["layers"][str(layer)]["out"][den]["a4"] for layer in LAYERS] for row in rows])
            point = float(np.exp(np.log(per.sum(0) / base.sum(0)).mean()))
            boot = np.exp(np.log(per[index].sum(1) / base[index].sum(1)).mean(1))
            body.append([f"{name} / {den}", f"{fmt(point)} [{fmt(np.quantile(boot, .025))}, {fmt(np.quantile(boot, .975))}]"])
    result["geometric_mean"] = body
    text.append(table(["ratio", "geometric mean over layers [95% interval over sequences]"], body))
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "local.md").write_text("\n".join(text))
    (OUT / "local.json").write_text(json.dumps(result, indent=1, default=float))
    print("\n".join(text))


def tf() -> None:
    root = EXP / "runs/mx_v/tf/development"
    meta = json.loads((root / "meta.json").read_text())
    files = sorted(root.glob("dev*.npz"), key=lambda p: int(p.stem[3:]))
    data = [dict(np.load(path)) for path in files]
    index = draws(len(data))
    passes = list(meta["passes"])
    text = [f"# MXFP4 V cache, teacher forcing (development, {len(data)} sequences)\n",
            f"Source: `{meta['command']}`. KL(BF16 || pass) over the whole vocabulary and NLL of the observed next token, mean over the measured positions "
            "of a sequence, then over sequences; differences against C0 with INT4 V, paired by sequence.\n"]
    stat = lambda key: np.array([row[key].astype(np.float64).mean() for row in data])      # noqa: E731
    low = lambda key: np.array([row[key].astype(np.float64)[row["p_next"] < 0.5].mean() for row in data])      # noqa: E731
    base_kl, base_nll = stat("kl_INT4"), stat("nll_INT4")
    body, result = [], {"sequences": [p.stem for p in files], "passes": {}}
    for name in passes:
        kl, nll, agree = stat(f"kl_{name}"), stat(f"nll_{name}"), stat(f"agree_{name}")
        row = [name, float(kl.mean()), ci(mean_ci(kl - base_kl, index)), float((kl.mean() - base_kl.mean()) / base_kl.mean()), float(nll.mean()),
               ci(mean_ci(nll - base_nll, index)), float(1 - agree.mean()), float(low(f"kl_{name}").mean()), ci(mean_ci(low(f"kl_{name}") - low("kl_INT4"), index))]
        body.append(row)
        result["passes"][name] = row[1:]
    result["bf16_nll"] = float(stat("nll_bf16").mean())
    text.append(table(["pass", "KL", "KL - INT4 [95%]", "relative change of KL", "NLL", "NLL - INT4 [95%]", "top-1 disagreement with BF16",
                       "KL where p_BF16(next) < 0.5", "same, minus INT4 [95%]"], body))
    text.append(f"\nBF16 NLL on the same positions: {fmt(result['bf16_nll'])}. Share of the INT4 KL removed by keeping V in floating point at every layer: "
                f"{fmt(1 - stat('kl_Vfloat_all').mean() / base_kl.mean())}.\n")
    pairs = [("MX_RNE_all", "INT4"), ("MX_DC_all", "MX_RNE_all"), ("MX_W_all", "MX_RNE_all"), ("MX_DC_all", "MX_W_all")]
    pairs += [(f"MX_RNE@{layer}", f"Vstar@{layer}") for layer in LAYERS] + [(f"MX_DC@{layer}", f"MX_RNE@{layer}") for layer in LAYERS] \
        + [(f"MX_W@{layer}", f"MX_RNE@{layer}") for layer in LAYERS] + [("INT4", f"Vstar@{layer}") for layer in LAYERS]
    body = [[f"{a} - {b}", ci(mean_ci(stat(f"kl_{a}") - stat(f"kl_{b}"), index), 5), ci(mean_ci(stat(f"nll_{a}") - stat(f"nll_{b}"), index), 5)] for a, b in pairs]
    result["pairs"] = body
    text.append("\n## Paired differences\n\n" + table(["difference", "KL [95%]", "NLL [95%]"], body))
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "tf.md").write_text("\n".join(text))
    (OUT / "tf.json").write_text(json.dumps(result, indent=1, default=float))
    print("\n".join(text))


def layer9() -> None:
    root = EXP / "runs/mx_v/layer9"
    policy = json.loads((root / "policy.json").read_text())
    candidates = json.loads((EXP / "configs/mx_v/candidates.json").read_text())
    text = ["# Layer-9 direction experiment (MXFP4 tables chosen by an answer-margin signal or by a next-token signal)\n"]
    result = {"policy": policy, "coverage": {name: {k: v for k, v in spec.items() if k != "questions"} for name, spec in candidates["sets"].items()}}
    text.append("## Sets and pairing coverage\n\n" + table(
        ["set", "questions with a conforming prefix", "paired (credible wrong answer)", "from earlier runs", "from BF16 short samples", "answer string already in the prefix"],
        [[name, spec["conforming"], spec["paired"], spec["paired_from_earlier_runs"], spec["paired_from_bf16_samples"], spec["answer_in_prefix"]]
         for name, spec in candidates["sets"].items()]))
    idx = policy["index"]
    text.append("## Calibration (fit_replay.py --fit)\n\n" + table(
        ["table", "ids (KV head 0 | KV head 1)", "margin MSE vs V*", "next-token MSE vs V*", "chosen by"],
        [[k, " ".join(map(str, policy["catalog"][k][0])) + " | " + " ".join(map(str, policy["catalog"][k][1])), policy["task_train_mse"][k], policy["lm_train_mse"][k],
          ", ".join(label for label, value in idx.items() if value == k)] for k in range(len(policy["catalog"]))])
        + f"\nCalibration questions in the fit: {len(policy['train_ids'])}. Task table {idx['task']}, LM table {idx['LM']}"
        + (": **the same table; the two signals cannot be told apart in this round.**\n" if idx["task"] == idx["LM"] else ".\n"))
    for name in ("calibration", "test"):
        path = root / f"{name}.json"
        if not path.exists():
            continue
        questions = json.loads(path.read_text())["questions"]
        paired = [q for q in questions if q["paired"]]
        index, index_all = draws(len(paired)), draws(len(questions))
        mean = lambda q, p, label: float(np.mean(q["policies"][p][label]))      # noqa: E731
        margin = lambda p, rows=paired: np.array([mean(q, p, "correct") - mean(q, p, "wrong") for q in rows])      # noqa: E731
        nll = lambda p: np.array([-mean(q, p, "correct") for q in questions])      # noqa: E731
        lm = lambda p: np.array([q["policies"][p]["lm"] for q in questions])      # noqa: E731
        available = [p for p in questions[0]["policies"]]
        labels = {f"T{v}": [] for v in idx.values()}
        for label, value in idx.items():
            labels[f"T{value}"].append(label)
        shown = [p for p in available if p.startswith("T") and "_" not in p and (name == "calibration" or p in labels)] + [p for p in ("INT4", "Vfloat_all", "MX_RNE_all", "BF16") if p in available]
        ref = margin("Vstar")
        res = result[name] = {"questions": len(questions), "paired": len(paired), "policies": {}}
        text.append(f"\n## {name.capitalize()} set: {len(questions)} questions, {len(paired)} paired\n")
        body = []
        for p in ["Vstar"] + shown:
            m = margin(p)
            a4 = None
            if p.startswith("T") or p == "INT4":
                a4 = float(sum(q["layer9"]["out"][p]["a4"] for q in questions) / sum(q["layer9"]["reference"]["linear"] for q in questions))
            row = [p + (" (" + ", ".join(labels[p]) + ")" if p in labels else ""), float(((m - ref) ** 2).mean()), float(np.abs(m - ref).mean()), float(m.mean()),
                   float((m < 0).mean()), int(((ref > 0) & (m <= 0)).sum()), int(((ref <= 0) & (m > 0)).sum()), float(nll(p).mean()),
                   ci(mean_ci(nll(p) - nll("Vstar"), index_all)), float(((nll(p) - nll("Vstar")) ** 2).mean()), float(((lm(p) - lm("Vstar")) ** 2).mean()), a4]
            body.append(row)
            res["policies"][p] = row[1:]
        text.append(table(["policy", "margin distortion (m - m_ref)^2", "mean |m - m_ref|", "mean margin m", "share ranking the wrong answer first",
                           "flips right -> wrong vs V*", "flips wrong -> right vs V*", "correct-answer NLL (all questions)", "NLL - V* [95%]",
                           "correct-answer distortion (NLL - NLL_ref)^2, all questions", "next-token distortion (lm - lm_ref)^2", "layer-9 real-A4 error / V* output energy"], body))
        text.append(f"\nV* ranks the wrong answer first on {int((ref <= 0).sum())} of {len(paired)} paired questions; BF16 on {int((margin('BF16') <= 0).sum())}.\n")
        nulls = [p for p in ("Vstar", "T0", "INT4") if f"{p}_chunk256" in available]
        if nulls:
            # amendment 1: same policy, same tokens, prefix fed in 256-token chunks instead of 512
            body = []
            for p in nulls:
                q = f"{p}_chunk256"
                body.append([f"{q} vs {p}", float(((margin(q) - margin(p)) ** 2).mean()), float(np.abs(margin(q) - margin(p)).mean()),
                             float(((nll(q) - nll(p)) ** 2).mean()), float(((lm(q) - lm(p)) ** 2).mean()),
                             float(((margin(q) - margin("Vstar_chunk256")) ** 2).mean()) if "Vstar_chunk256" in available else None])
            res["null_control"] = body
            text.append("\n### Null control (amendment 1): the same policy with the prefix fed in 256-token chunks\n\n" + table(
                ["pair", "margin distortion (m - m')^2", "mean |m - m'|", "correct-answer distortion, all questions", "next-token distortion",
                 "margin distortion vs V* within the 256-token chunking"], body)
                + "\nThe first row is the distortion with no change of V at all; a table whose distortion against V* is not below it cannot be told from no change by this readout.\n")
        if "Vfloat_all" in available:
            # same prefix, V of every layer in floating point: how much the answer readout depends on V at all
            body = []
            for a, b in (("Vfloat_all", "INT4"), ("MX_RNE_all", "INT4"), ("MX_RNE_all", "Vfloat_all"), ("INT4", "BF16"), ("Vfloat_all", "BF16")):
                if a in available and b in available:
                    body.append([f"{a} - {b}", ci(mean_ci(nll(a) - nll(b), index_all)), ci(mean_ci(margin(a) - margin(b), index)) if len(paired) else "n/a",
                                 ci(mean_ci(-(lm(a) - lm(b)), index_all))])
            res["all_layer_v"] = body
            text.append("\n### V of every layer in floating point or in MXFP4, same prefix\n\n" + table(
                ["difference", "correct-answer NLL [95%], all questions", "margin [95%], paired questions", "NLL of the next token of the prefix [95%], all questions"], body))
        if f"T{idx['task']}" in available:
            task = f"T{idx['task']}"
            d_task = (margin(task) - ref) ** 2
            body = []
            for label in ("RNE", "random", "LM", "DC"):
                other = f"T{idx[label]}"
                if other == task:
                    body.append([f"task - {label}", "same table", "", "", ""])
                    continue
                body.append([f"task - {label}", ci(mean_ci(d_task - (margin(other) - ref) ** 2, index)), ci(mean_ci(nll(task) - nll(other), index_all)),
                             ci(mean_ci(np.abs(margin(task) - ref) - np.abs(margin(other) - ref), index)),
                             ci(mean_ci((nll(task) - nll("Vstar")) ** 2 - (nll(other) - nll("Vstar")) ** 2, index_all), 5)])
            body.append(["task - INT4", ci(mean_ci(d_task - (margin("INT4") - ref) ** 2, index)), ci(mean_ci(nll(task) - nll("INT4"), index_all)),
                         ci(mean_ci(np.abs(margin(task) - ref) - np.abs(margin("INT4") - ref), index)),
                         ci(mean_ci((nll(task) - nll("Vstar")) ** 2 - (nll("INT4") - nll("Vstar")) ** 2, index_all), 5)])
            res["task_minus"] = body
            text.append("\n### Task table against the controls (paired by question)\n\n" + table(
                ["difference", "margin distortion [95%], paired questions", "correct-answer NLL [95%], all questions", "|m - m_ref| [95%]",
                 "correct-answer distortion [95%], all questions (not the selection objective)"], body))
            for stratum, flag in (("answer string already in the prefix", True), ("not yet in the prefix", False)):
                rows = [q for q in paired if q["correct_answer_in_prefix"] == flag]
                if not rows:
                    continue
                r = margin("Vstar", rows)
                text.append(f"\nStratum, {stratum} ({len(rows)} paired questions): margin distortion " + ", ".join(
                    f"{p} {fmt(float(((margin(p, rows) - r) ** 2).mean()))}" for p in shown if p.startswith("T") or p == "INT4") + ".\n")
        if name == "test" and (root / "score.json").exists():
            score = json.loads((root / "score.json").read_text())
            res["fit_replay_score"] = score
            upper = {label: value[2] for label, value in score["task_minus_control"].items()}
            task, rne = f"T{idx['task']}", f"T{idx['RNE']}"
            gate = {"task_minus_RNE_upper_below_zero": upper.get("RNE", 0) < 0 if idx["task"] != idx["RNE"] else False,
                    "task_minus_random_upper_below_zero": upper.get("random", 0) < 0 if idx["task"] != idx["random"] else False,
                    "task_nll_not_worse_than_RNE": bool(nll(task).mean() <= nll(rne).mean()),
                    "task_minus_LM_upper_below_zero": upper.get("LM", 0) < 0 if idx["task"] != idx["LM"] else False}
            gate["continuation"] = bool(gate["task_minus_RNE_upper_below_zero"] and gate["task_minus_random_upper_below_zero"] and gate["task_nll_not_worse_than_RNE"])
            res["gate"] = gate
            text.append("\n### fit_replay.py --score (the supplied tool)\n\n```json\n" + json.dumps(score, indent=1) + "\n```\n\n### Gate\n\n```json\n"
                        + json.dumps(gate, indent=1) + "\n```\n")
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "layer9.md").write_text("\n".join(text))
    (OUT / "layer9.json").write_text(json.dumps(result, indent=1, default=float))
    print("\n".join(text))


if __name__ == "__main__":
    {"local": local, "tf": tf, "layer9": layer9}[sys.argv[1]]()
