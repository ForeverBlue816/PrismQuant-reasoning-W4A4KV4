#!/usr/bin/env python3
"""Reports of the dynamics-aware rotation round (configs/dar/freeze.json). CPU only.

  dar_report.py pert-selftest [DIR]     checks of the single-perturbation measurement (freeze: section5 selftest_pass)
  dar_report.py wak [DIR] [--name N]    W / A / K attribution from the 8 cells, entries, controls, position buckets
"""
from __future__ import annotations

import json
import sys
from itertools import permutations
from pathlib import Path

import numpy as np

EXP = Path(__file__).resolve().parents[2]
OUT = EXP / "runs/dar/report"
SEED, BOOT = 20261221, 20000


def fmt(x, digits=4):
    if isinstance(x, str):
        return x
    if x is None or x != x:
        return "n/a"
    return f"{x:.{digits}f}" if (abs(x) < 1e4 and abs(x) >= 1e-3) or x == 0 else f"{x:.2e}"


def table(header, rows):
    out = ["| " + " | ".join(header) + " |", "|" + "|".join("---" for _ in header) + "|"]
    out += ["| " + " | ".join(fmt(c) for c in row) + " |" for row in rows]
    return "\n".join(out) + "\n"


def draws(n):
    return np.random.default_rng(SEED).integers(0, n, size=(BOOT, n))


def mean_ci(values, index=None):
    values = np.asarray(values, float)
    index = draws(len(values)) if index is None else index
    return float(values.mean()), *np.quantile(values[index].mean(1), [0.025, 0.975]).tolist()


def ratio_ci(num, den, index=None):
    num, den = np.asarray(num, float), np.asarray(den, float)
    index = draws(len(num)) if index is None else index
    return float(num.mean() / den.mean()), *np.quantile(num[index].mean(1) / den[index].mean(1), [0.025, 0.975]).tolist()


def ci(triple, digits=4):
    return f"{fmt(triple[0], digits)} [{fmt(triple[1], digits)}, {fmt(triple[2], digits)}]"


def dplus(d):
    return d[..., 1:65].mean(-1)


# ------------------------------------------------------------------------------------------------ self-test -----
def pert_selftest(directory: str = "runs/dar/perturb/selftest") -> None:
    root = EXP / directory
    meta = json.loads((root / "meta.json").read_text())
    names, layers = meta["rows"], meta["layers"]
    col = {name: i for i, name in enumerate(names)}
    files = sorted(root.glob("*.npz"))
    data = {f.stem: np.load(f) for f in files}
    controls = [item for f in sorted(root.glob("*.controls.json")) for item in json.loads(f.read_text())]
    text = [f"# Single-perturbation measurement: self-test ({len(files)} sequences, layers {layers})\n",
            f"Source: `{meta['command']}`. Rows of a batch: {', '.join(names)}.\n"]
    result = {"layers": {}, "sequences": list(data)}
    site = meta.get("site", "down")
    last = len(layers) - 1 if site != "qkv" else -1          # q/k/v input: the last layer is not a control (amendment 2)
    blank_in_batch = max(float(np.abs(d["d_main"][:, :, col["blank"]]).max()) for d in data.values())
    blank_single = np.array([item["blank_single_vs_batch"] for item in controls])
    repeat = max(item["batch_repeat_max_abs_difference"] for item in controls)
    last_rows = (np.concatenate([dplus(d["d_main"][:, last, 2:2 + len(meta["args"]["candidates"])]).ravel() for d in data.values()])
                 if last >= 0 else np.zeros(1))
    noise = max(float(np.quantile(blank_single, 0.95)), float(np.quantile(last_rows, 0.95)))
    result.update(blank_in_batch_max=blank_in_batch, blank_single_vs_batch_p95=float(np.quantile(blank_single, 0.95)),
                  blank_single_vs_batch_max=float(blank_single.max()), batch_repeat_max_abs_logprob_difference=repeat,
                  last_layer_dplus_p95=float(np.quantile(last_rows, 0.95)), last_layer_dplus_max=float(last_rows.max()), noise=noise)
    text.append(table(["control", "value"], [
        ["blank row inside the batch, largest |d_k|", blank_in_batch],
        ["clean row of the batch against the clean row alone, d_k: 95th percentile / largest", f"{fmt(result['blank_single_vs_batch_p95'])} / {fmt(float(blank_single.max()))}"],
        ["the same batch twice, largest |difference of log-probabilities|", repeat],
        [f"last layer ({layers[last]}), D+ of the candidates: 95th percentile / largest", f"{fmt(result['last_layer_dplus_p95'])} / {fmt(float(last_rows.max()))}"],
        ["noise (larger of the two 95th percentiles)", noise]]))
    body, scaling, replace = [], [], []
    for i, layer in enumerate(layers):
        per_question = np.array([dplus(d["d_main"][:, i, col["c0"]]).mean() for d in data.values()])
        d0 = np.concatenate([d["d_main"][:, i, col["c0"], 0] for d in data.values()])
        dp = np.concatenate([dplus(d["d_main"][:, i, col["c0"]]) for d in data.values()])
        seg = [float(np.concatenate([d["d_main"][:, i, col["c0"], a:b + 1].mean(-1) for d in data.values()]).mean()) for a, b in ((1, 8), (9, 32), (33, 64))]
        usable = bool(i != last and np.median(per_question) > 10 * noise)
        haar = np.concatenate([dplus(d["d_main"][:, i, col["haar"]]) for d in data.values()]) if "haar" in col else None
        e2 = np.concatenate([d["e2_main"][:, i, col["c0"]] for d in data.values()])
        e2h = np.concatenate([d["e2_main"][:, i, col["haar"]] for d in data.values()]) if "haar" in col else None
        kd = np.concatenate([d["d_main"][:, i, col["K4chunk"]] for d in data.values()]) if "K4chunk" in col else None
        result["layers"][str(layer)] = {"median_question_dplus_c0": float(np.median(per_question)), "ratio_to_noise": float(np.median(per_question) / noise) if noise > 0 else float("inf"),
                                        "usable": usable, "median_d0": float(np.median(d0)), "median_dplus": float(np.median(dp)), "segments": seg}
        body.append([layer, float(np.median(d0)), float(np.median(dp)), float(np.median(dp / d0)), *seg, float(np.median(per_question)),
                     fmt(float(np.median(per_question) / noise)) if noise > 0 else "inf (noise 0)", "last layer: control" if i == last else str(usable),
                     float(np.median(e2h / e2)) if e2h is not None else None, float(np.median(haar / np.maximum(dp, 1e-300))) if haar is not None and i != last else None,
                     float(np.median(kd[:, 0])) if kd is not None else None, float(np.median(dplus(kd))) if kd is not None else None])
        if i != last:
            row = [layer]
            for name, expect in (("c0x+0.5", 0.25), ("c0x+0.1", 0.01), ("c0x-0.1", 0.01), ("c0x-1", 1.0)):
                if name in col:
                    a = np.concatenate([dplus(d["d_main"][:, i, col[name]]) for d in data.values()])
                    a0 = np.concatenate([d["d_main"][:, i, col[name], 0] for d in data.values()])
                    row += [f"{fmt(float(np.median(a / dp)))} (D0 {fmt(float(np.median(a0 / d0)))}; expected {expect})"]
            scaling.append(row)
        items = [item for item in controls if item["layer"] == layer and item["H"] == 64]
        single = np.array([[item["single_replay"]["Dplus"], item["single_replay"]["batch_Dplus"], item["single_replay"]["D0"], item["single_replay"]["batch_D0"]] for item in items])
        checks = [item["replace_check"] for item in items if "replace_check" in item]
        row = [layer, len(items), float(np.median(single[:, 2] / single[:, 3])),
               float(np.median(single[:, 0] / single[:, 1])) if i != last else None, len(checks)]
        if checks:
            two = [c.get("two_float_models", {}) for c in checks]
            rel = np.array([c["e_relative_l2"] if "e_relative_l2" in c else c["two_float_models"]["e_relative_l2"] for c in checks])
            same = [c.get("same_path_e_relative_l2", c.get("same_path", {}).get("e_from_runtime_input_relative_l2")) for c in checks]
            equal = [c.get("quantizer_output_equal", c.get("same_path", {}).get("quantizer_output_equal")) for c in checks]
            r0 = np.array([c["runtime_D0"] / c["injected_D0"] for c in checks])
            rp = np.array([c["runtime_Dplus"] / c["injected_Dplus"] for c in checks if c["injected_Dplus"] > 10 * noise]) if i != last else np.array([])
            row += [float(rel.max()), f"{fmt(float(r0.min()))} .. {fmt(float(r0.max()))}",
                    f"{fmt(float(rp.min()))} .. {fmt(float(rp.max()))} (n={len(rp)})" if len(rp) else "n/a",
                    float(max(c["clean_KL_plain_vs_runtime_max"] for c in checks))]
            row += [str(all(equal)) if equal[0] is not None else "n/a", float(max(same)) if same[0] is not None else None,
                    float(np.median([t["rotated_input_relative_l2"] for t in two])) if two[0] else None,
                    float(np.median([t["share_of_values_quantized_to_another_level"] for t in two])) if two[0] else None]
            result["layers"][str(layer)]["replacement"] = {"e_relative_l2_max": float(rel.max()), "D0_ratio": [float(r0.min()), float(r0.max())],
                                                          "Dplus_ratio": [float(rp.min()), float(rp.max())] if len(rp) else None,
                                                          "quantizer_output_equal": all(equal) if equal[0] is not None else None,
                                                          "same_path_e_relative_l2_max": float(max(same)) if same[0] is not None else None}
        replace.append(row)
    text.append("\n## C0 error, per layer\n\n" + table(
        ["layer", "median D0", "median D+", "median D+ / D0", "mean d, k 1-8", "k 9-32", "k 33-64", "median over questions of the question-level D+",
         "that / noise", "usable (> 10 x noise)", "Haar / C0: ||e||^2", "Haar / C0: D+", "real K4 chunk: median D0", "real K4 chunk: median D+"], body))
    text.append("\n## Scaling of the C0 error (median ratio of D+ to D+ at the full error)\n\n" + table(["layer", "0.5 x", "+0.1 x", "-0.1 x", "-1 x"], scaling))
    text.append("\n## Batch against single replay, and the real A4 replacement in the rotated model\n\n" + table(
        ["layer", "points", "single / batch: D0", "single / batch: D+", "replacement points", "largest relative L2 difference of e", "runtime / injected D0: range",
         "runtime / injected D+: range (points above 10 x noise)", "largest d_k between the two clean models", "quantizer output bitwise equal (same input)",
         "same path: largest relative L2 difference of e", "two float models: median relative difference of the rotated input", "median share of values quantized to another level"], replace))
    passed = {"blank": blank_in_batch == 0 or blank_in_batch < 1e-12, "last_layer": result["last_layer_dplus_max"] <= max(10 * result["blank_single_vs_batch_max"], 1e-12),
              "replacement_e_two_float_models_within_1pct (first rule, replaced by amendment 1)": all(v.get("replacement", {"e_relative_l2_max": 0})["e_relative_l2_max"] <= 0.01 for v in result["layers"].values()),
              "replacement_same_path (amendment 1)": all((v["replacement"]["quantizer_output_equal"] is not False) and (v["replacement"]["same_path_e_relative_l2_max"] is None or v["replacement"]["same_path_e_relative_l2_max"] <= 1e-3)
                                                         for v in result["layers"].values() if v.get("replacement")),
              "replacement_dplus": all(0.9 <= r <= 1.1 for v in result["layers"].values() if v.get("replacement") and v["replacement"]["Dplus_ratio"] for r in v["replacement"]["Dplus_ratio"]),
              "usable_layers": [int(k) for k, v in result["layers"].items() if v["usable"]]}
    result["passed"] = passed
    text.append("\n## Verdict\n\n```json\n" + json.dumps(passed, indent=1) + "\n```\n")
    OUT.mkdir(parents=True, exist_ok=True)
    stem = "perturb_" + Path(directory).name
    (OUT / f"{stem}.md").write_text("\n".join(text))
    (OUT / f"{stem}.json").write_text(json.dumps(result, indent=1, default=float))
    print("\n".join(text))


# ---------------------------------------------------------------------------------------------- attribution -----
def shapley(cell) -> dict:
    """cell[(w, a, k)] with True = quantized. Value of a coalition S of quantized factors: KL(S) - KL(none)."""
    value = lambda s: cell[("W" in s, "A" in s, "K" in s)] - cell[(False, False, False)]      # noqa: E731
    out = {f: 0.0 for f in "WAK"}
    for order in permutations("WAK"):
        seen = set()
        for f in order:
            out[f] += (value(seen | {f}) - value(seen)) / 6
            seen.add(f)
    return out


def wak(directory: str = "runs/dar/wak/m1_dev32", name: str = "m1") -> None:
    root = EXP / directory
    meta = json.loads((root / "meta.json").read_text())
    files = sorted(root.glob("*.npz"))
    data = [np.load(f) for f in files]
    passes = [key[3:] for key in data[0].files if key.startswith("kl_")]
    kl = {p: np.array([d[f"kl_{p}"].mean() for d in data]) for p in passes}
    nll = {p: np.array([d[f"nll_{p}"].mean() for d in data]) for p in passes}
    dis = {p: np.array([1 - d[f"agree_{p}"].mean() for d in data]) for p in passes}
    index = draws(len(data))
    text = [f"# W / A / K attribution ({name}, {len(data)} sequences)\n", f"Source: `{meta['command']}`. KL(BF16 || pass), mean over the measured positions of a sequence, then over sequences; differences paired by sequence. V is INT4 as in C0 in every pass but `allfloat` and `fp32_plain`.\n"]
    result = {"sequences": len(data), "passes": {}}
    body = []
    for p in passes:
        row = [p, float(kl[p].mean()), ci(mean_ci(kl[p] - kl["W4A4K4"], index)), float(nll[p].mean()), ci(mean_ci(nll[p] - nll["W4A4K4"], index)), float(dis[p].mean())]
        result["passes"][p] = {"kl": row[1], "kl_minus_c0": mean_ci(kl[p] - kl["W4A4K4"], index), "nll": row[3], "top1_disagreement": row[5]}
        body.append(row)
    text.append(table(["pass", "KL", "KL - C0 [95%]", "NLL", "NLL - C0 [95%]", "top-1 disagreement with BF16"], body))
    cells = {(w, a, k): f"W{'4' if w else 'f'}A{'4' if a else 'f'}K{'4' if k else 'f'}" for w in (True, False) for a in (True, False) for k in (True, False)}
    if all(v in kl for v in cells.values()):
        per_sequence = [shapley({key: kl[v][i] for key, v in cells.items()}) for i in range(len(data))]
        total = kl["W4A4K4"] - kl["WfAfKf"]
        body = []
        for f in "WAK":
            share = np.array([s[f] for s in per_sequence])
            single = kl["W4A4K4"] - kl[cells[tuple(x != f for x in "WAK")]]          # restore f alone from C0
            alone = kl[cells[tuple(x == f for x in "WAK")]] - kl["WfAfKf"]             # f alone quantized
            body.append([f, ci(mean_ci(single, index)), ci(ratio_ci(single, kl["W4A4K4"], index)), ci(mean_ci(alone, index)), ci(mean_ci(share, index)), ci(ratio_ci(share, total, index))])
            result.setdefault("shapley", {})[f] = {"value": mean_ci(share, index), "share_of_total": ratio_ci(share, total, index),
                                                   "restore_alone": mean_ci(single, index), "quantize_alone": mean_ci(alone, index)}
        pair = lambda f, g: (kl["W4A4K4"] - kl[cells[tuple(x not in (f, g) for x in "WAK")]]) - (kl["W4A4K4"] - kl[cells[tuple(x != f for x in "WAK")]]) - (kl["W4A4K4"] - kl[cells[tuple(x != g for x in "WAK")]])      # noqa: E731
        inter = [[f"{f} x {g}", ci(mean_ci(pair(f, g), index))] for f, g in (("W", "A"), ("W", "K"), ("A", "K"))]
        three = total - sum(kl[cells[tuple(x == f for x in "WAK")]] - kl["WfAfKf"] for f in "WAK")
        result["total"] = mean_ci(total, index)
        result["v4_only"] = float(kl["WfAfKf"].mean())
        text.append(f"\n## Decomposition of KL(C0) - KL(only V4) = {ci(mean_ci(total, index))}; KL with only V4 left: {fmt(float(kl['WfAfKf'].mean()))}\n\n" + table(
            ["factor", "KL removed by restoring it alone", "share of the C0 KL", "KL added when it alone is quantized", "Shapley value", "Shapley share of the total"], body)
            + "\nSecond-order terms: gain of restoring both minus the two single gains (positive = the two errors amplify each other).\n\n" + table(["pair", "interaction [95%]"], inter)
            + f"\nTotal minus the sum of the three alone-quantized effects: {ci(mean_ci(three, index))}.\n")
    entries = [p for p in passes if p.startswith("A_")]
    if entries:
        body = [[p[2:], ci(mean_ci(kl["W4A4K4"] - kl[p], index)), ci(ratio_ci(kl["W4A4K4"] - kl[p], kl["W4A4K4"], index))] for p in entries]
        if "W4AfK4" in kl:
            body.append(["all four", ci(mean_ci(kl["W4A4K4"] - kl["W4AfK4"], index)), ci(ratio_ci(kl["W4A4K4"] - kl["W4AfK4"], kl["W4A4K4"], index))])
        result["entries"] = {row[0]: row[1] for row in body}
        text.append("\n## Activation quantizer by entry (one class restored, the other three and W, K, V as in C0)\n\n" + table(["entry", "KL removed [95%]", "share of the C0 KL"], body))
    edges = [0, 512, 1024, 2048, 4096, 8192]
    shown = [p for p in ("W4A4K4", "WfA4K4", "W4AfK4", "W4A4Kf", "WfAfKf") if p in kl]
    body = []
    for low, high in zip(edges[:-1], edges[1:]):
        row = [f"{low}-{high}"]
        for p in shown:
            parts = [d[f"kl_{p}"][low:high] for d in data if d[f"kl_{p}"].shape[0] > low]
            row.append(float(np.mean([part.mean() for part in parts])) if parts else None)
        body.append(row)
    text.append("\n## KL by position after the prompt (generated-token index)\n\n" + table(["positions"] + shown, body))
    result["buckets"] = {row[0]: dict(zip(shown, row[1:])) for row in body}
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"wak_{name}.md").write_text("\n".join(text))
    (OUT / f"wak_{name}.json").write_text(json.dumps(result, indent=1, default=float))
    print("\n".join(text))


if __name__ == "__main__":
    args = sys.argv[2:]
    name = args[args.index("--name") + 1] if "--name" in args else None
    positional = [a for i, a in enumerate(args) if a != "--name" and (i == 0 or args[i - 1] != "--name")]
    if sys.argv[1] == "pert-selftest":
        pert_selftest(*positional)
    elif sys.argv[1] == "wak":
        wak(*(positional or ["runs/dar/wak/m1_dev32"]), **({"name": name} if name else {}))
