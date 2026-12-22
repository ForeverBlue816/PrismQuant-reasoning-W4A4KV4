#!/usr/bin/env python3
"""DAR-Zero report (CPU): the selection pass of scripts/dar_zero.py against the rules frozen in
configs/dar/amendment_4.json, section 3.

Per question q with N targets (windows pooled by N), sources i over layers, entries and positions:
  J_iso(P)  = (c / 2N) sum_i w_i (||x_i||^2 - ||U^T x_i||^2)             w_i = mean over the 4 probes of ||g_pi||^2
  J_diag    = mean_p sum_i z_pi^2 / (2N)                                 z_pi = g_pi^T e_i, e_i the real INT4 error
  J_joint   = mean_p sum_windows (sum_i z_pi)^2 / (2N)
  J_cross   = J_joint - J_diag
  KL        = sum_windows KL(float || injected) / N
Mean over the questions; paired bootstrap over questions (20,000 resamples, seed 20261221).

Writes runs/dar/report/zero_<model>.json and .md.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

EXP = Path(__file__).resolve().parent.parent.parent
C_PRESET = {"m1": 6.53e-6, "m2": 3.91e-6}
ENTRY = {"qkv": [0], "gateup": [1], "both": [0, 1]}
BASIS_OF = {"c0": "c0", "haar": "haar", "f:zero_all": "all", "f:zero_joint": "joint", "f:zero_layer": "layer", "f:zero_dar": "dar"}
LABEL = {"c0": "R0 (C0)", "haar": "R1-Haar", "all": "R_all", "all_orig": "R_all (post-gamma)", "joint": "R_joint", "layer": "R_layer",
         "shuffle1": "R_shuffle1", "shuffle2": "R_shuffle2", "shuffle3": "R_shuffle3", "now": "R_now", "dar": "R_DAR", "own": "E_own"}
RESAMPLES, SEED = 20000, 20261221


def load(model: str, root: Path):
    rows = [json.loads(line) for line in open(EXP / f"data/dar/{model}_selection.jsonl") if line.strip()]
    questions = []
    for row in rows:
        files = sorted(root.glob(f"sel/{row['id']}_w*.npz"), key=lambda p: int(p.stem.rsplit("_w", 1)[1]))
        if files:
            questions.append((row["id"], [np.load(path) for path in files]))
    return questions


def per_question(questions, c: float):
    first = questions[0][1][0]
    names, real, configs = [str(n) for n in first["names"]], [str(n) for n in first["real"]], [str(n) for n in first["configs"]]
    q = len(questions)
    out = {"ids": [qid for qid, _ in questions], "names": names + ["own"], "real": real, "configs": configs,
           "targets": np.zeros(q), "sources": np.zeros(q),
           "iso": np.zeros((q, len(names) + 1, 3)),                 # candidate x (qkv, gateup, both)
           "weight": np.zeros((q, 3)), "weight_now": np.zeros((q, 3)),
           "diag": np.zeros((q, len(real), 3)), "joint": np.zeros((q, len(real), 3)), "kl": np.zeros((q, len(real), 3)),
           "e2": np.zeros((q, len(real), 2)), "res": np.zeros((q, len(real), 2)), "degenerate": np.zeros((q, len(real))),
           "ratio_tokens": [[] for _ in real]}
    for k, (_qid, windows) in enumerate(questions):
        for data in windows:
            s, targets = int(data["sources"]), int(data["hi"]) - int(data["lo"])
            out["targets"][k] += targets
            if s == 0 or targets == 0:
                continue
            out["sources"][k] += s
            w = data["w"].astype(np.float64).mean(0)[:, :, :s]                                  # [L, 2, s]
            w_now = data["w_now"].astype(np.float64).mean(0)[:, :, :s]
            x2 = data["x2"].astype(np.float64)[:, :, :s]
            inside = np.concatenate([data["xu2"].astype(np.float64)[:, :, :, :s], data["xu2_own"].astype(np.float64)[None, :, :, :s]])
            residual = np.clip(x2[None] - inside, 0, None)                                      # [C, L, 2, s]
            by_entry = (w[None] * residual).sum((1, 3))                                         # [C, 2]
            out["iso"][k, :, 0] += by_entry[:, 0]
            out["iso"][k, :, 1] += by_entry[:, 1]
            out["iso"][k, :, 2] += by_entry.sum(1)
            for target, value in ((out["weight"], w), (out["weight_now"], w_now)):
                entry = value.sum((0, 2))
                target[k] += np.array([entry[0], entry[1], entry.sum()])
            z = data["z"].astype(np.float64)[:, :, :, :, :s]                                    # [R, P, L, 2, s]
            e2 = data["e2"].astype(np.float64)[:, :, :, :s]                                     # [R, L, 2, s]
            for j, config in enumerate(configs):
                entries = ENTRY[config]
                part = z[:, :, :, entries]
                out["diag"][k, :, j] += np.square(part).sum((2, 3, 4)).mean(1)
                out["joint"][k, :, j] += np.square(part.sum((2, 3, 4))).mean(1)
            out["kl"][k] += data["kl_sum"]
            for r, name in enumerate(real):
                res = residual[names.index(BASIS_OF[name])]
                keep = res >= 1e-6 * x2
                out["degenerate"][k, r] += (~keep).sum()
                out["e2"][k, r] += (e2[r] * keep).sum((0, 2))
                out["res"][k, r] += (res * keep).sum((0, 2))
                ratio = (e2[r][keep] / res[keep])
                out["ratio_tokens"][r].append(np.quantile(ratio, [0.05, 0.5, 0.95]))
        n = out["targets"][k]
        out["iso"][k] *= c / (2 * n)
        out["diag"][k] /= 2 * n
        out["joint"][k] /= 2 * n
        out["kl"][k] /= n
    return out


def bootstrap(statistic, count: int):
    index = np.random.default_rng(SEED).integers(0, count, size=(RESAMPLES, count))
    values = np.array([statistic(row) for row in index])
    return [float(v) for v in np.quantile(values, [0.025, 0.975])]


def relative(a: np.ndarray, b: np.ndarray) -> dict:
    """mean(a) / mean(b) - 1 with the paired bootstrap interval over questions."""
    point = float(a.mean() / b.mean() - 1)
    low, high = bootstrap(lambda idx: a[idx].mean() / b[idx].mean() - 1, len(a))
    return {"relative_difference": point, "ci95": [low, high], "questions_lower": int((a < b).sum()), "questions": int(len(a))}


def mean_ci(a: np.ndarray) -> dict:
    low, high = bootstrap(lambda idx: a[idx].mean(), len(a))
    return {"mean": float(a.mean()), "ci95": [low, high]}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="m1")
    parser.add_argument("--root")
    cli = parser.parse_args()
    root = EXP / (cli.root or f"runs/dar/zero/{cli.model}")
    selftest = json.loads((root / "selftest.json").read_text())
    moments = json.loads((root / "moments.json").read_text())
    c = C_PRESET[cli.model]
    constant = selftest["constant"]
    questions = load(cli.model, root)
    data = per_question(questions, c)
    names, real, configs = data["names"], data["real"], data["configs"]
    both = configs.index("both")
    iso = {name: data["iso"][:, i, 2] for i, name in enumerate(names)}
    report = {"command": " ".join(sys.argv), "written": time.strftime("%F %T"), "model": cli.model, "questions": len(questions),
              "targets": int(data["targets"].sum()), "sources_per_site": int(data["sources"].sum()), "c_preset": c,
              "constant": constant, "c_used": "preset" if abs(constant["relative_difference"]) <= 0.05 else "preset and implementation (they differ by more than 5%)",
              "probe_statistics": {k: v for k, v in moments["probe_statistics"].items() if k not in ("site_mean", "weight_by_layer")},
              "half_probe_subspace_overlap": moments["half_probe_subspace_overlap"], "subspace_overlap": moments["subspace_overlap"],
              "selection_weight": {"now_share_of_joint_weight": float(data["weight_now"][:, 2].sum() / data["weight"][:, 2].sum()),
                                   "by_entry": {"qkv": float(data["weight"][:, 0].sum() / data["weight"][:, 2].sum()),
                                                "gateup": float(data["weight"][:, 1].sum() / data["weight"][:, 2].sum())}}}
    # J_iso of every candidate, ascending
    table = {}
    for i, name in enumerate(names):
        table[name] = {"label": LABEL[name], **mean_ci(iso[name]), "qkv": float(data["iso"][:, i, 0].mean()), "gateup": float(data["iso"][:, i, 1].mean()),
                       "vs_R_layer": relative(iso[name], iso["layer"]) if name != "layer" else None,
                       "vs_R_all": relative(iso[name], iso["all"]) if name != "all" else None,
                       "vs_R0": relative(iso[name], iso["c0"]) if name != "c0" else None}
        if abs(constant["relative_difference"]) > 0.05:
            table[name]["mean_with_implementation_c"] = table[name]["mean"] * constant["implementation_c"] / c
    report["j_iso"] = dict(sorted(table.items(), key=lambda item: item[1]["mean"]))
    # rule: future pairing
    dar = iso["dar"]
    versus = {other: relative(dar, iso[other]) for other in ("layer", "now", "shuffle1", "shuffle2", "shuffle3", "joint", "all", "c0")}
    drop = -versus["layer"]["relative_difference"]
    better = all(versus[o]["relative_difference"] < 0 for o in ("now", "shuffle1", "shuffle2", "shuffle3"))
    crosses = versus["layer"]["ci95"][0] < 0 < versus["layer"]["ci95"][1]
    report["future_pairing"] = {"R_DAR_vs": versus, "drop_vs_R_layer": drop, "at_least_5_percent": bool(drop >= 0.05),
                                "below_R_now_and_every_shuffle": bool(better), "interval_vs_R_layer_contains_zero": bool(crosses),
                                "verdict": ("to be confirmed" if crosses else "claimed") if drop >= 0.05 and better else "not claimed"}
    # lock and gates
    locked = min(("joint", "layer", "dar"), key=lambda name: iso[name].mean())
    lock_real, all_real = real.index(f"f:zero_{locked}"), real.index("f:zero_all")
    predicted = relative(iso[locked], iso["all"])
    measured = relative(data["kl"][:, lock_real, both], data["kl"][:, all_real, both])
    best_shared = min((n for n in names if n not in ("own", "haar")), key=lambda name: iso[name].mean())
    online = relative(iso["own"], iso[best_shared])
    report["lock"] = {"candidate": locked, "label": LABEL[locked], "predicted_vs_R_all": predicted, "measured_a4_only_kl_vs_R_all": measured,
                      "gptq_gate": bool(predicted["relative_difference"] <= -0.10 and measured["relative_difference"] < 0),
                      "best_shared_candidate": best_shared, "E_own_vs_best_shared": online, "online_gate": bool(online["relative_difference"] <= -0.20)}
    # real error against the predictions
    rows = {}
    for r, name in enumerate(real):
        base = names.index(BASIS_OF[name])
        entry = {}
        for j, config in enumerate(configs):
            kl, diag, joint = data["kl"][:, r, j], data["diag"][:, r, j], data["joint"][:, r, j]
            predicted_iso = data["iso"][:, base, j]
            item = {"kl": mean_ci(kl), "j_iso": mean_ci(predicted_iso), "j_diag": mean_ci(diag), "j_joint": mean_ci(joint), "j_cross": mean_ci(joint - diag),
                    "j_iso_over_kl": relative(predicted_iso, kl), "j_diag_over_kl": relative(diag, kl), "j_joint_over_kl": relative(joint, kl),
                    "cross_share_of_joint": float((joint - diag).mean() / joint.mean()),
                    "per_question_correlation_joint_kl": float(np.corrcoef(joint, kl)[0, 1]) if len(kl) > 2 else None}
            for key in ("j_iso_over_kl", "j_diag_over_kl", "j_joint_over_kl"):
                item[key]["within_25_percent"] = bool(abs(item[key]["relative_difference"]) <= 0.25)
            entry[config] = item
        e2, res = data["e2"][:, r], data["res"][:, r]
        entry["error_over_residual"] = {"pooled": float(e2.sum() / res.sum()), "qkv": float(e2[:, 0].sum() / res[:, 0].sum()),
                                        "gateup": float(e2[:, 1].sum() / res[:, 1].sum()), "preset": c * moments["rank"] * 128,
                                        "per_token_quantiles_5_50_95_median_over_windows": [float(v) for v in np.median(np.array(data["ratio_tokens"][r]), axis=0)],
                                        "degenerate_sources": int(data["degenerate"][:, r].sum())}
        if name != "c0":
            entry["kl_vs_R0"] = {config: relative(data["kl"][:, r, j], data["kl"][:, real.index("c0"), j]) for j, config in enumerate(configs)}
        rows[name] = entry
    report["real_error"] = rows
    # does the prediction order the rotations as the measurement does (both entries)?
    measured_order = sorted(real, key=lambda name: data["kl"][:, real.index(name), both].mean())
    report["order_both_entries"] = {"measured_kl": measured_order,
                                    "j_iso": sorted(real, key=lambda name: iso[BASIS_OF[name]].mean()),
                                    "j_diag": sorted(real, key=lambda name: data["diag"][:, real.index(name), both].mean()),
                                    "j_joint": sorted(real, key=lambda name: data["joint"][:, real.index(name), both].mean())}
    report["per_question"] = {"ids": data["ids"], "targets": data["targets"].tolist(),
                              "j_iso": {name: iso[name].tolist() for name in names},
                              "kl_both": {name: data["kl"][:, r, both].tolist() for r, name in enumerate(real)},
                              "j_joint_both": {name: data["joint"][:, r, both].tolist() for r, name in enumerate(real)},
                              "j_diag_both": {name: data["diag"][:, r, both].tolist() for r, name in enumerate(real)}}
    target = EXP / "runs/dar/report"
    target.mkdir(parents=True, exist_ok=True)
    (target / f"zero_{cli.model}.json").write_text(json.dumps(report, indent=1))

    pct = lambda v: f"{100 * v:+.1f}%"  # noqa: E731
    span = lambda item: f"{pct(item['relative_difference'])} [{pct(item['ci95'][0])}, {pct(item['ci95'][1])}]"  # noqa: E731
    stats = report["probe_statistics"]
    lines = [f"# DAR-Zero, {cli.model.upper()}: selection set ({len(questions)} questions, {report['targets']} targets)", "",
             f"Constant: preset c = {c:.3g}; implementation (Gaussian groups) {constant['implementation_c']:.3g} "
             f"({pct(constant['relative_difference'])}); {report['c_used']} used.", "",
             "## Probe (construction set)", "",
             f"- weight in the top 1% / 5% / 15% of the sources: {stats['top_share']['1%']:.3f} / {stats['top_share']['5%']:.3f} / {stats['top_share']['15%']:.3f}",
             f"- effective sample size: {stats['effective_sample_size']:.0f} of {stats['site_tokens']} site tokens ({100 * stats['effective_sample_share']:.2f}%)",
             f"- two probe halves: correlation of log w {stats['half_probe_correlation_log_w']:.3f}, of w {stats['half_probe_correlation_w']:.3f}; "
             f"top-r subspace overlap {report['half_probe_subspace_overlap']:.3f}",
             f"- share of the 'now' sensitivity in the joint weight: construction {stats['now_share_of_joint_weight']:.3f}, selection {report['selection_weight']['now_share_of_joint_weight']:.3f}",
             f"- joint weight by entry (selection): q/k/v {report['selection_weight']['by_entry']['qkv']:.3f}, gate/up {report['selection_weight']['by_entry']['gateup']:.3f}", "",
             "## J_iso on the selection set (same joint w for every candidate), ascending", "",
             "| candidate | J_iso | 95% CI | q/k/v | gate/up | vs R_layer | vs R_all | vs R0 |", "|---|---|---|---|---|---|---|---|"]
    for name, item in report["j_iso"].items():
        cells = [span(item[key]) if item[key] else "–" for key in ("vs_R_layer", "vs_R_all", "vs_R0")]
        lines.append(f"| {item['label']} | {item['mean']:.5f} | [{item['ci95'][0]:.5f}, {item['ci95'][1]:.5f}] | {item['qkv']:.5f} | {item['gateup']:.5f} | " + " | ".join(cells) + " |")
    fp = report["future_pairing"]
    lines += ["", "## Rules", "",
              f"- future pairing: R_DAR vs R_layer {span(fp['R_DAR_vs']['layer'])}; vs R_now {span(fp['R_DAR_vs']['now'])}; vs shuffles "
              + ", ".join(span(fp["R_DAR_vs"][f"shuffle{i}"]) for i in (1, 2, 3)) + f" -> **{fp['verdict']}**",
              f"- locked shared candidate: **{report['lock']['label']}**; predicted vs R_all {span(report['lock']['predicted_vs_R_all'])}; "
              f"measured A4-only KL (both entries) vs R_all {span(report['lock']['measured_a4_only_kl_vs_R_all'])} -> matched GPTQ: **{'yes' if report['lock']['gptq_gate'] else 'no'}**",
              f"- E_own vs the best shared candidate ({LABEL[best_shared]}): {span(online)} -> online-rotation test: **{'yes' if report['lock']['online_gate'] else 'no'}**", "",
              "## Real INT4 error at the sources: prediction against the measured KL", "",
              "| rotation | entries | KL | J_iso | J_diag | J_joint | J_cross | J_iso/KL-1 | J_diag/KL-1 | J_joint/KL-1 |", "|---|---|---|---|---|---|---|---|---|---|"]
    for name in real:
        for config in configs:
            item = rows[name][config]
            lines.append(f"| {LABEL[BASIS_OF[name]]} | {config} | {item['kl']['mean']:.5f} | {item['j_iso']['mean']:.5f} | {item['j_diag']['mean']:.5f} | "
                         f"{item['j_joint']['mean']:.5f} | {item['j_cross']['mean']:+.5f} | {span(item['j_iso_over_kl'])} | {span(item['j_diag_over_kl'])} | {span(item['j_joint_over_kl'])} |")
    lines += ["", "| rotation | KL vs R0, q/k/v | gate/up | both | error / residual energy (preset %.4f) | q/k/v | gate/up |" % (c * moments["rank"] * 128), "|---|---|---|---|---|---|---|"]
    for name in real:
        ratio = rows[name]["error_over_residual"]
        versus_c0 = [span(rows[name]["kl_vs_R0"][config]) for config in configs] if name != "c0" else ["–"] * 3
        lines.append(f"| {LABEL[BASIS_OF[name]]} | " + " | ".join(versus_c0) + f" | {ratio['pooled']:.4f} | {ratio['qkv']:.4f} | {ratio['gateup']:.4f} |")
    lines += ["", "Order by the measured KL (both entries): " + " < ".join(LABEL[BASIS_OF[n]] for n in report["order_both_entries"]["measured_kl"]),
              "Order by J_iso: " + " < ".join(LABEL[BASIS_OF[n]] for n in report["order_both_entries"]["j_iso"]),
              "Order by J_joint: " + " < ".join(LABEL[BASIS_OF[n]] for n in report["order_both_entries"]["j_joint"]), ""]
    (target / f"zero_{cli.model}.md").write_text("\n".join(lines))
    print("\n".join(lines))


if __name__ == "__main__":
    main()
