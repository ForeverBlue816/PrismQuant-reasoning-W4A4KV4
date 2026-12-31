#!/usr/bin/env python3
"""Rotation controls of M1 on MATH-500 (task of 2026-12-22, section 2; configs/dar/amendment_4.json). CPU only.

  dar_rot_math.py            -> runs/dar/report/rot_math500_m1.{md,json}, plots/dar_fig3_rotation_math500.png

Runs: all-Haar, R1-Haar, R2-Haar, R4-Haar (matched GPTQ, the other factors as C0) against the stored BF16, C0 and C1
runs; whatever is complete is reported. Metrics as in scripts/analysis/dar_budget.py. Differences are paired by
question with 20,000 bootstrap resamples (seed 20261221). The length ratio is exp(mean log(L_run / L_reference)) over
the questions both answer correctly (conditional on both outcomes: descriptive). Hesitation words per 1,000 tokens on
traces under 12,000 tokens: scripts/analysis/p0_traces.py. P->H: share of the progress paragraphs followed by a
hesitation paragraph, scripts/analysis/r3_theory_traces.py; the earlier rounds computed it on all traces, here it is
given for the traces under 12,000 tokens and for all traces.
"""
from __future__ import annotations

import gzip
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import dar_budget as db  # noqa: E402
import r3_theory_traces as chain  # noqa: E402
from dar_budget import BUDGETS, EXP  # noqa: E402

RUNS = {"bf16": "runs/e1/m1_bf16", "c0": "runs/e1/m1_prismquant_c0", "c1": "runs/e3/m1_prismquant_c1",
        "g1haar": "runs/dar/math500/m1_g1haar", "g1r1haar": "runs/dar/math500/m1_g1r1haar",
        "g1r2haar": "runs/dar/math500/m1_g1r2haar", "g1r4haar": "runs/dar/math500/m1_g1r4haar"}
LABEL = {"bf16": "BF16", "c0": "C0", "c1": "C1", "g1haar": "all-Haar", "g1r1haar": "R1-Haar", "g1r2haar": "R2-Haar", "g1r4haar": "R4-Haar"}
REPEAT = "runs/dar/math500/m1_c0_repeat100"
SHORT = 12000


def load(directory: str):
    path = EXP / directory / "graded_traces.jsonl.gz"
    if not path.exists():
        return None
    with gzip.open(path, "rt") as handle:
        return {row["idx"]: row for row in map(json.loads, handle)}


def text_stats(rows: dict, ids: list[int], hesitation) -> dict:
    short = [rows[i] for i in ids if rows[i]["n_tokens"] < SHORT]
    tokens = sum(row["n_tokens"] for row in short)
    words = sum(len(hesitation.findall(row["output"])) for row in short)
    out = {"traces_under_12000": len(short), "hesitation_per_1k_tokens": 1000 * words / max(tokens, 1)}
    for key, subset in (("under_12000", short), ("all", [rows[i] for i in ids])):
        compact = {k: (chain.paragraph_states(row["output"], hesitation), bool(row["hit_max_new_tokens"]), int(row["n_tokens"]))
                   for k, row in enumerate(subset)}
        stats = chain.chain(compact)
        out[f"p_to_h_{key}"] = stats["Q"][1][0]
        out[f"h_share_{key}"] = stats["h_share"]
    return out


def ratio(a: dict, b: dict) -> dict:
    both = a["good"] & b["good"]
    if not both.any():
        return {"n": 0}
    logs = np.log(a["tokens"][both] / b["tokens"][both])
    entry = db.boot_means(logs)[0]
    return {"n": int(both.sum()), "ratio": float(np.exp(entry["value"])), "low": float(np.exp(entry["low"])), "high": float(np.exp(entry["high"])),
            "first_longer": int((logs > 0).sum()), "first_shorter": int((logs < 0).sum()), "sd_log_ratio": float(logs.std(ddof=1)) if both.sum() > 1 else None}


def compare(a: dict, b: dict) -> dict:
    out = db.paired_differences(a, b)
    out["tokens"] = db.boot_means((a["tokens"] - b["tokens"]).astype(float))[0]
    out["length_ratio_both_correct"] = ratio(a, b)
    out["only_first_correct"], out["only_reference_correct"] = int((a["good"] & ~b["good"]).sum()), int((~a["good"] & b["good"]).sum())
    return out


def fixed_prefix_kl() -> dict:
    """Mean over the 32 development sequences of the per-sequence KL(BF16 || run), full W4A4KV4 (runs/dar/wak)."""
    base = EXP / "runs/dar/wak/m1_dev32"
    if not (base / "DONE").exists():
        return {}
    ids = sorted(p.stem for p in base.glob("*.npz"))
    per = lambda root: np.array([float(np.load(root / f"{i}.npz")["kl_W4A4K4"].mean()) for i in ids])  # noqa: E731
    c0 = per(base)
    out = {"c0": {"kl": float(c0.mean()), "minus_c0": {"value": 0.0, "low": 0.0, "high": 0.0}}}
    for tag in ("g1haar", "g1r1haar", "g1r2haar", "g1r4haar"):
        root = EXP / f"runs/dar/wak/m1_swap_{tag}"
        if (root / "DONE").exists():
            other = per(root)
            out[tag] = {"kl": float(other.mean()), "minus_c0": db.boot_means(other - c0)[0]}
    return out


def main() -> None:
    _runs, hesitation = chain.p0_definitions()
    rows = {key: load(directory) for key, directory in RUNS.items()}
    rows = {key: value for key, value in rows.items() if value is not None}
    ids = sorted(rows["c0"])
    for key, value in rows.items():
        assert sorted(value) == ids, f"{key}: another question set"
    a = {key: db.arrays(value, ids) for key, value in rows.items()}
    f = {key: db.features(value, ids) for key, value in rows.items()}
    kl = fixed_prefix_kl()
    result = {"command": " ".join(sys.argv), "written": time.strftime("%F %T"), "questions": len(ids), "runs": {}, "fixed_prefix_kl": kl,
              "missing": [key for key in RUNS if key not in rows]}
    for key in rows:
        stats = db.method_stats(a[key], f[key])
        stats.update(text_stats(rows[key], ids, hesitation))
        stats["directory"] = RUNS[key]
        if key != "c0":
            stats["minus_c0"] = compare(a[key], a["c0"])
        if key != "bf16":
            stats["minus_bf16"] = compare(a[key], a["bf16"])
        result["runs"][key] = stats
    # run-to-run: C0 again on the 100-problem subset under the batch of the new runs
    again = load(REPEAT)
    if again is not None:
        sub = sorted(again)
        x, y = db.arrays(again, sub), db.arrays(rows["c0"], sub)
        logs = np.log(x["tokens"] / y["tokens"])
        result["c0_repeat"] = {"questions": len(sub), "directory": REPEAT,
                               "another_output": int(sum(again[i]["output"] != rows["c0"][i]["output"] for i in sub)),
                               "another_correctness": int((x["good"] != y["good"]).sum()),
                               "correct_repeat": int(x["good"].sum()), "correct_original": int(y["good"].sum()),
                               "mean_tokens_repeat": float(x["tokens"].mean()), "mean_tokens_original": float(y["tokens"].mean()),
                               "sd_log_length_ratio_all": float(logs.std(ddof=1)), "repeat_minus_original": compare(x, y)}
        for key in rows:
            if key not in ("c0", "bf16", "c1"):
                z = db.arrays(rows[key], sub)
                result["c0_repeat"][f"{key}_minus_repeat"] = compare(z, x)
    full = result["runs"].get("g1haar", {}).get("minus_c0", {}).get("length_ratio_both_correct")
    result["claim"] = {"rule": "'on the M1 MATH-500 questions both answer correctly, C0 is shorter' only if the lower end of the all-Haar / C0 length-ratio interval is above 1",
                       "all_haar_over_c0": full, "stated": bool(full and full.get("n") and full["low"] > 1)}
    target = EXP / "runs/dar/report"
    (target / "rot_math500_m1.json").write_text(json.dumps(result, indent=1))

    span = lambda e, k=2: f"{e['value']:+.{k}f} [{e['low']:+.{k}f}, {e['high']:+.{k}f}]"  # noqa: E731
    rat = lambda r: f"{r['ratio']:.3f} [{r['low']:.3f}, {r['high']:.3f}] (n={r['n']}; {r['first_longer']} longer, {r['first_shorter']} shorter)" if r.get("n") else "n/a"  # noqa: E731
    lines = [f"# Rotation controls, M1, MATH-500 ({len(ids)} questions, 32,768 new tokens, seed 0)", "",
             "| run | within 16K | within 32K | budget area | mean tokens | at the limit | repeated tail | hesitation / 1K (< 12K) | P->H (< 12K) | P->H (all) | fixed-prefix KL |",
             "|---|---|---|---|---|---|---|---|---|---|---|"]
    for key, s in result["runs"].items():
        value = f"{kl[key]['kl']:.4f}" if key in kl else ("0" if key == "bf16" else "not on these sequences")
        lines.append(f"| {LABEL[key]} | {s['within']['16384']} | {s['within']['32768']} | {s['budget_area']:.2f} | {s['mean_tokens']:.0f} | "
                     f"{s['at_limit']} ({s['at_limit_share']:.1f}%) | {s['repeated_tail']} ({s['repeated_tail_share']:.1f}%) | "
                     f"{s['hesitation_per_1k_tokens']:.2f} ({s['traces_under_12000']}) | {s['p_to_h_under_12000']:.4f} | {s['p_to_h_all']:.4f} | {value} |")
    for reference in ("c0", "bf16"):
        lines += ["", f"| run - {LABEL[reference]} (paired) | budget area (pp) | within 16K (pp) | within 32K (pp) | tokens | length ratio, both correct | only run / only {LABEL[reference]} correct |",
                  "|---|---|---|---|---|---|---|"]
        for key, s in result["runs"].items():
            d = s.get(f"minus_{reference}")
            if d:
                lines.append(f"| {LABEL[key]} | {span(d['budget_area'])} | {span(d['accuracy_16k'])} | {span(d['accuracy_32k'])} | {span(d['tokens'], 0)} | "
                             f"{rat(d['length_ratio_both_correct'])} | {d['only_first_correct']} / {d['only_reference_correct']} |")
    if "c0_repeat" in result:
        r = result["c0_repeat"]
        d = r["repeat_minus_original"]
        lines += ["", f"## C0 decoded again ({r['questions']} questions, the batch of the new runs) against the stored C0 run", "",
                  f"- another output: {r['another_output']} of {r['questions']}; another correctness: {r['another_correctness']}; correct {r['correct_repeat']} against {r['correct_original']}",
                  f"- budget area {span(d['budget_area'])} pp; tokens {span(d['tokens'], 0)}; length ratio on both correct {rat(d['length_ratio_both_correct'])}; "
                  f"SD of the log length ratio over all questions {r['sd_log_length_ratio_all']:.3f}", "",
                  "| run - C0 decoded again (same 100 questions, same batch) | budget area (pp) | within 32K (pp) | tokens | length ratio, both correct |", "|---|---|---|---|---|"]
        for key in rows:
            d = r.get(f"{key}_minus_repeat")
            if d:
                lines.append(f"| {LABEL[key]} | {span(d['budget_area'])} | {span(d['accuracy_32k'])} | {span(d['tokens'], 0)} | {rat(d['length_ratio_both_correct'])} |")
    if kl:
        lines += ["", "## Fixed-prefix KL (32 development sequences) against the closed-loop result", "",
                  "| run | KL - C0 | budget area - C0 (pp) | length ratio to C0, both correct |", "|---|---|---|---|"]
        for key in ("g1r2haar", "g1r4haar", "g1r1haar", "g1haar"):
            if key in kl and key in result["runs"]:
                d = result["runs"][key]["minus_c0"]
                lines.append(f"| {LABEL[key]} | {span(kl[key]['minus_c0'], 4)} | {span(d['budget_area'])} | {rat(d['length_ratio_both_correct'])} |")
        if "c1" in result["runs"]:
            d = result["runs"]["c1"]["minus_c0"]
            lines += ["", f"C1 (no fixed-prefix KL on these 32 sequences outside its calibration set; kept apart): budget area - C0 {span(d['budget_area'])} pp, "
                      f"length ratio to C0 {rat(d['length_ratio_both_correct'])}."]
    claim = result["claim"]
    lines += ["", "Claim rule: " + ("**on the M1 MATH-500 questions both answer correctly, C0 is shorter than all-Haar** (" + rat(claim["all_haar_over_c0"]) + ")."
                                    if claim["stated"] else "not stated" + (f" (all-Haar / C0 {rat(claim['all_haar_over_c0'])})." if claim["all_haar_over_c0"] else " (run missing).")), ""]
    if result["missing"]:
        lines += ["Not complete yet: " + ", ".join(LABEL[key] for key in result["missing"]), ""]
    (target / "rot_math500_m1.md").write_text("\n".join(lines))
    print("\n".join(lines))
    figure(result, kl)


def figure(result: dict, kl: dict) -> None:
    keys = [key for key in ("c0", "g1r2haar", "g1r4haar", "g1r1haar", "g1haar") if key in kl and key in result["runs"]]
    if len(keys) < 3:
        return
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    ink, muted, mark = "#1f2328", "#6e7781", "#2f6fb0"
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 3.8), gridspec_kw={"wspace": 0.32})
    panels = [("budget area - C0 (pp)", lambda d: (d["budget_area"]["value"], d["budget_area"]["low"], d["budget_area"]["high"]), 0.0),
              ("length ratio to C0, both correct", lambda d: (d["length_ratio_both_correct"]["ratio"], d["length_ratio_both_correct"]["low"], d["length_ratio_both_correct"]["high"]), 1.0)]
    for ax, (title, pick, zero) in zip(axes, panels):
        ax.axhline(zero, color=muted, lw=0.8, ls=(0, (4, 3)))
        for key in keys:
            x = kl[key]["minus_c0"]
            if key == "c0":
                ax.plot([0], [zero], "o", ms=7, color=ink, mec="white", mew=1.5, zorder=3)
                ax.annotate("C0", (0, zero), xytext=(6, 6), textcoords="offset points", color=ink, fontsize=9)
                continue
            y, low, high = pick(result["runs"][key]["minus_c0"])
            ax.errorbar([x["value"]], [y], yerr=[[y - low], [high - y]], xerr=[[x["value"] - x["low"]], [x["high"] - x["value"]]],
                        fmt="o", ms=7, color=mark, mec="white", mew=1.5, elinewidth=1.2, capsize=0, zorder=3)
            ax.annotate(LABEL[key], (x["value"], y), xytext=(7, 6), textcoords="offset points", color=ink, fontsize=9)
        if "c1" in result["runs"]:
            y = pick(result["runs"]["c1"]["minus_c0"])[0]
            ax.axhline(y, color=muted, lw=0.8)
            ax.annotate("C1 (KL not measured on these sequences)", (1.0, y), xycoords=("axes fraction", "data"), xytext=(-4, 4 if ax is axes[0] else -11),
                        textcoords="offset points", ha="right", color=muted, fontsize=8)
        ax.set_xlabel("fixed-prefix KL - C0 (32 development sequences)", color=ink, fontsize=9)
        ax.set_title(title, loc="left", color=ink, fontsize=10)
        ax.tick_params(colors=muted, labelsize=8, length=0)
        ax.grid(axis="y", color="#d0d7de", lw=0.6)
        ax.set_axisbelow(True)
        for side in ("top", "right", "left"):
            ax.spines[side].set_visible(False)
        ax.spines["bottom"].set_color("#d0d7de")
    fig.suptitle("M1, MATH-500: rotation controls (95% intervals, paired by question)", x=0.01, ha="left", color=ink, fontsize=11)
    fig.savefig(EXP / "plots/dar_fig3_rotation_math500.png", dpi=160, bbox_inches="tight", facecolor="white")


if __name__ == "__main__":
    main()
