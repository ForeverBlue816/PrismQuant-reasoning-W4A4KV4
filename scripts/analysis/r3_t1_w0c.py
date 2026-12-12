"""Round 3 W0(c) and Addendum T1 from the per-position files of scripts/r3_top200.py.

W0(c)  per BF16 confidence group (probability BF16 gives the token that follows): mean of P_quant(H) - P_BF16(H),
       H the hesitation-word tokens, and the variance of z_quant - z_BF16 over BF16's top-200 tokens.
T1     on the top-200 tokens (p renormalized): V = Var_p(delta), b = max(delta) - min(delta), exact KL;
       log(1 + phi(-b) V) <= KL <= phi(b) V with phi(x) = (e^x - 1 - x) / x^2; tightness and the correlation
       between KL and (1 - p_max) b^2.
Writes runs/round3/theory/t1_w0c.json and t1_w0c_tables.md.
"""
import glob
import json
from pathlib import Path

import numpy as np

EXP = Path(__file__).resolve().parents[2]
LABELS = {"m1_prismquant_c0": "C0", "m1_prismquant_c1": "C1", "m1_prismquant_rtn": "RTN weights",
          "m1_prismquant_sym": "symmetric activations", "m1_prismquant_w1a": "W1a (lambda 0.5)",
          "m1_prismquant_w1b": "W1b (lambda 0.9)", "m1_prismquant_w1c": "W1c (lambda 0.9, GPTQ only)",
          "m1_prismquant_c1sym": "C1, symmetric activations", "m1_prismquant_w4": "W1b, symmetric activations (W4)"}
GROUPS = [(">0.99", 0.99, 2.0), ("0.9-0.99", 0.9, 0.99), ("0.5-0.9", 0.5, 0.9), ("<0.5", -1.0, 0.5)]


def phi(x: np.ndarray) -> np.ndarray:
    small = np.abs(x) < 1e-4
    safe = np.where(small, 1.0, x)
    return np.where(small, 0.5 + x / 6, np.expm1(safe) / safe ** 2 - 1 / safe)


def ranks(values: np.ndarray) -> np.ndarray:
    order = np.argsort(values, kind="stable")
    out = np.empty(len(values))
    out[order] = np.arange(len(values))
    return out


def load(directory: Path) -> dict:
    files = sorted(glob.glob(str(directory / "*" / "*.t200.npz")))
    parts = [np.load(path) for path in files]
    keys = set(parts[0].files).intersection(*[set(part.files) for part in parts])
    out = {"sequences": len(files), **{key: np.concatenate([part[key] for part in parts]) for key in keys}}
    summary = EXP / "runs/round2/measure" / directory.name / "summary.json"
    if "agree" not in out and summary.exists():
        p4 = json.loads(summary.read_text())["p4"]
        rows = p4["by_bf16_probability_of_next_token"] + [p4["all"]] if "all" in p4 else p4["by_bf16_probability_of_next_token"]
        key = next((k for k in rows[0] if "disagree" in k), None)
        out["a3"] = {row.get("group", "all"): row[key] for row in rows} if key else {}
    return out


def analyse(data: dict) -> dict:
    kl, kl200, v, b, p_next, p_max = (data[key].astype(np.float64) for key in ("kl", "kl200", "v", "b", "p_next", "p_max"))
    shift = data["hes_quant"].astype(np.float64) - data["hes_bf16"].astype(np.float64)
    out = {"sequences": data["sequences"], "positions": int(kl.shape[0]), "groups": []}
    for label, low, high in GROUPS + [("all", -1.0, 2.0)]:
        pick = (p_next > low) & (p_next <= high) if label != "<0.5" else (p_next < 0.5)
        if label == "0.5-0.9":
            pick = (p_next >= 0.5) & (p_next <= 0.9)
        entry = {"group": label, "share_of_positions": float(pick.mean()), "mean_hesitation_shift": float(shift[pick].mean()),
                 "mean_hesitation_bf16": float(data["hes_bf16"][pick].mean()),
                 "share_of_total_hesitation_shift": float(shift[pick].sum() / shift.sum()),
                 "mean_var200": float(data["var200"][pick].mean()), "median_var200": float(np.median(data["var200"][pick])),
                 "mean_v": float(v[pick].mean()), "mean_b": float(b[pick].mean()),
                 "mean_kl": float(kl[pick].mean()), "share_of_total_kl": float(kl[pick].sum() / kl.sum())}
        if "agree" in data:
            entry["top1_disagreement"] = float(1 - data["agree"][pick].mean())
        elif data.get("a3"):          # written before the pass stored `agree`: the A3 summary of the same sequences
            entry["top1_disagreement"] = data["a3"].get(label)
        out["groups"].append(entry)
    lower, upper = np.log1p(phi(-b) * v), phi(b) * v
    tolerance = 1e-9 + 1e-6 * kl200
    usable = kl200 > 1e-8
    x = (1 - p_max) * b ** 2
    positive = usable & (x > 0)
    out["t1"] = {
        "lower_bound_holds": float((lower <= kl200 + tolerance).mean()), "upper_bound_holds": float((kl200 <= upper + tolerance).mean()),
        "median_kl_over_lower": float(np.median(kl200[usable] / lower[usable])),
        "median_upper_over_kl": float(np.median(upper[usable] / kl200[usable])),
        "quartiles_kl_over_lower": [float(q) for q in np.percentile(kl200[usable] / lower[usable], [25, 75])],
        "quartiles_upper_over_kl": [float(q) for q in np.percentile(upper[usable] / kl200[usable], [25, 75])],
        "median_kl_over_half_v": float(np.median(kl200[usable] / (v[usable] / 2))),
        "mean_kl200": float(kl200.mean()), "mean_kl_full_vocabulary": float(kl.mean()),
        "mean_lower": float(lower.mean()), "mean_upper": float(upper.mean()), "mean_half_v": float(v.mean() / 2),
        "median_b": float(np.median(b)), "mean_v": float(v.mean()), "median_kl200": float(np.median(kl200)),
        "median_lower": float(np.median(lower)), "median_upper": float(np.median(upper)),
        "pearson_kl200_vs_x": float(np.corrcoef(kl200, x)[0, 1]), "spearman_kl200_vs_x": float(np.corrcoef(ranks(kl200), ranks(x))[0, 1]),
        "pearson_log_kl200_vs_log_x": float(np.corrcoef(np.log(kl200[positive]), np.log(x[positive]))[0, 1]),
        "pearson_kl_full_vs_x": float(np.corrcoef(kl, x)[0, 1]), "spearman_kl_full_vs_x": float(np.corrcoef(ranks(kl), ranks(x))[0, 1]),
        "pearson_kl200_vs_one_minus_p_max": float(np.corrcoef(kl200, 1 - p_max)[0, 1]),
        "pearson_kl200_vs_b2": float(np.corrcoef(kl200, b ** 2)[0, 1]),
        "x": "(1 - p_max) * b^2, p_max over the whole vocabulary",
    }
    return out


def main():
    report = {}
    for directory in sorted((EXP / "runs/round3/top200").glob("*")):
        if (directory / "DONE").exists():
            report[directory.name] = analyse(load(directory))
    out = EXP / "runs/round3/theory"
    out.mkdir(parents=True, exist_ok=True)
    (out / "t1_w0c.json").write_text(json.dumps(report, indent=1))
    names = [name for name in LABELS if name in report]
    text = ["**W0(c): shift of the hesitation-token mass, P_quant(H) - P_BF16(H), mean per position, by BF16 confidence group**", "",
            "| Positions (BF16 probability of its token) | share of positions | " + " | ".join(LABELS[n] for n in names) + " | BF16 mass P(H) |",
            "|---|---|" + "---|" * (len(names) + 1)]
    for index, (label, _, _) in enumerate(GROUPS + [("all", 0, 0)]):
        first = report[names[0]]["groups"][index]
        text.append(f"| {label} | {100 * first['share_of_positions']:.1f}% | "
                    + " | ".join(f"{report[n]['groups'][index]['mean_hesitation_shift']:+.5f}" for n in names)
                    + f" | {first['mean_hesitation_bf16']:.4f} |")
    text += ["", "**W0(c): variance of z_quant - z_BF16 over BF16's top-200 tokens, mean / median per position**", "",
             "| Positions | " + " | ".join(LABELS[n] for n in names) + " |", "|---|" + "---|" * len(names)]
    for index, (label, _, _) in enumerate(GROUPS + [("all", 0, 0)]):
        text.append(f"| {label} | " + " | ".join(
            f"{report[n]['groups'][index]['mean_var200']:.3f} / {report[n]['groups'][index]['median_var200']:.3f}" for n in names) + " |")
    text += ["", "**KL (whole vocabulary) by BF16 confidence group: mean KL / share of total KL / top-1 disagreement**", "",
             "| Positions | " + " | ".join(LABELS[n] for n in names) + " |", "|---|" + "---|" * len(names)]
    for index, (label, _, _) in enumerate(GROUPS + [("all", 0, 0)]):
        cells = []
        for n in names:
            g = report[n]["groups"][index]
            miss = f"{100 * g['top1_disagreement']:.1f}%" if "top1_disagreement" in g else "see A3"
            cells.append(f"{g['mean_kl']:.4f} / {100 * g['share_of_total_kl']:.0f}% / {miss}")
        text.append(f"| {label} | " + " | ".join(cells) + " |")
    text += ["", "**T1: log(1 + phi(-b) V) <= KL <= phi(b) V on BF16's top-200 tokens**", "",
             "| Checkpoint | positions | lower bound holds | upper bound holds | median KL / lower | median upper / KL | "
             "median KL / (V / 2) | mean KL (top-200) | median lower / KL / upper | median b | Pearson KL vs (1 - p_max) b^2 | "
             "Spearman | Pearson of logs | Pearson KL vs 1 - p_max | Pearson KL vs b^2 |", "|---|" + "---|" * 14]
    for n in names:
        t = report[n]["t1"]
        text.append(f"| {LABELS[n]} | {report[n]['positions']:,} | {100 * t['lower_bound_holds']:.2f}% | {100 * t['upper_bound_holds']:.2f}% | "
                    f"{t['median_kl_over_lower']:.2f} | {t['median_upper_over_kl']:.2f} | {t['median_kl_over_half_v']:.2f} | "
                    f"{t['mean_kl200']:.4f} | {t['median_lower']:.5f} / {t['median_kl200']:.5f} / {t['median_upper']:.5f} | {t['median_b']:.2f} | "
                    f"{t['pearson_kl200_vs_x']:.2f} | {t['spearman_kl200_vs_x']:.2f} | {t['pearson_log_kl200_vs_log_x']:.2f} | "
                    f"{t['pearson_kl200_vs_one_minus_p_max']:.2f} | {t['pearson_kl200_vs_b2']:.2f} |")
    (out / "t1_w0c_tables.md").write_text("\n".join(text) + "\n")
    print("\n".join(text))


if __name__ == "__main__":
    main()
