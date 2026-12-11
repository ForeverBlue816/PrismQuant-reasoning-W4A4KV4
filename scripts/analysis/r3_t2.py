"""Addendum T2: N_eff = sum_t (1 - p_max,t) of each BF16 trace, its relation to trace length, and the accuracy of
every quantized run by N_eff bin of the problem next to the same number of bins by BF16 trace length.
Reads runs/round3/theory/neff_*.json (scripts/r2_swap.py neff). Writes t2.json and t2_tables.md there."""
import ast
import gzip
import json
from pathlib import Path

import numpy as np

EXP = Path(__file__).resolve().parents[2]
NEFF = {"e1/m1_bf16": "neff_m1_math500.json", "aime/m1_bf16": "neff_m1_aime120.json", "e1/m2_bf16": "neff_m2_math500.json"}
BINS = 5


def runs() -> dict:
    tree = ast.parse((EXP / "scripts/analysis/p0_traces.py").read_text())
    for node in tree.body:
        if isinstance(node, ast.Assign) and getattr(node.targets[0], "id", "") == "RUNS":
            return ast.literal_eval(node.value)
    raise SystemExit("RUNS not found")


def graded(directory: str) -> dict:
    return {row["idx"]: bool(row["correct"]) for row in map(json.loads, gzip.open(EXP / "runs" / directory / "graded_traces.jsonl.gz", "rt"))}


def ranks(values):
    order = np.argsort(values, kind="stable")
    out = np.empty(len(values))
    out[order] = np.arange(len(values))
    return out


def auc(score, failed) -> float:
    """Probability that a failed problem has the larger score than a solved one (ties count half)."""
    score, failed = np.asarray(score, float), np.asarray(failed, bool)
    if failed.all() or not failed.any():
        return float("nan")
    rank = ranks(score) + 1
    for value in np.unique(score):                     # average ranks over ties
        same = score == value
        rank[same] = rank[same].mean()
    return float((rank[failed].sum() - failed.sum() * (failed.sum() + 1) / 2) / (failed.sum() * (~failed).sum()))


def bins_of(values, idxs):
    edges = np.quantile([values[i] for i in idxs], np.linspace(0, 1, BINS + 1))
    return [[i for i in idxs if (edges[k] <= values[i] < edges[k + 1]) or (k == BINS - 1 and values[i] == edges[-1])]
            for k in range(BINS)], edges


def main():
    out = EXP / "runs/round3/theory"
    report, text = {"relation": {}, "runs": {}}, []
    loaded = {}
    for reference, name in NEFF.items():
        path = out / name
        if not path.exists():
            continue
        per = {int(k): v for k, v in json.loads(path.read_text())["per_problem"].items()}
        loaded[reference] = per
        length = np.array([per[i]["n_tokens"] for i in sorted(per)], float)
        neff = np.array([per[i]["n_eff"] for i in sorted(per)], float)
        slope, intercept = np.polyfit(length, neff, 1)
        report["relation"][reference] = {
            "traces": len(per), "pearson": float(np.corrcoef(length, neff)[0, 1]),
            "spearman": float(np.corrcoef(ranks(length), ranks(neff))[0, 1]),
            "pearson_log": float(np.corrcoef(np.log(length), np.log(neff))[0, 1]),
            "slope_neff_per_token": float(slope), "intercept": float(intercept),
            "total_neff_over_total_tokens": float(neff.sum() / length.sum()),
            "ratio_quantiles_10_50_90": [float(q) for q in np.percentile(neff / length, [10, 50, 90])],
            "neff_quantiles_10_50_90": [float(q) for q in np.percentile(neff, [10, 50, 90])],
            "ratio_by_length_bin": [
                {"tokens": f"{low:,}-{high:,}" if high < 10 ** 9 else f"{low:,}+", "n": int(((length >= low) & (length < high)).sum()),
                 "mean_ratio": float((neff / length)[(length >= low) & (length < high)].mean())}
                for low, high in ((0, 1000), (1000, 2000), (2000, 4000), (4000, 8000), (8000, 16000), (16000, 10 ** 9))
                if ((length >= low) & (length < high)).any()]}
    text += ["**T2: N_eff = sum_t (1 - p_max,t) of the BF16 trace against its length**", "",
             "| BF16 run | traces | Pearson | Spearman | Pearson of logs | N_eff per token (totals) | N_eff / length, 10% / 50% / 90% of traces | N_eff, 10% / 50% / 90% |",
             "|---|---|---|---|---|---|---|---|"]
    for reference, r in report["relation"].items():
        text.append(f"| {reference} | {r['traces']} | {r['pearson']:.3f} | {r['spearman']:.3f} | {r['pearson_log']:.3f} | "
                    f"{r['total_neff_over_total_tokens']:.3f} | " + " / ".join(f"{q:.3f}" for q in r["ratio_quantiles_10_50_90"])
                    + " | " + " / ".join(f"{q:,.0f}" for q in r["neff_quantiles_10_50_90"]) + " |")
    text += ["", "| BF16 run | " + " | ".join(b["tokens"] for b in next(iter(report["relation"].values()))["ratio_by_length_bin"]) + " |"]
    text += ["|---|" + "---|" * len(next(iter(report["relation"].values()))["ratio_by_length_bin"])]
    for reference, r in report["relation"].items():
        cells = {b["tokens"]: f"{b['mean_ratio']:.3f} ({b['n']})" for b in r["ratio_by_length_bin"]}
        text.append(f"| {reference}: mean N_eff / length by trace length (traces) | "
                    + " | ".join(cells.get(b["tokens"], "") for b in next(iter(report["relation"].values()))["ratio_by_length_bin"]) + " |")
    text += ["", f"**T2: accuracy by quintile of the problem's BF16 N_eff, next to quintiles of its BF16 trace length** "
                 "(correct / problems per bin, lowest to highest; AUC = probability that a failed problem ranks above a solved one)", "",
             "| Run | problems | by N_eff: Q1 | Q2 | Q3 | Q4 | Q5 | AUC N_eff | by length: Q1 | Q2 | Q3 | Q4 | Q5 | AUC length |",
             "|---|" + "---|" * 13]
    for name, (directory, _model, reference) in runs().items():
        if reference not in loaded:
            continue
        per, correct = loaded[reference], graded(directory)
        idxs = sorted(correct)
        neff = {i: per[i]["n_eff"] for i in idxs}
        length = {i: per[i]["n_tokens"] for i in idxs}
        entry = {"problems": len(idxs), "correct": int(sum(correct.values()))}
        cells = []
        for key, values in (("n_eff", neff), ("length", length)):
            groups, edges = bins_of(values, idxs)
            entry[key] = {"edges": [float(e) for e in edges], "bins": [{"n": len(g), "correct": int(sum(correct[i] for i in g))} for g in groups],
                          "auc": auc([values[i] for i in idxs], [not correct[i] for i in idxs])}
            cells += [f"{b['correct']} / {b['n']}" for b in entry[key]["bins"]] + [f"{entry[key]['auc']:.3f}"]
        report["runs"][name] = entry
        text.append(f"| {name} | {len(idxs)} | " + " | ".join(cells) + " |")
    (out / "t2.json").write_text(json.dumps(report, indent=1))
    (out / "t2_tables.md").write_text("\n".join(text) + "\n")
    print("\n".join(text))


if __name__ == "__main__":
    main()
