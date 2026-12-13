#!/usr/bin/env python3
"""Generalization phase 1: tables from the graded traces (existing traces are reused; nothing is generated here).

Per model, benchmark and question set, for every method whose run is complete on that set:
  summary   completed and correct questions, questions only one side of a pair gets right, total generated tokens
            per correct question, tokens spent on questions that end wrong, mean / median / p90 length, share at the
            generation limit, share without a final answer
  bootstrap paired by question index (20,000 resamples of the questions, numpy default_rng(20261213), conditional on
            the one decoding per question): differences in final accuracy, in accuracy within each budget, and in
            tokens per correct question
  tokens    the paired difference in generated tokens, split at each budget B into min(L, B) (up to the budget) and
            max(L - B, 0) (beyond it), on all questions, and descriptively on the questions where both models exceed
            B and on the questions both answer correctly (conditional subsets: resampled within the subset)
  budgets   correct completions within each token budget (a question counts if its trace is correct and has at most
            B generated tokens), the accuracy that gives, and its difference from BF16 at the same budget
  long      number of generations longer than 8192, 12288 and 16384 tokens with how many of them end correct, and
            the generated tokens beyond each of those lengths
A run that is not complete on a question set is listed with its progress only. M2 MATH-500 is reported on its
round-1 200 questions, on the other 300, and on all 500. Cross-model tables use one set of question ids.
Writes runs/phase1/tables.md and runs/phase1/phase1.json.
"""
from __future__ import annotations

import glob
import gzip
import json
import statistics
import time
from pathlib import Path

import numpy as np

EXP = Path(__file__).resolve().parents[2]
BUDGETS = [2048, 4096, 8192, 12288, 16384, 24576, 32768]
LONG = [8192, 12288, 16384]
RESAMPLES, BOOT_SEED = 20000, 20261213
MODELS = {"m1": "DeepSeek-R1-Distill-Qwen-1.5B", "m3": "DeepSeek-R1-Distill-Qwen-7B", "m2": "Qwen3-4B-Thinking-2507"}
METHODS = {"bf16": "BF16", "prismquant_c0": "PrismQuant C0", "flatquant": "FlatQuant"}
M2_FIRST, M2_REST = "runs/e1/m2_{m}", "runs/phase1/m2_{m}_math500_rest"
SECTIONS = [      # (model, benchmark, question set, run directories merged, questions)
    ("m3", "MATH-500", "all 500", ["runs/phase1/m3_{m}_math500"], 500),
    ("m3", "AIME-120", "all 120", ["runs/aime/m3_{m}"], 120),
    ("m2", "MATH-500", "additional 300", [M2_REST], 300),      # reported on its own before it is combined
    ("m2", "MATH-500", "original 200", [M2_FIRST], 200),
    ("m2", "MATH-500", "all 500", [M2_FIRST, M2_REST], 500),
    ("m2", "AIME-120", "all 120", ["runs/aime/m2_{m}"], 120),
    ("m1", "MATH-500", "all 500", ["runs/e1/m1_{m}"], 500),
    ("m1", "AIME-120", "all 120", ["runs/aime/m1_{m}"], 120),
]


def load(directory: str) -> tuple[dict[int, dict], int]:
    """Graded rows of a finished run directory (empty if it is not finished), and the traces written so far."""
    path, summary = EXP / directory / "graded_traces.jsonl.gz", EXP / directory / "summary.json"
    if path.exists() and summary.exists() and json.loads(summary.read_text()).get("complete"):
        rows = {row["idx"]: row for row in map(json.loads, gzip.open(path, "rt"))}
        return rows, len(rows)
    seen = set()
    for file in glob.glob(str(EXP / directory / "traces*.jsonl")):
        for line in open(file):
            if line.strip():
                seen.add(json.loads(line)["idx"])
    return {}, len(seen)


def merged(directories: list[str], method: str) -> tuple[dict[int, dict], int, bool]:
    rows, written, complete = {}, 0, True
    for directory in directories:
        part, count = load(directory.format(m=method))
        complete &= bool(part)
        rows.update(part)
        written += count
    return (rows if complete else {}), written, complete


def stats(rows: dict[int, dict], ids: list[int]) -> dict:
    values = [rows[i] for i in ids]
    tokens = [row["n_tokens"] for row in values]
    good = [bool(row["correct"]) for row in values]
    count, total = len(values), sum(tokens)
    return {"n": count, "correct": sum(good), "accuracy": 100 * sum(good) / count,
            "mean_tokens": statistics.mean(tokens), "median_tokens": statistics.median(tokens), "total_tokens": total,
            "p90_tokens": float(np.percentile(tokens, 90)),
            "tokens_per_correct": total / sum(good) if sum(good) else None,
            "failed_tokens": sum(t for g, t in zip(good, tokens) if not g),
            "at_limit": sum(bool(row["hit_max_new_tokens"]) for row in values),
            "no_answer": sum(row["pred"] is None for row in values),
            "within": {b: sum(g and t <= b for g, t in zip(good, tokens)) for b in BUDGETS},
            "long": {b: {"n": sum(t > b for t in tokens), "correct": sum(g and t > b for g, t in zip(good, tokens))} for b in LONG},
            "beyond": {b: sum(max(t - b, 0) for t in tokens) for b in LONG}}


def paired(a: dict[int, dict], b: dict[int, dict], ids: list[int]) -> dict:
    ca, cb = [bool(a[i]["correct"]) for i in ids], [bool(b[i]["correct"]) for i in ids]
    return {"n": len(ids), "both": sum(x and y for x, y in zip(ca, cb)), "only_this": sum(x and not y for x, y in zip(ca, cb)),
            "only_other": sum(y and not x for x, y in zip(ca, cb)), "neither": sum(not x and not y for x, y in zip(ca, cb))}


def bootstrap(a: dict[int, dict], b: dict[int, dict], ids: list[int]) -> dict:
    """a minus b on the same question indices: point value and 95% interval of the differences in final accuracy and
    in accuracy within each budget (points), and of the relative difference in tokens per correct question (%)."""
    rng = np.random.default_rng(BOOT_SEED)
    draw = rng.integers(0, len(ids), size=(RESAMPLES, len(ids)))
    good = {key: np.array([bool(rows[i]["correct"]) for i in ids]) for key, rows in (("a", a), ("b", b))}
    tokens = {key: np.array([rows[i]["n_tokens"] for i in ids], dtype=np.int64) for key, rows in (("a", a), ("b", b))}
    out = {}

    def entry(point: float, samples: np.ndarray) -> dict:
        low, high = np.nanpercentile(samples, [2.5, 97.5])
        return {"value": float(point), "low": float(low), "high": float(high)}
    for name, budget in [("final", None)] + [(str(b), b) for b in BUDGETS]:
        hit = {key: good[key] & (tokens[key] <= budget) if budget else good[key] for key in good}
        diff = hit["a"].astype(np.int8) - hit["b"].astype(np.int8)
        out[name] = entry(100 * diff.mean(), 100 * diff[draw].mean(1))
    if good["a"].sum() and good["b"].sum():
        with np.errstate(divide="ignore", invalid="ignore"):
            cost = {key: tokens[key][draw].sum(1) / good[key][draw].sum(1) for key in good}
            samples = 100 * (cost["a"] / cost["b"] - 1)
        samples[~np.isfinite(samples)] = np.nan
        point = 100 * ((tokens["a"].sum() / good["a"].sum()) / (tokens["b"].sum() / good["b"].sum()) - 1)
        out["tokens_per_correct"] = {**entry(point, samples), "resamples_without_a_correct_question": int(np.isnan(samples).sum())}
    return out


def decomposition(a: dict[int, dict], b: dict[int, dict], ids: list[int]) -> dict:
    """Paired difference a minus b in generated tokens per question, split at each budget into the part up to the
    budget, min(L, B), and the part beyond it, max(L - B, 0). Mean per question with a 95% bootstrap interval."""
    length = {key: np.array([rows[i]["n_tokens"] for i in ids], dtype=np.int64) for key, rows in (("a", a), ("b", b))}
    good = {key: np.array([bool(rows[i]["correct"]) for i in ids]) for key, rows in (("a", a), ("b", b))}

    def mean_ci(values: np.ndarray) -> dict:
        if len(values) == 0:
            return {"n": 0}
        rng = np.random.default_rng(BOOT_SEED)
        samples = values[rng.integers(0, len(values), size=(RESAMPLES, len(values)))].mean(1) if len(values) > 1 else np.array([np.nan])
        low, high = (np.percentile(samples, [2.5, 97.5]) if len(values) > 1 else (np.nan, np.nan))
        return {"n": int(len(values)), "mean": float(values.mean()), "sum": int(values.sum()), "low": float(low), "high": float(high)}
    both_correct = good["a"] & good["b"]
    out = {"total": mean_ci(length["a"] - length["b"]), "both_correct_total": mean_ci((length["a"] - length["b"])[both_correct]),
           "budgets": {}}
    for budget in BUDGETS[:-1]:
        within = np.minimum(length["a"], budget) - np.minimum(length["b"], budget)
        beyond = np.maximum(length["a"] - budget, 0) - np.maximum(length["b"] - budget, 0)
        both_long = (length["a"] > budget) & (length["b"] > budget)
        out["budgets"][budget] = {
            "within": mean_ci(within), "beyond": mean_ci(beyond),
            "exceed": {"a": int((length["a"] > budget).sum()), "b": int((length["b"] > budget).sum())},
            "both_exceed_beyond": mean_ci(beyond[both_long]),
            "both_correct_within": mean_ci(within[both_correct]), "both_correct_beyond": mean_ci(beyond[both_correct])}
    return out


def decomposition_lines(first: str, second: str, d: dict) -> list[str]:
    def cell(e: dict) -> str:
        if not e.get("n"):
            return "-"
        return f"{e['mean']:+,.0f} [{e['low']:+,.0f}, {e['high']:+,.0f}]" if e["n"] > 1 else f"{e['mean']:+,.0f}"
    total, correct = d["total"], d["both_correct_total"]
    lines = ["", f"Generated tokens, {first} - {second}, mean paired difference per question with 95% interval: all {total['n']} questions "
             f"{cell(total)} (sum {total['sum']:+,}); the {correct.get('n', 0)} questions both answer correctly {cell(correct)}. "
             "Split at each budget B into min(L, B) and max(L - B, 0); the two conditional subsets are descriptive.", "",
             f"| B | all questions: up to B | all questions: beyond B | longer than B: {first} / {second} / both | both longer than B: beyond B | "
             "both correct: up to B | both correct: beyond B |", "|---|---|---|---|---|---|---|"]
    for budget, e in d["budgets"].items():
        lines.append(f"| {budget:,} | {cell(e['within'])} | {cell(e['beyond'])} | {e['exceed']['a']} / {e['exceed']['b']} / {e['both_exceed_beyond'].get('n', 0)} | "
                     f"{cell(e['both_exceed_beyond'])} | {cell(e['both_correct_within'])} | {cell(e['both_correct_beyond'])} |")
    return lines


def tables(title: str, runs: dict[str, dict[int, dict]], ids: list[int], progress: dict[str, str]) -> tuple[list[str], dict]:
    """The three tables of one question set. runs: method -> graded rows (complete on ids)."""
    s = {method: stats(rows, ids) for method, rows in runs.items()}
    lines = [f"### {title}", "", "| method | completed | correct | accuracy | only this / only BF16 correct | only this / only FlatQuant correct | "
             "tokens per correct | tokens on questions that end wrong (share) | mean tokens | median | p90 | at the limit | no final answer |",
             "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for method, label in METHODS.items():
        if method not in runs:
            lines.append(f"| {label} | {progress[method]} | | | | | | | | | | | |")
            continue
        r, cells = s[method], []
        for other in ("bf16", "flatquant"):
            if other == method or other not in runs:
                cells.append("-")
                continue
            c = paired(runs[method], runs[other], ids)
            r[f"vs_{other}"] = c
            r[f"bootstrap_vs_{other}"] = bootstrap(runs[method], runs[other], ids)
            cells.append(f"{c['only_this']} / {c['only_other']}")
        per_correct = f"{r['tokens_per_correct']:,.0f}" if r["tokens_per_correct"] else "-"
        lines.append(f"| {label} | {r['n']} | {r['correct']} | **{r['accuracy']:.1f}** | " + " | ".join(cells) + f" | {per_correct} | "
                     f"{r['failed_tokens']:,} ({100 * r['failed_tokens'] / r['total_tokens']:.1f}%) | {r['mean_tokens']:,.0f} | "
                     f"{r['median_tokens']:,.0f} | {r['p90_tokens']:,.0f} | {r['at_limit']} ({100 * r['at_limit'] / r['n']:.1f}%) | "
                     f"{r['no_answer']} ({100 * r['no_answer'] / r['n']:.1f}%) |")
    lines += ["", "Correct completions within each token budget: count (accuracy; difference from BF16 in points).", "",
              "| method | " + " | ".join(f"{b:,}" for b in BUDGETS) + " |", "|---|" + "---|" * len(BUDGETS)]
    for method, label in METHODS.items():
        if method not in runs:
            continue
        r, cells = s[method], []
        r["accuracy_within"] = {b: 100 * r["within"][b] / r["n"] for b in BUDGETS}
        for b in BUDGETS:
            if method == "bf16" or "bf16" not in runs:
                cells.append(f"{r['within'][b]} ({r['accuracy_within'][b]:.1f})")
            else:
                delta = 100 * (r["within"][b] - s["bf16"]["within"][b]) / r["n"]
                r.setdefault("delta_vs_bf16", {})[b] = delta
                cells.append(f"{r['within'][b]} ({r['accuracy_within'][b]:.1f}; {delta:+.1f})")
        lines.append(f"| {label} | " + " | ".join(cells) + " |")
    lines += ["", "Long generations: number (of which correct in the end), and generated tokens beyond each length (share of all generated tokens).", "",
              "| method | " + " | ".join(f"longer than {b:,}" for b in LONG) + " | " + " | ".join(f"tokens beyond {b:,}" for b in LONG) + " | all tokens |",
              "|---|" + "---|" * (2 * len(LONG) + 1)]
    for method, label in METHODS.items():
        if method not in runs:
            continue
        r = s[method]
        lines.append(f"| {label} | " + " | ".join(f"{r['long'][b]['n']} ({r['long'][b]['correct']} correct)" for b in LONG) + " | "
                     + " | ".join(f"{r['beyond'][b]:,} ({100 * r['beyond'][b] / r['total_tokens']:.1f}%)" for b in LONG)
                     + f" | {r['total_tokens']:,} |")
    pairs = [(m, o) for m, o in (("prismquant_c0", "bf16"), ("flatquant", "bf16"), ("prismquant_c0", "flatquant")) if m in runs and o in runs]
    if pairs:
        cell = lambda e, unit="": f"{e['value']:+.1f}{unit} [{e['low']:+.1f}, {e['high']:+.1f}]"  # noqa: E731
        lines += ["", f"Paired bootstrap over the same {len(ids)} question indices: difference and 95% interval "
                  "(accuracy in points, tokens per correct in %).", "",
                  "| quantity | " + " | ".join(f"{METHODS[m]} - {METHODS[o]}" for m, o in pairs) + " |", "|---|" + "---|" * len(pairs)]
        boots = [s[m][f"bootstrap_vs_{o}"] for m, o in pairs]
        lines.append("| final accuracy | " + " | ".join(cell(b["final"]) for b in boots) + " |")
        for budget in BUDGETS[:-1]:
            lines.append(f"| correct within {budget:,} | " + " | ".join(cell(b[str(budget)]) for b in boots) + " |")
        lines.append("| tokens per correct question | " + " | ".join(cell(b["tokens_per_correct"], "%") if "tokens_per_correct" in b else "-" for b in boots) + " |")
        for m, o in pairs:
            s[m][f"tokens_vs_{o}"] = decomposition(runs[m], runs[o], ids)
            lines += decomposition_lines(METHODS[m], METHODS[o], s[m][f"tokens_vs_{o}"])
    lines.append("")
    return lines, s


def hours_of(record: dict) -> float:
    if "seconds" in record:
        return record["seconds"] / 3600
    stamp = lambda text: time.mktime(time.strptime(text, "%Y-%m-%d %H:%M:%S"))  # noqa: E731
    return (stamp(record["finished"]) - stamp(record["started"])) / 3600


def calibration() -> list[str]:
    lines = ["### Calibration time and peak GPU memory", "",
             "| model | method | what was timed | hours on one GPU | peak GPU memory, allocated / reserved (GiB) | GPU |", "|---|---|---|---|---|---|"]

    def memory(record):
        peak = record.get("peak_gpu_memory_gib")
        return f"{peak['allocated']:.1f} / {peak['reserved']:.1f}" if peak else "not recorded"
    for model, name in MODELS.items():
        for path, note in ((f"runs/quantize/{model}_prismquant_c0.json", "the evaluated checkpoint"),
                           (f"runs/phase1/calibration_cost/{model}_prismquant.json", "repeat of the same calibration, for the cost only")):
            file = EXP / path
            if not file.exists():
                continue
            record = json.loads(file.read_text())
            lines.append(f"| {name} | PrismQuant C0 | {note}: rotations, rotation-only control and GPTQ on 128 x 2048 WikiText-2 tokens | "
                         f"{hours_of(record):.2f} | {memory(record)} | {record.get('gpu', '')} |")
        file = EXP / f"../models/flatquant/{model}_w4a4kv4/calibration.json"
        if file.exists():
            record = json.loads(file.read_text())
            minutes = record.get("calibration_minutes", record["minutes"])
            extra = "" if "calibration_minutes" in record else " (includes its perplexity check)"
            lines.append(f"| {name} | FlatQuant | the existing checkpoint: 15 epochs on 128 x 2048 WikiText-2 tokens{extra} | {minutes / 60:.2f} | "
                         f"{memory(record)} | {record.get('gpu', '')} |")
    return lines + [""]


def verification() -> list[str]:
    files = sorted(glob.glob(str(EXP / "runs/phase1/verify/*_prismquant_c0.json")))
    if not files:
        return []
    lines = ["### PrismQuant C0 checkpoints: reload, configuration, rotation-only equivalence, perplexity", "",
             "WikiText-2 test, 146 windows of 2,048 tokens, float32 NLL.", "",
             "| model | layer files | weight groups checked | most distinct values in a group of 128 | rotation-only: max abs logit difference | "
             "rotation-only: perplexity difference | PPL float32 | PPL weights only (W4) | PPL W4A4KV4, pipeline evaluation | "
             "PPL W4A4KV4, harness reload |", "|---|---|---|---|---|---|---|---|---|---|"]
    for file in files:
        v = json.loads(Path(file).read_text())
        control = (v["rotation_only"]["control"] or [{}])[0]
        p = v["perplexity"]
        number = lambda key, form: format(float(control[key]), form) if key in control else "not recorded"  # noqa: E731
        lines.append(f"| {MODELS[v['model']]} | {v['reload']['layer_files']} | {v['reload']['groups_checked']:,} | "
                     f"{v['reload']['max_distinct_values_in_a_group']} | {number('max_abs_logit_difference', '.2e')} | "
                     f"{number('ppl_abs_difference', '.2e')} | {p['fp32']:.3f} | {p['w4_only']:.3f} | {p['w4a4kv4_pipeline']:.3f} | "
                     f"{p['w4a4kv4_harness_reload']:.3f} |")
    return lines + [""]


def main() -> None:
    out = EXP / "runs/phase1"
    out.mkdir(parents=True, exist_ok=True)
    result, lines, complete_runs = {}, [], {}
    for model, benchmark, subset, directories, expected in SECTIONS:
        runs, progress = {}, {}
        for method in METHODS:
            rows, written, complete = merged(directories, method)
            if complete and len(rows) == expected:
                runs[method] = rows
            else:
                progress[method] = f"not complete: {written} of {expected} traces" if written else "not run"
        key = f"{model}/{benchmark}/{subset}"
        complete_runs[(model, benchmark, subset)] = runs
        if not runs:
            lines += [f"### {MODELS[model]}, {benchmark}, {subset}", "", "| method | status |", "|---|---|",
                      *(f"| {METHODS[m]} | {progress[m]} |" for m in METHODS), ""]
            result[key] = {"complete": [], "progress": progress}
            continue
        ids = sorted(next(iter(runs.values())))
        part, s = tables(f"{MODELS[model]}, {benchmark}, {subset}", runs, ids, progress)
        lines += part
        result[key] = {"complete": list(runs), "progress": progress, **s}

    # Cross-model comparison on one set of question ids per table: for every model and method the largest complete
    # question set, then the ids common to all models in the table.
    for benchmark in ("MATH-500", "AIME-120"):
        pool = {m: {} for m in MODELS}
        for (model, bench, subset), runs in complete_runs.items():
            if bench == benchmark:
                for method, rows in runs.items():
                    if len(rows) > len(pool[model].get(method, {})):
                        pool[model][method] = rows
        for methods in (("bf16", "prismquant_c0"), ("bf16", "prismquant_c0", "flatquant")):
            models = [m for m in MODELS if all(method in pool[m] for method in methods)]
            if len(models) < 2:
                continue
            ids = sorted(set.intersection(*(set(pool[m][method]) for m in models for method in methods)))
            lines += [f"### Cross-model, {benchmark}, the same {len(ids)} question ids: " + ", ".join(METHODS[m] for m in methods), "",
                      "| model | " + " | ".join(f"{METHODS[m]}: correct (accuracy)" for m in methods) + " | "
                      + " | ".join(f"{METHODS[m]} - BF16 (points)" for m in methods[1:]) + " | "
                      + " | ".join(f"{METHODS[m]}: mean tokens" for m in methods) + " | "
                      + " | ".join(f"{METHODS[m]} within 8,192: correct; difference from BF16 (points)" for m in methods[1:]) + " |",
                      "|---|" + "---|" * (len(methods) * 2 + 2 * (len(methods) - 1))]
            entry = {}
            for m in models:
                s = {method: stats(pool[m][method], ids) for method in methods}
                entry[m] = s
                lines.append(f"| {MODELS[m]} | " + " | ".join(f"{s[x]['correct']} ({s[x]['accuracy']:.1f})" for x in methods) + " | "
                             + " | ".join(f"{s[x]['accuracy'] - s['bf16']['accuracy']:+.1f}" for x in methods[1:]) + " | "
                             + " | ".join(f"{s[x]['mean_tokens']:,.0f}" for x in methods) + " | "
                             + " | ".join(f"{s[x]['within'][8192]}; {100 * (s[x]['within'][8192] - s['bf16']['within'][8192]) / len(ids):+.1f}"
                                          for x in methods[1:]) + " |")
            lines.append("")
            result[f"cross/{benchmark}/{'+'.join(methods)}"] = {"ids": ids, "models": entry}
    lines += calibration() + verification()
    (out / "tables.md").write_text("\n".join(lines) + "\n")
    (out / "phase1.json").write_text(json.dumps(result, indent=1))
    print("\n".join(lines))


if __name__ == "__main__":
    main()
