#!/usr/bin/env python3
"""Dynamics-Aware Rotation, section 7.2: budget-accuracy curves recomputed from the graded Phase 1 traces.

CPU only. Nothing is generated, truncated or regraded: every number comes from the stored graded traces
(graded_traces.jsonl.gz of the finished Phase 1 runs, found through scripts/analysis/p1_report.py).

Definitions
  budgets      B = 2048, 4096, 8192, 12288, 16384, 24576, 32768 generated tokens
  Acc(B)       mean over the questions of [final graded answer correct AND generated length L_i <= B]. A correct
               number that appears before the budget does not count, and no trace is cut or forced to answer.
  budget area  trapezoid integral of Acc(B) in percent over x = log2(B) across the seven budgets, divided by
               log2(32768) - log2(2048) = 4; in percentage points
  intervals    95% percentile intervals from 20,000 paired bootstrap resamples of the questions,
               numpy.random.default_rng(20261221), restarted for every comparison; conditional on the one decoding
               per question
The traces store the output as text only (no token ids), so the thinking / answer split at the first "</think>" is
reported in characters; total lengths are exact generated-token counts.

Writes runs/dar/budget/phase1.json, runs/dar/budget/phase1.md, runs/dar/budget/m2_aime_16k.csv,
plots/dar_budget_curves_phase1.png and plots/dar_budget_diff_8k_24k.png.
"""
from __future__ import annotations

import csv
import json
import math
import re
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from p1_report import BUDGETS, EXP, METHODS, MODELS, SECTIONS, merged  # noqa: E402

RESAMPLES, BOOT_SEED = 20000, 20261221
LIMIT = 32768
FINE = list(range(8192, 24576 + 1, 512))
CLOSE = "</think>"
END_MARKERS = ("<|im_end|>", "<｜end▁of▁sentence｜>")
TAIL, PIECE, REPEATS = 2000, 200, 3
SHORT = {"m1": "M1", "m2": "M2", "m3": "M3"}
# The six groups on their full question sets, then the one extra set on which a third complete method exists.
MAIN = [(model, benchmark, f"all {n}") for benchmark, n in (("MATH-500", 500), ("AIME-120", 120)) for model in ("m1", "m2", "m3")]
EXTRA = [("m2", "MATH-500", "original 200")]
PAIRS = [("prismquant_c0", "bf16"), ("flatquant", "bf16"), ("prismquant_c0", "flatquant")]
OUT = EXP / "runs/dar/budget"


# ---------------------------------------------------------------------------------------------------------------
# Metric

def area_weights(budgets: list[int] = BUDGETS) -> np.ndarray:
    """Weights w with budget area = sum_k w_k * Acc(B_k): trapezoid rule on x = log2(B), divided by the x range."""
    x = np.log2(np.asarray(budgets, dtype=float))
    w = np.zeros(len(x))
    w[:-1] += np.diff(x) / 2
    w[1:] += np.diff(x) / 2
    return w / (x[-1] - x[0])


def budget_area(accuracy_percent, budgets: list[int] = BUDGETS) -> float:
    """Normalized trapezoid area of the accuracies (percent) at the budgets, in percentage points."""
    return float(np.dot(area_weights(budgets), np.asarray(accuracy_percent, dtype=float)))


def area_from_counts(counts, n: int, budgets: list[int] = BUDGETS) -> float:
    return budget_area([100 * c / n for c in counts], budgets)


def within_matrix(good: np.ndarray, tokens: np.ndarray, budgets: list[int]) -> np.ndarray:
    """(questions, budgets) booleans: finally correct and at most B generated tokens."""
    return good[:, None] & (tokens[:, None] <= np.asarray(budgets)[None, :])


def boot_means(values: np.ndarray) -> list[dict]:
    """Mean of each column of values (questions x quantities) with a 95% interval: 20,000 resamples of the rows,
    the same resampled rows for every column."""
    values = np.asarray(values, dtype=float)
    if values.ndim == 1:
        values = values[:, None]
    n = len(values)
    if n == 0:
        return [{"n": 0} for _ in range(values.shape[1])]
    rng = np.random.default_rng(BOOT_SEED)
    draw = rng.integers(0, n, size=(RESAMPLES, n))
    counts = np.bincount((draw + n * np.arange(RESAMPLES)[:, None]).ravel(), minlength=RESAMPLES * n).reshape(RESAMPLES, n)
    samples = counts.astype(float) @ values / n
    low, high = np.percentile(samples, [2.5, 97.5], axis=0)
    return [{"n": n, "value": float(values[:, k].mean()), "low": float(low[k]), "high": float(high[k])} for k in range(values.shape[1])]


# ---------------------------------------------------------------------------------------------------------------
# Traces

def arrays(rows: dict[int, dict], ids: list[int]) -> dict:
    return {"good": np.array([bool(rows[i]["correct"]) for i in ids]),
            "tokens": np.array([rows[i]["n_tokens"] for i in ids], dtype=np.int64),
            "limit": np.array([bool(rows[i]["hit_max_new_tokens"]) for i in ids])}


def text_features(output: str) -> dict:
    """Characters before the first </think> (thinking) and after it (answer), the end-of-turn marker removed first.
    Without a </think> the whole output is thinking. Repetition: the last 2,000 characters contain some
    200-character substring at 3 or more different start positions (overlaps allowed)."""
    for marker in END_MARKERS:
        if output.endswith(marker):
            output = output[: -len(marker)]
            break
    position = output.find(CLOSE)
    think = position if position >= 0 else len(output)
    answer = len(output) - position - len(CLOSE) if position >= 0 else 0
    tail, seen, repeated = output[-TAIL:], {}, False
    for start in range(len(tail) - PIECE + 1):
        piece = tail[start:start + PIECE]
        seen[piece] = seen.get(piece, 0) + 1
        if seen[piece] >= REPEATS:
            repeated = True
            break
    return {"closed": position >= 0, "think_chars": think, "answer_chars": answer, "repeated": repeated}


def features(rows: dict[int, dict], ids: list[int]) -> dict:
    f = [text_features(rows[i]["output"]) for i in ids]
    return {key: np.array([e[key] for e in f]) for key in f[0]}


def load_sets() -> dict:
    """Every question set of MAIN and EXTRA: the complete methods, their graded rows and the question ids."""
    sections = {(model, benchmark, subset): (directories, expected) for model, benchmark, subset, directories, expected in SECTIONS}
    sets = {}
    for model, benchmark, subset in MAIN + EXTRA:
        directories, expected = sections[(model, benchmark, subset)]
        runs, progress = {}, {}
        for method in METHODS:
            rows, written, complete = merged(directories, method)
            if complete and len(rows) == expected:
                runs[method] = rows
            else:
                progress[method] = f"not complete: {written} of {expected} traces" if written else "not run"
        ids = sorted(next(iter(runs.values())))
        assert all(sorted(rows) == ids for rows in runs.values()), (model, benchmark, subset)
        key = f"{model}/{benchmark}" + ("" if (model, benchmark, subset) in MAIN else f"/{subset}")
        sets[key] = {"model": model, "benchmark": benchmark, "subset": subset, "ids": ids, "runs": runs, "progress": progress,
                     "title": f"{MODELS[model]}, {benchmark}, {subset}"}
    return sets


# ---------------------------------------------------------------------------------------------------------------
# Analyses

def method_stats(a: dict, f: dict) -> dict:
    n, good, tokens, limit = len(a["good"]), a["good"], a["tokens"], a["limit"]
    counts = within_matrix(good, tokens, BUDGETS).sum(0)
    accuracy = [100 * int(c) / n for c in counts]
    assert int(counts[-1]) == int(good.sum()) and tokens.max() <= LIMIT
    return {"n": n, "final_correct": int(good.sum()),
            "within": {str(b): int(c) for b, c in zip(BUDGETS, counts)},
            "accuracy_within": {str(b): acc for b, acc in zip(BUDGETS, accuracy)},
            "budget_area": budget_area(accuracy), "accuracy_16k": accuracy[BUDGETS.index(16384)], "accuracy_32k": accuracy[-1],
            "natural_end": int((~limit).sum()), "at_limit": int(limit.sum()),
            "natural_end_share": 100 * float((~limit).mean()), "at_limit_share": 100 * float(limit.mean()),
            "mean_tokens": float(tokens.mean()), "total_tokens": int(tokens.sum()),
            "tokens_per_correct": float(tokens.sum() / good.sum()) if good.sum() else None,
            "with_close_think": int(f["closed"].sum()), "with_close_think_share": 100 * float(f["closed"].mean()),
            "repeated_tail": int(f["repeated"].sum()), "repeated_tail_share": 100 * float(f["repeated"].mean()),
            "repeated_tail_at_limit": int((f["repeated"] & limit).sum()), "repeated_tail_natural_end": int((f["repeated"] & ~limit).sum())}


def paired_differences(a: dict, b: dict) -> dict:
    """a minus b on the same questions: budget area, accuracy within 16,384 and within 32,768 (points)."""
    wa, wb = (within_matrix(x["good"], x["tokens"], BUDGETS).astype(float) for x in (a, b))
    diff = 100 * (wa - wb)
    columns = np.stack([diff @ area_weights(), diff[:, BUDGETS.index(16384)], diff[:, -1]], axis=1)
    area, at16, at32 = boot_means(columns)
    return {"budget_area": area, "accuracy_16k": at16, "accuracy_32k": at32}


def fine_grid(a: dict, b: dict) -> dict:
    """a minus b in Acc(B) on the fine grid, with a pointwise 95% interval, and where the difference sits."""
    wa, wb = (within_matrix(x["good"], x["tokens"], FINE) for x in (a, b))
    n = len(wa)
    diff = 100 * (wa.astype(float) - wb.astype(float))
    entries = boot_means(diff)
    values = np.array([e["value"] for e in entries])
    low, high = int(values.argmin()), int(values.argmax())
    out = {"budgets": FINE, "count_a": wa.sum(0).tolist(), "count_b": wb.sum(0).tolist(),
           "count_difference": (wa.sum(0) - wb.sum(0)).tolist(), "difference": values.tolist(),
           "low": [e["low"] for e in entries], "high": [e["high"] for e in entries], "n": n,
           "most_negative": {"budget": FINE[low], "difference": float(values[low])},
           "most_positive": {"budget": FINE[high], "difference": float(values[high])},
           "mean_over_grid": float(values.mean()), "at_8192": float(values[0]), "at_24576": float(values[-1])}
    out["final_difference"] = 100 * float(a["good"].mean() - b["good"].mean())      # at 32,768: the gap in final accuracy
    out["most_negative_minus_final"] = out["most_negative"]["difference"] - out["final_difference"]
    if values[low] < 0:      # the budgets around the minimum where the gap is at least half as deep
        left = right = low
        while left > 0 and values[left - 1] <= values[low] / 2:
            left -= 1
        while right < len(FINE) - 1 and values[right + 1] <= values[low] / 2:
            right += 1
        out["half_depth_range"] = [FINE[left], FINE[right]]
        out["grid_points_at_half_depth"] = int((values <= values[low] / 2).sum())
    return out


def conditional_lengths(a: dict, b: dict, fa: dict, fb: dict) -> dict:
    """Questions both finally answer correctly: a minus b in generated tokens (exact) and in characters of the
    thinking and the answer segment. Conditional on the outcome of both runs, so descriptive only; resampled within
    the subset. The token split is an approximation: each trace's tokens allotted in proportion to its characters."""
    both = a["good"] & b["good"]
    n = int(both.sum())
    if n == 0:
        return {"n": 0}

    def approx(x, f):
        total = np.maximum(f["think_chars"] + f["answer_chars"], 1)
        return x["tokens"] * f["think_chars"] / total, x["tokens"] * f["answer_chars"] / total
    ta, aa = approx(a, fa)
    tb, ab = approx(b, fb)
    columns = np.stack([a["tokens"] - b["tokens"], fa["think_chars"] - fb["think_chars"], fa["answer_chars"] - fb["answer_chars"],
                        (fa["think_chars"] + fa["answer_chars"]) - (fb["think_chars"] + fb["answer_chars"]), ta - tb, aa - ab], axis=1)[both]
    names = ["tokens", "think_characters", "answer_characters", "all_characters", "think_tokens_approx", "answer_tokens_approx"]
    out = {"n": n, "unit_of_split": "characters", "difference": dict(zip(names, boot_means(columns)))}
    for key, x, f in (("a", a, fa), ("b", b, fb)):
        out[f"mean_{key}"] = {"tokens": float(x["tokens"][both].mean()), "think_characters": float(f["think_chars"][both].mean()),
                              "answer_characters": float(f["answer_chars"][both].mean()),
                              "with_close_think": int(f["closed"][both].sum())}
    out["a_longer"], out["b_longer"] = int((columns[:, 0] > 0).sum()), int((columns[:, 0] < 0).sum())
    return out


def decomposition_16k(a: dict, b: dict, ids: list[int], budget: int = 16384) -> tuple[dict, list[dict]]:
    """a = BF16, b = PrismQuant C0. Per question: within the budget and correct, for each method."""
    wa, wb = a["good"] & (a["tokens"] <= budget), b["good"] & (b["tokens"] <= budget)

    def two_by_two(mask: np.ndarray) -> dict:
        return {"n": int(mask.sum()), "both": int((wa & wb & mask).sum()), "only_bf16": int((wa & ~wb & mask).sum()),
                "only_c0": int((~wa & wb & mask).sum()), "neither": int((~wa & ~wb & mask).sum()),
                "bf16_within": int((wa & mask).sum()), "c0_within": int((wb & mask).sum()),
                "net_bf16_minus_c0": int((wa & mask).sum()) - int((wb & mask).sum())}
    final = {"both_final_correct": a["good"] & b["good"], "only_bf16_final_correct": a["good"] & ~b["good"],
             "only_c0_final_correct": ~a["good"] & b["good"], "neither_final_correct": ~a["good"] & ~b["good"]}
    everything = np.ones(len(ids), dtype=bool)
    out = {"budget": budget, "all_questions": two_by_two(everything), "by_final_outcome": {k: two_by_two(m) for k, m in final.items()}}
    one = final["only_bf16_final_correct"] | final["only_c0_final_correct"]
    out["net_split"] = {"net_bf16_minus_c0": out["all_questions"]["net_bf16_minus_c0"],
                        "both_final_correct_different_length": out["by_final_outcome"]["both_final_correct"]["net_bf16_minus_c0"],
                        "only_one_final_correct": two_by_two(one)["net_bf16_minus_c0"]}
    assert out["net_split"]["net_bf16_minus_c0"] == out["net_split"]["both_final_correct_different_length"] + out["net_split"]["only_one_final_correct"]
    label = {(True, True): "both_within_16k", (True, False): "only_bf16_within_16k", (False, True): "only_c0_within_16k",
             (False, False): "neither_within_16k"}
    table = []
    for k, idx in enumerate(ids):
        table.append({"idx": idx, "bf16_correct": int(a["good"][k]), "bf16_tokens": int(a["tokens"][k]), "bf16_at_limit": int(a["limit"][k]),
                      "c0_correct": int(b["good"][k]), "c0_tokens": int(b["tokens"][k]), "c0_at_limit": int(b["limit"][k]),
                      "class": label[(bool(wa[k]), bool(wb[k]))], "final_class": next(name for name, m in final.items() if m[k])})
    return out, table


# ---------------------------------------------------------------------------------------------------------------
# Check against the Phase 1 report

def phase1_counts() -> dict:
    """Within-budget counts printed in runs/phase1/tables.md: title -> method label -> counts at the seven budgets."""
    counts, title, reading = {}, None, False
    for line in (EXP / "runs/phase1/tables.md").read_text().splitlines():
        if line.startswith("### "):
            title, reading = line[4:].strip(), False
        elif line.startswith("Correct completions within each token budget"):
            reading = True
        elif reading and line.startswith("|"):
            cells = [c.strip() for c in line.strip().strip("|").split("|")]
            if cells[0] in METHODS.values():
                counts.setdefault(title, {})[cells[0]] = [int(re.match(r"\d+", c).group()) for c in cells[1:]]
        elif reading and counts.get(title) and not line.strip():
            reading = False
    return counts


def check_phase1(result: dict, sets: dict) -> dict:
    printed = phase1_counts()
    stored = json.loads((EXP / "runs/phase1/phase1.json").read_text())
    compared, mismatches = 0, []
    for key, group in sets.items():
        for method in group["runs"]:
            mine = [result["groups"][key]["methods"][method]["within"][str(b)] for b in BUDGETS]
            table = printed.get(group["title"], {}).get(METHODS[method])
            entry = stored.get(f"{group['model']}/{group['benchmark']}/{group['subset']}", {}).get(method, {}).get("within")
            saved = [entry[str(b)] for b in BUDGETS] if entry else None
            compared += len(BUDGETS)
            if mine != table or mine != saved:
                mismatches.append({"set": key, "method": method, "here": mine, "tables_md": table, "phase1_json": saved})
    return {"counts_compared": compared, "sets": len(sets), "mismatches": mismatches, "match": not mismatches}


# ---------------------------------------------------------------------------------------------------------------
# Output

def interval(e: dict, digits: int = 2) -> str:
    return f"{e['value']:+.{digits}f} [{e['low']:+.{digits}f}, {e['high']:+.{digits}f}]"


def whole(e: dict) -> str:
    return f"{e['value']:+,.0f} [{e['low']:+,.0f}, {e['high']:+,.0f}]"


def name(group: dict) -> str:
    extra = "" if group["subset"].startswith("all") else f" ({group['subset']})"
    return f"{SHORT[group['model']]} {group['benchmark']}{extra}"


def markdown(result: dict, sets: dict) -> list[str]:
    groups = result["groups"]
    main = [f"{m}/{b}" for m, b, _ in MAIN]
    check = result["check_against_phase1"]
    lines = ["# Budget-accuracy curves of the Phase 1 traces (section 7.2)", "",
             "Recomputed on CPU from the stored graded traces by `scripts/analysis/dar_budget.py`; nothing was generated, cut or regraded. "
             "M1 = DeepSeek-R1-Distill-Qwen-1.5B, M2 = Qwen3-4B-Thinking-2507, M3 = DeepSeek-R1-Distill-Qwen-7B. "
             "FlatQuant is listed where a complete run exists: M1 on both benchmarks and M2 on the 200 round-1 MATH-500 questions "
             "(given as its own question set with all three methods on the same 200 questions).", "",
             "- Acc(B) = mean over the questions of [final graded answer correct and generated length <= B]. "
             "A correct number that appears before the budget does not count; no trace is cut or forced to answer.",
             "- Budget area = trapezoid integral of Acc(B) in percent over log2(B) across "
             + ", ".join(f"{b:,}" for b in BUDGETS) + ", divided by 4; in percentage points.",
             f"- Intervals: 95% percentile intervals, {RESAMPLES:,} paired bootstrap resamples of the questions, "
             f"`numpy.random.default_rng({BOOT_SEED})`, conditional on the one decoding per question.",
             "- Figures: `plots/dar_budget_curves_phase1.png`, `plots/dar_budget_diff_8k_24k.png`. "
             "Per-question M2 AIME table: `runs/dar/budget/m2_aime_16k.csv`. All numbers: `runs/dar/budget/phase1.json`.", "",
             "## Check against the Phase 1 report", ""]
    if check["match"]:
        lines.append(f"All {check['counts_compared']} within-budget counts ({check['sets']} question sets, every complete method, seven budgets) "
                     "are identical to the counts printed in `runs/phase1/tables.md` and stored in `runs/phase1/phase1.json`. "
                     "The count at 32,768 equals the number of finally correct answers in every run.")
    else:
        lines.append(f"MISMATCH with `runs/phase1/tables.md` / `runs/phase1/phase1.json` in {len(check['mismatches'])} rows: "
                     + json.dumps(check["mismatches"]))
    test = result["metric_test"]
    lines += ["", f"Metric test (`scripts/test_dar_budget.py`): M2 AIME-120 counts give a budget area of {test['bf16']:.2f} for BF16 and "
              f"{test['prismquant_c0']:.2f} for PrismQuant C0, difference {test['difference']:.2f}; the same values come out of the traces.", "",
              "## 1. Budget area and paired differences", "",
              "| group | questions | BF16 | PrismQuant C0 | C0 - BF16 | FlatQuant | FlatQuant - BF16 | C0 - FlatQuant |", "|---|---|---|---|---|---|---|---|"]
    for key in main + [k for k in groups if k not in main]:
        g = groups[key]
        m, d = g["methods"], g["differences"]
        flat = f"{m['flatquant']['budget_area']:.2f}" if "flatquant" in m else "-"
        cells = [interval(d[p]["budget_area"]) if p in d else "-" for p in ("prismquant_c0-bf16", "flatquant-bf16", "prismquant_c0-flatquant")]
        lines.append(f"| {name(sets[key])} | {g['n']} | {m['bf16']['budget_area']:.2f} | {m['prismquant_c0']['budget_area']:.2f} | {cells[0]} | "
                     f"{flat} | {cells[1]} | {cells[2]} |")
    lines += ["", "Accuracy within 16,384 and within 32,768 tokens (percent), with the paired differences in points.", "",
              "| group | BF16 16K | C0 16K | C0 - BF16, 16K | BF16 32K | C0 32K | C0 - BF16, 32K |", "|---|---|---|---|---|---|---|"]
    for key in main + [k for k in groups if k not in main]:
        g = groups[key]
        m, d = g["methods"], g["differences"]["prismquant_c0-bf16"]
        lines.append(f"| {name(sets[key])} | {m['bf16']['accuracy_16k']:.1f} | {m['prismquant_c0']['accuracy_16k']:.1f} | {interval(d['accuracy_16k'], 1)} | "
                     f"{m['bf16']['accuracy_32k']:.1f} | {m['prismquant_c0']['accuracy_32k']:.1f} | {interval(d['accuracy_32k'], 1)} |")
    rows = [(key, pair) for key in groups for pair in ("flatquant-bf16", "prismquant_c0-flatquant") if pair in groups[key]["differences"]]
    lines += ["", "FlatQuant pairs, paired differences in points.", "", "| group | pair | budget area | 16K accuracy | 32K accuracy |", "|---|---|---|---|---|"]
    for key, pair in rows:
        d = groups[key]["differences"][pair]
        first, second = pair.split("-")
        lines.append(f"| {name(sets[key])} | {METHODS[first]} - {METHODS[second]} | {interval(d['budget_area'])} | {interval(d['accuracy_16k'], 1)} | "
                     f"{interval(d['accuracy_32k'], 1)} |")

    lines += ["", "## 2. Curves, endings and cost per group", "",
              "Correct within each budget: count (percent). Natural end = the generation stopped by itself; at the limit = it reached "
              f"{LIMIT:,} generated tokens. Tokens per correct = all generated tokens of the run divided by the finally correct answers.", "",
              "| group | method | " + " | ".join(f"{b:,}" for b in BUDGETS) + " | budget area | natural end | at the limit | mean tokens | tokens per correct |",
              "|---|---|" + "---|" * (len(BUDGETS) + 5)]
    for key in groups:
        for method, s in groups[key]["methods"].items():
            cost = f"{s['tokens_per_correct']:,.0f}" if s["tokens_per_correct"] else "-"
            lines.append(f"| {name(sets[key])} | {METHODS[method]} | "
                         + " | ".join(f"{s['within'][str(b)]} ({s['accuracy_within'][str(b)]:.1f})" for b in BUDGETS)
                         + f" | {s['budget_area']:.2f} | {s['natural_end']} ({s['natural_end_share']:.1f}%) | {s['at_limit']} ({s['at_limit_share']:.1f}%) | "
                         f"{s['mean_tokens']:,.0f} | {cost} |")

    d = result["m2_aime_16k"]
    everything, both = d["all_questions"], d["by_final_outcome"]["both_final_correct"]
    one_a, one_b = d["by_final_outcome"]["only_bf16_final_correct"], d["by_final_outcome"]["only_c0_final_correct"]
    split = d["net_split"]
    lines += ["", "## 3. M2 AIME-120 at 16,384 tokens, question by question", "",
              "A question is \"within\" for a method when its final answer is correct and its generation has at most 16,384 tokens.", "",
              "| questions | n | both within | only BF16 within | only C0 within | neither | BF16 within | C0 within | net BF16 - C0 |", "|---|---|---|---|---|---|---|---|---|"]
    for label, e in (("all 120", everything), ("both finally correct at 32K", both), ("only BF16 finally correct", one_a),
                     ("only C0 finally correct", one_b), ("neither finally correct", d["by_final_outcome"]["neither_final_correct"])):
        lines.append(f"| {label} | {e['n']} | {e['both']} | {e['only_bf16']} | {e['only_c0']} | {e['neither']} | {e['bf16_within']} | {e['c0_within']} | "
                     f"{e['net_bf16_minus_c0']:+d} |")
    lines += ["", f"Net difference at 16K: {everything['bf16_within']} - {everything['c0_within']} = {split['net_bf16_minus_c0']:+d} questions. "
              f"Of these, {split['both_final_correct_different_length']:+d} come from the {both['n']} questions both methods finally answer correctly "
              f"but with different lengths ({both['only_bf16']} where only BF16 is within 16K against {both['only_c0']} where only C0 is), and "
              f"{split['only_one_final_correct']:+d} from the questions only one method finally answers correctly "
              f"({one_a['bf16_within']} of BF16's {one_a['n']} within 16K against {one_b['c0_within']} of C0's {one_b['n']}).",
              "", "## 4. C0 - BF16 between 8,192 and 24,576 tokens, in steps of 512", "",
              "Difference in Acc(B), points. Final = the difference at 32,768, the gap in final accuracy; most negative - final is the part of the "
              "deepest gap that is not a gap in final accuracy. Half-depth range: the budgets around the most negative point where the difference "
              "is at least half as negative; the last column counts all grid points (of 33) that deep. Figure: `plots/dar_budget_diff_8k_24k.png`.", "",
              "| group | at 8,192 | most negative (at B) | most positive (at B) | at 24,576 | final (32,768) | most negative - final | mean over the grid | "
              "half-depth range | grid points at half depth |", "|---|---|---|---|---|---|---|---|---|---|"]
    for key in main:
        f = groups[key]["fine_grid"]
        half = f"{f['half_depth_range'][0]:,} to {f['half_depth_range'][1]:,}" if "half_depth_range" in f else "-"
        lines.append(f"| {name(sets[key])} | {f['at_8192']:+.1f} | {f['most_negative']['difference']:+.1f} ({f['most_negative']['budget']:,}) | "
                     f"{f['most_positive']['difference']:+.1f} ({f['most_positive']['budget']:,}) | {f['at_24576']:+.1f} | {f['final_difference']:+.1f} | "
                     f"{f['most_negative_minus_final']:+.1f} | {f['mean_over_grid']:+.2f} | "
                     f"{half} | {f.get('grid_points_at_half_depth', '-')} |")
    f = groups["m2/AIME-120"]["fine_grid"]
    lines += ["", "M2 AIME-120 on the grid, every 2,048 tokens: difference in questions (points) [pointwise 95% interval].", "",
              "| B | " + " | ".join(f"{b:,}" for b in FINE[::4]) + " |", "|---|" + "---|" * len(FINE[::4]),
              "| C0 - BF16 | " + " | ".join(f"{f['count_difference'][k]:+d} ({f['difference'][k]:+.1f}) [{f['low'][k]:+.1f}, {f['high'][k]:+.1f}]"
                                           for k in range(0, len(FINE), 4)) + " |"]

    lines += ["", "## 5. Questions both methods answer correctly at 32K: length (conditional, descriptive)", "",
              "Conditional on the final outcome of both runs, so this describes the traces and is not an effect estimate; intervals resample "
              "within the subset. The traces store text only, without token ids, so the split at the first `</think>` is in **characters** "
              "(thinking = characters before the marker, answer = characters after it, end-of-turn marker removed); the total is in exact "
              "generated tokens. The token split in the last two columns is approximate: each trace's tokens allotted to the two segments in "
              "proportion to their characters.", "",
              "| group | both correct | mean tokens BF16 / C0 | C0 - BF16, tokens | C0 longer / BF16 longer | thinking, characters | answer, characters | "
              "thinking, tokens (approx.) | answer, tokens (approx.) |", "|---|---|---|---|---|---|---|---|---|"]
    for key in main:
        c = groups[key]["both_correct_32k"]
        e = c["difference"]
        lines.append(f"| {name(sets[key])} | {c['n']} | {c['mean_b']['tokens']:,.0f} / {c['mean_a']['tokens']:,.0f} | {whole(e['tokens'])} | "
                     f"{c['a_longer']} / {c['b_longer']} | {whole(e['think_characters'])} | {whole(e['answer_characters'])} | "
                     f"{whole(e['think_tokens_approx'])} | {whole(e['answer_tokens_approx'])} |")
    lines += ["", "Per method, all questions of the set: traces that contain `</think>`, and traces with a repeated tail. Repeated tail = the last "
              f"{TAIL:,} characters of the output (end-of-turn marker removed) contain some {PIECE}-character substring at {REPEATS} or more "
              "different start positions (overlaps allowed).", "",
              "| group | method | with `</think>` | repeated tail | repeated tail among traces at the limit | repeated tail among natural ends |",
              "|---|---|---|---|---|---|"]
    for key in groups:
        for method, s in groups[key]["methods"].items():
            lines.append(f"| {name(sets[key])} | {METHODS[method]} | {s['with_close_think']} ({s['with_close_think_share']:.1f}%) | "
                         f"{s['repeated_tail']} ({s['repeated_tail_share']:.1f}%) | {s['repeated_tail_at_limit']} of {s['at_limit']} | "
                         f"{s['repeated_tail_natural_end']} of {s['natural_end']} |")
    return lines + [""]


BLUE, ORANGE, AQUA, INK, MUTED = "#257de0", "#f47230", "#00b894", "#191919", "#666666"


def plots(result: dict, sets: dict) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 10, "text.color": INK, "axes.labelcolor": INK, "axes.edgecolor": MUTED, "xtick.color": MUTED,
                         "ytick.color": MUTED, "axes.spines.top": False, "axes.spines.right": False})
    groups = result["groups"]
    style = {"bf16": (BLUE, "o", "-"), "prismquant_c0": (ORANGE, "s", "-"), "flatquant": (AQUA, "^", "--")}
    ticks = [f"{b // 1024}K" for b in BUDGETS]
    figure, axes = plt.subplots(2, 3, figsize=(14, 8), sharey="row")
    for row, benchmark in enumerate(("MATH-500", "AIME-120")):
        for column, model in enumerate(("m1", "m2", "m3")):
            ax, key = axes[row, column], f"{model}/{benchmark}"
            curves = [(method, s, "") for method, s in groups[key]["methods"].items()]
            for extra, group in groups.items():      # a method complete only on a subset of this group's questions
                if extra.startswith(key + "/"):
                    curves += [(method, s, f", {sets[extra]['subset'].split()[-1]} round-1 questions")
                               for method, s in group["methods"].items() if method not in groups[key]["methods"]]
            for method, s, note in curves:
                color, marker, line = style[method]
                ax.plot(BUDGETS, [s["accuracy_within"][str(b)] for b in BUDGETS], color=color, marker=marker, linestyle=":" if note else line,
                        linewidth=2, markersize=7, markeredgecolor="white", markeredgewidth=1,
                        label=f"{METHODS[method]}{note}: area {s['budget_area']:.2f}")
            ax.set_xscale("log", base=2)
            ax.set_xticks(BUDGETS)
            ax.set_xticklabels(ticks)
            ax.minorticks_off()
            ax.grid(True, color="#e3e3e3", linewidth=0.8)
            ax.set_axisbelow(True)
            ax.set_title(f"{SHORT[model]} {benchmark}, {groups[key]['n']} questions\n{MODELS[model]}", fontsize=10.5, loc="left")
            ax.legend(loc="upper left" if benchmark == "AIME-120" else "lower right", frameon=False, fontsize=9.5)
            ax.tick_params(labelleft=True)
            if row == 1:
                ax.set_xlabel("Budget B, generated tokens (log2 scale)")
            if column == 0:
                ax.set_ylabel("Acc(B): correct and finished within B (%)")
        axes[row, 0].set_ylim(0, 100)
    figure.suptitle("Phase 1 traces: accuracy within a token budget. Budget area = normalized trapezoid area over log2(B), percentage points",
                    fontsize=12, x=0.01, ha="left")
    figure.tight_layout(rect=(0, 0, 1, 0.96))
    figure.savefig(EXP / "plots/dar_budget_curves_phase1.png", dpi=150)
    plt.close(figure)

    figure, ax = plt.subplots(figsize=(11, 6))
    color = {"m1": BLUE, "m2": ORANGE, "m3": AQUA}
    band = groups["m2/AIME-120"]["fine_grid"]
    ax.fill_between(FINE, band["low"], band["high"], color=ORANGE, alpha=0.13, linewidth=0, label="M2 AIME-120: pointwise 95% interval")
    ax.axhline(0, color=MUTED, linewidth=1)
    for model, benchmark, _ in MAIN:
        f = groups[f"{model}/{benchmark}"]["fine_grid"]
        aime = benchmark == "AIME-120"
        ax.plot(FINE, f["difference"], color=color[model], linestyle="-" if aime else "--", linewidth=2.2 if aime else 1.6,
                marker="o" if aime else "s", markersize=5 if aime else 4.5, markerfacecolor=color[model] if aime else "white",
                markeredgecolor=color[model], label=f"{SHORT[model]} {benchmark} ({f['n']} questions)")
    ax.set_xticks(list(range(8192, 24576 + 1, 2048)))
    ax.set_xticklabels([f"{b:,}" for b in range(8192, 24576 + 1, 2048)])
    ax.set_xlim(8192 - 256, 24576 + 256)
    ax.grid(True, color="#e3e3e3", linewidth=0.8)
    ax.set_axisbelow(True)
    ax.set_xlabel("Budget B, generated tokens (steps of 512)")
    ax.set_ylabel("Acc(B) difference, PrismQuant C0 - BF16 (percentage points)")
    ax.set_title("Phase 1 traces: PrismQuant C0 - BF16 in accuracy within budget, 8,192 to 24,576 tokens", loc="left", fontsize=12)
    ax.legend(frameon=False, fontsize=9.5, ncol=4, loc="upper center", bbox_to_anchor=(0.5, -0.11))
    figure.tight_layout()
    figure.savefig(EXP / "plots/dar_budget_diff_8k_24k.png", dpi=150)
    plt.close(figure)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    sets = load_sets()
    result = {"definitions": {"budgets": BUDGETS, "limit": LIMIT, "fine_grid": [FINE[0], FINE[-1], 512], "resamples": RESAMPLES, "seed": BOOT_SEED,
                              "accuracy": "mean over questions of [final graded answer correct and generated tokens <= B]",
                              "budget_area": "trapezoid integral of Acc(B) in percent over log2(B) across the budgets, divided by 4",
                              "segments": "characters before / after the first </think>, end-of-turn marker removed (no token ids in the traces)",
                              "repeated_tail": f"last {TAIL} characters contain a {PIECE}-character substring at {REPEATS} or more start positions"},
              "groups": {}}
    for key, group in sets.items():
        ids = group["ids"]
        a = {method: arrays(rows, ids) for method, rows in group["runs"].items()}
        f = {method: features(rows, ids) for method, rows in group["runs"].items()}
        entry = {"model": MODELS[group["model"]], "benchmark": group["benchmark"], "question_set": group["subset"], "n": len(ids),
                 "not_complete": group["progress"], "methods": {method: method_stats(a[method], f[method]) for method in a}, "differences": {}}
        for first, second in PAIRS:
            if first in a and second in a:
                entry["differences"][f"{first}-{second}"] = paired_differences(a[first], a[second])
        entry["fine_grid"] = fine_grid(a["prismquant_c0"], a["bf16"])
        entry["both_correct_32k"] = conditional_lengths(a["prismquant_c0"], a["bf16"], f["prismquant_c0"], f["bf16"])
        result["groups"][key] = entry
        if key == "m2/AIME-120":
            result["m2_aime_16k"], table = decomposition_16k(a["bf16"], a["prismquant_c0"], ids)
            with open(OUT / "m2_aime_16k.csv", "w", newline="") as handle:
                writer = csv.DictWriter(handle, fieldnames=list(table[0]))
                writer.writeheader()
                writer.writerows(table)
    m = result["groups"]["m2/AIME-120"]["methods"]
    result["metric_test"] = {"bf16": m["bf16"]["budget_area"], "prismquant_c0": m["prismquant_c0"]["budget_area"],
                             "difference": m["bf16"]["budget_area"] - m["prismquant_c0"]["budget_area"]}
    result["check_against_phase1"] = check_phase1(result, sets)
    assert all(math.isfinite(e["budget_area"]) for g in result["groups"].values() for e in g["methods"].values())
    (OUT / "phase1.json").write_text(json.dumps(result, indent=1))
    lines = markdown(result, sets)
    (OUT / "phase1.md").write_text("\n".join(lines))
    plots(result, sets)
    print("\n".join(lines))


if __name__ == "__main__":
    main()
