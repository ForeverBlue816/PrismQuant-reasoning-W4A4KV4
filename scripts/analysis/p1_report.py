#!/usr/bin/env python3
"""Generalization phase 1: one table per model and benchmark, from the graded traces (existing ones are reused).

Per run: accuracy, mean and median generated tokens, share at the generation limit, share without a boxed final
answer, accuracy by completion budget (a question counts if it is answered correctly within B generated tokens),
paired counts against BF16 and FlatQuant, and the calibration cost of each quantized checkpoint.
Writes runs/phase1/tables.md and runs/phase1/phase1.json. Runs that are not finished are listed with their progress.
"""
from __future__ import annotations

import glob
import gzip
import json
import statistics
from pathlib import Path

EXP = Path(__file__).resolve().parents[2]
BUDGETS = [2000, 4000, 8000, 12000, 16000, 24000, 32000]
MODELS = {"m1": "DeepSeek-R1-Distill-Qwen-1.5B", "m3": "DeepSeek-R1-Distill-Qwen-7B", "m2": "Qwen3-4B-Thinking-2507"}
METHODS = {"bf16": "BF16", "prismquant_c0": "PrismQuant C0", "flatquant": "FlatQuant"}
RUNS = {      # (model, benchmark) -> method -> run directories whose traces are merged
    ("m1", "MATH-500"): {m: [f"runs/e1/m1_{m}"] for m in METHODS},
    ("m1", "AIME-120"): {m: [f"runs/aime/m1_{m}"] for m in METHODS},
    ("m3", "MATH-500"): {m: [f"runs/phase1/m3_{m}_math500"] for m in METHODS},
    ("m3", "AIME-120"): {m: [f"runs/aime/m3_{m}"] for m in METHODS},
    ("m2", "MATH-500"): {m: [f"runs/e1/m2_{m}", f"runs/phase1/m2_{m}_math500_rest"] for m in METHODS},
    ("m2", "AIME-120"): {m: [f"runs/aime/m2_{m}"] for m in METHODS},
}
EXPECTED = {"MATH-500": 500, "AIME-120": 120}


def load(directories: list[str]) -> tuple[dict[int, dict], int]:
    """Graded rows of the finished directories, and the number of traces written so far in all of them."""
    rows, written = {}, 0
    for directory in directories:
        path = EXP / directory / "graded_traces.jsonl.gz"
        count = sum(sum(1 for line in open(p) if line.strip()) for p in glob.glob(str(EXP / directory / "traces*.jsonl")))
        summary = EXP / directory / "summary.json"
        if path.exists() and summary.exists() and json.loads(summary.read_text()).get("complete"):
            part = {row["idx"]: row for row in map(json.loads, gzip.open(path, "rt"))}
            rows.update(part)
            written += len(part)
        else:
            written += count
    return rows, written


def stats(rows: dict[int, dict]) -> dict:
    values = list(rows.values())
    tokens = [row["n_tokens"] for row in values]
    count = len(values)
    return {"n": count, "correct": sum(bool(row["correct"]) for row in values),
            "accuracy": 100 * sum(bool(row["correct"]) for row in values) / count,
            "mean_tokens": statistics.mean(tokens), "median_tokens": statistics.median(tokens),
            "at_limit": 100 * sum(bool(row["hit_max_new_tokens"]) for row in values) / count,
            "no_answer": 100 * sum(row["pred"] is None for row in values) / count,
            "budget": {b: 100 * sum(bool(row["correct"]) and row["n_tokens"] <= b for row in values) / count for b in BUDGETS},
            "tokens_per_correct": sum(tokens) / max(sum(bool(row["correct"]) for row in values), 1)}


def paired(a: dict[int, dict], b: dict[int, dict]) -> dict:
    ids = sorted(set(a) & set(b))
    ca, cb = [bool(a[i]["correct"]) for i in ids], [bool(b[i]["correct"]) for i in ids]
    return {"n": len(ids), "both": sum(x and y for x, y in zip(ca, cb)), "only_this": sum(x and not y for x, y in zip(ca, cb)),
            "only_other": sum(y and not x for x, y in zip(ca, cb)), "neither": sum(not x and not y for x, y in zip(ca, cb))}


def calibration() -> list[str]:
    lines = ["| model | method | calibration | GPU-hours (one GPU) | peak GPU memory, allocated / reserved (GiB) | GPU |", "|---|---|---|---|---|---|"]
    def memory(record):
        peak = record.get("peak_gpu_memory_gib")
        return f"{peak['allocated']:.1f} / {peak['reserved']:.1f}" if peak else "not recorded"
    for model, name in MODELS.items():
        for path, note in ((f"runs/quantize/{model}_prismquant_c0.json", "the evaluated checkpoint"),
                           (f"runs/phase1/calibration_cost/{model}_prismquant.json", "repeat, cost measurement only")):
            file = EXP / path
            if not file.exists():
                continue
            record = json.loads(file.read_text())
            if "seconds" in record:
                hours = record["seconds"] / 3600
            else:
                import time
                hours = (time.mktime(time.strptime(record["finished"], "%Y-%m-%d %H:%M:%S"))
                         - time.mktime(time.strptime(record["started"], "%Y-%m-%d %H:%M:%S"))) / 3600
            lines.append(f"| {name} | PrismQuant C0 | {note}: rotations + control + GPTQ, 128 x 2048 WikiText-2 tokens | {hours:.2f} | "
                         f"{memory(record)} | {record.get('gpu', '')} |")
        for path, note in ((f"../models/flatquant/{model}_w4a4kv4/calibration.json", "the evaluated checkpoint"),
                           (f"../models/flatquant/costprobe_{model}/calibration.json", "repeat, cost measurement only")):
            file = EXP / path
            if not file.exists():
                continue
            record = json.loads(file.read_text())
            minutes = record.get("calibration_minutes", record["minutes"])
            extra = "" if "calibration_minutes" in record else " (includes the perplexity check)"
            lines.append(f"| {name} | FlatQuant | {note}: 15 epochs, 128 x 2048 WikiText-2 tokens{extra} | {minutes / 60:.2f} | "
                         f"{memory(record)} | {record.get('gpu', '')} |")
    return lines


def main() -> None:
    out = EXP / "runs/phase1"
    out.mkdir(parents=True, exist_ok=True)
    result, lines = {}, []
    for (model, benchmark), methods in RUNS.items():
        expected = EXPECTED[benchmark]
        loaded = {method: load(directories) for method, directories in methods.items()}
        lines += [f"### {MODELS[model]}, {benchmark}", "",
                  "| method | questions | accuracy | mean tokens | median tokens | at the limit | no final answer | "
                  + " | ".join(f"acc. within {b // 1000}K" for b in BUDGETS) + " | vs BF16: both / only this / only BF16 / neither | "
                  "vs FlatQuant: both / only this / only FlatQuant / neither |", "|---|---|---|---|---|---|---|" + "---|" * (len(BUDGETS) + 2)]
        entry = {}
        for method, label in METHODS.items():
            rows, written = loaded[method]
            if len(rows) < expected:
                lines.append(f"| {label} | {written} of {expected} generated | not finished |" + " |" * (len(BUDGETS) + 6))
                entry[method] = {"finished": False, "written": written}
                continue
            s = stats(rows)
            cells = []
            for other in ("bf16", "flatquant"):
                other_rows = loaded[other][0]
                if other == method or len(other_rows) < expected:
                    cells.append("-")
                    continue
                c = paired(rows, other_rows)
                s[f"vs_{other}"] = c
                cells.append(f"{c['both']} / {c['only_this']} / {c['only_other']} / {c['neither']}")
            entry[method] = {"finished": True, **s}
            lines.append(f"| {label} | {s['n']} | **{s['accuracy']:.1f}** ({s['correct']}) | {s['mean_tokens']:,.0f} | {s['median_tokens']:,.0f} | "
                         f"{s['at_limit']:.1f}% | {s['no_answer']:.1f}% | " + " | ".join(f"{s['budget'][b]:.1f}" for b in BUDGETS)
                         + " | " + " | ".join(cells) + " |")
        lines.append("")
        result[f"{model}/{benchmark}"] = entry
    lines += ["### Calibration cost", ""] + calibration() + [""]
    (out / "tables.md").write_text("\n".join(lines) + "\n")
    (out / "phase1.json").write_text(json.dumps(result, indent=1))
    print("\n".join(lines))


if __name__ == "__main__":
    main()
