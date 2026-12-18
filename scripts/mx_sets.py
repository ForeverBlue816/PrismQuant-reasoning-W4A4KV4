#!/usr/bin/env python3
"""Question sets of the layer-9 direction experiment (task of 2026-12-18, section 4). CPU only; no model is run.

  calibration   the 32 development question ids of configs/v_rounding/freeze.json
  test          the first 32 eligible train-pool questions by pool index that were never used before
  continuation  the next 32 eligible ones (for the paired continuation, only if the gate is passed)

Never used = not in any group of the earlier rounds for either model (development / C1 and C2 calibration tokens,
P1(a), P1(b), held-out diagnostic, answer set, reserved confirmation, the capped pool of round 2), and its normalized
question text equal to no question of those groups, of MATH-500 or of AIME-120. Eligible = in addition the BF16 trace
of the pool (seed 0) has more than 1,024 output tokens and its first 1,024 tokens contain neither </think> nor \\boxed
(still thinking, no final answer yet). Correctness of any run is not looked at when the ids are chosen; the questions
skipped for the prefix rule are counted and listed. For the calibration ids the same prefix rule is checked and the
violations are listed (those questions are left out of the fit).

Prefix = prompt tokens + the first 1,024 output token ids as stored in the trace (no string is re-encoded).
Candidates: correct = the data set's answer. Wrong = the first prediction, in the fixed source order below, that the
grader (scripts/grade.py, math_equal) finds not equivalent and that has the format class of the correct answer; if
there is none the question waits for scripts/mx_wrong.py (BF16, at most two short samples, seeds 901 and 902).
Writes configs/mx_v/sets.json.
"""
from __future__ import annotations

import argparse
import gzip
import json
import re
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
PREFIX = 1024
SOURCES = ("runs/round2/pool/m1_bf16_long", "runs/e3/m1_c2_traces_from_c1", "runs/round2/pool/m2_bf16", "runs/e3/m1_pool_bf16")


def normalize(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "", text.lower())


def format_class(answer: str) -> str:
    """Coarse format of an answer string (after the grader's strip_string)."""
    text = answer.replace("\\dfrac", "\\frac").replace("\\tfrac", "\\frac").replace(" ", "")
    if re.fullmatch(r"-?\d+", text):
        return "integer"
    if re.fullmatch(r"-?\d*\.\d+", text):
        return "decimal"
    if re.fullmatch(r"-?\\frac\{\d+\}\{\d+\}|-?\d+/\d+", text):
        return "fraction"
    if re.search(r"[,;]|\\cup|\\infty", text) or re.fullmatch(r"[\(\[].*[\)\]]", text):
        return "tuple_or_interval"
    return "expression"


def occurs(answer: str, text: str) -> bool:
    """The (stripped) answer string occurs in the prefix text, spaces and \\dfrac ignored; a number must not be part
    of a longer number. A string match only: an answer may occur without being recognized as the answer."""
    squeeze = lambda s: re.sub(r"\s+", "", s.replace("\\dfrac", "\\frac").replace("\\tfrac", "\\frac"))      # noqa: E731
    needle = squeeze(answer)
    if not needle:
        return False
    return re.search(r"(?<![\d.])" + re.escape(needle) + r"(?!\.?\d)", squeeze(text)) is not None


def finalize(exp_root: Path, cli) -> None:
    """Merge the BF16 short samples (scripts/mx_wrong.py) into the candidate list: configs/mx_v/candidates.json."""
    import grade
    sets = json.loads((exp_root / cli.out).read_text())
    samples = json.loads((exp_root / cli.samples).read_text())["samples"]
    out = {"written": time.strftime("%F %T"), "command": " ".join(sys.argv), "template": json.loads((exp_root / cli.samples).read_text())["template"],
           "rule": sets["wrong_answer_rule"], "sets": {}}
    for name, spec in sets["sets"].items():
        rows = []
        for question in spec["questions"]:
            gold, wrong, tried = question["correct_stripped"], question["wrong"], []
            if wrong is None:
                for sample in samples.get(str(question["pool_idx"]), []):
                    try:
                        text = grade.strip_string(sample["text"]) if sample["closed"] else ""
                    except Exception:  # noqa: BLE001 - a sample the normalizer cannot read is not a candidate
                        text = ""
                    try:
                        same = bool(text) and bool(grade.math_equal(text, gold, timeout=True))
                    except Exception:  # noqa: BLE001
                        same = False
                    ok = sample["closed"] and text != "" and not same and format_class(text) == question["format"]
                    tried.append({"seed": sample["seed"], "raw": sample["text"], "stripped": text, "closed": sample["closed"],
                                  "equivalent": same, "format": format_class(text) if text else None, "accepted": bool(ok)})
                    if ok and wrong is None:
                        wrong = {"text": text, "source": f"bf16_short_sample_seed{sample['seed']}"}
            rows.append({"pool_idx": question["pool_idx"], "unique_id": question["unique_id"], "conforming": question["conforming"],
                         "correct": gold, "wrong": wrong["text"] if wrong else None, "wrong_source": wrong["source"] if wrong else None,
                         "format": question["format"], "correct_answer_in_prefix": question["correct_answer_in_prefix"], "samples": tried})
        usable = [row for row in rows if row["conforming"]]
        out["sets"][name] = {"questions": rows, "conforming": len(usable), "paired": sum(row["wrong"] is not None for row in usable),
                             "paired_from_earlier_runs": sum(bool(row["wrong_source"]) and row["wrong_source"].startswith("runs/") for row in usable),
                             "paired_from_bf16_samples": sum(bool(row["wrong_source"]) and row["wrong_source"].startswith("bf16") for row in usable),
                             "answer_in_prefix": sum(row["correct_answer_in_prefix"] for row in usable)}
        print(name, {key: value for key, value in out["sets"][name].items() if key != "questions"})
    (exp_root / cli.candidates).write_text(json.dumps(out, indent=1))


def grade_continuation(path: Path) -> None:
    """Grade the rows of scripts/mx_continue.py with the benchmark grader: <path stem>_graded.json."""
    import grade
    data = json.loads(path.read_text())
    out = []
    for row in data["rows"]:
        if row.get("boxed_from_text"):
            pred, correct = grade.grade_one(row["text"], row["gold"])
        elif row["answer"] is None:
            pred, correct = None, False
        else:
            pred, correct = grade.grade_one("\\boxed{" + row["answer"] + "}", row["gold"])
        out.append({key: row[key] for key in ("pool_idx", "method", "labels", "seed", "branch", "generated_tokens")} | {"pred": pred, "correct": bool(correct)})
    path.with_name(path.stem + "_graded.json").write_text(json.dumps(out, indent=1))
    print("graded", len(out), "rows; correct", sum(row["correct"] for row in out))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", default="configs/mx_v/sets.json")
    parser.add_argument("--finalize", action="store_true")
    parser.add_argument("--grade", help="continuation.json of scripts/mx_continue.py: grade every row")
    parser.add_argument("--samples", default="runs/mx_v/layer9/wrong_samples.json")
    parser.add_argument("--candidates", default="configs/mx_v/candidates.json")
    cli = parser.parse_args()
    exp_root = HERE.parent
    if cli.finalize:
        return finalize(exp_root, cli)
    if cli.grade:
        return grade_continuation(Path(cli.grade))
    import grade
    import rq_common as rq
    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(rq.snapshot_path(rq.MODELS["m1"]["id"]))
    freeze = json.loads((exp_root / "configs/v_rounding/freeze.json").read_text())
    pool = {int(row["idx"]): row for row in map(json.loads, open(exp_root / "data/calib_pool_seed0_512.jsonl"))}
    traces = {}
    for path in sorted((exp_root / "runs/e3/m1_pool_bf16").glob("traces*.jsonl")):
        for line in open(path):
            if line.strip():
                row = json.loads(line)
                traces[int(row["idx"])] = row
    assert set(traces) == set(pool) and all(traces[i]["unique_id"] == pool[i]["unique_id"] for i in pool)

    # --- every group used before -------------------------------------------------------------------------------
    groups = {f"v_rounding/{name}": [int(i) for i in spec["pool_idx"]] for name, spec in freeze["sets"].items()}
    for model in ("m1", "m2"):
        inputs = json.loads((exp_root / f"data/round2/{model}_inputs.json").read_text())
        groups[f"round2/{model}_p1a"] = [int(i) for i in inputs["p1a_pool_idx"]]
        groups[f"round2/{model}_p1b"] = [int(i) for i in inputs["p1b_targets"]]
    for name in ("m1_c1_tokens_n32_l8192", "m1_c2_tokens_n32_l8192"):
        groups[f"calibration/{name}"] = [int(i) for i in json.loads((exp_root / f"data/{name}.manifest.json").read_text())["problems"]]
    groups["round2/capped_pool"] = [int(json.loads(line)["idx"]) for line in open(exp_root / "data/round2_m1_pool_capped.jsonl")]
    round4 = json.loads((exp_root / "configs/round4/freeze.json").read_text())
    groups["round4/reserved"] = [int(i) for i in round4["reserved_confirmation"]["pool_idx"]]
    groups["round4/selection"] = [int(i) for i in round4["selection"]["primary"]["pool_idx"]]
    used = set().union(*groups.values())
    benchmark = {normalize(row["problem"]) for row in rq.load_math500()}
    benchmark |= {normalize(json.loads(line)["problem"]) for line in open(exp_root / "data/aime120.jsonl")}
    used_text = {normalize(pool[i]["problem"]) for i in used}
    by_text = {}
    for idx in sorted(pool):
        by_text.setdefault(normalize(pool[idx]["problem"]), []).append(idx)

    # --- predictions of earlier, independent runs (wrong-answer candidates) ------------------------------------
    predictions = {}
    for source in SOURCES:
        for line in gzip.open(exp_root / source / "graded_traces.jsonl.gz", "rt"):
            row = json.loads(line)
            if str(row.get("unique_id", "")).startswith("train/") and row.get("pred") not in (None, "", "None"):
                predictions.setdefault(row["unique_id"], []).append((source, row["pred"]))

    def prefix_check(idx: int) -> dict:
        trace = traces[idx]
        text = tokenizer.decode(trace["output_ids"][:PREFIX])
        reasons = []
        if trace["n_tokens"] <= PREFIX:
            reasons.append("trace has no more than 1,024 output tokens")
        if "</think>" in text:
            reasons.append("thinking ends inside the prefix")
        if "\\boxed" in text:
            reasons.append("a boxed answer inside the prefix")
        return {"conforming": not reasons, "reasons": reasons, "text": text}

    def entry(idx: int) -> dict:
        row, trace = pool[idx], traces[idx]
        check = prefix_check(idx)
        gold = grade.strip_string(row["answer"])
        kind = format_class(gold)
        appeared = occurs(gold, check["text"])
        wrong = None
        tried = []
        for source, pred in predictions.get(row["unique_id"], []):
            pred = grade.strip_string(pred)
            try:
                same = bool(grade.math_equal(pred, gold, timeout=True))
            except Exception:  # noqa: BLE001
                same = False
            ok = (not same) and format_class(pred) == kind and pred != ""
            tried.append({"source": source, "pred": pred, "equivalent": same, "format": format_class(pred)})
            if ok and wrong is None:
                wrong = {"text": pred, "source": source}
        return {"pool_idx": idx, "unique_id": row["unique_id"], "subject": row["subject"], "level": row["level"],
                "n_prompt_tokens": trace["n_prompt_tokens"], "bf16_trace_tokens": trace["n_tokens"], "prefix_tokens": PREFIX,
                "conforming": check["conforming"], "nonconforming_reasons": check["reasons"],
                "correct": row["answer"], "correct_stripped": gold, "format": kind, "correct_answer_in_prefix": bool(appeared),
                "wrong": wrong, "earlier_predictions": tried}

    calibration = [entry(idx) for idx in groups["v_rounding/development"]]
    fresh, skipped_prefix, skipped_text = [], [], []
    for idx in sorted(pool):
        if idx in used:
            continue
        text = normalize(pool[idx]["problem"])
        if text in benchmark or text in used_text or by_text[text][0] != idx:
            skipped_text.append(idx)
            continue
        check = prefix_check(idx)
        if not check["conforming"]:
            skipped_prefix.append({"pool_idx": idx, "reasons": check["reasons"]})
            continue
        fresh.append(idx)
    test, continuation = fresh[:32], fresh[32:64]
    skipped_before = lambda last: [row for row in skipped_prefix if row["pool_idx"] < last]      # noqa: E731
    out = {
        "written": time.strftime("%F %T"), "command": " ".join(sys.argv), "pool": "data/calib_pool_seed0_512.jsonl (512 MATH train problems, seed 0)",
        "traces": "runs/e3/m1_pool_bf16 (M1 BF16, seed 0, output_ids as generated)", "prefix_tokens": PREFIX,
        "prefix_rule": "more than 1,024 output tokens; no </think> and no \\boxed in the first 1,024",
        "wrong_answer_sources_in_order": list(SOURCES),
        "wrong_answer_rule": "first earlier prediction that math_equal finds not equivalent to the answer and that has its format class; "
                             "otherwise BF16 short samples with seeds 901, 902 (scripts/mx_wrong.py); otherwise none",
        "excluded_groups": {name: sorted(ids) for name, ids in groups.items()}, "excluded_pool_questions": len(used),
        "excluded_for_text": skipped_text, "benchmark_texts": len(benchmark),
        "available_after_exclusion": len(pool) - len(used) - len(skipped_text),
        "eligible": len(fresh),
        "sets": {
            "calibration": {"ids": [row["pool_idx"] for row in calibration], "questions": calibration,
                            "nonconforming": [row["pool_idx"] for row in calibration if not row["conforming"]]},
            "test": {"ids": test, "questions": [entry(idx) for idx in test],
                     "skipped_for_prefix_rule": skipped_before(test[-1]) if test else []},
            "continuation": {"ids": continuation, "questions": [entry(idx) for idx in continuation],
                             "skipped_for_prefix_rule": [row for row in skipped_before(continuation[-1]) if row["pool_idx"] > test[-1]] if continuation else []}}}
    (exp_root / cli.out).parent.mkdir(parents=True, exist_ok=True)
    (exp_root / cli.out).write_text(json.dumps(out, indent=1))
    for name, spec in out["sets"].items():
        questions = spec["questions"]
        usable = [row for row in questions if row["conforming"]]
        print(name, "ids", len(questions), "conforming", len(usable), "with earlier wrong answer", sum(row["wrong"] is not None for row in usable),
              "answer already in prefix", sum(row["correct_answer_in_prefix"] for row in usable),
              "skipped for prefix rule", len(spec.get("skipped_for_prefix_rule", [])), "ids", spec["ids"][:6], "...", spec["ids"][-1:])
    print("used", len(used), "text-excluded", len(skipped_text), "eligible", len(fresh))


if __name__ == "__main__":
    main()
