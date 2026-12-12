#!/usr/bin/env python3
"""Round 4 report, W3 context: cost per correct answer of W1a against C1, recomputed from the graded traces.

Tokens per correct = total generated tokens / number of correct answers. Relative change with a paired bootstrap
over questions (20,000 draws, both runs resampled with the same questions). Writes runs/round4/w3_context.{json,md}.
"""
import gzip
import json
import re
from pathlib import Path

import numpy as np

EXP = Path(__file__).resolve().parents[2]
SUBSET = set(json.loads((EXP / "configs/m1_ablation_subset_seed0_100.json").read_text())["indices"])
PATTERN = re.compile(json.loads((EXP / "runs/round2/p0/p0.json").read_text())["hesitation_regex"], re.IGNORECASE)
DRAWS, CUT = 20000, 12000


def load(directory: str) -> dict[int, dict]:
    return {row["idx"]: row for row in map(json.loads, gzip.open(EXP / "runs" / directory / "graded_traces.jsonl.gz", "rt"))}


def compare(a: dict, b: dict, keep=None) -> dict:
    ids = sorted(idx for idx in a if keep is None or keep(idx))
    assert ids == sorted(idx for idx in b if keep is None or keep(idx))
    ta, tb = (np.array([run[i]["n_tokens"] for i in ids], float) for run in (a, b))
    ca, cb = (np.array([bool(run[i]["correct"]) for i in ids], float) for run in (a, b))
    cost = lambda t, c: t.sum() / c.sum()                                    # noqa: E731
    rng = np.random.default_rng(0)
    draws = rng.integers(0, len(ids), size=(DRAWS, len(ids)))
    ratio = (ta[draws].sum(1) / ca[draws].sum(1)) / (tb[draws].sum(1) / cb[draws].sum(1)) - 1
    return {"n": len(ids), "correct": [int(ca.sum()), int(cb.sum())], "tokens_per_correct": [cost(ta, ca), cost(tb, cb)],
            "relative_change": cost(ta, ca) / cost(tb, cb) - 1, "interval": np.percentile(ratio, [2.5, 97.5]).tolist(),
            "token_difference": float(ta.sum() - tb.sum()),
            "difference_up_to_cut": float(np.minimum(ta, CUT).sum() - np.minimum(tb, CUT).sum()),
            "difference_past_cut": float(np.maximum(ta - CUT, 0).sum() - np.maximum(tb - CUT, 0).sum())}


def hundred(directory: str) -> dict:
    rows = [row for idx, row in load(directory).items() if idx in SUBSET]
    short = [row for row in rows if row["n_tokens"] < CUT]
    return {"n": len(rows), "correct": sum(bool(r["correct"]) for r in rows), "traces_under_12000": len(short),
            "hesitation_per_1000": 1000 * sum(len(PATTERN.findall(r["output"])) for r in short) / sum(r["n_tokens"] for r in short)}


def main() -> None:
    w1a, c1 = load("round3/w3/m1_prismquant_w1a_math500"), load("e3/m1_prismquant_c1")
    w1a_aime, c1_aime = load("round3/w3/m1_prismquant_w1a_aime120"), load("round3/w3/m1_prismquant_c1_aime120")
    result = {"MATH-500": compare(w1a, c1), "MATH excluding W2": compare(w1a, c1, lambda idx: idx not in SUBSET),
              "AIME-120": compare(w1a_aime, c1_aime)}
    w2, w3 = load("round3/w2/m1_prismquant_w1a"), {i: r for i, r in w1a.items() if i in SUBSET}
    same = {"w2": hundred("round3/w2/m1_prismquant_w1a"), "w3": hundred("round3/w3/m1_prismquant_w1a_math500"),
            "prompts_identical": all(w2[i]["prompt"] == w3[i]["prompt"] for i in w3),
            "correctness_changed": sum(bool(w2[i]["correct"]) != bool(w3[i]["correct"]) for i in w3),
            "outputs_identical": sum(w2[i]["output"] == w3[i]["output"] for i in w3)}
    (EXP / "runs/round4").mkdir(parents=True, exist_ok=True)
    (EXP / "runs/round4/w3_context.json").write_text(json.dumps({"splits": result, "same_100": same}, indent=1))
    lines = ["| Split | questions | W1a / C1 correct | W1a / C1 tokens per correct | relative change [95% interval] |", "|---|---|---|---|---|"]
    for name, row in result.items():
        lines.append(f"| {name} | {row['n']} | {row['correct'][0]} / {row['correct'][1]} | "
                     f"{row['tokens_per_correct'][0]:,.0f} / {row['tokens_per_correct'][1]:,.0f} | "
                     f"{100 * row['relative_change']:+.1f}% [{100 * row['interval'][0]:+.1f}%, {100 * row['interval'][1]:+.1f}%] |")
    m = result["MATH-500"]
    lines += ["", f"MATH-500, W1a minus C1: {m['token_difference']:+,.0f} tokens in total; "
              f"{m['difference_past_cut']:+,.0f} of them ({100 * m['difference_past_cut'] / m['token_difference']:.1f}%) in the part of each "
              f"trace past 12,000 tokens (L = min(L, 12,000) + max(L - 12,000, 0)), {m['difference_up_to_cut']:+,.0f} in the part up to it.",
              "", f"Same 100 questions under W1a: W2 run {same['w2']['correct']} correct, {same['w2']['hesitation_per_1000']:.2f} markers per 1,000 tokens "
              f"({same['w2']['traces_under_12000']} traces under 12,000 tokens); W3 run {same['w3']['correct']} correct, "
              f"{same['w3']['hesitation_per_1000']:.2f} ({same['w3']['traces_under_12000']} traces). Prompt strings identical: "
              f"{same['prompts_identical']}; correctness differs on {same['correctness_changed']} questions; "
              f"{same['outputs_identical']} of 100 outputs are identical."]
    (EXP / "runs/round4/w3_context.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
