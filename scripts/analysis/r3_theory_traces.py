#!/usr/bin/env python3
"""Round 3, theory checks on existing traces (CPU only, one run in memory at a time).

T3  Paragraph-level absorbing chain. Every trace is split into paragraphs at blank lines; a paragraph is
    "H" (hesitation) when it begins with a hesitation word, otherwise "P" (progress). Transition counts
    between consecutive paragraphs give Q (2x2, order [H, P]); a trace that stops by itself is absorbed
    from its last paragraph, a trace that hit max_new_tokens is censored there. N = (I - Q)^-1.
T4  Quantiles of the trace length in tokens and their ratios to BF16.

The BF16 reference of a run is always restricted to the problem indices of that run.
Runs: RUNS of p0_traces.py plus every complete run in runs/round2/{b,c,swap}/* found at run time.

    python scripts/analysis/r3_theory_traces.py [--out runs/round3/theory]
"""
from __future__ import annotations

import os

for _name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_name, "1")

import argparse  # noqa: E402
import ast  # noqa: E402
import gzip  # noqa: E402
import json  # noqa: E402
import math  # noqa: E402
import re  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402

EXP = Path(__file__).resolve().parents[2]
P0_SOURCE = EXP / "scripts" / "analysis" / "p0_traces.py"
ROUND2_GLOBS = ("round2/b/*", "round2/c/*", "round2/swap/*")
ROUND2_MODEL, ROUND2_REFERENCE = "m1", "e1/m1_bf16"
STATES = ("H", "P")
QUANTILES = (50, 75, 90, 95)

PARAGRAPH_SPLIT = re.compile(r"\n\s*\n")
LEADING_THINK = re.compile(r"\A\s*<think>")
SPECIAL_TOKEN = re.compile(r"<｜[^<>\n]*?｜>|<\|[^<>\n]*?\|>")
LEADING_NON_WORD = re.compile(r"\A[\W_]+")

GROUPS = ["M1 MATH-500", "M1 AIME-120", "M1 ablations (100 problems)", "M2", "Round-2 runs (M1 MATH-500, 100 problems)"]


def p0_definitions() -> tuple[dict, re.Pattern]:
    """RUNS and HESITATION of p0_traces.py, read from its source (importing it would load torch)."""
    runs = pattern = None
    for node in ast.parse(P0_SOURCE.read_text()).body:
        if not isinstance(node, ast.Assign) or len(node.targets) != 1 or not isinstance(node.targets[0], ast.Name):
            continue
        if node.targets[0].id == "RUNS":
            runs = ast.literal_eval(node.value)
        elif node.targets[0].id == "HESITATION":
            pattern = ast.literal_eval(node.value.args[0])
    if runs is None or pattern is None:
        raise SystemExit("RUNS or HESITATION not found in scripts/analysis/p0_traces.py")
    stored = EXP / "runs" / "round2" / "p0" / "p0.json"
    if stored.exists() and json.loads(stored.read_text()).get("hesitation_regex") != pattern:
        print("warning: hesitation regex of p0_traces.py differs from runs/round2/p0/p0.json", flush=True)
    return runs, re.compile(pattern, re.IGNORECASE)


def group_of(name: str) -> str:
    if name.startswith("round2/"):
        return GROUPS[4]
    if name.startswith("M1 ablation"):
        return GROUPS[2]
    if name.startswith("M1 MATH-500"):
        return GROUPS[0]
    if name.startswith("M1 AIME"):
        return GROUPS[1]
    if name.startswith("M2"):
        return GROUPS[3]
    return "Other"


def discover_runs(base: dict) -> tuple[dict, list[str]]:
    """name -> (directory, model, BF16 directory); round-2 runs need summary.json with complete = true."""
    runs = {name: tuple(value) for name, value in base.items()}
    skipped = []
    for pattern in ROUND2_GLOBS:
        for path in sorted((EXP / "runs").glob(pattern)):
            if not path.is_dir():
                continue
            name = path.relative_to(EXP / "runs").as_posix()
            try:
                complete = json.loads((path / "summary.json").read_text()).get("complete") is True
            except (OSError, ValueError):
                complete = False
            if complete and (path / "graded_traces.jsonl.gz").exists():
                runs[name] = (name, ROUND2_MODEL, ROUND2_REFERENCE)
            else:
                skipped.append(name)
    return runs, skipped


def paragraph_states(output: str, hesitation: re.Pattern) -> str:
    """One letter per paragraph of a trace: H when the paragraph begins with a hesitation word, else P."""
    text = LEADING_THINK.sub("", output, count=1)
    text = SPECIAL_TOKEN.sub("", text).replace("</think>", "")
    states = []
    for piece in PARAGRAPH_SPLIT.split(text):
        piece = piece.strip()
        if piece:
            states.append("H" if hesitation.match(LEADING_NON_WORD.sub("", piece)) else "P")
    return "".join(states)


def load_compact(directory: str, hesitation: re.Pattern) -> dict[int, tuple[str, bool, int]]:
    """idx -> (paragraph states, hit_max_new_tokens, n_tokens); the text is dropped line by line."""
    rows = {}
    with gzip.open(EXP / "runs" / directory / "graded_traces.jsonl.gz", "rt", encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                row = json.loads(line)
                rows[row["idx"]] = (paragraph_states(row["output"], hesitation), bool(row["hit_max_new_tokens"]),
                                    int(row["n_tokens"]))
    return rows


def chain(rows: dict[int, tuple[str, bool, int]]) -> dict:
    """T3 statistics of a set of traces. All matrices are in the order [H, P]."""
    transitions = np.zeros((2, 2))
    absorptions = np.zeros(2)
    first = np.zeros(2)
    lengths, h_counts, censored = [], [], []
    for states, hit_max, _ in rows.values():
        code = [STATES.index(state) for state in states]
        lengths.append(len(code))
        h_counts.append(states.count("H"))
        censored.append(hit_max)
        if not code:
            continue
        first[code[0]] += 1
        for source, target in zip(code, code[1:]):
            transitions[source, target] += 1
        if not hit_max:
            absorptions[code[-1]] += 1
    lengths, h_counts, censored = np.array(lengths), np.array(h_counts), np.array(censored, dtype=bool)
    outgoing = transitions.sum(axis=1) + absorptions
    empty_rows = [STATES[i] for i in range(2) if outgoing[i] == 0]
    with np.errstate(invalid="ignore", divide="ignore"):
        q = transitions / outgoing[:, None]
        a = absorptions / outgoing
    pi0 = first / first.sum() if first.sum() else np.full(2, np.nan)
    result = {
        "n_traces": int(len(lengths)), "n_censored": int(censored.sum()), "n_empty_traces": int((lengths == 0).sum()),
        "n_paragraphs": int(lengths.sum()), "n_h_paragraphs": int(h_counts.sum()),
        "h_share": float(h_counts.sum() / lengths.sum()) if lengths.sum() else math.nan,
        "transition_counts": transitions.tolist(), "absorption_counts": absorptions.tolist(),
        "first_paragraph_counts": first.tolist(), "outgoing_events": outgoing.tolist(),
        "rows_without_events": empty_rows,
        "pi0": pi0.tolist(), "Q": q.tolist(), "a": a.tolist(),
        "observed_mean_paragraphs_all": float(lengths.mean()) if len(lengths) else math.nan,
        "observed_mean_paragraphs_uncensored": float(lengths[~censored].mean()) if (~censored).any() else math.nan,
        "observed_mean_paragraphs_censored": float(lengths[censored].mean()) if censored.any() else math.nan,
        "observed_mean_h_paragraphs_all": float(h_counts.mean()) if len(lengths) else math.nan,
        "observed_mean_h_paragraphs_uncensored": float(h_counts[~censored].mean()) if (~censored).any() else math.nan,
        "spectral_radius": math.nan, "N": None, "predicted_paragraphs": math.nan, "predicted_h_paragraphs": math.nan,
        "predicted_p_paragraphs": math.nan, "expected_remaining_paragraphs_from": None,
    }
    if not empty_rows:
        radius = float(np.abs(np.linalg.eigvals(q)).max())
        result["spectral_radius"] = radius
        if radius < 1 - 1e-12:
            n = np.linalg.inv(np.eye(2) - q)
            visits = pi0 @ n
            result.update({"N": n.tolist(), "predicted_paragraphs": float(visits.sum()),
                           "predicted_h_paragraphs": float(visits[0]), "predicted_p_paragraphs": float(visits[1]),
                           "expected_remaining_paragraphs_from": (n @ np.ones(2)).tolist()})
    return result


def compare(run: dict, reference: dict) -> dict:
    """Identity N_q - N = N_q (Q_q - Q) N and the split of the change of the predicted paragraph count."""
    if run["N"] is None or reference["N"] is None:
        return {"identity_max_abs_residual": math.nan}
    n_q, n, q_q, q = (np.array(x) for x in (run["N"], reference["N"], run["Q"], reference["Q"]))
    pi_q, pi = np.array(run["pi0"]), np.array(reference["pi0"])
    ones = np.ones(2)
    delta = q_q - q
    residual = (n_q - n) - n_q @ delta @ n
    visits_q, remaining = pi @ n_q, n @ ones           # pi0 N_q (row), N 1 (column)
    by_entry = visits_q[:, None] * delta * remaining[None, :]
    total = float(pi_q @ n_q @ ones - pi @ n @ ones)
    initial = float((pi_q - pi) @ n_q @ ones)
    transition = float(pi @ (n_q - n) @ ones)
    return {
        "identity_max_abs_residual": float(np.abs(residual).max()),
        "delta_Q": delta.tolist(), "delta_N": (n_q - n).tolist(),
        "predicted_paragraphs_run": float(pi_q @ n_q @ ones), "predicted_paragraphs_reference": float(pi @ n @ ones),
        "predicted_change": total,
        "predicted_change_from_pi0": initial,           # (pi0_q - pi0) N_q 1
        "predicted_change_from_Q": transition,          # pi0 (N_q - N) 1 = pi0 N_q (Q_q - Q) N 1
        "predicted_change_from_Q_by_entry": by_entry.tolist(),   # [i][j] = (pi0 N_q)_i dQ_ij (N 1)_j
        "predicted_change_from_Q_by_row": by_entry.sum(axis=1).tolist(),
        "decomposition_residual": float(total - initial - by_entry.sum()),
    }


def length_quantiles(rows: dict[int, tuple[str, bool, int]]) -> dict:
    tokens = np.array([row[2] for row in rows.values()], dtype=float)
    result = {f"q{q}": float(np.percentile(tokens, q)) for q in QUANTILES}
    result["mean"] = float(tokens.mean())
    return result


def clean(value):
    """NaN and infinity are not JSON: store null."""
    if isinstance(value, dict):
        return {key: clean(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [clean(item) for item in value]
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def fmt(value, digits: int) -> str:
    return "n/a" if value is None or (isinstance(value, float) and not math.isfinite(value)) else f"{value:,.{digits}f}"


def t3_cells(label: str, stats: dict, residual) -> list[str]:
    q, a = stats["Q"], stats["a"]
    n = stats["N"] or [[None, None], [None, None]]
    if residual is None:
        shown = ""
    elif isinstance(residual, float) and math.isfinite(residual):
        shown = f"{residual:.1e}"
    else:
        shown = "n/a"
    return [label, f"{stats['n_traces']:,}", f"{stats['n_censored']:,}", f"{stats['n_paragraphs']:,}",
            fmt(stats["h_share"], 3), fmt(q[0][0], 3), fmt(q[0][1], 3), fmt(q[1][0], 3), fmt(q[1][1], 3),
            fmt(a[0], 4), fmt(a[1], 4), fmt(stats["spectral_radius"], 4),   # 3 decimals would show 0.000 and 1.000
            fmt(n[0][0], 1), fmt(n[0][1], 1), fmt(n[1][0], 1), fmt(n[1][1], 1),
            fmt(stats["predicted_paragraphs"], 1), fmt(stats["observed_mean_paragraphs_all"], 1),
            fmt(stats["observed_mean_paragraphs_uncensored"], 1), shown]


def write_tables(report: dict, path: Path) -> None:
    t3_head = ["Run", "traces", "censored", "paragraphs", "H share", "Q_HH", "Q_HP", "Q_PH", "Q_PP", "a_H", "a_P",
               "spectral radius", "N_HH", "N_HP", "N_PH", "N_PP", "predicted paragraphs (pi0 N 1)",
               "observed mean paragraphs (all)", "observed mean paragraphs (uncensored)", "identity residual"]
    t4_head = ["Run", "q50", "q75", "q90", "q95", "q50 / BF16", "q75 / BF16", "q90 / BF16", "q95 / BF16"]
    t3 = ["| " + " | ".join(t3_head) + " |", "|" + "---|" * len(t3_head)]
    t4 = ["| " + " | ".join(t4_head) + " |", "|" + "---|" * len(t4_head)]
    groups = GROUPS + sorted({run["group"] for run in report["runs"].values()} - set(GROUPS))
    for group in groups:
        members = [(name, run) for name, run in report["runs"].items() if run["group"] == group]
        if not members:
            continue
        t3.append("| " + " | ".join([f"**{group}**"] + [""] * (len(t3_head) - 1)) + " |")
        t4.append("| " + " | ".join([f"**{group}**"] + [""] * (len(t4_head) - 1)) + " |")
        own = {run["directory"] for _, run in members if run["is_reference"]}
        shown = set()
        for name, run in members:
            # a BF16 reference restricted to a subset of problems gets its own row, once per subset
            key = (run["reference_directory"], run["reference_idx_key"])
            if not run["is_reference"] and key not in shown and not (
                    run["reference_directory"] in own and run["reference_is_full_run"]):
                shown.add(key)
                label = f"BF16 on the same {run['reference']['t3']['n_traces']} problems ({run['reference_directory']})"
                t3.append("| " + " | ".join(t3_cells(label, run["reference"]["t3"], None)) + " |")
                t4.append("| " + " | ".join([label] + [fmt(run["reference"]["t4"][f"q{q}"], 1) for q in QUANTILES]
                                            + ["1.00"] * len(QUANTILES)) + " |")
            residual = None if run["is_reference"] else run["t3_vs_reference"]["identity_max_abs_residual"]
            t3.append("| " + " | ".join(t3_cells(name, run["t3"], residual)) + " |")
            t4.append("| " + " | ".join([name] + [fmt(run["t4"][f"q{q}"], 1) for q in QUANTILES]
                                        + [fmt(run["t4"]["ratio_to_reference"][f"q{q}"], 2) for q in QUANTILES]) + " |")
    lines = [
        "**T3: paragraph-level chain**", "",
        "Paragraphs are the pieces of a trace between blank lines. H = the paragraph begins with a hesitation word, "
        "P = any other paragraph. Q is the transition matrix between consecutive paragraphs (order [H, P]), "
        "a = 1 - row sum of Q is the probability that the trace ends after the paragraph, N = (I - Q)^-1. "
        "A trace that hit max_new_tokens is censored: its last paragraph has no outgoing event. "
        "Lengths are paragraphs per trace. The identity residual is max |N_q - N - N_q (Q_q - Q) N| against BF16 "
        "on the same problems.", "",
        *t3, "",
        "**T4: trace length quantiles (generated tokens)**", "",
        "Ratios are to BF16 on the same problems.", "",
        *t4, "",
    ]
    path.write_text("\n".join(lines), encoding="utf-8")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", default=str(EXP / "runs" / "round3" / "theory"))
    args = parser.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    base, hesitation = p0_definitions()
    runs, skipped = discover_runs(base)
    for name in skipped:
        print(f"skip {name}: no complete summary.json", flush=True)

    references: dict[str, dict] = {}      # compact rows of the BF16 runs (letters and integers only)
    report = {
        "definitions": {
            "hesitation_regex": hesitation.pattern, "hesitation_flags": "IGNORECASE",
            "paragraph_split_regex": PARAGRAPH_SPLIT.pattern,
            "removed_before_split": [LEADING_THINK.pattern, SPECIAL_TOKEN.pattern, "</think>"],
            "leading_characters_stripped_before_match": LEADING_NON_WORD.pattern,
            "states": list(STATES), "matrix_order": "[H, P]; Q[i][j] = P(next = j | current = i)",
            "censoring": "a trace with hit_max_new_tokens contributes no outgoing event from its last paragraph",
            "quantiles": "numpy.percentile, linear interpolation",
            "reference": "the BF16 run restricted to the problem indices of the run",
        },
        "skipped_incomplete": skipped, "runs": {},
    }
    for name, (directory, model, reference_directory) in runs.items():
        if not (EXP / "runs" / directory / "graded_traces.jsonl.gz").exists():
            print(f"skip {name}: no graded_traces.jsonl.gz", flush=True)
            report["skipped_incomplete"].append(directory)
            continue
        if reference_directory not in references:
            references[reference_directory] = load_compact(reference_directory, hesitation)
        full_reference = references[reference_directory]
        is_reference = directory == reference_directory
        rows = full_reference if is_reference else load_compact(directory, hesitation)
        missing = sorted(set(rows) - set(full_reference))
        restricted = {idx: full_reference[idx] for idx in rows if idx in full_reference}
        t3, t4 = chain(rows), length_quantiles(rows)
        ref_t3, ref_t4 = (t3, t4) if is_reference else (chain(restricted), length_quantiles(restricted))
        t4["ratio_to_reference"] = {key: (value / ref_t4[key] if ref_t4[key] else math.nan)
                                    for key, value in t4.items() if key != "ratio_to_reference"}
        entry = {
            "directory": directory, "model": model, "group": group_of(name), "is_reference": is_reference,
            "reference_directory": reference_directory, "reference_is_full_run": len(restricted) == len(full_reference),
            "reference_idx_key": f"{len(restricted)}:{min(restricted)}-{max(restricted)}:{sum(restricted)}",
            "n_idx_missing_in_reference": len(missing), "t3": t3, "t4": t4,
        }
        if not is_reference:
            entry["reference"] = {"t3": ref_t3, "t4": ref_t4}
            entry["t3_vs_reference"] = compare(t3, ref_t3)
        report["runs"][name] = entry
        if missing:
            print(f"warning: {name}: {len(missing)} problems are not in {reference_directory}", flush=True)
        if t3["rows_without_events"]:
            print(f"warning: {name}: no outgoing events from {t3['rows_without_events']}", flush=True)
        print(f"{name}: traces {t3['n_traces']} censored {t3['n_censored']} paragraphs {t3['n_paragraphs']} "
              f"H share {fmt(t3['h_share'], 3)} radius {fmt(t3['spectral_radius'], 4)} "
              f"predicted {fmt(t3['predicted_paragraphs'], 1)} observed {fmt(t3['observed_mean_paragraphs_all'], 1)} "
              f"q50 {fmt(t4['q50'], 1)} ratio {fmt(t4['ratio_to_reference']['q50'], 2)}", flush=True)
        del rows

    (out / "t3_t4.json").write_text(json.dumps(clean(report), indent=1, allow_nan=False), encoding="utf-8")
    write_tables(clean(report), out / "t3_t4_tables.md")
    print(f"wrote {(out / 't3_t4.json').relative_to(EXP) if out.is_relative_to(EXP) else 't3_t4.json'} and t3_t4_tables.md")


if __name__ == "__main__":
    main()
