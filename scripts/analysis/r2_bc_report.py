"""Round 2, parts B and C: one table per injected/rescaled checkpoint on the 100-problem subset.

Columns: accuracy, hesitation words per 1,000 tokens (traces under 12,000 tokens, as in P0), length ratio against
plain BF16 on problems both solve (median of the per-problem ratio, and ratio of the token totals), % at max_new_tokens.
Writes runs/round2/bc_tables.md and runs/round2/bc.json.
"""
import gzip
import json
import re
import statistics
from pathlib import Path

EXP = Path(__file__).resolve().parents[2]
SUBSET = set(json.loads((EXP / "configs/m1_ablation_subset_seed0_100.json").read_text())["indices"])
PATTERN = re.compile(json.loads((EXP / "runs/round2/p0/p0.json").read_text())["hesitation_regex"], re.IGNORECASE)
BF16 = "e1/m1_bf16"
SOURCES = {     # key in run names -> (label, round-1 run of the quantized checkpoint, measurement directory)
    "c0": ("PrismQuant C0", "e1/m1_prismquant_c0", "m1_prismquant_c0"),
    "rtn": ("RTN weights", "ablation/m1_rtn_weights", "m1_prismquant_rtn"),
    "sym": ("symmetric activations", "ablation/m1_act_per_token", "m1_prismquant_sym"),
}
FACTORS = {
    "b5": "B5 mean error only (measured per-channel offset after each RMSNorm)",
    "b1": "B1 attention only (scores x rho_attn)", "b2": "B2 normalization only (RMSNorm output x rho)",
    "b3": "B3 output only (temperature 0.6 x tau)", "b4": "B4 noise only (orthogonal, measured variance)",
    "c1": "C1 attention only (1 / rho_attn, clipped to [1, 1.5])", "c2": "C2 normalization only (RMSNorm weight / rho)",
    "c3": "C3 attention + normalization", "c4": "C4 output only (temperature 0.6 / tau)",
    "c5": "C5 floor-corrected normalization",
}


def rows_of(directory: str) -> dict[int, dict]:
    path = EXP / "runs" / directory / "graded_traces.jsonl.gz"
    return {row["idx"]: row for row in map(json.loads, gzip.open(path, "rt")) if row["idx"] in SUBSET}


def stats(rows: dict[int, dict], base: dict[int, dict], limit: int = 32768) -> dict:
    short = [row for row in rows.values() if row["n_tokens"] < 12000]
    both = [idx for idx in rows if rows[idx]["correct"] and base[idx]["correct"]]
    ratios = [rows[idx]["n_tokens"] / base[idx]["n_tokens"] for idx in both]
    return {
        "n": len(rows), "correct": sum(bool(row["correct"]) for row in rows.values()),
        "hesitation": 1000 * sum(len(PATTERN.findall(row["output"])) for row in short) / sum(row["n_tokens"] for row in short),
        "both_solve": len(both), "length_ratio_median": statistics.median(ratios),
        "length_ratio_total": sum(rows[idx]["n_tokens"] for idx in both) / sum(base[idx]["n_tokens"] for idx in both),
        "median_tokens": statistics.median(row["n_tokens"] for row in rows.values()),
        "pct_at_limit": 100 * sum(row["n_tokens"] >= limit for row in rows.values()) / len(rows),
    }


def line(label: str, entry: dict, setting: str = "") -> str:
    return (f"| {label} | {setting} | **{entry['hesitation']:.1f}** | {entry['correct']} / {entry['n']} | "
            f"{entry['length_ratio_median']:.2f} | {entry['length_ratio_total']:.2f} | {entry['both_solve']} | "
            f"{entry['median_tokens']:,.0f} | {entry['pct_at_limit']:.0f}% |")


HEADER = ("| Run | setting | hesitation words per 1,000 tokens | correct | length ratio vs BF16 (median, both solve) | "
          "length ratio vs BF16 (token totals, both solve) | problems both solve | median tokens | at max_new_tokens |\n"
          "|---|---|---|---|---|---|---|---|---|")
SWAP = {"u": "U: quantized at uncertain steps, BF16 otherwise", "v": "V: BF16 at uncertain steps, quantized otherwise"}


def setting_of(source: str, factor: str) -> str:
    path = EXP / f"configs/round2/interventions/{SOURCES[source][2]}__{factor.upper()}.json"
    if not path.exists():
        return ""
    config = json.loads(path.read_text())
    if "temperature" in config:
        return f"temperature {config['temperature']:.4f}"
    if "norm_floor" in config:
        floors = config["norm_floor"]
        values = list(floors.values()) if isinstance(floors, dict) else floors
        gains = [value["gain"] for value in values if isinstance(value, dict) and "gain" in value]
        return f"mean gain {statistics.mean(gains):.3f}" if gains else ""
    return ""


def main():
    base = rows_of(BF16)
    report, text, parts = {}, [], {}
    for part, title in (("b", "B: one factor injected into BF16"), ("c", "C: closed-form rescaling of the quantized model")):
        for source, (label, quantized, _) in SOURCES.items():
            done = {}
            for factor in sorted(FACTORS):
                if factor[0] != part:
                    continue
                directory = f"round2/{part}/{source}_{factor}"
                summary = EXP / "runs" / directory / "summary.json"
                if summary.exists() and json.loads(summary.read_text()).get("complete"):
                    done[factor] = stats(rows_of(directory), base)
            if not done:
                continue
            reference = {"BF16": stats(base, base), label: stats(rows_of(quantized), base)}
            text += [f"**{title}; magnitudes measured on {label}**" if part == "b" else f"**{title}: {label}**", "", HEADER,
                     line("BF16 (round 1)", reference["BF16"]), line(f"{label} (round 1)", reference[label])]
            text += [line(FACTORS[factor], entry, setting_of(source, factor)) for factor, entry in done.items()] + [""]
            report[f"{part}_{source}"] = {**reference, **done}
        parts[part], text = text, []
    threshold = EXP / "configs/round2/swap_threshold_m1.json"
    for source, (label, quantized, _) in SOURCES.items():
        done = {}
        for mode in SWAP:
            directory = f"round2/swap/{source}_{mode}"
            summary = EXP / "runs" / directory / "summary.json"
            if summary.exists() and json.loads(summary.read_text()).get("complete"):
                rows = rows_of(directory)
                done[mode] = {**stats(rows, base), "uncertain_share": sum(row["n_uncertain_steps"] for row in rows.values())
                              / sum(row["n_tokens"] for row in rows.values())}
        if not done:
            continue
        value = json.loads(threshold.read_text())["threshold"]
        reference = {"BF16": stats(base, base), label: stats(rows_of(quantized), base)}
        text += [f"**Swap test: BF16 and {label} on the same prefix; uncertain = BF16 top probability below {value}**", "",
                 HEADER.replace("| setting |", "| share of uncertain steps |"),
                 line("BF16 (round 1)", reference["BF16"]), line(f"{label} (round 1)", reference[label])]
        text += [line(SWAP[mode], entry, f"{100 * entry['uncertain_share']:.1f}%") for mode, entry in done.items()] + [""]
        report[f"swap_{source}"] = {**reference, **done}
    parts["swap"] = text
    (EXP / "runs/round2/bc.json").write_text(json.dumps(report, indent=1))
    for part, lines in parts.items():
        if lines:
            (EXP / f"runs/round2/tables_{part}.md").write_text("\n".join(lines) + "\n")
            print("\n".join(lines))


if __name__ == "__main__":
    main()
