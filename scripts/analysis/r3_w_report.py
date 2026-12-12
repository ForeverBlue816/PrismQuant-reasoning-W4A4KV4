"""Round 3, W1-W3 tables.

  runs/round3/w1_tables.md   what each weighted calibration did (from the quantization records)
  runs/round3/w2_tables.md   W2(a) teacher forcing against C1 (runs/round3/theory/t1_w0c.json) and
                             W2(b) generation on the 100-problem subset
  runs/round3/w3_tables.md   W3 full MATH-500 and AIME-120 with paired counts against C1 and BF16
"""
import gzip
import json
import sys
from pathlib import Path

EXP = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(__file__).resolve().parent))
import r2_bc_report as bc  # noqa: E402

TAGS = {"c1": "C1 (unweighted)", "w1a": "W1a (lambda 0.5)", "w1b": "W1b (lambda 0.9)", "w1c": "W1c (lambda 0.9, GPTQ only)"}
GEN = {"c1": "e3/m1_prismquant_c1", "w1a": "round3/w2/m1_prismquant_w1a", "w1b": "round3/w2/m1_prismquant_w1b",
       "w1c": "round3/w2/m1_prismquant_w1c"}


def complete(directory: str) -> bool:
    summary = EXP / "runs" / directory / "summary.json"
    return summary.exists() and json.loads(summary.read_text()).get("complete")


def w1() -> None:
    text = ["| Checkpoint | lambda | weighted statistics | v_t: min / max | share of the weight on the top 15% of positions | "
            "rotation-only control (rotated, unquantized model against the reference) | weighted calls: R1 sketch / R2 / R1 energy / R4 sketch / R4 energy / GPTQ Hessian |",
            "|---|---|---|---|---|---|---|"]
    found = False
    for tag in ("w1a", "w1b", "w1c"):
        path = EXP / f"runs/quantize/m1_prismquant_{tag}.json"
        if not path.exists():
            continue
        found = True
        record = json.loads(path.read_text())
        w = record["token_weighting"]
        calls = w["weighted_statistics_calls"]
        control = record["rotation_only_control"][0] if record.get("rotation_only_control") else {}
        ppl = (f"{'passed' if str(control.get('passed')) == 'True' else 'FAILED'}, max logit difference "
               f"{float(control.get('max_abs_logit_difference', 'nan')):.1e}")
        text.append(f"| {TAGS[tag]} | {w['lambda']} | {'rotations and GPTQ Hessian' if w['scope'] == 'both' else 'GPTQ Hessian only'} | "
                    f"{w['v_min']:.3f} / {w['v_max']:.3f} | {100 * w['weight_share_top_15pct']:.1f}% | {ppl} | "
                    + " / ".join(str(calls[k]) for k in ("r1_sketch", "r2_v_moment", "r1_energy", "r4_sketch", "r4_energy", "gptq_hessian")) + " |")
    if found:
        (EXP / "runs/round3/w1_tables.md").write_text("\n".join(text) + "\n")


def w2(tags_labels=None, gen=None, target="w2_tables.md", title="W2") -> None:
    global TAGS, GEN
    saved = TAGS, GEN
    if tags_labels:
        TAGS, GEN = tags_labels, gen
    try:
        _w2(target, title)
    finally:
        TAGS, GEN = saved


def _w2(target: str, title: str) -> None:
    text = []
    theory = EXP / "runs/round3/theory/t1_w0c.json"
    data = json.loads(theory.read_text()) if theory.exists() else {}
    tags = [tag for tag in TAGS if f"m1_prismquant_{tag}" in data]
    if len(tags) > 1:
        text += [f"**{title}(a): teacher forcing on the 32 long BF16 traces (500,515 positions)**", "",
                 "| Checkpoint | mean KL | KL where BF16 gives its token >0.99 | 0.9-0.99 | 0.5-0.9 | <0.5 | top-1 disagreement at <0.5 | all positions | "
                 "P_quant(H) - P_BF16(H) at <0.5 | all positions | variance of the logit difference (top-200), mean |", "|---|" + "---|" * 10]
        for tag in tags:
            groups = {g["group"]: g for g in data[f"m1_prismquant_{tag}"]["groups"]}
            text.append(f"| {TAGS[tag]} | {groups['all']['mean_kl']:.4f} | " + " | ".join(f"{groups[g]['mean_kl']:.4f}" for g in (">0.99", "0.9-0.99", "0.5-0.9", "<0.5"))
                        + f" | {100 * groups['<0.5']['top1_disagreement']:.1f}% | {100 * groups['all']['top1_disagreement']:.1f}% | "
                        f"{groups['<0.5']['mean_hesitation_shift']:+.5f} | {groups['all']['mean_hesitation_shift']:+.5f} | {groups['all']['mean_var200']:.3f} |")
        text.append("")
    done = [tag for tag in TAGS if complete(GEN[tag])]
    if len(done) > 1:
        base = bc.rows_of(bc.BF16)
        text += [f"**{title}(b): generation on the 100-problem subset**", "", bc.HEADER.replace("| setting |", "| |"),
                 bc.line("BF16 (round 1)", bc.stats(base, base))]
        text += [bc.line(TAGS[tag] + (" (round 1)" if GEN[tag].startswith(("e3/", "ablation/")) else ""), bc.stats(bc.rows_of(GEN[tag]), base)) for tag in done]
        text.append("")
    if text:
        (EXP / "runs/round3" / target).write_text("\n".join(text) + "\n")


def graded(directory: str) -> dict:
    return {row["idx"]: row for row in map(json.loads, gzip.open(EXP / "runs" / directory / "graded_traces.jsonl.gz", "rt"))}


def w3() -> None:
    choice = EXP / "configs/round3/w3_best.json"
    if not choice.exists():
        return
    tag = json.loads(choice.read_text())["tag"]
    text = []
    for title, ours, others in (
            ("MATH-500 (500 problems)", f"round3/w3/m1_prismquant_{tag}_math500", {"C1": "e3/m1_prismquant_c1", "BF16": "e1/m1_bf16"}),
            ("AIME-120", f"round3/w3/m1_prismquant_{tag}_aime120", {"C1": "round3/w3/m1_prismquant_c1_aime120", "BF16": "aime/m1_bf16"})):
        if not complete(ours) or not all(complete(d) for d in others.values()):
            continue
        rows = graded(ours)
        runs = {TAGS[tag]: rows, **{name: graded(d) for name, d in others.items()}}
        pattern = bc.PATTERN
        text += [f"**W3: {title}**", "", "| Run | correct | accuracy | hesitation words per 1,000 tokens | median tokens | mean tokens | at max_new_tokens |",
                 "|---|---|---|---|---|---|---|"]
        for name, table in runs.items():
            short = [r for r in table.values() if r["n_tokens"] < 12000]
            tokens = sorted(r["n_tokens"] for r in table.values())
            text.append(f"| {name} | {sum(bool(r['correct']) for r in table.values())} / {len(table)} | "
                        f"{100 * sum(bool(r['correct']) for r in table.values()) / len(table):.1f} | "
                        f"{1000 * sum(len(pattern.findall(r['output'])) for r in short) / sum(r['n_tokens'] for r in short):.1f} | "
                        f"{(tokens[(len(tokens) - 1) // 2] + tokens[len(tokens) // 2]) / 2:,.0f} | {sum(tokens) / len(tokens):,.0f} | "
                        f"{100 * sum(r['hit_max_new_tokens'] for r in table.values()) / len(table):.1f}% |")
        text += ["", f"| Paired counts, {TAGS[tag]} against | both correct | only {TAGS[tag]} | only the other | neither |", "|---|---|---|---|---|"]
        for name, directory in others.items():
            other = runs[name]
            a = {i: bool(rows[i]["correct"]) for i in rows}
            b = {i: bool(other[i]["correct"]) for i in rows}
            text.append(f"| {name} | {sum(a[i] and b[i] for i in a)} | {sum(a[i] and not b[i] for i in a)} | "
                        f"{sum(b[i] and not a[i] for i in a)} | {sum(not a[i] and not b[i] for i in a)} |")
        text.append("")
    if text:
        (EXP / "runs/round3/w3_tables.md").write_text("\n".join(text) + "\n")


if __name__ == "__main__":
    w1()
    w2()
    w2({"sym": "C0, symmetric activations", "c1sym": "C1, symmetric activations (unweighted)",
        "w4": "W1b (lambda 0.9), symmetric activations"},
       {"sym": "ablation/m1_act_per_token", "c1sym": "round3/w4/m1_prismquant_c1sym", "w4": "round3/w4/m1_prismquant_w4"},
       "w4_tables.md", "W4")
    w3()
