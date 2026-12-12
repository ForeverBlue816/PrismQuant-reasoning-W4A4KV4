#!/usr/bin/env python3
"""Round 4 report tables: G2 (offline replay of R4 sign masks, selection, bundles) and G1 (rotation controls).

Reads runs/round4/g2 and runs/round4/tf/*; writes runs/round4/{g2_tables.md,g1_tables.md,kl_tables.md,r4.json}.
All intervals: paired bootstrap over prompts (20,000 draws). Tokens are never resampled.
"""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import numpy as np

EXP = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(EXP / "scripts"))
OUT = EXP / "runs/round4"
G2 = OUT / "g2"
DRAWS = 20000
LAYERS, MASKS = (0, 9, 18, 27), 8
THRESHOLD_NEXT, THRESHOLD_MAX = 0.5, 0.5726
RNG = np.random.default_rng(0)


def interval(values: np.ndarray) -> list[float]:
    """Bootstrap interval of the mean of prompt-level values."""
    draws = RNG.integers(0, len(values), size=(DRAWS, len(values)))
    return np.percentile(values[draws].mean(1), [2.5, 97.5]).tolist()


def ratio_interval(num_a, den_a, num_b, den_b) -> list[float]:
    """Bootstrap interval of the token-weighted difference sum(a)/sum(n) - sum(b)/sum(n), prompts resampled."""
    draws = RNG.integers(0, len(num_a), size=(DRAWS, len(num_a)))
    return np.percentile(num_a[draws].sum(1) / den_a[draws].sum(1) - num_b[draws].sum(1) / den_b[draws].sum(1), [2.5, 97.5]).tolist()


def fmt(value: float, digits: int = 4) -> str:
    return f"{value:.{digits}f}"


def pm(value: float, digits: int = 4) -> str:
    return f"{value:+.{digits}f}"


# ------------------------------------------------------------------------------------------------ G2 ---

def g2(freeze: dict) -> tuple[list[str], dict]:
    import r4_g2
    fp = json.loads((G2 / "fp.json").read_text())
    refit = json.loads((G2 / "refit.json").read_text())
    selection = json.loads((G2 / "selection.json").read_text())
    names = {"calib_c1": [f"c1_{i}" for i in freeze["selection"]["primary"]["pool_idx"]],
             "calib_wiki": [f"wiki_{i}" for i in range(freeze["selection"]["secondary"]["sequences"])],
             "heldout": freeze["heldout"]["ids"]}
    tables = {name: r4_g2.prompt_table(G2 / "replay" / name, ids) for name, ids in names.items()}
    result = {"selection": selection, "fp": fp, "refit_rows": refit["rows"]}
    lines = []

    # checks
    lines += ["**Checks.**", ""]
    eq = fp["full_precision_equivalence"]
    lines.append(f"- Full-precision equivalence with the mask mirrored in the down_proj weight basis (all four layers switched to mask j, "
                 f"{fp['probe_tokens']} tokens): relative logit error {min(r['relative_l2_logit_error'] for r in eq):.2e} to "
                 f"{max(r['relative_l2_logit_error'] for r in eq):.2e} over the eight masks (C0's own mask: {eq[0]['relative_l2_logit_error']:.2e}); "
                 f"maximum absolute logit difference {max(r['max_abs_logit_error'] for r in eq):.2e}.")
    lines.append(f"- Unfused reference: W_orig x against the fused full-precision weight on R4 x with R1 undone, relative error "
                 f"{max(r['relative_error'] for r in fp['unfused_reference']):.1e} at most over the four layers.")
    checks = {key: 0.0 for key in ("check_group_mean", "check_energy")}
    inverse = []
    for name, ids in names.items():
        for item in ids:
            data = np.load(G2 / "replay" / name / f"{item}.npz")
            for key in checks:
                checks[key] = max(checks[key], float(data[key].max()))
            inverse.append(np.abs(data["check_inverse"] - 1).max())
    lines.append(f"- Invariance at fixed input, before quantization, over every position of the three sets: group means differ from C0's by "
                 f"at most {checks['check_group_mean']:.1e} of the largest group mean (the DC slot, which carries the protected directions, and its sign are "
                 f"frozen, so the protected energy is the same number); total energy differs from the input's by at most {checks['check_energy']:.1e} (relative).")
    lines.append(f"- MSE after the inverse rotation equals the MSE in the rotated basis: ratio within {max(inverse):.1e} of 1 (first chunk of every sequence).")
    removed = sum(len(v) for v in fp["removed_as_output_permutations"].values())
    share = [v for row in fp["share_of_signs_different_from_c0"].values() for v in row[1:]]
    lines.append(f"- Masks equivalent to a permutation of the outputs inside each group (product with C0's mask is a Walsh function in every group): "
                 f"{removed} of 28 removed. The alternatives differ from C0 in {100 * min(share):.1f}% to {100 * max(share):.1f}% of the signs.")
    c0 = [row for row in refit["rows"] if row["mask"] == 0]
    lines.append("- GPTQ refit with C0's own mask against the C0 checkpoint (same weights, same calibration stream): relative difference "
                 + ", ".join(f"{row['c0_checkpoint_relative_difference']:.1e}" for row in c0) + " at layers 0, 9, 18, 27; identical entries "
                 + ", ".join(f"{100 * row['c0_checkpoint_identical_entries']:.2f}%" for row in c0) + ".")
    degenerate = {name: (int(t["zero_range"].sum()), int(t["underflow"].sum())) for name, t in tables.items()}
    lines.append("- Degenerate groups, summed over the eight masks: " + "; ".join(
        f"{name}: {z} zero-range, {u} scale-underflow" for name, (z, u) in degenerate.items()) + ".")
    result["checks"] = {**checks, "inverse": float(max(inverse)), "degenerate": degenerate}
    lines.append("")

    # per-mask table on the primary calibration set
    cal, held = tables["calib_c1"], tables["heldout"]
    lines += ["**Per mask, calibration prompts (32 C1 sequences, mean over prompts).** Range: mean group range (max - min) after the rotation. "
              "MSE: activation quantization error per element. Output error: sum_t |error at the down_proj output|^2 / sum_t |reference output|^2. "
              "Range-matched: the A4-only output error divided by the activation MSE, relative to C0 (the part of a mask's effect that its "
              "step size does not explain).", "",
              "| layer | mask | range | MSE | MSE / step^2 | output error, A4 only | range-matched vs C0 | output error, W4A4 (refit) | output error, W4 only (refit) | held-out: A4 only | held-out: W4A4 |",
              "|---|---|---|---|---|---|---|---|---|---|---|"]
    for li, layer in enumerate(LAYERS):
        for j in range(MASKS):
            tags = [tag for tag, key in (("winner", "winner"), ("range-only", "range_only"), ("worst", "worst"), ("random", "random"))
                    if selection[key][li] == j]
            label = ("C0" if j == 0 else f"alt {j}") + (f" ({', '.join(tags)})" if tags else "")
            gain = (cal["a4"][:, li, j] / cal["in_mse"][:, li, j]).mean() / (cal["a4"][:, li, 0] / cal["in_mse"][:, li, 0]).mean()
            lines.append(f"| {layer} | {label} | {cal['range'][:, li, j].mean():.4f} | {cal['in_mse'][:, li, j].mean():.3e} | "
                         f"{cal['ratio'][:, li, j].mean():.4f} | {cal['a4'][:, li, j].mean():.5f} | {gain:.4f} | "
                         f"{cal['w4a4'][:, li, j].mean():.5f} | {cal['w4'][:, li, j].mean():.5f} | "
                         f"{held['a4'][:, li, j].mean():.5f} | {held['w4a4'][:, li, j].mean():.5f} |")
    lines.append("")

    # selection stability
    prompts = np.arange(cal["a4"].shape[0])
    halves = {"first half": prompts[:16], "second half": prompts[16:], "even": prompts[::2], "odd": prompts[1::2]}
    stability = {name: r4_g2.choose(cal, subset) for name, subset in halves.items()}
    resampled = np.zeros((len(LAYERS), MASKS))
    for _ in range(2000):
        pick = r4_g2.choose(cal, RNG.integers(0, len(prompts), len(prompts)))["winner"]
        for li, j in enumerate(pick):
            resampled[li, j] += 1
    rank_corr = []
    for li in range(len(LAYERS)):
        a, b = cal["a4"][halves["first half"], li].mean(0), cal["a4"][halves["second half"], li].mean(0)
        c = tables["calib_wiki"]["a4"][:, li].mean(0)
        full = cal["a4"][:, li].mean(0)
        hold = held["a4"][:, li].mean(0)
        spearman = lambda x, y: float(np.corrcoef(np.argsort(np.argsort(x)), np.argsort(np.argsort(y)))[0, 1])   # noqa: E731
        rank_corr.append({"halves": spearman(a, b), "wikitext": spearman(full, c), "heldout": spearman(full, hold),
                          "heldout_w4a4": spearman(full, held["w4a4"][:, li].mean(0))})
    name_of = lambda j: "C0" if j == 0 else f"alt {j}"   # noqa: E731
    lines += ["**Frozen choice per layer and its stability.** Winner, range-only and worst come from the 32 calibration prompts (A4 only, "
              "full-precision weights). Resampled: share of 2,000 resamples of the calibration prompts in which the same winner is chosen. "
              "Rank correlation (Spearman, eight masks) of the calibration ordering with the ordering on the other half, on C0's WikiText-2 "
              "calibration windows, and on the held-out prompts.", "",
              "| layer | winner | range-only | worst | winner on halves (first / second / even / odd) | resampled: winner kept | winner on WikiText-2 windows | "
              "rank corr. between halves | calibration vs WikiText-2 | calibration vs held-out (A4 only) | calibration vs held-out (W4A4) |",
              "|---|---|---|---|---|---|---|---|---|---|---|"]
    for li, layer in enumerate(LAYERS):
        lines.append(f"| {layer} | {name_of(selection['winner'][li])} | {name_of(selection['range_only'][li])} | {name_of(selection['worst'][li])} | "
                     + " / ".join(name_of(stability[h]["winner"][li]) for h in halves) + f" | {100 * resampled[li, selection['winner'][li]] / 2000:.0f}% | "
                     f"{name_of(selection['secondary_wikitext']['winner'][li])} | {rank_corr[li]['halves']:+.2f} | {rank_corr[li]['wikitext']:+.2f} | "
                     f"{rank_corr[li]['heldout']:+.2f} | {rank_corr[li]['heldout_w4a4']:+.2f} |")
    lines.append("")
    result["stability"] = {"halves": stability, "resampled_winner_counts": resampled.tolist(), "rank_correlation": rank_corr}

    # held-out change against C0
    lines += ["**Held-out prompts (22), local down_proj output error against C0, same inputs.** Relative change of the mean over prompts; "
              "interval: paired bootstrap over prompts of the mean prompt-level difference, divided by C0's mean. Token-weighted: errors and "
              "reference energies summed over all tokens of all prompts.", "",
              "| layer | choice | mask | A4 only: change vs C0 [95%] | prompts lower / 22 | A4 only, token-weighted | W4A4 (refit): change vs C0 [95%] | prompts lower / 22 | W4A4, token-weighted |",
              "|---|---|---|---|---|---|---|---|---|"]
    pooled = {}
    for kind in ("a4", "w4a4"):
        key = "se_a4" if kind == "a4" else "se_w4a4"
        num = np.zeros((len(LAYERS), MASKS))
        den = np.zeros(len(LAYERS))
        oracle = np.zeros(len(LAYERS))
        for item in names["heldout"]:
            data = np.load(G2 / "replay" / "heldout" / f"{item}.npz")
            num += data[key].astype(np.float64).sum(-1)
            den += data["reference"].astype(np.float64).sum(-1)
            oracle += data[key].astype(np.float64).min(1).sum(-1)
        pooled[kind] = {"ratio": num / den[:, None], "oracle": oracle / den}
    held_rows = []
    for li, layer in enumerate(LAYERS):
        for choice, key in (("winner", "winner"), ("range-only", "range_only"), ("worst", "worst"), ("random (alt 1)", "random")):
            j = selection[key][li]
            cells = []
            entry = {"layer": layer, "choice": choice, "mask": j}
            for kind in ("a4", "w4a4"):
                diff = held[kind][:, li, j] - held[kind][:, li, 0]
                base = held[kind][:, li, 0].mean()
                low, high = interval(diff)
                entry[kind] = {"change": diff.mean() / base, "interval": [low / base, high / base], "lower": int((diff < 0).sum()),
                               "token_weighted": pooled[kind]["ratio"][li, j] / pooled[kind]["ratio"][li, 0] - 1}
                cells += [f"{100 * diff.mean() / base:+.2f}% [{100 * low / base:+.2f}%, {100 * high / base:+.2f}%]" if j else "0 (C0)",
                          f"{int((diff < 0).sum())}" if j else "-", f"{100 * entry[kind]['token_weighted']:+.2f}%" if j else "0"]
            held_rows.append(entry)
            lines.append(f"| {layer} | {choice} | {name_of(j)} | " + " | ".join(cells) + " |")
    lines.append("")
    result["heldout_local"] = held_rows
    lines += ["**Context only.** Best-to-worst spread of the eight masks on the held-out prompts (mean over prompts), and the per-token oracle "
              "(for every token the mask with the lowest error; no fixed mask can do this).", "",
              "| layer | A4 only: best / C0 / worst | spread (worst / best - 1) | per-token oracle vs C0 | W4A4: best / C0 / worst | spread | per-token oracle vs C0 |",
              "|---|---|---|---|---|---|---|"]
    for li, layer in enumerate(LAYERS):
        cells = []
        for kind in ("a4", "w4a4"):
            mean = held[kind][:, li].mean(0)
            cells += [f"{mean.min():.5f} / {mean[0]:.5f} / {mean.max():.5f}", f"{100 * (mean.max() / mean.min() - 1):.1f}%",
                      f"{100 * (pooled[kind]['oracle'][li] / pooled[kind]['ratio'][li, 0] - 1):+.1f}%"]
        lines.append(f"| {layer} | " + " | ".join(cells) + " |")
    lines.append("")
    return lines, result


# ------------------------------------------------------------------------------------------------ KL ---

def load_tf(tag: str, ids: list[str]) -> dict | None:
    directory = OUT / "tf" / f"m1_{tag}" / "m1_p1a"
    if not (directory.parent / "DONE").exists():
        return None
    return {name: dict(np.load(directory / f"{name}.t200.npz")) for name in ids}


def kl_table(variants: dict[str, str], ids: list[str], reference_tag: str = "c0") -> tuple[list[str], dict]:
    """Variants against C0 on the same prefixes. Bins from the BF16 pass stored with the C0 run."""
    c0 = load_tf(reference_tag, ids)
    bins = {"all": {n: np.ones_like(c0[n]["kl"], bool) for n in ids},
            "historical": {n: c0[n]["p_next"] < THRESHOLD_NEXT for n in ids},
            "prospective": {n: c0[n]["p_max"] < THRESHOLD_MAX for n in ids}}
    counts = {name: int(sum(mask[n].sum() for n in ids)) for name, mask in bins.items()}
    both = int(sum((bins["historical"][n] & bins["prospective"][n]).sum() for n in ids))
    lines = [f"Measured positions: {counts['all']:,} on {len(ids)} prompts. Historical bin (p_BF16 of the observed next token < 0.5): "
             f"{counts['historical']:,} ({100 * counts['historical'] / counts['all']:.1f}%). Prospective bin (max p_BF16 < 0.5726): "
             f"{counts['prospective']:,} ({100 * counts['prospective'] / counts['all']:.1f}%). In both: {both:,} "
             f"({100 * both / counts['historical']:.1f}% of the historical bin, {100 * both / counts['prospective']:.1f}% of the prospective bin).", ""]
    result = {"counts": counts, "overlap": both, "variants": {}}

    def sums(run: dict, metric: str, mask: dict) -> tuple[np.ndarray, np.ndarray]:
        values = {n: (run[n]["kl"] if metric == "kl" else 1.0 - run[n]["agree"].astype(float)) for n in ids}
        return (np.array([values[n][mask[n]].sum() for n in ids]), np.array([mask[n].sum() for n in ids], float))

    header = ("| variant | bin | KL: token-weighted | difference vs C0 [95%] | KL: mean over prompts | prompt-level difference [95%] | prompts lower / "
              f"{len(ids)} | top-1 disagreement | difference vs C0 [95%] |")
    lines += [header, "|---|---|---|---|---|---|---|---|---|"]
    base = {(metric, name): sums(c0, metric, mask) for metric in ("kl", "dis") for name, mask in bins.items()}
    for name in bins:
        num, den = base[("kl", name)]
        dnum, _ = base[("dis", name)]
        lines.append(f"| C0 | {name} | {num.sum() / den.sum():.4f} | - | {(num / den).mean():.4f} | - | - | {100 * dnum.sum() / den.sum():.2f}% | - |")
    for tag, label in variants.items():
        run = load_tf(tag, ids)
        if run is None:
            lines.append(f"| {label} | not finished | | | | | | | |")
            continue
        moved = sum(int(((run[n]["p_max"] < THRESHOLD_MAX) != bins["prospective"][n]).sum()) for n in ids)
        entry = {"bin_membership_differs": moved}
        for name, mask in bins.items():
            num, den = sums(run, "kl", mask)
            bnum, bden = base[("kl", name)]
            per_prompt = num / den - bnum / bden
            low, high = ratio_interval(num, den, bnum, bden)
            plow, phigh = interval(per_prompt)
            dnum, _ = sums(run, "dis", mask)
            bd, _ = base[("dis", name)]
            dlow, dhigh = ratio_interval(dnum, den, bd, bden)
            weighted = num.sum() / den.sum()
            entry[name] = {"kl": weighted, "difference": weighted - bnum.sum() / bden.sum(), "interval": [low, high],
                           "prompt_mean": float((num / den).mean()), "prompt_difference": float(per_prompt.mean()),
                           "prompt_interval": [plow, phigh], "prompts_lower": int((per_prompt < 0).sum()),
                           "disagreement": dnum.sum() / den.sum(), "disagreement_difference": dnum.sum() / den.sum() - bd.sum() / bden.sum(),
                           "disagreement_interval": [dlow, dhigh], "per_prompt_difference": per_prompt.tolist()}
            e = entry[name]
            lines.append(f"| {label} | {name} | {e['kl']:.4f} | {e['difference']:+.4f} [{low:+.4f}, {high:+.4f}] | {e['prompt_mean']:.4f} | "
                         f"{e['prompt_difference']:+.4f} [{plow:+.4f}, {phigh:+.4f}] | {e['prompts_lower']} | {100 * e['disagreement']:.2f}% | "
                         f"{100 * e['disagreement_difference']:+.2f} pt [{100 * dlow:+.2f}, {100 * dhigh:+.2f}] |")
        result["variants"][tag] = entry
    lines.append("")
    return lines, result


def gpu_time() -> list[str]:
    try:
        text = subprocess.run(["sacct", "-n", "-X", "-P", "-S", "2026-12-12T12:00", "-o", "jobname,jobid,state,elapsed,alloctres"],
                              capture_output=True, text=True, timeout=60).stdout
    except Exception:       # noqa: BLE001
        return []
    lines = ["| job | id | state | elapsed (one GPU) |", "|---|---|---|---|"]
    total = 0
    for row in text.splitlines():
        name, job, state, elapsed, _tres = row.split("|")
        if not (name.startswith("rq-r4") or "g1" in name) or elapsed == "00:00:00":
            continue
        h, m, s = (int(x) for x in elapsed.split(":"))
        total += 3600 * h + 60 * m + s
        lines.append(f"| {name} | {job} | {state.split()[0]} | {elapsed} |")
    lines += [f"| total | | | {total / 3600:.2f} GPU-hours |", ""]
    return lines


def main() -> None:
    freeze = json.loads((EXP / "configs/round4/freeze.json").read_text())
    ids = freeze["heldout"]["ids"]
    summary = {}
    if (G2 / "DONE").exists():
        lines, summary["g2"] = g2(freeze)
        (OUT / "g2_tables.md").write_text("\n".join(lines) + "\n")
    if load_tf("c0", ids) is not None:
        bundles = {"g2c0refit": "C0 masks, GPTQ fit repeated", "g2sel": "selected masks (bundle)", "g2range": "range-only masks (bundle)",
                   "g2rand": "random masks: alt 1 (bundle)", "g2worst": "worst masks (bundle)"}
        lines, summary["g2_kl"] = kl_table(bundles, ids)
        (OUT / "g2_kl_tables.md").write_text("\n".join(lines) + "\n")
        controls = {"g1haar": "Haar at R1, R2, R4", "g1id": "identity at R1, R2, R4", "g1r4haar": "Haar at R4 only (C0's R1, R2)",
                    "g1r4id": "identity at R4 only (C0's R1, R2)"}
        lines, summary["g1_kl"] = kl_table(controls, ids)
        (OUT / "g1_kl_tables.md").write_text("\n".join(lines) + "\n")
        old = EXP / "runs/round3/top200/m1_prismquant_c0/m1_p1a"
        if old.exists():       # the C0 pass of round 3 against the repeat of this round: run-to-run difference of the same computation
            new = load_tf("c0", ids)
            diffs = [np.abs(np.load(old / f"{n}.t200.npz")["kl"] - new[n]["kl"]) for n in ids]
            means = [float(np.load(old / f"{n}.t200.npz")["kl"].mean() - new[n]["kl"].mean()) for n in ids]
            summary["c0_repeat"] = {"max_abs_position_difference": float(max(d.max() for d in diffs)),
                                    "mean_abs_position_difference": float(np.concatenate(diffs).mean()),
                                    "max_abs_prompt_mean_difference": float(np.abs(means).max())}
    (OUT / "gpu_time.md").write_text("\n".join(gpu_time()) + "\n")
    (OUT / "r4.json").write_text(json.dumps(summary, indent=1, default=float))
    for name in ("g2_tables.md", "g2_kl_tables.md", "g1_kl_tables.md", "gpu_time.md"):
        if (OUT / name).exists():
            print(f"==== {name}\n{(OUT / name).read_text()}")
    print(json.dumps(summary.get("c0_repeat"), indent=1))


if __name__ == "__main__":
    main()
