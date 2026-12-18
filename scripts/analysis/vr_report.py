#!/usr/bin/env python3
"""V rounding: tables from the local replay (vr_local.py) and the fixed-prefix replay (vr_tf.py).

Usage: vr_report.py <set> [--tf-sets heldout answer_set]   ->  runs/v_rounding/report/<set>.md and .json
Intervals: prompts resampled in pairs, 20,000 resamples, numpy default_rng(20261214), 95% percentile.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

EXP = Path(__file__).resolve().parents[2]
ROOT = EXP / "runs/v_rounding"
DRAWS, SEED = 20000, 20261214
OTHERS = ("B", "C", "C1", "C2")
DIRECTION = {"B": "u", "C": "c0", "C1": "c1", "C2": "c2"}


def ratio_ci(num: np.ndarray, den: np.ndarray) -> tuple[float, float, float]:
    """Ratio of sums over prompts with a prompt bootstrap."""
    rng = np.random.default_rng(SEED)
    draw = rng.integers(0, len(num), size=(DRAWS, len(num)))
    low, high = np.percentile(num[draw].sum(1) / den[draw].sum(1), [2.5, 97.5])
    return float(num.sum() / den.sum()), float(low), float(high)


def diff_ci(num_a, den_a, num_b, den_b) -> tuple[float, float, float]:
    """sum(a)/sum(n_a) - sum(b)/sum(n_b) with a prompt bootstrap."""
    rng = np.random.default_rng(SEED)
    draw = rng.integers(0, len(num_a), size=(DRAWS, len(num_a)))
    samples = num_a[draw].sum(1) / den_a[draw].sum(1) - num_b[draw].sum(1) / den_b[draw].sum(1)
    low, high = np.percentile(samples, [2.5, 97.5])
    return float(num_a.sum() / den_a.sum() - num_b.sum() / den_b.sum()), float(low), float(high)


def show(value: tuple[float, float, float], digits: int = 4, sign: bool = False) -> str:
    form = f"{{:{'+' if sign else ''}.{digits}f}}"
    return f"{form.format(value[0])} [{form.format(value[1])}, {form.format(value[2])}]"


def local(name: str, freeze: dict) -> tuple[list[str], dict]:
    directory = ROOT / "local" / name
    files = sorted(path for path in directory.glob("*.json") if path.name != "meta.json")
    if not files:
        return [f"Local replay on {name}: not run.", ""], {}
    rows = [json.loads(path.read_text()) for path in files]
    meta = json.loads((directory / "meta.json").read_text())
    layers = [str(layer) for layer in freeze["layers"]]
    g = freeze["local_replay"]["rho"]["group"]
    result = {"prompts": [row["id"] for row in rows], "layers": {}}
    lines = [f"Prompts: {len(rows)}. Tokens per prompt: {min(r['tokens'] for r in rows):,} to {max(r['tokens'] for r in rows):,}.", "",
             "**R2 and the constant vector.** R2 = Hadamard(signs x permute(reflect(x))). The direction that R2 sends to "
             "u = 1/sqrt(g) is one slot before the Hadamard step:", "",
             "| layer | R2 rank | g | cos^2 of R2(R2^T u) with u | largest squared entry of permute(reflect(R2^T u)) | its slot |", "|---|---|---|---|---|---|"]
    for layer in layers:
        a = meta["r2_alignment"][layer]
        lines.append(f"| {layer} | {a['r2_rank']} | {a['group']} | {a['cos2_R2(R2^T u)_with_u']:.6f} | "
                     f"{a['after_reflectors_and_permutation_largest_squared_entry']:.6f} | {a['slot_of_that_entry']} |")
    # the calibration record of R2: one reflector sends the leading direction of the calibration V second moment to slot 0
    # (nar.extended_experiment._householders_to_anchors: column i goes to coordinate i * b), and the Hadamard step sends
    # slot 0 to the constant vector
    factors = EXP.parent / "pq_work/m1_c0/activations/r1_distill_qwen_1.5b/e14_rotations"
    if factors.exists():
        import torch
        lines += ["", "Calibration record of R2 (128 x 2,048 WikiText-2 tokens): the reflector maps the leading direction of the V second "
                  "moment, pooled over the KV heads, to slot 0, which the Hadamard step maps to the constant vector.", "",
                  "| layer | energy share of that direction at calibration | mapping error of the reflector | cos^2 of the preimage of slot 0 "
                  "with R2^T u measured in the run |", "|---|---|---|---|"]
        result["r2_calibration"] = {}
        for layer in layers:
            payload = torch.load(factors / f"r2_v_layer_{int(layer):02d}.pt", map_location="cpu", weights_only=True)
            reflector = payload["reflectors"][0].double()
            preimage = -2 * reflector[0] * reflector
            preimage[0] += 1
            measured = np.load(directory / f"r2_preimage_of_u_layer{layer}.npy").astype(np.float64)
            cos2 = float((preimage.numpy() @ measured) ** 2 / (preimage.square().sum().item() * (measured @ measured)))
            share = float(payload["top_eigenvalue"]) / float(payload["trace"])
            result["r2_calibration"][layer] = {"share": share, "anchor_error": float(payload["anchor_error"]), "cos2_preimage": cos2}
            lines.append(f"| {layer} | {100 * share:.2f}% | {float(payload['anchor_error']):.1e} | {cos2:.6f} |")
    # second moment of the rotated V: is u its leading direction?
    lines += ["", "**Is the protected direction the high-energy direction of the real V?** Uncentered second moment of the rotated V "
              "before quantization, summed over prompts and tokens, per layer and KV head.", "",
              "| layer | KV head | energy share along u | 1/g | largest eigenvalue share | cos^2(leading eigenvector, u) | rank of u among "
              "the eigen-directions by its Rayleigh quotient | energy share along the sign direction c0 |", "|---|---|---|---|---|---|---|---|"]
    moments = {}
    for row in rows:
        data = np.load(directory / f"{row['id']}.npz")
        for layer in layers:
            moments[layer] = moments.get(layer, 0) + data[f"L{layer}_second_moment"].astype(np.float64)
    u = np.full(g, g ** -0.5)
    result["second_moment"] = {}
    for layer in layers:
        for head in range(moments[layer].shape[0]):
            matrix = moments[layer][head]
            values, vectors = np.linalg.eigh(matrix)
            share_u = float(u @ matrix @ u / np.trace(matrix))
            c0 = sum(np.array(r["layers"][layer]["L1"]["value_energy"]["c0"][head]) for r in rows) / sum(
                np.array(r["layers"][layer]["L1"]["value_energy"]["total"][head]) for r in rows)
            entry = {"share_u": share_u, "top_share": float(values[-1] / values.sum()), "cos2_top_u": float((vectors[:, -1] @ u) ** 2),
                     "rank_of_u": int((values > u @ matrix @ u).sum()) + 1, "share_c0": float(c0)}
            result["second_moment"][f"{layer}/{head}"] = entry
            lines.append(f"| {layer} | {head} | {100 * share_u:.2f}% | {100 / g:.2f}% | {100 * entry['top_share']:.2f}% | {entry['cos2_top_u']:.4f} | "
                         f"{entry['rank_of_u']} | {100 * entry['share_c0']:.2f}% |")

    # L1
    lines += ["", "**L1. Quantization error of V** (sums over prompts, tokens and both KV heads; against the real input). Theory for "
              f"independent uniform fractional parts, g = {g}: protected direction / {g}, complement x {1 + 2 / g:.4f}, total x {1 + (g - 1) / g ** 2:.4f}.", "",
              "| layer | variant | error along its protected direction: A / variant | error along u: variant / A | complement of its direction: "
              "variant / A | total: variant / A | total against the clipped input: variant / A | codes changed | groups changed | clipped elements | "
              "degenerate groups |", "|---|---|---|---|---|---|---|---|---|---|---|"]

    def l1_sum(layer: str, variant: str, key: str, head=None) -> np.ndarray:
        return np.array([sum(r["layers"][layer]["L1"][variant][key]) if head is None else r["layers"][layer]["L1"][variant][key][head] for r in rows], float)
    result["L1"] = {}
    for layer in layers:
        tokens = np.array([r["layers"][layer]["L1"]["tokens"] for r in rows], float)
        kv_heads = len(rows[0]["layers"][layer]["L1"]["A"]["total"])
        elements = tokens * kv_heads * g
        for variant in OTHERS:
            d = DIRECTION[variant]
            protected = ratio_ci(l1_sum(layer, "A", d), l1_sum(layer, variant, d))
            along_u = ratio_ci(l1_sum(layer, variant, "u"), l1_sum(layer, "A", "u"))
            complement = ratio_ci(l1_sum(layer, variant, "total") - l1_sum(layer, variant, d), l1_sum(layer, "A", "total") - l1_sum(layer, "A", d))
            total = ratio_ci(l1_sum(layer, variant, "total"), l1_sum(layer, "A", "total"))
            clipped = ratio_ci(l1_sum(layer, variant, "total_vs_clipped"), l1_sum(layer, "A", "total_vs_clipped"))
            entry = {"protected_gain": protected, "along_u": along_u, "complement": complement, "total": total, "total_vs_clipped": clipped,
                     "codes_changed": float(l1_sum(layer, variant, "codes_changed").sum() / elements.sum()),
                     "groups_changed": float(l1_sum(layer, variant, "groups_changed").sum() / (tokens * kv_heads).sum()),
                     "clipped_elements": float(l1_sum(layer, variant, "clipped_elements").sum() / elements.sum()),
                     "degenerate_groups": int(l1_sum(layer, variant, "degenerate_groups").sum())}
            result["L1"][f"{layer}/{variant}"] = entry
            lines.append(f"| {layer} | {variant} | {show(protected, 1)} | {show(along_u)} | {show(complement)} | {show(total)} | {show(clipped)} | "
                         f"{100 * entry['codes_changed']:.2f}% | {100 * entry['groups_changed']:.1f}% | {100 * entry['clipped_elements']:.3f}% | "
                         f"{entry['degenerate_groups']} |")
    lines += ["", "L1 by KV head, variant B: error along u A / B, total B / A.", "", "| layer | KV head | along u: A / B | total: B / A |", "|---|---|---|---|"]
    for layer in layers:
        for head in range(len(rows[0]["layers"][layer]["L1"]["A"]["total"])):
            lines.append(f"| {layer} | {head} | {show(ratio_ci(l1_sum(layer, 'A', 'u', head), l1_sum(layer, 'B', 'u', head)), 1)} | "
                         f"{show(ratio_ci(l1_sum(layer, 'B', 'total', head), l1_sum(layer, 'A', 'total', head)))} |")

    # L2
    lines += ["", "**L2. Error of the attention output against V*** (this layer's V not quantized; queries, keys, mask and attention weights "
              "of A fixed). Sum over the measured query positions, ratio to A, prompts resampled.", "",
              "| layer | variant | attention output | through o_proj (frozen linear map) | through the real A4 and o_proj | A's error relative to "
              "the V* output energy (linear) |", "|---|---|---|---|---|---|"]

    def l2(layer: str, variant: str, key: str) -> np.ndarray:
        return np.array([r["layers"][layer]["L2"]["variants"][variant][key] for r in rows], float)
    result["L2"] = {}
    for layer in layers:
        reference = np.array([r["layers"][layer]["L2"]["reference"]["linear"] for r in rows], float)
        for variant in OTHERS:
            entry = {key: ratio_ci(l2(layer, variant, key), l2(layer, "A", key)) for key in ("attention", "linear", "a4")}
            result["L2"][f"{layer}/{variant}"] = entry
            lines.append(f"| {layer} | {variant} | {show(entry['attention'])} | {show(entry['linear'])} | {show(entry['a4'])} | "
                         f"{l2(layer, 'A', 'linear').sum() / reference.sum():.2e} |")
        entry = {key: ratio_ci(l2(layer, "B", key), l2(layer, "C", key)) for key in ("attention", "linear", "a4")}
        result["L2"][f"{layer}/B_over_C"] = entry
        lines.append(f"| {layer} | B / C | {show(entry['attention'])} | {show(entry['linear'])} | {show(entry['a4'])} | |")
    # all four layers together: geometric mean of the per-layer ratios, per prompt bootstrap
    rng = np.random.default_rng(SEED)
    draw = rng.integers(0, len(rows), size=(DRAWS, len(rows)))
    lines += ["", "Geometric mean over the four layers of the ratio of sums (A4 path):", "", "| comparison | ratio |", "|---|---|"]
    for top, bottom in (("B", "A"), ("C", "A"), ("C1", "A"), ("C2", "A"), ("B", "C")):
        logs = sum(np.log(l2(layer, top, "a4")[draw].sum(1) / l2(layer, bottom, "a4")[draw].sum(1)) for layer in layers) / len(layers)
        point = float(np.exp(sum(np.log(l2(layer, top, "a4").sum() / l2(layer, bottom, "a4").sum()) for layer in layers) / len(layers)))
        low, high = np.exp(np.percentile(logs, [2.5, 97.5]))
        result["L2"][f"all/{top}_over_{bottom}"] = (point, float(low), float(high))
        lines.append(f"| {top} / {bottom} | {show((point, float(low), float(high)))} |")

    # rho per source token
    edges = np.array(freeze["local_replay"]["rho"]["bins"])
    labels = [f"[{edges[i]:.4f}, {edges[i + 1]:.4f})" for i in range(len(edges) - 1)]
    lines += ["", f"**rho per source token** (B stacked over every measured query that reads the token outside the window). Balance point "
              f"2/(g+1) = {2 / (g + 1):.4f}; 1/g = {1 / g:.4f}. Predicted ratio of a bin: 1 + 2/g - (1 + 1/g) rho, weighted by s^2 |B|_F^2. "
              "Measured: sum of |B e|^2 of the variant over the sum for A.", "",
              "| layer | rho bin | groups | share of the weight | weighted mean rho | predicted B / A | measured B / A | measured C / A |", "|---|---|---|---|---|---|---|---|"]
    result["rho_token"], pooled = {}, {}
    for layer in layers:
        store = {key: [] for key in ("rho", "weight", "A", "B", "C", "rho_c0")}
        for row in rows:
            data = np.load(directory / f"{row['id']}.npz")
            norm = data[f"L{layer}_norm"].astype(np.float64)
            keep = norm > 0
            store["rho"].append(data[f"L{layer}_rho_u"][keep].astype(np.float64))
            store["rho_c0"].append(data[f"L{layer}_rho_c0"][keep].astype(np.float64))
            store["weight"].append((data[f"L{layer}_scale"].astype(np.float64) ** 2 * norm)[keep])
            for name in ("A", "B", "C"):
                store[name].append(data[f"L{layer}_measured_{name}"][keep])
        s = {key: np.concatenate(parts) for key, parts in store.items()}
        pooled[layer] = s
        index = np.clip(np.digitize(s["rho"], edges[1:-1]), 0, len(labels) - 1)
        entry = {"groups": int(len(s["rho"])), "share_above_balance": float((s["rho"] > 2 / (g + 1)).mean()),
                 "weight_share_above_balance": float(s["weight"][s["rho"] > 2 / (g + 1)].sum() / s["weight"].sum()),
                 "quantiles": np.percentile(s["rho"], [5, 25, 50, 75, 95, 99]).tolist(), "bins": []}
        for b, label in enumerate(labels):
            pick = index == b
            if not pick.any():
                continue
            weight = s["weight"][pick]
            mean_rho = float((weight * s["rho"][pick]).sum() / weight.sum())
            row_entry = {"bin": label, "groups": int(pick.sum()), "weight_share": float(weight.sum() / s["weight"].sum()), "mean_rho": mean_rho,
                         "predicted": 1 + 2 / g - (1 + 1 / g) * mean_rho, "B": float(s["B"][pick].sum() / s["A"][pick].sum()),
                         "C": float(s["C"][pick].sum() / s["A"][pick].sum())}
            entry["bins"].append(row_entry)
            lines.append(f"| {layer} | {label} | {row_entry['groups']:,} | {100 * row_entry['weight_share']:.1f}% | {mean_rho:.4f} | "
                         f"{row_entry['predicted']:.4f} | {row_entry['B']:.4f} | {row_entry['C']:.4f} |")
        mean_rho = float((s["weight"] * s["rho"]).sum() / s["weight"].sum())
        entry["all"] = {"mean_rho": mean_rho, "predicted": 1 + 2 / g - (1 + 1 / g) * mean_rho, "B": float(s["B"].sum() / s["A"].sum()),
                        "C": float(s["C"].sum() / s["A"].sum()),
                        "mean_rho_c0": float((s["weight"] * s["rho_c0"]).sum() / s["weight"].sum())}
        entry["all"]["predicted_C"] = 1 + 2 / g - (1 + 1 / g) * entry["all"]["mean_rho_c0"]
        lines.append(f"| {layer} | all | {entry['groups']:,} | 100% | {mean_rho:.4f} | {entry['all']['predicted']:.4f} | {entry['all']['B']:.4f} | "
                     f"{entry['all']['C']:.4f} |")
        result["rho_token"][layer] = entry
    lines += ["", "| layer | groups with rho above the balance point | their share of the weight | rho quantiles 5 / 25 / 50 / 75 / 95 / 99% | "
              "weighted mean rho along c0 | predicted C / A from it |", "|---|---|---|---|---|---|"]
    for layer in layers:
        e = result["rho_token"][layer]
        lines.append(f"| {layer} | {100 * e['share_above_balance']:.1f}% | {100 * e['weight_share_above_balance']:.1f}% | "
                     + " / ".join(f"{q:.4f}" for q in e["quantiles"]) + f" | {e['all']['mean_rho_c0']:.4f} | {e['all']['predicted_C']:.4f} |")

    # single queries
    lines += ["", "**rho per single query** (pairs of one source token and one query, two fixed query offsets per 512-token chunk).", "",
              "| layer | rho bin | pairs | weighted mean rho | predicted B / A | measured B / A | measured C / A |", "|---|---|---|---|---|---|---|"]
    result["rho_pair"] = {}
    for layer in layers:
        tables = [r["layers"][layer]["pairs"]["bins"]["u"] for r in rows]
        entry = []
        for b, label in enumerate(labels):
            count = sum(t["count"][b] for t in tables)
            if not count:
                continue
            weight = sum(t["weight"][b] for t in tables)
            mean_rho = sum(t["weighted_rho"][b] for t in tables) / weight
            measured = {name: sum(t[name][b] for t in tables) for name in ("A", "B", "C")}
            item = {"bin": label, "pairs": count, "mean_rho": mean_rho, "predicted": 1 + 2 / g - (1 + 1 / g) * mean_rho,
                    "B": measured["B"] / measured["A"], "C": measured["C"] / measured["A"]}
            entry.append(item)
            lines.append(f"| {layer} | {label} | {count:,} | {mean_rho:.4f} | {item['predicted']:.4f} | {item['B']:.4f} | {item['C']:.4f} |")
        result["rho_pair"][layer] = {"bins": entry, "zero_maps": sum(r["layers"][layer]["pairs"]["zero_maps"] for r in rows),
                                     "pairs": sum(r["layers"][layer]["pairs"]["pairs"] for r in rows)}
    lines.append("")
    return lines, result


def replay(name: str, freeze: dict) -> tuple[list[str], dict]:
    directory = ROOT / "tf" / name
    files = sorted(directory.glob("*.npz"))
    if not files:
        return [f"Fixed-prefix replay on {name}: not run.", ""], {}
    runs = {path.stem: dict(np.load(path)) for path in files}
    ids = sorted(runs)
    bins = {"all positions": lambda r: np.ones_like(r["p_next"], bool),
            "p_BF16(next) < 0.5": lambda r: r["p_next"] < freeze["end_to_end"]["bins"]["p_next_below"],
            "max p_BF16 < 0.5726": lambda r: r["p_max"] < freeze["end_to_end"]["bins"]["p_max_below"]}
    result = {"prompts": ids, "positions": int(sum(len(runs[n]["p_next"]) for n in ids))}
    lines = [f"Prompts: {len(ids)}; measured positions: {result['positions']:,}.", "",
             "| positions | count | KL A | KL A again | KL B | KL C | A again - A | B - A | C - A | B - C | prompts with B below A | "
             "top-1 disagreement A / B / C | B - A (points) |", "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for label, rule in bins.items():
        mask = {n: rule(runs[n]) for n in ids}
        den = np.array([mask[n].sum() for n in ids], float)
        keep = den > 0
        kl = {v: np.array([runs[n][f"kl_{v}"][mask[n]].sum() for n in ids])[keep] for v in ("A", "A_repeat", "B", "C")}
        dis = {v: np.array([(1 - runs[n][f"agree_{v}"])[mask[n]].sum() for n in ids])[keep] for v in ("A", "B", "C")}
        d = den[keep]
        entry = {"count": int(d.sum()), **{v: float(kl[v].sum() / d.sum()) for v in kl},
                 "A_repeat-A": diff_ci(kl["A_repeat"], d, kl["A"], d), "B-A": diff_ci(kl["B"], d, kl["A"], d), "C-A": diff_ci(kl["C"], d, kl["A"], d),
                 "B-C": diff_ci(kl["B"], d, kl["C"], d), "prompts_B_below_A": int((kl["B"] / d < kl["A"] / d).sum()), "prompts": int(keep.sum()),
                 "disagreement": {v: float(dis[v].sum() / d.sum()) for v in dis}, "disagreement_B-A": diff_ci(dis["B"], d, dis["A"], d)}
        result[label] = entry
        lines.append(f"| {label} | {entry['count']:,} | {entry['A']:.4f} | {entry['A_repeat']:.4f} | {entry['B']:.4f} | {entry['C']:.4f} | "
                     f"{show(entry['A_repeat-A'], 5, True)} | {show(entry['B-A'], 4, True)} | {show(entry['C-A'], 4, True)} | {show(entry['B-C'], 4, True)} | "
                     f"{entry['prompts_B_below_A']} of {entry['prompts']} | " + " / ".join(f"{100 * entry['disagreement'][v]:.2f}%" for v in ("A", "B", "C"))
                     + f" | {show(tuple(100 * x for x in entry['disagreement_B-A']), 2, True)} |")
    nll = {v: np.array([runs[n][f"nll_{v}"].sum() for n in ids]) for v in ("A", "A_repeat", "B", "C", "bf16")}
    count = np.array([len(runs[n]["p_next"]) for n in ids], float)
    result["nll_next_token"] = {**{v: float(nll[v].sum() / count.sum()) for v in nll}, "B-A": diff_ci(nll["B"], count, nll["A"], count),
                                "C-A": diff_ci(nll["C"], count, nll["A"], count), "B-C": diff_ci(nll["B"], count, nll["C"], count),
                                "A_repeat-A": diff_ci(nll["A_repeat"], count, nll["A"], count)}
    e = result["nll_next_token"]
    lines += ["", f"NLL of the observed next token (the BF16 trace), per token: BF16 {e['bf16']:.4f}, A {e['A']:.4f}, B {e['B']:.4f}, C {e['C']:.4f}; "
              f"B - A {show(e['B-A'], 4, True)}, C - A {show(e['C-A'], 4, True)}, B - C {show(e['B-C'], 4, True)}, A again - A {show(e['A_repeat-A'], 5, True)}.", ""]
    with_answer = [n for n in ids if "answer_index" in runs[n] and len(runs[n]["answer_index"])]
    if with_answer:
        tokens = np.array([len(runs[n]["answer_index"]) for n in with_answer], float)
        answer = {v: np.array([runs[n][f"nll_{v}"][runs[n]["answer_index"]].sum() for n in with_answer]) for v in ("A", "A_repeat", "B", "C", "bf16")}
        ones = np.ones_like(tokens)
        per_prompt = {v: answer[v] / tokens for v in answer}
        entry = {"prompts": len(with_answer), "answer_tokens": int(tokens.sum()),
                 **{v: float(per_prompt[v].mean()) for v in per_prompt},
                 "B-A": diff_ci(per_prompt["B"], ones, per_prompt["A"], ones), "C-A": diff_ci(per_prompt["C"], ones, per_prompt["A"], ones),
                 "B-C": diff_ci(per_prompt["B"], ones, per_prompt["C"], ones), "A_repeat-A": diff_ci(per_prompt["A_repeat"], ones, per_prompt["A"], ones),
                 "prompts_B_below_A": int((per_prompt["B"] < per_prompt["A"]).sum()), "prompts_B_above_A": int((per_prompt["B"] > per_prompt["A"]).sum()),
                 "prompts_C_below_A": int((per_prompt["C"] < per_prompt["A"]).sum()),
                 "token_weighted": {v: float(answer[v].sum() / tokens.sum()) for v in answer}}
        result["answer_nll"] = entry
        lines += [f"**Answer readout**: NLL of the tokens inside the final \\boxed{{}} of the BF16 trace, given the BF16 prefix; mean over "
                  f"{entry['prompts']} prompts of the per-token NLL of the prompt's answer ({entry['answer_tokens']} answer tokens).", "",
                  "| BF16 | A | A again | B | C | A again - A | B - A | C - A | B - C | prompts: B below / above A | prompts: C below A |",
                  "|---|---|---|---|---|---|---|---|---|---|---|",
                  f"| {entry['bf16']:.4f} | {entry['A']:.4f} | {entry['A_repeat']:.4f} | {entry['B']:.4f} | {entry['C']:.4f} | "
                  f"{show(entry['A_repeat-A'], 5, True)} | {show(entry['B-A'], 4, True)} | {show(entry['C-A'], 4, True)} | {show(entry['B-C'], 4, True)} | "
                  f"{entry['prompts_B_below_A']} / {entry['prompts_B_above_A']} | {entry['prompts_C_below_A']} |", ""]
    return lines, result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("set", help="local-replay set: development or heldout")
    parser.add_argument("--tf-sets", nargs="*", help="fixed-prefix sets (default: the same set)")
    cli = parser.parse_args()
    freeze = json.loads((EXP / "configs/v_rounding/freeze.json").read_text())
    out = ROOT / "report"
    out.mkdir(parents=True, exist_ok=True)
    lines, result = [f"### Local replay, {cli.set}", ""], {}
    part, result["local"] = local(cli.set, freeze)
    lines += part
    for name in cli.tf_sets if cli.tf_sets is not None else [cli.set]:
        part, result[f"tf/{name}"] = replay(name, freeze)
        lines += [f"### Fixed-prefix replay (L3), {name}", ""] + part
    (out / f"{cli.set}.md").write_text("\n".join(lines) + "\n")
    (out / f"{cli.set}.json").write_text(json.dumps(result, indent=1, default=float))
    print("\n".join(lines))


if __name__ == "__main__":
    main()
