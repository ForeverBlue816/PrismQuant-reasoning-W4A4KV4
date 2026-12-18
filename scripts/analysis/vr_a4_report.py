#!/usr/bin/env python3
"""Tables of the A4 diagnostic (scripts/vr_a4_diag.py): runs/v_rounding/report/a4_diag.{md,json}.

Squared errors are summed over queries first (per prompt and over all prompts); ratios are taken afterwards. B - A and
C - A are differences of sums with the same V* reference, split with scripts/a4_split.py.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

EXP = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(EXP / "scripts"))
import a4_split as split  # noqa: E402

ROOT = EXP / "runs/v_rounding/a4_diag"
COLUMNS = ("linear", "fixed", "dynamic", "grid_sq", "grid_cross", "regrid_sq", "regrid_cross")
PEAK = (0.0, 0.1, 0.3, 0.5, 0.7, 0.9, 0.99, 1.0000001)


def fmt(x, digits=4):
    if isinstance(x, str):
        return x
    if x != x:
        return "n/a"
    return f"{x:.{digits}f}" if abs(x) < 1e4 and (abs(x) >= 1e-3 or x == 0) else f"{x:.3e}"


def table(header, rows):
    out = ["| " + " | ".join(header) + " |", "|" + "|".join("---" for _ in header) + "|"]
    out += ["| " + " | ".join(fmt(c) for c in row) + " |" for row in rows]
    return "\n".join(out) + "\n"


def main() -> None:
    meta = json.loads((ROOT / "meta.json").read_text())
    prompts = list(meta["prompts"])
    text = ["# A4 diagnostic: why joint rounding of V loses through the real A4\n",
            f"Source: `{meta['command']}`; development sequences {', '.join(prompts)} (8,192 tokens each); layers {meta['layers']}. "
            "Q/K, attention weights, the 32-token window, o_proj and the query positions are those of one pass of the C0 model; only V "
            "of the layer changes. Reference for every variant: V* (this layer's V not quantized). L = linear, F = requantized on the A4 "
            "grid of x*, D = real dynamic A4. All sums are over measured queries; ratios are ratios of sums.\n"]
    result = {"prompts": prompts, "layers": {}}
    for layer in meta["layers"]:
        data = {p: dict(np.load(ROOT / f"{p}_L{layer}.npz")) for p in prompts}
        total = lambda key, p=None: float(sum(data[q][key].astype(np.float64).sum() for q in ([p] if p else prompts)))      # noqa: E731
        res = result["layers"][str(layer)] = {}
        text.append(f"\n## Layer {layer}\n")

        # 1. reproduction against the local replay
        rows, repro = [], {}
        for p in prompts + [None]:
            local = None
            if p:
                local = json.loads((EXP / f"runs/v_rounding/local/development/{p}.json").read_text())["layers"][str(layer)]["L2"]["variants"]
            row = [p or "all", total("A_linear", p), total("A_dynamic", p)]
            for name in ("B", "C"):
                row += [total(f"{name}_linear", p) / total("A_linear", p), total(f"{name}_dynamic", p) / total("A_dynamic", p)]
            if local:
                row += [local["B"]["linear"] / local["A"]["linear"], local["B"]["a4"] / local["A"]["a4"],
                        abs(total("A_dynamic", p) / local["A"]["a4"] - 1)]
            else:
                row += ["", "", ""]
            rows.append(row)
            repro[p or "all"] = row[1:]
        res["reproduction"] = repro
        text.append("### Reproduction\n\nDenominators (A) are raw sums of squared projected error.\n\n" + table(
            ["prompt", "A linear SSE", "A real-A4 SSE", "B/A linear", "B/A real A4", "C/A linear", "C/A real A4",
             "local replay B/A linear", "local replay B/A real A4", "rel. diff of A real-A4 SSE"], rows))

        # 2. stages
        rows = []
        for name in "ABC":
            l, f, d = total(f"{name}_linear"), total(f"{name}_fixed"), total(f"{name}_dynamic")
            rows.append([name, l, f, d, f / l, d / f, d / l, total(f"{name}_direct"), total(f"{name}_direct") / d])
        res["stages"] = {row[0]: row[1:] for row in rows}
        text.append("### Three stages per variant\n\n" + table(
            ["variant", "linear L", "fixed grid F", "real A4 D", "F/L", "D/F", "D/L", "runtime output through A4", "runtime / D"], rows))

        # 3. excess split
        def excess(other, p=None):
            a = {k: np.concatenate([data[q][f"A_{k}"].astype(np.float64) for q in ([p] if p else prompts)]) for k in COLUMNS}
            b = {k: np.concatenate([data[q][f"{other}_{k}"].astype(np.float64) for q in ([p] if p else prompts)]) for k in COLUMNS}
            parts = split.excess(a, b)
            parts["grid_sq"], parts["grid_cross"] = b["grid_sq"] - a["grid_sq"], b["grid_cross"] - a["grid_cross"]
            parts["regrid_sq"], parts["regrid_cross"] = b["regrid_sq"] - a["regrid_sq"], b["regrid_cross"] - a["regrid_cross"]
            return parts, a["dynamic"].sum()
        res["excess"] = {}
        for other in ("B", "C"):
            rows = []
            for p in prompts + [None]:
                parts, den = excess(other, p)
                sums = {k: float(v.sum()) for k, v in parts.items()}
                assert abs(sums["linear"] + sums["fixed_increment"] + sums["dynamic_increment"] - sums["total"]) <= 1e-9 * max(den, 1e-30)
                rows.append([p or "all", den, sums["total"], sums["total"] / den, sums["linear"] / den, sums["fixed_increment"] / den,
                             sums["dynamic_increment"] / den, sums["grid_sq"] / den, sums["grid_cross"] / den, sums["regrid_sq"] / den, sums["regrid_cross"] / den])
            res["excess"][other] = {row[0]: row[1:] for row in rows}
            text.append(f"### {other} - A, split of the real-A4 squared error\n\nColumns after the raw amounts are shares of A's real-A4 SSE "
                        "(the denominator). total = linear + fixed-grid increment + dynamic increment; fixed-grid increment = grid sq + grid cross; "
                        "dynamic increment = regrid sq + regrid cross.\n\n" + table(
                ["prompt", "A real-A4 SSE", f"{other}-A raw", "total", "linear", "fixed-grid increment", "dynamic increment",
                 "grid sq", "grid cross", "regrid sq", "regrid cross"], rows))

        # 4. scale and offset released one at a time
        rows = []
        for name in "ABC":
            f, o, s, d = (total(f"{name}_{k}") for k in ("fixed", "offset_only", "scale_only", "dynamic"))
            rows.append([name, f, o - f, s - f, d - o - s + f, d - f])
        den = total("A_dynamic")
        for other in ("B", "C"):
            base, row = rows[0], rows["ABC".index(other)]
            rows.append([f"({other} - A) / A real-A4 SSE"] + [(row[i] - base[i]) / den for i in range(1, 6)])
        res["release"] = {row[0]: row[1:] for row in rows}
        text.append("### From the fixed grid to the dynamic grid: offset and scale released one at a time\n\n" + table(
            ["variant", "fixed grid F", "offset only - F", "scale only - F", "interaction", "D - F"], rows))

        # 5. rates
        rows = []
        heads = data[prompts[0]]["A_head_offset_changed"].shape[1]
        elements = heads * 128
        queries = sum(len(data[p]["query"]) for p in prompts)
        for name in "ABC":
            rows.append([name, total(f"{name}_codes_crossed_fixed") / (queries * elements), total(f"{name}_elements_outside_fixed_grid") / (queries * elements),
                         total(f"{name}_codes_changed_dynamic") / (queries * elements), total(f"{name}_head_offset_changed") / (queries * heads),
                         total(f"{name}_head_scale_changed") / (queries * heads), total(f"{name}_head_argmin_changed") / (queries * heads),
                         total(f"{name}_head_argmax_changed") / (queries * heads),
                         sum(float((data[p][f"{name}_head_dynamic"] == 0).sum()) for p in prompts) / (queries * heads),
                         total(f"{name}_direct_codes_differing") / (queries * elements)])
        res["rates"] = {row[0]: row[1:] for row in rows}
        text.append("### Rates (share of elements, or of query x head groups)\n\n" + table(
            ["variant", "codes crossed on the fixed grid", "elements outside the fixed grid", "codes changed, real A4", "offset changed", "scale changed",
             "arg-min channel changed", "arg-max channel changed", "groups with zero error after A4", "runtime output: elements differing after A4"], rows))

        # 6. worst 1% of queries
        rows = []
        for other in ("B", "C"):
            parts, den = excess(other)
            d = parts["total"]
            order = np.argsort(-d)
            top = order[:max(1, len(d) // 100)]
            positive = d[d > 0].sum()
            rows.append([f"{other} - A", len(d), float((d > 0).mean()), positive / den, d[d < 0].sum() / den, d.sum() / den, d[top].sum() / positive,
                         d[top].sum() / den, parts["linear"][top].sum() / den, parts["fixed_increment"][top].sum() / den, parts["dynamic_increment"][top].sum() / den])
        res["worst"] = {row[0]: row[1:] for row in rows}
        text.append("### Queries: where the excess sits\n\nShares of A's real-A4 SSE unless stated.\n\n" + table(
            ["difference", "queries", "share of queries with positive excess", "sum of positive excess", "sum of negative excess", "signed net",
             "top 1% of queries: share of all positive excess", "top 1%: amount", "top 1%: linear", "top 1%: fixed-grid increment", "top 1%: dynamic increment"], rows))

        # 7. heads and attention peakedness (before o_proj, so heads add)
        cat = lambda key: np.concatenate([data[p][key].astype(np.float64) for p in prompts])      # noqa: E731
        peak = cat("head_top1_outside")
        rows = []
        for h in range(heads):
            row = [f"head {h} (KV {h // (heads // 2)})", float(peak[:, h].mean())]
            for name in "ABC":
                l, f, d = (cat(f"{name}_head_{k}")[:, h].sum() for k in ("linear", "fixed", "dynamic"))
                row += [l, f / l, d / l]
            row += [cat("B_head_dynamic")[:, h].sum() / cat("A_head_dynamic")[:, h].sum()]
            rows.append(row)
        res["heads"] = {row[0]: row[1:] for row in rows}
        text.append("### Per head, before o_proj (squared error of the o_proj input, summed over queries)\n\n" + table(
            ["head", "mean largest outside-window weight", "A linear", "A F/L", "A D/L", "B linear", "B F/L", "B D/L", "C linear", "C F/L", "C D/L", "B/A after A4"], rows))
        rows = []
        for low, high in zip(PEAK[:-1], PEAK[1:]):
            pick = (peak >= low) & (peak < high)
            row = [f"[{low:g}, {min(high, 1):g})", float(pick.mean())]
            for name in "ABC":
                l, f, d = (cat(f"{name}_head_{k}")[pick].sum() for k in ("linear", "fixed", "dynamic"))
                row += [l, f / max(l, 1e-300), d / max(l, 1e-300)]
            row += [cat("B_head_dynamic")[pick].sum() / max(cat("A_head_dynamic")[pick].sum(), 1e-300),
                    float((cat("A_head_dynamic")[pick] == 0).mean()) if pick.any() else float("nan"),
                    float((cat("B_head_dynamic")[pick] == 0).mean()) if pick.any() else float("nan"),
                    (cat("B_head_dynamic")[pick].sum() - cat("A_head_dynamic")[pick].sum()) / (cat("B_head_dynamic").sum() - cat("A_head_dynamic").sum())]
            rows.append(row)
        res["peakedness"] = {row[0]: row[1:] for row in rows}
        text.append("### By the largest attention weight on one source outside the window (query x head groups)\n\n" + table(
            ["largest outside weight", "share of groups", "A linear", "A F/L", "A D/L", "B linear", "B F/L", "B D/L", "C linear", "C F/L", "C D/L",
             "B/A after A4", "A: groups with zero error after A4", "B: same", "share of the head-level B - A excess"], rows))

        # 7b. the difference from nearest rounding, before and after A4
        if f"B_gap_linear" in data[prompts[0]]:
            rows = []
            for other in ("B", "C"):
                excess_raw = total(f"{other}_dynamic") - total("A_dynamic")
                gl, gf, gd, gc = (total(f"{other}_gap_{k}") for k in ("linear", "fixed", "dynamic", "cross"))
                assert abs(gd + gc - excess_raw) <= 1e-6 * total("A_dynamic")
                rows.append([other, gl, gf, gd, gf / gl, gd / gl, gc, excess_raw, gd / total("A_dynamic"), gc / total("A_dynamic"),
                             float(np.concatenate([data[p][f"{other}_head_gap_unchanged_by_a4"] for p in prompts]).mean())])
            res["gap"] = {row[0]: row[1:] for row in rows}
            text.append("### The difference from nearest rounding, before and after A4\n\n"
                        "gap = x_j - x_A (the codes that the variant changes, weighted by attention). Projected squared error of the gap before A4, "
                        "after the fixed grid and after the real A4; j's real-A4 SSE minus A's = gap after A4 + cross term with A's error after A4.\n\n" + table(
                ["variant", "gap, linear", "gap, fixed grid", "gap, real A4", "fixed / linear", "real A4 / linear", "cross term with A", "j - A (raw)",
                 "gap after A4 / A real-A4 SSE", "cross / A real-A4 SSE", "share of query x head groups whose gap passes A4 unchanged"], rows))
            rows = []
            for low, high in zip(PEAK[:-1], PEAK[1:]):
                pick = (peak >= low) & (peak < high)
                row = [f"[{low:g}, {min(high, 1):g})"]
                for other in ("B", "C"):
                    gl, gd, gc = (cat(f"{other}_head_gap_{k}")[pick].sum() for k in ("linear", "dynamic", "cross"))
                    row += [gl, gd / max(gl, 1e-300), gc / max(gl, 1e-300), float(cat(f"{other}_head_gap_unchanged_by_a4")[pick].mean()) if pick.any() else float("nan")]
                row.append(cat("B_head_gap_linear")[pick].sum() / max(cat("C_head_gap_linear")[pick].sum(), 1e-300))
                rows.append(row)
            res["gap_by_peakedness"] = {row[0]: row[1:] for row in rows}
            text.append("By the largest outside-window attention weight, per head before o_proj:\n\n" + table(
                ["largest outside weight", "B gap linear", "B gap after A4 / linear", "B cross / linear", "B groups unchanged by A4",
                 "C gap linear", "C gap after A4 / linear", "C cross / linear", "C groups unchanged by A4", "B gap / C gap (linear)"], rows))

        # 8. mean (per head) and the rest, each projected alone
        rows = []
        for name in "ABC":
            rows.append([name] + [total(f"{name}_{stage}_{part}") for stage in ("linear", "fixed", "dynamic") for part in ("dc", "ac")])
        res["dc_ac"] = {row[0]: row[1:] for row in rows}
        text.append("### Head-mean part and the rest of the pre-projection error, each projected alone (they do not add: cross term left out)\n\n" + table(
            ["variant", "linear mean", "linear rest", "fixed mean", "fixed rest", "real A4 mean", "real A4 rest"], rows))

        # 9. path checks
        checks = {p: meta["prompts"][p]["checks"][str(layer)] for p in prompts}
        res["checks"] = checks
        text.append("### Path checks\n\n" + table(
            ["prompt", "o_proj inputs compared (elements)", "differing from A4(runtime output of A)", "dynamic replica mismatches",
             "max |runtime output - (star + delta)|", "max |runtime V* output - star|", "elements where A4(runtime V*) != A4(star)"],
            [[p, c["o_proj_inputs_compared"], c["o_proj_input_elements_differing"], c["dynamic_replica_mismatches"],
              c["max_abs_direct_minus_star_plus_delta"], c["max_abs_runtime_star_minus_star"], total("star_runtime_codes_differing", p)]
             for p, c in checks.items()]))
    (EXP / "runs/v_rounding/report/a4_diag.md").write_text("\n".join(text))
    (EXP / "runs/v_rounding/report/a4_diag.json").write_text(json.dumps(result, indent=1, default=float))
    print("\n".join(text))


if __name__ == "__main__":
    main()
