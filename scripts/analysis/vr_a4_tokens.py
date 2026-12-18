#!/usr/bin/env python3
"""A4 diagnostic, layer 0: which source tokens carry the peaked far attention, and how many codes each rounding rule
changes on them. For query x head groups whose largest outside-window attention weight is at least 0.99, the gap that
survives A4 is predicted as w^2 x (codes changed on that source token) x scale^2 (every changed code moves by one step).
Writes runs/v_rounding/report/a4_tokens.{md,json}."""
from __future__ import annotations

import collections
import json
import sys
from pathlib import Path

import numpy as np

EXP = Path(__file__).resolve().parents[2]
ROOT = EXP / "runs/v_rounding/a4_diag"
sys.path.insert(0, str(EXP / "scripts"))


def main() -> None:
    meta = json.loads((ROOT / "meta.json").read_text())
    prompts = list(meta["prompts"])
    names = ("B", "C", "C1", "C2")
    out = {}
    text = ["# A4 diagnostic: source tokens behind the peaked far attention\n"]
    try:
        import rq_common as rq
        from transformers import AutoTokenizer
        tokenizer = AutoTokenizer.from_pretrained(rq.snapshot_path(rq.MODELS["m1"]["id"]))
    except Exception:  # noqa: BLE001
        tokenizer = None
    for layer in meta["layers"]:
        predicted = {name: 0.0 for name in names}
        measured = {name: 0.0 for name in ("B", "C")}
        by_token = collections.defaultdict(lambda: {"groups": 0, "positions": set(), **{name: 0.0 for name in names}})
        all_tokens = {name: [0.0, 0.0] for name in names}
        groups = total_groups = 0
        position0 = 0
        for p in prompts:
            d = np.load(ROOT / f"{p}_L{layer}.npz")
            t = np.load(ROOT / f"{p}_L{layer}_tokens.npz")
            peak, source = d["head_top1_outside"], d["head_top1_source"]
            heads = peak.shape[1]
            kv = np.arange(heads) // (heads // t["scale"].shape[0])
            pick = peak >= 0.99
            total_groups += pick.size
            groups += int(pick.sum())
            q, h = np.nonzero(pick)
            src, k, w = source[q, h], kv[h], peak[q, h].astype(np.float64)
            position0 += int((src == 0).sum())
            scale2 = t["scale"].astype(np.float64)[k, src] ** 2
            for name in names:
                energy = w ** 2 * t[f"flips_{name}"][k, src] * scale2
                predicted[name] += float(energy.sum())
                for token, pos, e in zip(t["ids"][src], src, energy):
                    entry = by_token[int(token)]
                    entry[name] += float(e)
                    if name == "B":
                        entry["groups"] += 1
                        entry["positions"].add(int(pos))
                flips = t[f"flips_{name}"].astype(np.float64)
                all_tokens[name][0] += float(flips.sum())
                all_tokens[name][1] += float((flips * t["scale"].astype(np.float64) ** 2).sum())
            for name in measured:
                measured[name] += float(d[f"{name}_head_gap_dynamic"].astype(np.float64)[pick].sum())
        top = sorted(by_token.items(), key=lambda item: -item[1]["B"])[:12]
        rows = [[repr(tokenizer.decode([token])) if tokenizer else str(token), token, e["groups"], len(e["positions"])] + [e[name] for name in names] for token, e in top]
        out[str(layer)] = {"groups_at_least_0.99": groups, "share_of_groups": groups / max(total_groups, 1), "top1_source_is_position_0": position0,
                           "predicted_gap": predicted, "measured_gap_after_a4": measured,
                           "codes_changed_all_tokens": {name: v[0] for name, v in all_tokens.items()},
                           "scale2_weighted_codes_changed_all_tokens": {name: v[1] for name, v in all_tokens.items()}, "top_tokens": rows}
        text.append(f"\n## Layer {layer}\n\nGroups (query x head) with largest outside-window weight >= 0.99: {groups:,} ({groups / max(total_groups, 1):.2%}); "
                    f"their source is position 0 (the BOS token) in {position0:,}.\n")
        if not groups:
            continue
        text.append("| | B | C | C1 | C2 |\n|---|---|---|---|---|\n"
                    "| predicted gap energy in these groups: sum of w^2 x codes changed x scale^2 | " + " | ".join(f"{predicted[n]:.3f}" for n in names) + " |\n"
                    "| measured gap after the real A4 (per head, before o_proj) | " + " | ".join(f"{measured[n]:.3f}" if n in measured else "not run" for n in names) + " |\n"
                    "| codes changed, all tokens of the sequences (both KV heads) | " + " | ".join(f"{all_tokens[n][0]:,.0f}" for n in names) + " |\n"
                    "| same, weighted by scale^2 | " + " | ".join(f"{all_tokens[n][1]:.3f}" for n in names) + " |\n")
        text.append("\nSource tokens by their share of B's predicted gap:\n\n| token | id | groups | distinct positions | B | C | C1 | C2 |\n|---|---|---|---|---|---|---|---|\n"
                    + "\n".join("| " + " | ".join(f"{c:.3f}" if isinstance(c, float) else str(c) for c in row) + " |" for row in rows) + "\n")
    (EXP / "runs/v_rounding/report/a4_tokens.md").write_text("\n".join(text))
    (EXP / "runs/v_rounding/report/a4_tokens.json").write_text(json.dumps(out, indent=1))
    print("\n".join(text))


if __name__ == "__main__":
    main()
