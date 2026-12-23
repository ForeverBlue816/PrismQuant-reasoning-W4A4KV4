#!/usr/bin/env python3
"""Mechanism analysis of the R1 sensitivity (configs/dar/amendment_6.json, exploratory and descriptive). CPU only.

  dar_mech_report.py --model m2        -> runs/dar/report/mech_<model>.{md,json}

(a) existing statistics, runs/dar/zero/<model>/sel: per layer and entry the share of the current target (w_now) and of
    future targets (w - w_now) in the joint weight; concentration; which tokens the top 1% of the sources are.
(b) runs/dar/mech/<model> (scripts/dar_mech.py), if present: the joint weight by prediction distance and, at the q/k/v
    entry, by path (q, k, v and the cross terms); checks against the existing w and w_now.
(c) the same files: attention a position receives from later positions against its future weight.

Per question: sums over its windows divided by its targets; then the mean over the questions. Intervals: bootstrap
over questions, 20,000 resamples, seed 20261221.
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

EXP = Path(__file__).resolve().parents[2]
RESAMPLES, SEED = 20000, 20261221
CLASSES = ("0", "1-8", "9-32", "33-128", "129-512", ">512")
PAIRS = (("q", "q"), ("k", "k"), ("v", "v"), ("q", "k"), ("q", "v"), ("k", "v"))


def interval(values: np.ndarray, weights: np.ndarray | None = None) -> tuple[float, float, float]:
    """Ratio of means (values / weights) or mean over questions, with a bootstrap over questions."""
    rng = np.random.default_rng(SEED)
    index = rng.integers(0, len(values), size=(RESAMPLES, len(values)))
    if weights is None:
        stat, point = values[index].mean(1), float(values.mean())
    else:
        stat, point = values[index].sum(1) / weights[index].sum(1), float(values.sum() / weights.sum())
    low, high = np.percentile(stat, [2.5, 97.5])
    return point, float(low), float(high)


def fmt(triple, digits: int = 3) -> str:
    return f"{triple[0]:.{digits}f} [{triple[1]:.{digits}f}, {triple[2]:.{digits}f}]"


def ranks(x: np.ndarray) -> np.ndarray:
    order = np.argsort(x, kind="stable")
    out = np.empty(len(x))
    out[order] = np.arange(len(x))
    return out


def spearman(a: np.ndarray, b: np.ndarray) -> float:
    ra, rb = ranks(a), ranks(b)
    ra, rb = ra - ra.mean(), rb - rb.mean()
    return float((ra * rb).sum() / max(np.sqrt((ra ** 2).sum() * (rb ** 2).sum()), 1e-30))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="m2")
    cli = parser.parse_args()
    model = cli.model
    rows = [json.loads(line) for line in open(EXP / f"data/dar/{model}_selection.jsonl") if line.strip()]
    sel, mech = EXP / f"runs/dar/zero/{model}/sel", EXP / f"runs/dar/mech/{model}"
    have_mech = (mech / "DONE").exists()
    lines = [f"# Where the sensitivity of the R1 entries comes from ({model.upper()}, {len(rows)} selection questions)", "",
             "Exploratory and descriptive (configs/dar/amendment_6.json). Floating-point model; weight of a source = squared",
             "gradient of the log-probability of sampled targets with respect to the entry's input, as in DAR-Zero.", ""]
    result: dict = {"model": model}

    # ---------------------------------------------------------------- (a) existing statistics ---------------------
    per_question = []                 # [L, 2] sums of w and of w_now, divided by the question's targets
    token_weight = defaultdict(lambda: np.zeros(3))          # token id -> [future q/k/v weight in the top 1%, count in the top 1%, count]
    region = np.zeros((2, 2))         # [prompt, generated] x [future weight, sources]
    top_share = []
    first = np.zeros((2, 2))          # [q/k/v, gate/up] x [future weight at position 0 of the sequence, future weight of all sources]
    WHERE = ("position 0", "rest of the prompt", "generated tokens")
    iso_names, diag_names = ("c0", "all", "layer", "dar"), ("c0", "f:zero_all", "f:zero_layer", "f:zero_dar")
    iso_q, diag_q, residual0 = [], [], {name: [] for name in iso_names}      # per question [candidates, entries, where]
    windows_w = {}                    # (id, window) -> per-source arrays for (c) and the checks
    for row in rows:
        total, now, targets = 0, 0, 0
        iso_parts, diag_parts = np.zeros((len(iso_names), 2, 3)), np.zeros((len(diag_names), 2, 3))
        for path in sorted(sel.glob(f"{row['id']}_w*.npz")):
            data = np.load(path)
            sources, start = int(data["sources"]), int(data["start"])
            targets += int(data["hi"]) - int(data["lo"])
            if sources == 0:
                continue
            # the prediction and the measured-error estimate by where the source is (existing arrays, no new rotation)
            positions = np.arange(start, start + sources)
            where = np.where(positions == 0, 0, np.where(positions < row["measure_start"], 1, 2))
            w_full = data["w"].mean(0)[:, :, :sources].astype(np.float64)
            x2, names, real = data["x2"][:, :, :sources].astype(np.float64), list(data["names"]), list(data["real"])
            for c, name in enumerate(iso_names):
                per_source = (w_full * (x2 - data["xu2"][names.index(name)][:, :, :sources])).sum(0)       # [2, sources]
                for part in range(3):
                    iso_parts[c, :, part] += per_source[:, where == part].sum(-1)
                if start == 0:
                    residual0[name].append(float(1 - data["xu2"][names.index(name)][:, 0, 0].sum() / x2[:, 0, 0].sum()))
            for c, name in enumerate(diag_names):
                per_source = np.square(data["z"][real.index(name)][:, :, :, :sources].astype(np.float64)).mean(0).sum(0)
                for part in range(3):
                    diag_parts[c, :, part] += per_source[:, where == part].sum(-1)
            w = data["w"].mean(0)[:, :, :sources].astype(np.float64)
            w_now = data["w_now"].mean(0)[:, :, :sources].astype(np.float64)
            total, now = total + w.sum(-1), now + w_now.sum(-1)
            future = np.clip(w - w_now, 0, None)
            windows_w[(row["id"], int(data["index"]))] = {"future": future.astype(np.float32), "now": w_now.astype(np.float32),
                                                          "w_sum": w.sum(-1), "now_sum": w_now.sum(-1), "targets": int(data["hi"]) - int(data["lo"])}
            for e in range(2):
                first[e] += [future[:, e, 0].sum() if start == 0 else 0.0, future[:, e].sum()]
            score = future[:, 0].sum(0)                                   # per source: future weight at the q/k/v entry, all layers
            cut = np.quantile(score, 0.99)
            top_share.append(score[score >= cut].sum() / max(score.sum(), 1e-30))
            ids = np.array(row["ids"][start:start + sources])
            for token, value, is_top in zip(ids, score, score >= cut):
                entry = token_weight[int(token)]
                entry[2] += 1
                if is_top:
                    entry[0] += value
                    entry[1] += 1
            generated = (np.arange(start, start + sources) >= row["measure_start"]).astype(int)
            for part in (0, 1):
                region[part] += [score[generated == part].sum(), int((generated == part).sum())]
        per_question.append((total / targets, now / targets))
        iso_q.append(iso_parts / targets)
        diag_q.append(diag_parts / targets)
    total = np.stack([item[0] for item in per_question])                 # [Q, L, 2]
    now = np.stack([item[1] for item in per_question])
    layers = total.shape[1]
    entry_share = [interval(total[:, :, e].sum(1), total.sum((1, 2))) for e in range(2)]
    now_share = [interval(now[:, :, e].sum(1), total[:, :, e].sum(1)) for e in range(2)]
    lines += ["## (a) Current against future targets (existing DAR-Zero statistics)", "",
              "| entry | share of the joint weight | of it from the current target | from future targets |", "|---|---|---|---|"]
    for e, name in enumerate(("q/k/v", "gate/up")):
        lines.append(f"| {name} | {fmt(entry_share[e])} | {fmt(now_share[e])} | {1 - now_share[e][0]:.3f} |")
    mean_total, mean_now = total.mean(0), now.mean(0)
    thirds = [range(0, layers // 3), range(layers // 3, 2 * layers // 3), range(2 * layers // 3, layers)]
    lines += ["", "| layers | q/k/v: share of the joint weight | current-target part | gate/up: share | current-target part |", "|---|---|---|---|---|"]
    for name, group in zip(("first third", "middle third", "last third"), thirds):
        group = list(group)
        lines.append(f"| {name} ({group[0]}-{group[-1]}) | {mean_total[group, 0].sum() / mean_total.sum():.3f} | "
                     f"{mean_now[group, 0].sum() / mean_total[group, 0].sum():.3f} | {mean_total[group, 1].sum() / mean_total.sum():.3f} | "
                     f"{mean_now[group, 1].sum() / mean_total[group, 1].sum():.3f} |")
    lines += ["", "Per layer (share of the joint weight / current-target part):", "", "| layer | q/k/v | gate/up |", "|---|---|---|"]
    for layer in range(layers):
        lines.append(f"| {layer} | {mean_total[layer, 0] / mean_total.sum():.4f} / {mean_now[layer, 0] / mean_total[layer, 0]:.2f} | "
                     f"{mean_total[layer, 1] / mean_total.sum():.4f} / {mean_now[layer, 1] / mean_total[layer, 1]:.2f} |")
    result["a"] = {"entry_share": entry_share, "current_share": now_share,
                   "per_layer_share": (mean_total / mean_total.sum()).tolist(), "per_layer_current": (mean_now / mean_total).tolist(),
                   "top1pct_share_of_future_qkv_weight_per_window_median": float(np.median(top_share))}
    # which tokens are the top 1% of the sources by future q/k/v weight
    sys.path.insert(0, str(EXP / "scripts"))
    try:
        import rq_common as rq
        from transformers import AutoTokenizer
        tokenizer = AutoTokenizer.from_pretrained(rq.snapshot_path(rq.MODELS[model]["id"]))
        decode = lambda token: repr(tokenizer.decode([token]))  # noqa: E731
    except Exception as error:      # the table is still useful with ids
        decode = lambda token: f"id {token}"  # noqa: E731
        lines.append(f"(tokenizer not loaded: {error!r})")
    all_top = sum(value[0] for value in token_weight.values())
    count_top, count_all = sum(value[1] for value in token_weight.values()), sum(value[2] for value in token_weight.values())
    lines += ["", f"Top 1% of the sources of a window by future q/k/v weight (summed over layers): median share of that weight "
              f"{np.median(top_share):.3f}. Tokens that hold most of the top-1% weight:", "",
              "| token | share of the top-1% weight | share of the top-1% sources | share of all sources |", "|---|---|---|---|"]
    table = []
    for token, value in sorted(token_weight.items(), key=lambda item: -item[1][0])[:15]:
        table.append({"token": decode(token), "weight_share": value[0] / all_top, "top_share": value[1] / count_top, "base_share": value[2] / count_all})
        lines.append(f"| `{table[-1]['token']}` | {table[-1]['weight_share']:.3f} | {table[-1]['top_share']:.3f} | {table[-1]['base_share']:.4f} |")
    lines += ["", f"Future q/k/v weight in the prompt part of the sources: {region[0, 0] / region[:, 0].sum():.3f} "
              f"(the prompt is {region[0, 1] / region[:, 1].sum():.3f} of the sources).", ""]
    lines += [f"Position 0 of the sequence (one source per question) holds {first[0, 0] / first[0, 1]:.3f} of the future weight of the q/k/v entry "
              f"and {first[1, 0] / first[1, 1]:.3f} of the future weight of the gate/up entry. Its input is the same vector in every sequence.", ""]
    result["a"]["position0_share_of_future_weight"] = {"qkv": float(first[0, 0] / first[0, 1]), "gateup": float(first[1, 0] / first[1, 1])}
    iso_q, diag_q = np.stack(iso_q), np.stack(diag_q)                       # [Q, candidates, entries, where]
    lines += ["Where the difference between R_layer and R_DAR comes from at the q/k/v entry (existing selection arrays):", "",
              "| quantity | position 0 | rest of the prompt | generated tokens |", "|---|---|---|---|"]
    attribution = {}
    for label, array, names_ in (("J_iso(R_layer) - J_iso(R_DAR), share", iso_q, iso_names), ("J_diag(R_layer) - J_diag(R_DAR), share (real INT4 error)", diag_q, diag_names)):
        a, b = [n for n in names_ if n.endswith("layer")][0], [n for n in names_ if n.endswith("dar")][0]
        difference = array[:, names_.index(a), 0] - array[:, names_.index(b), 0]        # [Q, where]
        cells = [interval(difference[:, part], difference.sum(1)) for part in range(3)]
        attribution[label] = cells
        lines.append(f"| {label} | " + " | ".join(fmt(cell) for cell in cells) + " |")
    for label, array, names_ in (("J_iso", iso_q, iso_names), ("J_diag (real INT4 error)", diag_q, diag_names)):
        for name in names_:
            values = array[:, names_.index(name), 0]
            cells = [interval(values[:, part], values.sum(1)) for part in range(3)]
            attribution[f"{label} of {name}"] = cells
            lines.append(f"| {label} of {name}: share by source | " + " | ".join(fmt(cell) for cell in cells) + " |")
    lines += ["", "Part of the squared norm of position 0's q/k/v input left outside the protected subspace (all layers): "
              + ", ".join(f"{name} {np.mean(values):.3f}" for name, values in residual0.items()) + ".", ""]
    result["a"]["attribution_by_source"] = attribution
    result["a"]["position0_residual_energy"] = {name: float(np.mean(values)) for name, values in residual0.items()}
    result["a"]["top_tokens"] = table
    result["a"]["prompt_share_of_future_weight"] = float(region[0, 0] / region[:, 0].sum())
    result["a"]["prompt_share_of_sources"] = float(region[0, 1] / region[:, 1].sum())

    # ---------------------------------------------------------------- (b) distance and path ------------------------
    if have_mech:
        gram_q, gate_q, check = [], [], {"w": [0.0, 0.0], "mech": [0.0, 0.0], "now": [0.0, 0.0], "mech0": [0.0, 0.0]}
        attention_rows = []
        for row in rows:
            gram, gate, targets = 0, 0, 0
            for path in sorted(mech.glob(f"{row['id']}_w*.npz")):
                data = np.load(path)
                scale = float(data["targets"]) / float(data["sampled"])
                gram, gate = gram + scale * data["gram"][0], gate + scale * data["gate"][0]
                targets += int(data["targets"])
                key = (row["id"], int(data["index"]))
                if key in windows_w:
                    existing = windows_w[key]
                    limited_q, limited_g = scale * data["gram"][1], scale * data["gate"][1]
                    check["mech"][0] += limited_q.sum(); check["mech"][1] += limited_g.sum()
                    check["mech0"][0] += limited_q[:, 0].sum(); check["mech0"][1] += limited_g[:, 0].sum()
                    check["w"][0] += existing["w_sum"][:, 0].sum(); check["w"][1] += existing["w_sum"][:, 1].sum()
                    check["now"][0] += existing["now_sum"][:, 0].sum(); check["now"][1] += existing["now_sum"][:, 1].sum()
                    # (c) received attention against the future weight, per layer of this window
                    received = data["received"]                                  # [L, 7, T]
                    sources = existing["future"].shape[-1]
                    far = received[:, 4:, :sources].sum(1)                        # read from more than 32 positions later
                    for layer in range(layers):
                        future, now_w = existing["future"][layer, 0], existing["now"][layer, 0]
                        if sources < 200:
                            continue
                        top = future >= np.quantile(future, 0.99)
                        attention_rows.append({
                            "layer": layer,
                            "rho_all": spearman(future, received[layer, 0, :sources]),
                            "rho_head": spearman(future, received[layer, 1, :sources]),
                            "rho_far": spearman(future, far[layer]),
                            "rho_now": spearman(now_w, received[layer, 0, :sources]),
                            "rho_gateup": spearman(existing["future"][layer, 1], received[layer, 0, :sources]),
                            "top_all": float(received[layer, 0, :sources][top].mean() / max(received[layer, 0, :sources].mean(), 1e-30)),
                            "top_far": float(far[layer][top].mean() / max(far[layer].mean(), 1e-30)),
                            "top_head": float(received[layer, 1, :sources][top].mean() / max(received[layer, 1, :sources].mean(), 1e-30))})
            gram_q.append(gram / targets)
            gate_q.append(gate / targets)
        gram_q, gate_q = np.stack(gram_q), np.stack(gate_q)                      # [Q, L, C, 3, 3], [Q, L, C]
        qkv_total = gram_q.sum((-1, -2))                                          # [Q, L, C]
        lines += ["## (b) By prediction distance (target position - source position, inside the 4096-token window)", "",
                  "| distance | q/k/v entry: share of its weight | gate/up entry: share of its weight |", "|---|---|---|"]
        distance = {"qkv": [], "gateup": []}
        for c, name in enumerate(CLASSES):
            a = interval(qkv_total[:, :, c].sum(1), qkv_total.sum((1, 2)))
            b = interval(gate_q[:, :, c].sum(1), gate_q.sum((1, 2)))
            distance["qkv"].append(a); distance["gateup"].append(b)
            lines.append(f"| {name} | {fmt(a)} | {fmt(b)} |")
        entry_b = interval(qkv_total.sum((1, 2)), qkv_total.sum((1, 2)) + gate_q.sum((1, 2)))
        lines += ["", f"q/k/v share of the joint weight by this estimate: {fmt(entry_b)} (existing probes: {fmt(entry_share[0])}).", "",
                  "Paths at the q/k/v entry (g = g_Q + g_K + g_V; diagonal terms ||g_p||^2 and cross terms 2 g_p . g_p' as shares of the entry's weight in the class):", "",
                  "| distance | Q | K | V | 2 Q.K | 2 Q.V | 2 K.V |", "|---|---|---|---|---|---|---|"]
        index = {"q": 0, "k": 1, "v": 2}
        paths = {}
        blocks = [(name, [c]) for c, name in enumerate(CLASSES)] + [("future (1 and more)", list(range(1, len(CLASSES)))), ("all", list(range(len(CLASSES))))]
        for name, group in blocks:
            denominator = qkv_total[:, :, group].sum((1, 2))
            cells = []
            for a, b in PAIRS:
                values = gram_q[:, :, group][..., index[a], index[b]].sum((1, 2)) * (1 if a == b else 2)
                cells.append(interval(values, denominator))
            paths[name] = cells
            lines.append(f"| {name} | " + " | ".join(fmt(cell) for cell in cells) + " |")
        lines += ["", "Paths of the future weight (distance 1 and more) by depth:", "", "| layers | share of the entry's future weight | Q | K | V | 2 Q.K | 2 Q.V | 2 K.V |", "|---|---|---|---|---|---|---|---|"]
        future_classes = list(range(1, len(CLASSES)))
        all_future = gram_q[:, :, future_classes].sum((1, 2, 3, 4))
        for name, group in zip(("first third", "middle third", "last third"), thirds):
            group = list(group)
            part = gram_q[:, group][:, :, future_classes]                         # [Q, layers, classes, 3, 3]
            denominator = part.sum((1, 2, 3, 4))
            cells = [interval(part[..., index[a], index[b]].sum((1, 2)) * (1 if a == b else 2), denominator) for a, b in PAIRS]
            lines.append(f"| {name} | {fmt(interval(denominator, all_future))} | " + " | ".join(fmt(cell) for cell in cells) + " |")
        lines += ["", "Checks against the existing probes on the same windows (sources of section 3 only): "
                  f"total weight, this estimate / existing w: q/k/v {check['mech'][0] / check['w'][0]:.3f}, gate/up {check['mech'][1] / check['w'][1]:.3f}; "
                  f"distance 0 / existing w_now: q/k/v {check['mech0'][0] / check['now'][0]:.3f}, gate/up {check['mech0'][1] / check['now'][1]:.3f}.", ""]
        result["b"] = {"distance": distance, "paths": paths, "qkv_entry_share": entry_b,
                       "check_total_over_w": [check["mech"][e] / check["w"][e] for e in range(2)],
                       "check_class0_over_w_now": [check["mech0"][e] / check["now"][e] for e in range(2)]}
        # ------------------------------------------------------------ (c) attention --------------------------------
        lines += ["## (c) Is a sensitive position one that later positions read?", "",
                  "Per layer and window: rank correlation over the sources between the weight of a source at that layer's q/k/v entry",
                  "and the attention it receives in that layer from later positions of the window (mean over heads). Median over windows;",
                  "the last column is the received attention of the top 1% of the sources by future weight over the mean of all sources.", "",
                  "| layers | future weight ~ attention received | ~ largest per-head sum | ~ received from more than 32 later | current-target weight ~ received | gate/up future weight ~ received | top 1%: received / mean | top 1%: from more than 32 later / mean |",
                  "|---|---|---|---|---|---|---|---|"]
        summary = {}
        for name, group in list(zip(("first third", "middle third", "last third"), thirds)) + [("all layers", range(layers))]:
            chosen = [item for item in attention_rows if item["layer"] in group]
            cell = {key: float(np.median([item[key] for item in chosen])) for key in ("rho_all", "rho_head", "rho_far", "rho_now", "rho_gateup", "top_all", "top_far")}
            summary[name] = cell
            lines.append(f"| {name} | {cell['rho_all']:.3f} | {cell['rho_head']:.3f} | {cell['rho_far']:.3f} | {cell['rho_now']:.3f} | "
                         f"{cell['rho_gateup']:.3f} | {cell['top_all']:.2f} | {cell['top_far']:.2f} |")
        lines.append("")
        result["c"] = summary
    else:
        lines += ["(b), (c): runs/dar/mech not complete yet.", ""]

    # ---------------------------------------------------------------- (d) the error by position of the source ------
    lines += ["## (d) Does the gain of R_DAR come from position 0?", "",
              "Existing A4-only KL of the selection stage (error at every source of the window), first windows against later windows.",
              "In a later window the earlier tokens, position 0 and the prompt among them, are a clean floating-point prefix.", "",
              "| windows | questions | entry | C0 | R_all | R_layer | R_DAR | R_DAR / R_layer | R_DAR / R_all | R_all / C0 |", "|---|---|---|---|---|---|---|---|---|---|"]
    split = {}
    for label, later in (("first", False), ("later", True)):
        sums, counts = [], []
        for row in rows:
            total, targets = np.zeros((6, 3)), 0
            for path in sorted(sel.glob(f"{row['id']}_w*.npz")):
                data = np.load(path)
                if (int(data["start"]) > 0) == later and int(data["hi"]) > int(data["lo"]):
                    total += data["kl_sum"]
                    targets += int(data["hi"]) - int(data["lo"])
                    real, configs = list(data["real"]), list(data["configs"])
            if targets:
                sums.append(total)
                counts.append(targets)
        sums, counts = np.stack(sums), np.array(counts, dtype=np.float64)
        split[label] = {}
        for entry in ("qkv", "gateup", "both"):
            k = configs.index(entry)
            value = {name: sums[:, real.index(key), k] for name, key in (("c0", "c0"), ("all", "f:zero_all"), ("layer", "f:zero_layer"), ("dar", "f:zero_dar"))}
            cell = {"kl": {name: float(v.sum() / counts.sum()) for name, v in value.items()}, "dar_over_layer": interval(value["dar"], value["layer"]),
                    "dar_over_all": interval(value["dar"], value["all"]), "all_over_c0": interval(value["all"], value["c0"])}
            split[label][entry] = cell
            lines.append(f"| {label} | {len(counts)} | {entry} | " + " | ".join(f"{cell['kl'][name]:.5f}" for name in ("c0", "all", "layer", "dar"))
                         + f" | {fmt(cell['dar_over_layer'])} | {fmt(cell['dar_over_all'])} | {fmt(cell['all_over_c0'])} |")
    lines.append("")
    result["d"] = {"window_split": split}
    first_dir = EXP / f"runs/dar/first/{model}"
    if (first_dir / "DONE").exists():
        files = [first_dir / f"{row['id']}.npz" for row in rows if (first_dir / f"{row['id']}.npz").exists()]
        data = [np.load(path) for path in files]
        rotations, masks, entries = list(data[0]["rotations"]), list(data[0]["masks"]), list(data[0]["entries"])
        kl = [d["kl"].astype(np.float64) for d in data]                                   # [rotations, masks, entries, targets]
        sums, counts = np.stack([k.sum(-1) for k in kl]), np.array([k.shape[-1] for k in kl], dtype=np.float64)
        check = json.loads((first_dir / "check.json").read_text())
        against = np.array([float(d["against_selection"]) for d in data])
        saved_sums = []
        for row, d in zip([row for row in rows if (first_dir / f"{row['id']}.npz").exists()], data):
            reference = np.load(EXP / f"runs/dar/zero/{model}/sel/{row['id']}_w0.npz")
            real, configs = list(reference["real"]), list(reference["configs"])
            saved_sums.append([[reference["kl_sum"][real.index(name), configs.index(entry)] for entry in entries] for name in rotations])
        pooled = float(np.abs(sums[:, :, 0].sum(0) / np.array(saved_sums).sum(0) - 1).max())
        lines += [f"Error at chosen sources only (scripts/dar_first.py, configs/dar/amendment_6a.json; first window of {len(files)} questions, "
                  f"{int(counts.sum())} targets). Check against the selection stage (mask 'all', same error and targets): the preset bound "
                  f"of 2% per sequence is **{'met' if check['passed'] else 'not met'}** (largest difference of one sequence "
                  f"{check['all_mask_against_selection_max_relative_difference']:.3f}). {int((against < 1e-9).sum())} of {len(files)} sequences are "
                  f"reproduced to 1e-9 (their selection pass ran on the same GPU model as this job); the others differ by "
                  f"{np.median(against[against >= 1e-9]) if (against >= 1e-9).any() else 0.0:.3f} in the median with either sign, and the KL summed "
                  f"over the {len(files)} sequences differs by at most {pooled:.3f} over rotations and entries. The dynamic INT4 rounding makes the "
                  "KL of a single sequence depend on the hardware's last bits; the tables below are means over sequences with paired intervals.", ""]
        result.setdefault("d", {})["check"] = {"preset_bound_met": bool(check["passed"]), "largest_difference_of_one_sequence": float(against.max()),
                                               "sequences_reproduced_to_1e-9": int((against < 1e-9).sum()), "pooled_largest_difference": pooled}
        masked = {}
        for entry in entries:
            e = entries.index(entry)
            lines += [f"Entry {entry}: mean KL per target.", "", "| R1 | " + " | ".join(masks) + " | not0 / all | only0 / all | notprompt / all |", "|---|" + "---|" * (len(masks) + 3)]
            masked[entry] = {}
            for name in rotations:
                value = sums[:, rotations.index(name), :, e]                               # [Q, masks]
                cell = {"kl": {mask: float(value[:, m].sum() / counts.sum()) for m, mask in enumerate(masks)},
                        **{f"{mask}_over_all": interval(value[:, masks.index(mask)], value[:, 0]) for mask in ("not0", "only0", "notprompt")}}
                masked[entry][name] = cell
                lines.append(f"| {name.split(':')[-1]} | " + " | ".join(f"{cell['kl'][mask]:.5f}" for mask in masks)
                             + " | " + " | ".join(fmt(cell[f"{mask}_over_all"]) for mask in ("not0", "only0", "notprompt")) + " |")
            lines += ["", "| ratio | " + " | ".join(masks) + " |", "|---|" + "---|" * len(masks)]
            for a, b in (("f:zero_dar", "f:zero_layer"), ("f:zero_dar", "f:zero_all"), ("f:zero_all", "c0")):
                cells = [interval(sums[:, rotations.index(a), m, e], sums[:, rotations.index(b), m, e]) for m in range(len(masks))]
                masked[entry][f"{a}/{b}"] = dict(zip(masks, cells))
                lines.append(f"| {a.split('_')[-1]} / {b.split('_')[-1]} | " + " | ".join(fmt(cell) for cell in cells) + " |")
            lines.append("")
        # by position of the target: the error at position 0 alone, under C0 and R_layer, q/k/v entry
        edges = [0, 512, 1024, 2048, 4096]
        lines += ["KL at the q/k/v entry by position of the target (error at position 0 only / error at every source):", "",
                  "| R1 | " + " | ".join(f"{a}-{b}" for a, b in zip(edges[:-1], edges[1:])) + " |", "|---|" + "---|" * (len(edges) - 1)]
        by_position = {}
        for name in rotations:
            c, cells = rotations.index(name), []
            for a, b in zip(edges[:-1], edges[1:]):
                numerator = denominator = 0.0
                for d, k in zip(data, kl):
                    position = np.arange(int(d["lo"]), int(d["hi"])) + 1                     # the predicted token's position
                    chosen = (position >= a) & (position < b)
                    numerator += k[c, masks.index("only0"), 0, chosen].sum()
                    denominator += k[c, 0, 0, chosen].sum()
                cells.append(numerator / max(denominator, 1e-30))
            by_position[name] = cells
            lines.append(f"| {name.split(':')[-1]} | " + " | ".join(f"{cell:.3f}" for cell in cells) + " |")
        lines.append("")
        result["d"]["masked"] = masked
        result["d"]["only0_share_by_target_position"] = by_position
    else:
        lines += ["Masked error (scripts/dar_first.py): not complete yet.", ""]
    out = EXP / "runs/dar/report"
    (out / f"mech_{model}.md").write_text("\n".join(lines))
    (out / f"mech_{model}.json").write_text(json.dumps(result, indent=1))
    print("\n".join(lines))


if __name__ == "__main__":
    main()
