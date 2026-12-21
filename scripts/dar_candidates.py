#!/usr/bin/env python3
"""Candidate R4 rotations from the construction sequences (task of 2026-12-21, section 6.1).

For every target layer the uncentered second moment S of the down_proj input x (original model, float32, the
reasoning tokens of the construction sequences) is accumulated exactly, in four disjoint parts:
(early | late half of each sequence's reasoning tokens) x (question subset A | B, alternating in hash order).
A candidate is the pipeline's own construction applied to one sum of parts:

    all    A + B, early + late      early  the early halves      late  the late halves
    qa     subset A                 qb     subset B

top-m eigenvectors of S (m = number of active reflectors of the C0 factor of that layer), Householder reflectors to
the anchors (act.reflectors_from_vectors), balanced permutation from the coordinate energies after the reflectors
(act.balanced_orders; the energies are diag(G S G^T), exact instead of the pipeline's token-stride sample), block
size and signs of C0. Same structure and the same run-time cost as the C0 factor. Files:
runs/dar/candidates/<model>/<name>/down_layer_XX.pt (act.RotationFactor.save).

The same five sums are formed for R1, the global rotation of the residual stream: second moment of the outputs of
input_layernorm pooled over all layers (the pipeline's definition), rank and block size of the C0 R1; <name>/r1.pt.

--probe-root DIR --tracks r4 r1 (section 6.2, configs/dar/amendment_3.json): only the two probe candidates are built.
S is accumulated again as above ('all'); T is the second moment of the stored probe gradients carried to the
quantizer's space (R4: W^T g of DIR/<model>_down; R1: w * g of DIR/<model>_gateup and <model>_qkv, w the RMSNorm
weight of the entry); the factor is built from 3 S / tr(S) + T / tr(T). gnow uses g_now, gfut uses g_fut.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import dar_perturb  # noqa: E402
import dar_wak  # noqa: E402
import rq_common as rq  # noqa: E402

SUMS = {"all": ("eA", "eB", "lA", "lB"), "early": ("eA", "eB"), "late": ("lA", "lB"), "qa": ("eA", "lA"), "qb": ("eB", "lB")}


def build_factor(act, second_moment: torch.Tensor, rank: int, b: int):
    """The pipeline's factor from a second-moment matrix [n, n] (float64, on the GPU)."""
    values, vectors = torch.linalg.eigh(second_moment)
    order = torch.argsort(values, descending=True)[:rank]
    top = vectors[:, order].float()
    reflectors, active, error = act.reflectors_from_vectors(top, b)
    half = act.apply_reflectors(second_moment.float(), reflectors, active)          # S G^T
    energies = act.apply_reflectors(half.T.contiguous(), reflectors, active).diagonal().clamp_min(0)   # diag(G S G^T)
    source, target = act.balanced_orders(energies.sqrt().unsqueeze(0), top.shape[1], b)
    factor = act.RotationFactor(n=top.shape[0], b=b, reflectors=reflectors, active=active,
                                source_order=source.to(top.device), target_order=target.to(top.device), anchor_error=error)
    info = {"rank": int(active.sum()), "anchor_error": float(error),
            "energy_in_top": float(values[order].clamp_min(0).sum() / values.clamp_min(0).sum()), "trace": float(values.sum())}
    return factor, top, info


def probe_candidates(cli, exp_root, out, model, rotations, rows, parts, r1_parts, tokens, meta) -> None:
    import numpy as np
    act, n, hidden = rotations.act, rotations.n, rotations.set.hidden
    root = exp_root / cli.probe_root
    ids = [row["id"] for row in rows]

    def gradients(site: str, key: str, layer: int) -> torch.Tensor:
        info = json.loads((root / f"{cli.model}_{site}" / "meta.json").read_text())
        if info["sequences"] != ids:
            raise ValueError(f"{site}: the probe was not run on these sequences")
        index = info["layers"].index(layer)
        return torch.cat([torch.tensor(np.load(root / f"{cli.model}_{site}" / f"{i}.npz")[key][:, index]).reshape(-1, hidden) for i in ids]).double().cuda()

    count_all = sum(tokens.values())
    record = {"command": " ".join(sys.argv), "tracks": cli.tracks, "mix": "3 S / tr(S) + T / tr(T)", "candidates": {}, "r1": {}}
    blocks = model.model.layers
    for name, key in (("gnow", "g_now"), ("gfut", "g_fut")):
        (out / name).mkdir(exist_ok=True)
        if "r4" in cli.tracks:
            for layer in cli.layers:
                c0 = rotations.set.r4[layer]
                rank, b = int(c0.active.sum()), int(c0.b)
                S = sum(parts[(layer, part)] for part in SUMS["all"]) / count_all
                v = gradients("down", key, layer) @ blocks[layer].mlp.down_proj.weight.double()          # rows: W^T g
                T = v.T @ v / v.shape[0]
                factor, top, info = build_factor(act, 3 * S / S.trace() + T / T.trace(), rank, b)
                top_s = torch.linalg.eigh(S).eigenvectors[:, -rank:].float()
                path = out / name / f"down_layer_{layer:02d}.pt"
                factor.save(path, {"source": f"scripts/dar_candidates.py {name}", "layer": layer, "gradients": int(v.shape[0])})
                x = torch.randn((4, n), device="cuda")
                forward, inverse = rotations.pair(f"f:{name}", layer)
                info.update(gradients=int(v.shape[0]), sha256=hashlib.sha256(path.read_bytes()).hexdigest(), c0_rank=rank, group=b,
                            round_trip=float((inverse(forward(x)) - x).norm() / x.norm()),
                            subspace_overlap_with_all=float((top.T @ top_s).square().sum() / rank),
                            share_of_T_in_top=float((T @ top.double()).mul(top.double()).sum() / T.trace()),
                            share_of_T_in_top_of_S=float((T @ top_s.double()).mul(top_s.double()).sum() / T.trace()))
                record["candidates"].setdefault(name, {})[str(layer)] = info
                del S, T, v
        if "r1" in cli.tracks:
            c0 = rotations.set.r1
            rank, group = int(c0.active.sum()), int(c0.b)
            S = sum(r1_parts[part] for part in SUMS["all"]) / (count_all * len(blocks))
            T = torch.zeros_like(S)
            total = 0
            for site in ("gateup", "qkv"):
                for layer in cli.layers:
                    weight = dar_perturb.site_modules(blocks[layer], site)[3].double()
                    v = gradients(site, key, layer) * weight
                    T += v.T @ v
                    total += v.shape[0]
            T /= total
            factor, top, info = build_factor(act, 3 * S / S.trace() + T / T.trace(), rank, group)
            top_s = torch.linalg.eigh(S).eigenvectors[:, -rank:].float()
            path = out / name / "r1.pt"
            factor.save(path, {"source": f"scripts/dar_candidates.py {name}", "gradients": total})
            x = torch.randn((4, hidden), device="cuda")
            forward, inverse = rotations.pair(f"f:{name}", 0, "r1")
            info.update(gradients=total, sha256=hashlib.sha256(path.read_bytes()).hexdigest(), c0_rank=rank, group=group,
                        round_trip=float((inverse(forward(x)) - x).norm() / x.norm()),
                        subspace_overlap_with_all=float((top.T @ top_s).square().sum() / rank),
                        share_of_T_in_top=float((T @ top.double()).mul(top.double()).sum() / T.trace()),
                        share_of_T_in_top_of_S=float((T @ top_s.double()).mul(top_s.double()).sum() / T.trace()))
            record["r1"][name] = info
    record.update({k: meta[k] for k in ("sequences", "tokens")}, **rq.environment_record())
    suffix = "_".join(cli.tracks)
    (out / f"meta_probe_{suffix}.json").write_text(json.dumps(record, indent=1, default=str))
    print(json.dumps(record, indent=1, default=str))
    (out / f"DONE_probe_{suffix}").write_text(time.strftime("%F %T"))


@torch.inference_mode()
def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="m1")
    parser.add_argument("--tag", default="c0")
    parser.add_argument("--sequences", required=True)
    parser.add_argument("--rows", type=int, nargs="*")
    parser.add_argument("--layers", type=int, nargs="+", required=True)
    parser.add_argument("--probe-root", help="directory with the outputs of scripts/dar_probe.py; builds gnow and gfut only")
    parser.add_argument("--tracks", nargs="+", default=["r4", "r1"], choices=["r4", "r1"])
    cli = parser.parse_args()
    exp_root = HERE.parent
    out = exp_root / "runs/dar/candidates" / cli.model
    out.mkdir(parents=True, exist_ok=True)
    from transformers import AutoModelForCausalLM, DynamicCache
    model = AutoModelForCausalLM.from_pretrained(rq.snapshot_path(rq.MODELS[cli.model]["id"]), torch_dtype=torch.float32).cuda().eval()
    rotations = dar_perturb.Rotations(cli.model, cli.tag, model.config, exp_root)
    act, n = rotations.act, rotations.n
    rows = dar_wak.load_rows(cli, exp_root)
    order = sorted(range(len(rows)), key=lambda i: hashlib.sha256(f"dar-20261221-{cli.model}-subset-{rows[i]['id']}".encode()).hexdigest())
    subset = {rows[i]["id"]: "AB"[rank % 2] for rank, i in enumerate(order)}
    parts = {(layer, key): torch.zeros((n, n), dtype=torch.float64, device="cuda") for layer in cli.layers for key in SUMS["all"]}
    tokens = {key: 0 for key in SUMS["all"]}
    state = {}

    def hook(layer):
        def run(_module, inputs):
            if state:
                x = inputs[0][0, state["low"]:state["high"]].double()
                for half, piece in (("e", x[:state["split"]]), ("l", x[state["split"]:])):
                    if piece.shape[0]:
                        parts[(layer, half + state["subset"])].addmm_(piece.T, piece)
        return run

    for layer in cli.layers:
        model.model.layers[layer].mlp.down_proj.register_forward_pre_hook(hook(layer))
    # R1: the pipeline pools the outputs of input_layernorm of every layer, equally by token (e14.calibrate_rotations)
    hidden = rotations.set.hidden
    r1_parts = {key: torch.zeros((hidden, hidden), dtype=torch.float64, device="cuda") for key in SUMS["all"]}

    def r1_hook(_module, _inputs, output):
        if state:
            x = output[0, state["low"]:state["high"]].double()
            for half, piece in (("e", x[:state["split"]]), ("l", x[state["split"]:])):
                if piece.shape[0]:
                    r1_parts[half + state["subset"]].addmm_(piece.T, piece)

    for block in model.model.layers:
        block.input_layernorm.register_forward_hook(r1_hook)
    started = time.time()
    for row in rows:
        ids = torch.tensor(row["ids"], dtype=torch.long)
        first, length = row["measure_start"], len(row["ids"])
        middle = first + (length - first) // 2
        cache = DynamicCache()
        for start in range(0, length, 512):
            piece = ids[start:start + 512].unsqueeze(0).to("cuda")
            low, high = max(first - start, 0), piece.shape[1]
            state.clear()
            if high > low:
                split = min(max(middle - start, low), high) - low
                state.update(low=low, high=high, split=split, subset=subset[row["id"]])
                tokens["e" + subset[row["id"]]] += split
                tokens["l" + subset[row["id"]]] += high - low - split
            positions = torch.arange(start, start + piece.shape[1], device="cuda").unsqueeze(0)
            cache = model.model(input_ids=piece, position_ids=positions, past_key_values=cache, use_cache=True).past_key_values
        state.clear()
        del cache
        print(f"[dar_candidates] {row['id']} {(time.time() - started) / 60:.1f} min", flush=True)
    meta = {"command": " ".join(sys.argv), "model": cli.model, "layers": cli.layers, "sequences": [row["id"] for row in rows],
            "subset": subset, "tokens": tokens, "candidates": {}, "started": time.strftime("%F %T"), **rq.environment_record()}
    if cli.probe_root:
        probe_candidates(cli, exp_root, out, model, rotations, rows, parts, r1_parts, tokens, meta)
        return
    tops = {}
    for layer in cli.layers:
        c0 = rotations.set.r4[layer]
        rank, b = int(c0.active.sum()), int(c0.b)
        sums = {name: sum(parts[(layer, key)] for key in keys) for name, keys in SUMS.items()}
        for name, total in sums.items():
            count = sum(tokens[key] for key in SUMS[name])
            factor, top, info = build_factor(act, total / count, rank, b)
            (out / name).mkdir(exist_ok=True)
            path = out / name / f"down_layer_{layer:02d}.pt"
            factor.save(path, {"source": f"scripts/dar_candidates.py {name}", "layer": layer, "rows": count})
            x = torch.randn((4, n), device="cuda")
            forward, inverse = rotations.pair(f"f:{name}", layer)
            info.update(tokens=count, sha256=hashlib.sha256(path.read_bytes()).hexdigest(), c0_rank=rank, group=b,
                        round_trip=float((inverse(forward(x)) - x).norm() / x.norm()),
                        norm_ratio=float(forward(x).norm() / x.norm()))
            tops[(layer, name)] = top
            meta["candidates"].setdefault(name, {})[str(layer)] = info
        for name in SUMS:      # squared cosines between the top subspaces of the candidates, relative to the rank
            meta["candidates"][name][str(layer)]["subspace_overlap_with_all"] = float(
                (tops[(layer, name)].T @ tops[(layer, "all")]).square().sum() / rank)
        del sums
    c0 = rotations.set.r1
    rank, group, layers_total = int(c0.active.sum()), int(c0.b), len(model.model.layers)
    meta["r1"] = {}
    r1_tops = {}
    for name, keys in SUMS.items():
        count = sum(tokens[key] for key in keys) * layers_total
        factor, top, info = build_factor(act, sum(r1_parts[key] for key in keys) / count, rank, group)
        path = out / name / "r1.pt"
        factor.save(path, {"source": f"scripts/dar_candidates.py {name}", "rows": count,
                           "definition": "top directions of the input_layernorm outputs pooled equally by token across all layers"})
        x = torch.randn((4, hidden), device="cuda")
        forward, inverse = rotations.pair(f"f:{name}", 0, "r1")
        info.update(rows=count, sha256=hashlib.sha256(path.read_bytes()).hexdigest(), c0_rank=rank, group=group,
                    round_trip=float((inverse(forward(x)) - x).norm() / x.norm()))
        r1_tops[name] = top
        meta["r1"][name] = info
    for name in SUMS:
        meta["r1"][name]["subspace_overlap_with_all"] = float((r1_tops[name].T @ r1_tops["all"]).square().sum() / rank)
    (out / "meta.json").write_text(json.dumps(meta, indent=1, default=str))
    print(json.dumps({"r4": meta["candidates"], "r1": meta["r1"]}, indent=1))
    (out / "DONE").write_text(time.strftime("%F %T"))


if __name__ == "__main__":
    main()
