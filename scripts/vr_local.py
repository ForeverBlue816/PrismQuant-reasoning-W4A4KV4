#!/usr/bin/env python3
"""V rounding, local replay (L1, L2 and rho of configs/v_rounding/freeze.json).

One teacher-forced forward pass of the C0 model with the pipeline's own V rounding (variant A), 512-token chunks.
At the frozen layers the attention call is intercepted: the rotated V before quantization, the attention weights
(queries, effective keys and mask of A) and the o_proj weight are fixed, and only V is replaced.

L1  per layer and KV head, for A, B, C, C1, C2: squared quantization error of V along the constant direction, along
    each sign direction and in total, against the real input and against the clipped input; clip rate; codes changed.
    Tokens: every token that is read outside the 32-token window by at least one query of the sequence.
L2  per layer: error of the attention output against V* (this layer's V not quantized), summed over the measured
    query positions with all heads and positions inside the norm: at the attention output, through the o_proj weight
    (frozen linear map), and through the real A4 of the o_proj input followed by o_proj.
rho per source token and KV head: with B the map from the token's V group to the later o_proj outputs (attention
    weights of the query heads sharing the KV head times the o_proj column blocks), rho = |B u|^2 / |B|_F^2 and the
    measured |B e|^2 of every variant; per token (B stacked over all measured queries that read the token outside the
    window) and per pair (single queries at two fixed offsets of every chunk, binned here).
Outputs per sequence: <out>/<id>.json (sums) and <out>/<id>.npz (per-token arrays, second moments of V).
"""
from __future__ import annotations

import argparse
import gzip
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import r2_measure as rm  # noqa: E402
import rq_common as rq  # noqa: E402

VARIANTS = (("A", "nearest", None), ("B", "joint", None), ("C", "signed", 0), ("C1", "signed", 1), ("C2", "signed", 2))
WINDOW, CHUNK, PAIR_OFFSETS = 32, 512, (127, 383)


class Sink:
    """Accumulators of one sequence at the frozen layers."""

    def __init__(self, layers, measure_start: int, length: int, base, vr, bins):
        self.layers, self.start, self.length, self.base, self.vr = set(layers), measure_start, length, base, vr
        self.bins = torch.tensor(bins, dtype=torch.float64)
        self.state: dict[int, dict] = {}

    def flips(self, layer: int, kv_heads: int, group: int, device) -> dict:
        out = {}
        for name, mode, seed in VARIANTS:
            out[name] = None if seed is None else torch.stack(
                [self.vr.sign_mask(seed, layer, head, group) for head in range(kv_heads)]).lt(0).view(1, kv_heads, 1, 1, group).to(device)
        return out

    def errors(self, layer: int, value: torch.Tensor, detail: bool = False):
        """Quantization error of every variant on value [1, kv_heads, T, g]."""
        group = value.shape[-1]
        flips = self.flips(layer, value.shape[1], group, value.device)
        out = {}
        for name, mode, _seed in VARIANTS:
            deq, info = self.vr.v_qdq(self.base, value, group, mode, flips[name], detail=True)
            out[name] = (deq - value, info) if detail else deq - value
        return out, flips

    @torch.inference_mode()
    def chunk(self, layer: int, module, first_query: int, weights: torch.Tensor, value: torch.Tensor) -> None:
        if layer not in self.layers:
            return
        device = value.device
        kv_heads, total, group = value.shape[1], value.shape[2], value.shape[3]
        heads = weights.shape[1]
        share = heads // kv_heads
        state = self.state.setdefault(layer, {
            "S": torch.zeros((kv_heads, self.length, share, share), dtype=torch.float64, device=device),
            "l2": {name: {"attention": 0.0, "linear": 0.0, "a4": 0.0, "linear_by_kv_head": [0.0] * kv_heads} for name, _, _ in VARIANTS},
            "reference": {"attention": 0.0, "linear": 0.0, "queries": 0}, "pairs": [], "value": None, "module": module})
        state["value"] = value                       # the last call holds the V of the whole sequence
        positions = first_query + torch.arange(weights.shape[2], device=device)
        measured = positions >= self.start
        if not bool(measured.any()):
            return
        source = torch.arange(total, device=device)
        outside = source.unsqueeze(0) <= positions[measured].unsqueeze(1) - WINDOW          # [Tm, T]: read outside the window
        w = weights[0][:, measured]                                                          # [heads, Tm, T]
        wq = (w * outside).view(kv_heads, share, -1, total)
        errors, _ = self.errors(layer, value)
        weight = module.o_proj.weight.float()

        def to_rows(per_head: torch.Tensor) -> torch.Tensor:      # [kv, share, Tm, g] -> [Tm, heads * g], heads ordered as repeat_kv
            return per_head.permute(2, 0, 1, 3).reshape(per_head.shape[2], heads * group)

        star = to_rows(torch.matmul(w.view(kv_heads, share, -1, total), value[0].unsqueeze(1)))     # attention output under V*
        star_a4 = self.base.dynamic_asym_int4(star, group)[0]
        state["reference"]["attention"] += float(star.double().square().sum())
        state["reference"]["linear"] += float((star @ weight.T).double().square().sum())
        state["reference"]["queries"] += int(measured.sum())
        for name, _, _ in VARIANTS:
            delta = to_rows(torch.matmul(wq, errors[name][0].unsqueeze(1)))                 # attention output error against V*
            entry = state["l2"][name]
            entry["attention"] += float(delta.double().square().sum())
            entry["linear"] += float((delta @ weight.T).double().square().sum())
            through = (self.base.dynamic_asym_int4(star + delta, group)[0] - star_a4) @ weight.T
            entry["a4"] += float(through.double().square().sum())
            for kv in range(kv_heads):
                columns = slice(kv * share * group, (kv + 1) * share * group)
                entry["linear_by_kv_head"][kv] += float((delta[:, columns] @ weight[:, columns].T).double().square().sum())
        x = wq.permute(0, 3, 1, 2).double()                                                  # [kv, T, share, Tm]
        state["S"][:, :total] += torch.matmul(x, x.transpose(-1, -2))
        local = torch.nonzero(measured).flatten()
        for offset in PAIR_OFFSETS:
            if offset < weights.shape[2] and bool(measured[offset]):
                row = int((local == offset).nonzero()[0])
                state["pairs"].append((first_query + offset, wq[:, :, row, :].float().cpu()))

    @torch.inference_mode()
    def finalize(self) -> tuple[dict, dict]:
        summary, arrays = {}, {}
        for layer, state in sorted(self.state.items()):
            value, module = state["value"], state["module"]
            device = value.device
            kv_heads, total, group = value.shape[1], value.shape[2], value.shape[3]
            share = module.o_proj.weight.shape[1] // group // kv_heads
            used = total - WINDOW                    # tokens 0 .. total-33 are read outside the window by a later query
            errors, flips = self.errors(layer, value, detail=True)
            u = torch.full((group,), group ** -0.5, dtype=torch.float64, device=device)
            directions = {"u": u.expand(kv_heads, group)}
            for name, _, seed in VARIANTS:
                if seed is not None:
                    directions[f"c{seed}"] = torch.where(flips[name].view(kv_heads, group), -u, u)
            v = value[0, :, :used].double()                                                  # [kv, used, g]
            l1 = {"tokens": used, "groups_per_kv_head": used,
                  "value_energy": {"total": v.square().sum((1, 2)).tolist(),
                                   **{key: (v * d.unsqueeze(1)).sum(-1).square().sum(1).tolist() for key, d in directions.items()}}}
            arrays[f"L{layer}_second_moment"] = torch.matmul(v.transpose(1, 2), v).float().cpu().numpy()
            for name, _, _ in VARIANTS:
                error, info = errors[name]
                e = error[0, :, :used].double()
                live = ~info["degenerate"][0, :, :used, 0, 0]
                y = info["y"][0, :, :used, 0].double()
                clipped_input = y.clamp(0, 15) * info["scale"][0, :, :used, 0].double() + info["zero"][0, :, :used, 0].double()
                e_clipped = (v + e) - clipped_input
                entry = {"total": e.square().sum((1, 2)).tolist(), "total_vs_clipped": e_clipped.square().sum((1, 2)).tolist(),
                         "codes_changed": ((info["codes"] != info["nearest"])[0, :, :used, 0].sum((1, 2))).tolist(),
                         "groups_changed": ((info["codes"] != info["nearest"])[0, :, :used, 0].any(-1).sum(1)).tolist(),
                         "clipped_elements": (((y < 0) | (y > 15)) & live.unsqueeze(-1)).sum((1, 2)).tolist(),
                         "degenerate_groups": (~live).sum(1).tolist()}
                for key, d in directions.items():
                    entry[key] = (e * d.unsqueeze(1)).sum(-1).square().sum(1).tolist()
                    entry[key + "_vs_clipped"] = (e_clipped * d.unsqueeze(1)).sum(-1).square().sum(1).tolist()
                l1[name] = entry
            # rho per source token: B stacked over the measured queries that read the token outside the window
            weight = module.o_proj.weight.double()
            blocks = weight.view(weight.shape[0], kv_heads, share, group).permute(1, 2, 0, 3)     # [kv, share, out, g]
            gram = torch.einsum("kjdc,kidc->kji", blocks, blocks)
            gram_dir = {key: torch.einsum("kjd,kid->kji", torch.einsum("kjdc,kc->kjd", blocks, d), torch.einsum("kjdc,kc->kjd", blocks, d))
                        for key, d in directions.items()}
            S = state["S"][:, :total]
            norm = (S * gram.unsqueeze(1)).sum((-1, -2))                                          # [kv, T]
            arrays[f"L{layer}_norm"] = norm.float().cpu().numpy()
            arrays[f"L{layer}_scale"] = errors["A"][1]["scale"][0, :, :, 0, 0].float().cpu().numpy()
            for key, g_dir in gram_dir.items():
                arrays[f"L{layer}_rho_{key}"] = ((S * g_dir.unsqueeze(1)).sum((-1, -2)) / norm.clamp_min(1e-300)).float().cpu().numpy()
            error_gram = {}
            for name, _, _ in VARIANTS:
                e = errors[name][0][0].double()                                                   # [kv, T, g]
                grams = []
                for begin in range(0, total, 2048):
                    mapped = torch.einsum("ktc,kjdc->ktjd", e[:, begin:begin + 2048], blocks)
                    grams.append(torch.matmul(mapped, mapped.transpose(-1, -2)))
                error_gram[name] = torch.cat(grams, dim=1)                                        # [kv, T, share, share]
                arrays[f"L{layer}_measured_{name}"] = (S * error_gram[name]).sum((-1, -2)).cpu().numpy()
            # single queries (pairs): binned by rho here
            edges = self.bins.to(device)
            scale2 = errors["A"][1]["scale"][0, :, :, 0, 0].double().square()
            table = {key: {"count": [0] * (len(edges) - 1), "weight": [0.0] * (len(edges) - 1),
                           **{name: [0.0] * (len(edges) - 1) for name, _, _ in VARIANTS}} for key in ("u", "c0")}
            zero_maps = pairs = 0
            for position, w in state["pairs"]:
                w = w.to(device).double()                                                         # [kv, share, T]
                span = position - WINDOW + 1                                                      # sources 0 .. position-32
                w = w[:, :, :span]
                den = torch.einsum("kjt,kji,kit->kt", w, gram, w)
                keep = den > 0
                zero_maps += int((~keep).sum())
                pairs += int(keep.sum())
                measured = {name: torch.einsum("kjt,ktji,kit->kt", w, error_gram[name][:, :span], w) for name, _, _ in VARIANTS}
                for key in ("u", "c0"):
                    rho = torch.einsum("kjt,kji,kit->kt", w, gram_dir[key], w) / den.clamp_min(1e-300)
                    index = torch.bucketize(rho.clamp(0, 1), edges[1:-1], right=True)
                    for b in range(len(edges) - 1):
                        pick = keep & (index == b)
                        table[key]["count"][b] += int(pick.sum())
                        table[key]["weight"][b] += float((scale2[:, :span] * den)[pick].sum())
                        for name, _, _ in VARIANTS:
                            table[key][name][b] += float(measured[name][pick].sum())
                    table[key].setdefault("weighted_rho", [0.0] * (len(edges) - 1))
                    for b in range(len(edges) - 1):
                        pick = keep & (index == b)
                        table[key]["weighted_rho"][b] += float((scale2[:, :span] * den * rho)[pick].sum())
            summary[str(layer)] = {"L1": l1, "L2": {"variants": state["l2"], "reference": state["reference"]},
                                   "pairs": {"queries": len(state["pairs"]), "pairs": pairs, "zero_maps": zero_maps, "bins": table},
                                   "tokens_never_read_outside_window": int((norm[0] <= 0).sum())}
        return summary, arrays


def load_sequences(cli, exp_root: Path, freeze: dict) -> list[dict]:
    if cli.set == "heldout":
        wanted = set(freeze["sets"]["heldout_diagnostic"]["ids"])
        rows = [json.loads(line) for line in open(exp_root / freeze["sets"]["heldout_diagnostic"]["file"]) if line.strip()]
        return [{"id": row["id"], "ids": row["ids"], "measure_start": row["measure_start"]} for row in rows if row["id"] in wanted]
    development = freeze["sets"]["development"]
    tokens = torch.load(exp_root / development["tokens"], map_location="cpu", weights_only=True)
    pool = {}
    with gzip.open(exp_root / "runs/e3/m1_pool_bf16/graded_traces.jsonl.gz", "rt") as handle:
        for line in handle:
            row = json.loads(line)
            pool[row["idx"]] = row["n_prompt_tokens"]
    rows = cli.rows if cli.rows is not None else development["small_sample_rows"]
    return [{"id": f"dev{development['pool_idx'][row]}", "ids": tokens[row].tolist(),
             "measure_start": pool[development["pool_idx"][row]]} for row in rows]


@torch.inference_mode()
def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--set", required=True, choices=["development", "heldout"])
    parser.add_argument("--rows", type=int, nargs="*", help="development: rows of the token tensor (default: the frozen small sample)")
    parser.add_argument("--limit", type=int, help="truncate every sequence to this many tokens (tests)")
    parser.add_argument("--out", required=True)
    cli = parser.parse_args()
    exp_root = Path(__file__).resolve().parent.parent
    freeze = json.loads((exp_root / "configs/v_rounding/freeze.json").read_text())
    out = exp_root / cli.out
    out.mkdir(parents=True, exist_ok=True)
    import pq_pipeline
    import pq_vround
    from nar import e14_w4a4kv4 as e14
    from nar import experiment as base

    os.environ["RQ_FAST_RUNTIME"] = "0"
    model, hooks, info = pq_pipeline.load_runtime("m1", "c0", "w4a4kv4_vnearest")
    settings = dict(activation_kind=hooks.activation_kind, quantize_kv=True)
    rotations = hooks.rotations
    hooks.close()

    class Capture(pq_vround.build(e14, base, "nearest")):
        sink = None

        def attention(self, module, query, key, value, attention_mask, **kwargs):
            self.v_keep_weights = True
            result = super().attention(module, query, key, value, attention_mask, **kwargs)
            if self.sink is not None:
                self.sink.chunk(self.layer_of[id(module)], module, key.shape[-2] - query.shape[-2], self.last_weights, value)
            self.last_weights = None
            return result

    capture = Capture(model, rotations, **settings)
    capture.install()
    # R2 and the constant vector: the direction that R2 sends to u, and what the rotation does to it step by step
    alignment = {}
    from nar import e19_qwen3_e2e as e19
    group = rotations.head_dim
    u = torch.full((1, group), group ** -0.5, device="cuda")
    for layer in freeze["layers"]:
        direction = e19.apply_transpose(rotations, "r2", layer, u)                           # R2^T u
        back = rotations.apply("r2", layer, direction)
        factor = rotations.r2[layer]
        from nar import activation_experiments as act
        reflected = act.apply_reflectors(direction.float(), factor.reflectors, factor.active)
        permuted = torch.empty_like(reflected)
        permuted[:, factor.target_order] = reflected[:, factor.source_order]
        alignment[str(layer)] = {
            "r2_rank": int(factor.active.sum()), "group": group, "block": factor.b,
            "cos2_R2(R2^T u)_with_u": float((back * u).sum() ** 2 / back.square().sum()),
            "after_reflectors_and_permutation_largest_squared_entry": float(permuted.square().max() / permuted.square().sum()),
            "slot_of_that_entry": int(permuted.abs().argmax()),
            "note": "R2 = Hadamard(signs * permute(reflect(x))): the preimage of the constant vector is a single slot before the "
                    "Hadamard step, the first slot of the block, which is where the protected direction is anchored"}
        arrays_direction = direction[0].float().cpu().numpy()
        np.save(out / f"r2_preimage_of_u_layer{layer}.npy", arrays_direction)
    meta = {"command": " ".join(sys.argv), "args": vars(cli), "checkpoint": info, "layers": freeze["layers"], "window": WINDOW,
            "chunk": CHUNK, "pair_offsets": PAIR_OFFSETS, "variants": [name for name, _, _ in VARIANTS], "r2_alignment": alignment,
            "started": time.strftime("%F %T"), **rq.environment_record()}
    (out / "meta.json").write_text(json.dumps(meta, indent=1, default=str))
    print(json.dumps(alignment, indent=1), flush=True)

    started = time.time()
    for count, row in enumerate(load_sequences(cli, exp_root, freeze)):
        target = out / f"{row['id']}.json"
        if target.exists():
            continue
        ids = row["ids"][:cli.limit] if cli.limit else row["ids"]
        sink = Capture.sink = Sink(freeze["layers"], row["measure_start"], len(ids), base, pq_vround, freeze["local_replay"]["rho"]["bins"])
        stepper = rm.Stepper(model)
        tensor = torch.tensor(ids, dtype=torch.long)
        for start in range(0, len(ids), CHUNK):
            stepper(tensor[start:start + CHUNK].unsqueeze(0), start)
        Capture.sink = None
        summary, arrays = sink.finalize()
        np.savez_compressed(out / f"{row['id']}.npz", **arrays)
        target.write_text(json.dumps({"id": row["id"], "tokens": len(ids), "measure_start": row["measure_start"], "layers": summary}))
        del sink, stepper
        torch.cuda.empty_cache()
        l2 = summary[str(freeze["layers"][1])]["L2"]["variants"]
        print(f"[local] {count + 1} {row['id']} {len(ids)} tokens; layer {freeze['layers'][1]} a4 error B/A "
              f"{l2['B']['a4'] / max(l2['A']['a4'], 1e-300):.4f} C/A {l2['C']['a4'] / max(l2['A']['a4'], 1e-300):.4f} "
              f"{(time.time() - started) / 60:.1f} min", flush=True)
    (out / "DONE").write_text(time.strftime("%F %T"))


if __name__ == "__main__":
    main()
