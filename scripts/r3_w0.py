#!/usr/bin/env python3
"""Round 3, W0(a) and W0(b): decision weights on the calibration tokens and what they do to the rotation statistics.

W0(a)  BF16 (default attention) runs once over the calibration sequences; w_t = 1 - sum_i p_t(i)^2 with p_t the
       next-token distribution at position t (temperature 1, whole vocabulary). Saved as a [N, L] tensor.
W0(b)  In the same pass, at four depths (first block, 1/3, 2/3, last) and at the three sites whose statistics define
       the rotations, S = mean_t x_t x_t^T and S_w = sum_t w_t x_t x_t^T / sum_t w_t:

         r1    output of input_layernorm, width d (R1; the method pools this site over all layers: row "pooled")
         r2_v  output of v_proj, per head, width head_dim (R2)
         r4    input of down_proj, width of the MLP (R4)

       Reported: principal angles between the top-k eigenspaces of S and S_w (k = the rank nar_kmax uses at the site:
       width // 128 for r1 and r4, 1 for r2_v) and the relative Frobenius difference.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import rq_common as rq  # noqa: E402

GROUP = 128


class Moments:
    def __init__(self, width: int):
        self.plain = torch.zeros(width, width, dtype=torch.float64, device="cuda")
        self.weighted = torch.zeros(width, width, dtype=torch.float64, device="cuda")
        self.rows, self.weight = 0, 0.0

    def add(self, rows: torch.Tensor, weights: torch.Tensor) -> None:
        """rows [T, width] (any float dtype), weights [T]."""
        rows = rows.float()
        self.plain += (rows.T @ rows).double()
        scaled = rows * weights.float().sqrt().unsqueeze(1)
        self.weighted += (scaled.T @ scaled).double()
        self.rows += rows.shape[0]
        self.weight += float(weights.double().sum())

    def compare(self, rank: int) -> dict:
        plain, weighted = self.plain / self.rows, self.weighted / self.weight
        plain, weighted = (plain + plain.T) / 2, (weighted + weighted.T) / 2
        values, vectors = torch.linalg.eigh(plain)
        values_w, vectors_w = torch.linalg.eigh(weighted)
        top, top_w = vectors[:, -rank:], vectors_w[:, -rank:]
        cosines = torch.linalg.svdvals(top.T @ top_w).clamp(0, 1)
        angles = torch.rad2deg(torch.acos(cosines))
        trace, trace_w = plain.trace(), weighted.trace()
        return {
            "width": plain.shape[0], "rank": rank, "rows": self.rows,
            "principal_angle_max_deg": float(angles.max()), "principal_angle_mean_deg": float(angles.mean()),
            "principal_angle_median_deg": float(angles.median()),
            "angles_above_10_deg": int((angles > 10).sum()), "angles_above_45_deg": int((angles > 45).sum()),
            "relative_frobenius": float((weighted - plain).norm() / plain.norm()),
            "relative_frobenius_unit_trace": float((weighted / trace_w - plain / trace).norm() / (plain / trace).norm()),
            "trace_ratio_weighted_over_plain": float(trace_w / trace),
            "top_k_energy_share_plain": float(values[-rank:].sum() / trace),
            "top_k_energy_share_weighted": float(values_w[-rank:].sum() / trace_w),
            # share of the weighted statistic's energy inside the unweighted top-k space, against its own top-k space
            "weighted_energy_in_plain_space": float((top.T @ weighted @ top).trace() / trace_w),
        }


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True, choices=list(rq.MODELS))
    parser.add_argument("--tokens", required=True, help="[N, L] calibration tokens")
    parser.add_argument("--weights-out", required=True, help=".pt: {'w': [N, L] float32, 'p_max': [N, L] float32}")
    parser.add_argument("--out", required=True, help="JSON report")
    parser.add_argument("--limit", type=int)
    cli = parser.parse_args()
    exp_root = Path(__file__).resolve().parent.parent
    from transformers import AutoModelForCausalLM
    path = rq.snapshot_path(rq.MODELS[cli.model]["id"])
    model = AutoModelForCausalLM.from_pretrained(path, torch_dtype=torch.bfloat16).cuda().eval()
    tokens = torch.load(exp_root / cli.tokens, map_location="cpu", weights_only=True)[:cli.limit]
    layers = model.model.layers
    count = len(layers)
    depths = {"first": 0, "one third": round((count - 1) / 3), "two thirds": round(2 * (count - 1) / 3), "last": count - 1}
    config = model.config
    head_dim = config.hidden_size // config.num_attention_heads
    captured: dict[tuple[str, int], torch.Tensor] = {}
    handles = []
    for index, block in enumerate(layers):
        handles.append(block.input_layernorm.register_forward_hook(
            lambda _m, _i, output, index=index: captured.__setitem__(("r1", index), output[0])))
        if index in depths.values():
            handles.append(block.self_attn.v_proj.register_forward_hook(
                lambda _m, _i, output, index=index: captured.__setitem__(("r2_v", index), output[0])))
            handles.append(block.mlp.down_proj.register_forward_pre_hook(
                lambda _m, inputs, index=index: captured.__setitem__(("r4", index), inputs[0][0])))
    moments = {("r1", "pooled"): Moments(config.hidden_size)}
    for index in depths.values():
        moments[("r1", index)] = Moments(config.hidden_size)
        moments[("r2_v", index)] = Moments(head_dim)
        moments[("r4", index)] = Moments(config.intermediate_size)
    weights = torch.zeros(tokens.shape, dtype=torch.float32)
    top = torch.zeros(tokens.shape, dtype=torch.float32)
    started = time.time()
    for row in range(tokens.shape[0]):
        captured.clear()
        hidden = model.model(input_ids=tokens[row:row + 1].cuda(), use_cache=False).last_hidden_state[0]
        for start in range(0, hidden.shape[0], 1024):
            p = torch.softmax(model.lm_head(hidden[start:start + 1024]).float(), dim=-1)
            weights[row, start:start + 1024] = (1 - p.pow(2).sum(-1)).cpu()
            top[row, start:start + 1024] = p.max(-1).values.cpu()
        w = weights[row].cuda()
        for (site, index), value in captured.items():
            if site == "r1":
                moments[("r1", "pooled")].add(value, w)
            if (site, index) not in moments:
                continue
            if site == "r2_v":      # every head of the token is a row with the token's weight
                heads = value.shape[-1] // head_dim
                moments[(site, index)].add(value.reshape(-1, head_dim), w.repeat_interleave(heads))
            else:
                moments[(site, index)].add(value, w)
        print(f"[w0] {row + 1}/{tokens.shape[0]} mean w {float(weights[row].mean()):.4f} "
              f"{(time.time() - started) / 60:.1f} min", flush=True)
    for handle in handles:
        handle.remove()
    out = exp_root / cli.weights_out
    out.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"w": weights, "p_max": top}, out)
    flat = np.sort(weights.numpy().ravel().astype(np.float64))[::-1]
    cumulative = np.cumsum(flat) / flat.sum()
    quantiles = [1, 5, 10, 25, 50, 75, 85, 90, 95, 99]
    report = {
        "model": cli.model, "tokens": cli.tokens, "sequences": int(tokens.shape[0]), "length": int(tokens.shape[1]),
        "definition": "w_t = 1 - sum_i p_t(i)^2, BF16 next-token distribution at position t, temperature 1",
        "w": {"mean": float(flat.mean()), "std": float(flat.std()),
              "quantiles": {str(q): float(np.percentile(flat, q)) for q in quantiles},
              "share_below_0.01": float((flat < 0.01).mean()), "share_below_0.1": float((flat < 0.1).mean()),
              "share_above_0.5": float((flat > 0.5).mean()),
              "histogram_20_bins_0_1": np.histogram(flat, bins=20, range=(0, 1))[0].tolist(),
              "weight_share_of_top_positions": {f"{share}%": float(cumulative[int(len(flat) * share / 100) - 1])
                                                for share in (1, 5, 10, 15, 25, 50)},
              "mean_by_position_1k": [float(weights[:, start:start + 1024].mean()) for start in range(0, tokens.shape[1], 1024)]},
        "p_max": {"mean_one_minus_p_max": float(1 - top.mean()), "share_below_0.5": float((top < 0.5).float().mean())},
        "depths": depths, "sites": [],
        "statistics_dtype": "activations of the BF16 forward pass, accumulated in float64",
        "command": " ".join(sys.argv), **rq.environment_record()}
    for (site, index), moment in moments.items():
        rank = 1 if site == "r2_v" else moment.plain.shape[0] // GROUP
        depth = next((name for name, value in depths.items() if value == index), "all layers pooled")
        report["sites"].append({"site": site, "layer": index, "depth": depth, **moment.compare(rank)})
        print(f"[w0] {site} {index}: {report['sites'][-1]}", flush=True)
    (exp_root / cli.out).parent.mkdir(parents=True, exist_ok=True)
    (exp_root / cli.out).write_text(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
