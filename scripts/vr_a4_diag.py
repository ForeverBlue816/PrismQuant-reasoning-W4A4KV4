#!/usr/bin/env python3
"""V rounding: why the projected error of joint rounding rises through the real A4 (diagnostic of 2026-12-18).

Development sequences (the frozen small sample), layer 0 (main) and layer 9 (control). One teacher-forced pass of the
C0 model with the pipeline's own V rounding; at the two layers the attention call is intercepted as in
scripts/vr_local.py: queries, effective keys, mask, attention weights, the 32-token window, o_proj and the query
positions are those of that pass, and only V changes. For A (nearest), B (joint) and C (signed, mask 0), against V*
(this layer's V not quantized):

  L  linear:        (x_j - x*) W^T
  F  fixed grid:    (Q*(x_j) - Q*(x*)) W^T, Q* = requantization on the A4 grid (scale, offset per head) of x*
  D  dynamic A4:    (Q(x_j) - Q(x*)) W^T, Q = the pipeline's dynamic_asym_int4 on groups of 128 (one head)

with x* = star (attention output under V*), x_j = star + delta_j, all heads projected together before squaring.
scripts/a4_split.py (supplied, unchanged) gives the additive split per query; kept in addition per query:
  offset_only, scale_only   D with only the offset, or only the scale, of the grid released (the other from x*)
  *_dc, *_ac                the pre-projection error split into its per-head mean and the rest, each projected alone
  direct                    D recomputed from the runtime's own attention output (quantized V plus the correction of
                            the recent window, the model's function called in each mode) instead of star + delta
  gap_*                     for B and C: the difference from nearest rounding (delta_j - delta_A, and the same after the
                            fixed grid and after the real A4), its projected squared error, and the cross term with A
  counts                    codes that cross on the fixed grid, elements outside it, heads whose offset / scale /
                            arg-min / arg-max channel changes, heads with no error left after A4
and per query and head (before o_proj, so heads add): squared error at the three stages, the largest attention
weight on a source outside the window and the attention mass outside the window.
Outputs: <out>/<id>_L<layer>.npz, <out>/meta.json, <out>/DONE.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import a4_split as split  # noqa: E402
import r2_measure as rm  # noqa: E402
import rq_common as rq  # noqa: E402
import vr_local  # noqa: E402

VARIANTS = (("A", "nearest", None), ("B", "joint", None), ("C", "signed", 0))
WINDOW, CHUNK = 32, 512


class Diag:
    def __init__(self, layers, measure_start: int, base, vr):
        self.layers, self.start, self.base, self.vr = set(layers), measure_start, base, vr
        self.rows: dict[int, dict[str, list]] = {layer: {} for layer in layers}
        self.pending: dict[int, torch.Tensor] = {}
        self.tokens: dict[int, dict] = {}
        self.checks = {layer: {"o_proj_inputs_compared": 0, "o_proj_input_elements_differing": 0, "o_proj_calls": 0,
                               "dynamic_replica_mismatches": 0, "max_abs_direct_minus_star_plus_delta": 0.0,
                               "max_abs_runtime_star_minus_star": 0.0} for layer in layers}

    def add(self, layer: int, key: str, value) -> None:
        if torch.is_tensor(value):
            value = value.detach().cpu().numpy()
        self.rows[layer].setdefault(key, []).append(np.asarray(value))

    @torch.inference_mode()
    def chunk(self, layer: int, module, first_query: int, weights: torch.Tensor, value: torch.Tensor, runtime: dict) -> None:
        """weights [1, heads, Tq, T]; value [1, kv, T, g]; runtime[name] = the model's attention output [1, Tq, heads, g]."""
        base, vr = self.base, self.vr
        device = value.device
        kv_heads, total, group = value.shape[1], value.shape[2], value.shape[3]
        heads, queries = weights.shape[1], weights.shape[2]
        share = heads // kv_heads
        dyn = lambda x: base.dynamic_asym_int4(x, group)[0]                      # noqa: E731
        direct_all = {name: out[0].reshape(queries, heads * group) for name, out in runtime.items()}
        self.pending[layer] = dyn(direct_all["A"])                               # what o_proj must receive in the real pass
        positions = first_query + torch.arange(queries, device=device)
        measured = positions >= self.start
        if not bool(measured.any()):
            return
        from transformers.models.llama.modeling_llama import repeat_kv
        source = torch.arange(total, device=device)
        outside = source.unsqueeze(0) <= positions[measured].unsqueeze(1) - WINDOW
        w = weights[0][:, measured]                                              # [heads, Tm, T]
        w4 = w.view(kv_heads, share, -1, total)
        wq = (w * outside).view(kv_heads, share, -1, total)
        weight = module.o_proj.weight.float()

        def to_rows(per_head: torch.Tensor) -> torch.Tensor:                     # [kv, share, Tm, g] -> [Tm, heads * g]
            return per_head.permute(2, 0, 1, 3).reshape(per_head.shape[2], heads * group)

        def per_head(vector: torch.Tensor) -> torch.Tensor:                      # [Tm, heads * g] -> [Tm, heads, g]
            return vector.view(vector.shape[0], heads, group)

        def sse(vector: torch.Tensor) -> torch.Tensor:                           # projected squared error per query
            return (vector @ weight.T).double().square().sum(1)

        def dc(vector: torch.Tensor) -> torch.Tensor:
            return per_head(vector).mean(-1, keepdim=True).expand(-1, -1, group).reshape(vector.shape)

        star = to_rows(torch.matmul(w4, value[0].unsqueeze(1)))
        star_a4 = dyn(star)
        grid = split.reference_grid(base, vr, star, group)                      # raises if the frozen grid is not the real A4 at x*
        _, info_star = vr.v_qdq(base, star, group, "nearest", detail=True)
        scale_star, zero_star, codes_star = grid[2], grid[3], info_star["codes"]
        star_runtime = torch.matmul(weights, repeat_kv(value, share)).transpose(1, 2)[0].reshape(queries, heads * group)[measured]
        star_runtime_a4 = dyn(star_runtime)
        check = self.checks[layer]
        check["max_abs_runtime_star_minus_star"] = max(check["max_abs_runtime_star_minus_star"], float((star_runtime - star).abs().max()))
        self.add(layer, "query", positions[measured])
        self.add(layer, "star_energy", sse(star))
        self.add(layer, "star_runtime_codes_differing", (star_runtime_a4 != star_a4).sum(1))
        self.add(layer, "head_top1_outside", (w * outside).amax(-1).T.float())   # [Tm, heads]
        self.add(layer, "head_mass_outside", (w * outside).sum(-1).T.float())
        self.add(layer, "head_top1_source", (w * outside).argmax(-1).T.int())                 # position of that source
        # per source token (whole context of this call; the last call of a sequence covers every token): codes that
        # each variant changes against nearest, and the INT4 scale of the token's group
        detail, _ = vr_local.Sink.errors(self, layer, value, detail=True)
        self.tokens[layer] = {"scale": detail["A"][1]["scale"][0, :, :, 0, 0].float().cpu().numpy()}
        for name in ("B", "C", "C1", "C2"):
            info = detail[name][1]
            self.tokens[layer][f"flips_{name}"] = (info["codes"] != info["nearest"]).sum(-1)[0, :, :, 0].int().cpu().numpy()
        del detail
        star_min, star_max = per_head(star).argmin(-1), per_head(star).argmax(-1)
        errors, _ = vr_local.Sink.errors(self, layer, value)
        for name, _, _ in VARIANTS:
            delta = to_rows(torch.matmul(wq, errors[name][0].unsqueeze(1)))
            x = star + delta
            fixed = split.fixed_qdq(x, grid)
            dynamic, info = vr.v_qdq(base, x, group, "nearest", detail=True)
            check["dynamic_replica_mismatches"] += int((dynamic != dyn(x)).sum())
            linear_v, fixed_v, dynamic_v = delta, fixed - star_a4, dynamic - star_a4
            rows = split.terms(linear_v @ weight.T, fixed_v @ weight.T, dynamic_v @ weight.T)
            split.check(rows)
            for key, column in rows.items():
                self.add(layer, f"{name}_{key}", column)
            self.add(layer, f"{name}_offset_only", sse(split.fixed_qdq(x, (base, group, scale_star, info["zero"])) - star_a4))
            self.add(layer, f"{name}_scale_only", sse(split.fixed_qdq(x, (base, group, info["scale"], zero_star)) - star_a4))
            for label, vector in (("linear", linear_v), ("fixed", fixed_v), ("dynamic", dynamic_v)):
                self.add(layer, f"{name}_{label}_dc", sse(dc(vector)))
                self.add(layer, f"{name}_{label}_ac", sse(vector - dc(vector)))
                self.add(layer, f"{name}_head_{label}", per_head(vector).double().square().sum(-1).float())
            xg = per_head(x)
            y_fixed = (xg - zero_star.view(-1, heads, 1)) / scale_star.view(-1, heads, 1)
            codes_fixed = torch.round(y_fixed).clamp(0, 15)
            star_codes = codes_star.view(-1, heads, group)
            self.add(layer, f"{name}_codes_crossed_fixed", (codes_fixed != star_codes).sum((1, 2)))
            self.add(layer, f"{name}_elements_outside_fixed_grid", ((y_fixed < 0) | (y_fixed > 15)).sum((1, 2)))
            self.add(layer, f"{name}_codes_changed_dynamic", (info["codes"].view(-1, heads, group) != star_codes).sum((1, 2)))
            offset_changed = (info["zero"].view(-1, heads) != zero_star.view(-1, heads))
            scale_changed = (info["scale"].view(-1, heads) != scale_star.view(-1, heads))
            self.add(layer, f"{name}_head_offset_changed", offset_changed)
            self.add(layer, f"{name}_head_scale_changed", scale_changed)
            self.add(layer, f"{name}_head_argmin_changed", xg.argmin(-1) != star_min)
            self.add(layer, f"{name}_head_argmax_changed", xg.argmax(-1) != star_max)
            self.add(layer, f"{name}_head_delta_at_star_min", per_head(delta).gather(-1, star_min.unsqueeze(-1)).squeeze(-1))
            self.add(layer, f"{name}_head_delta_at_star_max", per_head(delta).gather(-1, star_max.unsqueeze(-1)).squeeze(-1))
            self.add(layer, f"{name}_head_delta_abs", per_head(delta).abs().sum(-1))
            # the runtime's own output for this mode: quantized V plus the correction of the recent window
            direct = direct_all[name][measured]
            check["max_abs_direct_minus_star_plus_delta"] = max(check["max_abs_direct_minus_star_plus_delta"], float((direct - x).abs().max()))
            direct_a4 = dyn(direct)
            self.add(layer, f"{name}_direct", sse(direct_a4 - star_runtime_a4))
            self.add(layer, f"{name}_direct_codes_differing", (direct_a4 != dynamic).sum(1))
            # what separates the variant from nearest rounding, before and after A4: if nearest rounding of V passes
            # through A4 unchanged in effect, the error left after A4 is the difference of the codes from nearest
            if name == "A":
                nearest = {"delta": delta, "fixed": fixed, "dynamic": dynamic}
            else:
                gap = {key: value - nearest[key] for key, value in (("delta", delta), ("fixed", fixed), ("dynamic", dynamic))}
                base_error = nearest["dynamic"] - star_a4
                self.add(layer, f"{name}_gap_linear", sse(gap["delta"]))
                self.add(layer, f"{name}_gap_fixed", sse(gap["fixed"]))
                self.add(layer, f"{name}_gap_dynamic", sse(gap["dynamic"]))
                self.add(layer, f"{name}_gap_cross", 2 * ((base_error @ weight.T).double() * (gap["dynamic"] @ weight.T).double()).sum(1))
                self.add(layer, f"{name}_head_gap_linear", per_head(gap["delta"]).double().square().sum(-1).float())
                self.add(layer, f"{name}_head_gap_dynamic", per_head(gap["dynamic"]).double().square().sum(-1).float())
                self.add(layer, f"{name}_head_gap_cross", (2 * per_head(base_error).double() * per_head(gap["dynamic"]).double()).sum(-1).float())
                self.add(layer, f"{name}_head_gap_unchanged_by_a4", ((gap["dynamic"] - gap["delta"]).abs() <= 1e-6 * star.abs().amax()).view(-1, heads, group).all(-1))

    def flips(self, layer, kv_heads, group, device):                              # used by vr_local.Sink.errors
        return vr_local.Sink.flips(self, layer, kv_heads, group, device)

    def o_proj_input(self, layer: int, tensor: torch.Tensor) -> None:
        check = self.checks[layer]
        check["o_proj_calls"] += 1
        expected = self.pending.pop(layer, None)
        if expected is None:
            return
        actual = tensor[0].reshape(expected.shape)
        check["o_proj_inputs_compared"] += actual.numel()
        check["o_proj_input_elements_differing"] += int((actual != expected).sum())


@torch.inference_mode()
def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--layers", type=int, nargs="*", default=[0, 9])
    parser.add_argument("--rows", type=int, nargs="*")
    parser.add_argument("--limit", type=int)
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
    targets = set(cli.layers)

    class Capture(pq_vround.build(e14, base, "nearest")):
        sink = None

        def attention(self, module, query, key, value, attention_mask, **kwargs):
            layer = self.layer_of[id(module)]
            if self.sink is None or layer not in targets:
                return super().attention(module, query, key, value, attention_mask, **kwargs)
            self.v_keep_weights = True
            runtime = {}
            for name, mode, seed in VARIANTS:                                    # the model's own function in each mode
                self.v_mode, self.v_seed = mode, seed
                runtime[name] = super().attention(module, query, key, value, attention_mask, **kwargs)[0]
                if name == "A":
                    weights = self.last_weights
            self.v_mode, self.v_seed = "nearest", None
            self.v_keep_weights, self.last_weights = False, None
            self.sink.chunk(layer, module, key.shape[-2] - query.shape[-2], weights, value, runtime)
            return runtime["A"], None

    capture = Capture(model, rotations, **settings)
    capture.install()
    handles = []
    for layer in sorted(targets):                                                # registered after the pipeline's hooks: sees the A4 output
        def hook(_module, inputs, layer=layer):
            if Capture.sink is not None:
                Capture.sink.o_proj_input(layer, inputs[0])
        handles.append(model.model.layers[layer].self_attn.o_proj.register_forward_pre_hook(hook))
    meta = {"command": " ".join(sys.argv), "args": vars(cli), "checkpoint": info, "layers": sorted(targets), "window": WINDOW,
            "chunk": CHUNK, "variants": [name for name, _, _ in VARIANTS], "started": time.strftime("%F %T"),
            "split": "scripts/a4_split.py (supplied 2026-12-18, unchanged)", "prompts": {}, **rq.environment_record()}
    started = time.time()
    for count, row in enumerate(vr_local.load_sequences(argparse.Namespace(set="development", rows=cli.rows), exp_root, freeze)):
        ids = row["ids"][:cli.limit] if cli.limit else row["ids"]
        sink = Capture.sink = Diag(sorted(targets), row["measure_start"], base, pq_vround)
        stepper = rm.Stepper(model)
        tensor = torch.tensor(ids, dtype=torch.long)
        for start in range(0, len(ids), CHUNK):
            stepper(tensor[start:start + CHUNK].unsqueeze(0), start)
        Capture.sink = None
        meta["prompts"][row["id"]] = {"tokens": len(ids), "measure_start": row["measure_start"], "checks": sink.checks}
        for layer in sorted(targets):
            arrays = {key: np.concatenate(parts) for key, parts in sink.rows[layer].items()}
            np.savez_compressed(out / f"{row['id']}_L{layer}.npz", **arrays)
            np.savez_compressed(out / f"{row['id']}_L{layer}_tokens.npz", ids=np.asarray(ids), **sink.tokens[layer])
            ratio = {name: arrays[f"{name}_dynamic"].sum() / arrays["A_dynamic"].sum() for name in ("B", "C")}
            linear = {name: arrays[f"{name}_linear"].sum() / arrays["A_linear"].sum() for name in ("B", "C")}
            print(f"[a4] {count + 1} {row['id']} layer {layer}: linear B/A {linear['B']:.4f} C/A {linear['C']:.4f}; "
                  f"fixed B/A {arrays['B_fixed'].sum() / arrays['A_fixed'].sum():.4f}; dynamic B/A {ratio['B']:.4f} C/A {ratio['C']:.4f}; "
                  f"direct B/A {arrays['B_direct'].sum() / arrays['A_direct'].sum():.4f}; checks {json.dumps(sink.checks[layer])} "
                  f"{(time.time() - started) / 60:.1f} min", flush=True)
        del sink, stepper
        torch.cuda.empty_cache()
        (out / "meta.json").write_text(json.dumps(meta, indent=1, default=str))
    for handle in handles:
        handle.remove()
    (out / "DONE").write_text(time.strftime("%F %T"))


if __name__ == "__main__":
    main()
