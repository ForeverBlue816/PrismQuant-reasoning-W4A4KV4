#!/usr/bin/env python3
"""Acceptance checks of the V-only MXFP4 runtime (scripts/pq_mxv.py), one GPU, M1 C0, a development sequence.

1. Encoder against the supplied NumPy reference (scripts/mx_ref) on real rotated V of layers 0, 9, 18, 27, for the
   10 tables of fit_replay.catalog(): 4-bit codes, scale bytes and decoded values must be identical. On the same
   data: scale bytes equal across policies, block SSE within (1 + eps) of RNE, share of codes changed, error along the
   protected sign vector, whole-head mean error.
2. Window boundary. With MX at one layer the attention output must equal
   weights @ V + (weights restricted to sources of age >= 32) @ (MX(V) - V); the same formula with 31 or 33 must not
   fit. Age = query position - source position.
3. One call against 512-token chunks (the per-token cache of encoded values on and off), next to the same comparison
   for the INT4 runtime (yardstick).
4. Untouched parts. With MX at layer 9 only: the V inputs and INT4 outputs of layers 0..8 and the V input and the
   attention weights (K path) of layer 9 are bitwise those of the INT4 run; every other layer still goes through the
   INT4 quantizer; with layer 9 "float" the quantizer returns its input.
5. Shapes and logical payload: codes, packed bytes, scale bytes; the INT4 scale and offset are FP16 values.
Writes <out> and, if everything holds, <out>.PASSED next to it.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE / "mx_ref"))
import pq_mxv  # noqa: E402
import r2_measure as rm  # noqa: E402
import rq_common as rq  # noqa: E402

LAYERS = (0, 9, 18, 27)
WINDOW = 32


@torch.inference_mode()
def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", required=True)
    parser.add_argument("--tokens", type=int, default=2048)
    cli = parser.parse_args()
    exp_root = HERE.parent
    out = exp_root / cli.out
    out.parent.mkdir(parents=True, exist_ok=True)
    from fit_direction import encode as ref_encode, mx as ref
    from fit_replay import catalog
    import pq_vround
    import pq_pipeline  # noqa: F401  (puts the research code on the import path)
    from nar import experiment as base
    from transformers.models.llama.modeling_llama import repeat_kv
    tables = catalog()
    freeze = json.loads((exp_root / "configs/v_rounding/freeze.json").read_text())
    ids = torch.load(exp_root / freeze["sets"]["development"]["tokens"], map_location="cpu", weights_only=True)[0][:cli.tokens]
    model, hooks, info = pq_mxv.load_runtime()
    group = hooks.rotations.head_dim

    class Probe:
        """Keeps (attention weights, V, output, first query position) of every attention call of its layers."""
        def __init__(self):
            self.layers, self.seen = set(), []

        def __call__(self, layer, module, first_query, weights, value, output):
            self.seen.append((weights, value, output, first_query))

        def update(self, layer, seen):
            self.layers, self.seen = (set() if layer is None else {layer}), seen

        def __getitem__(self, key):
            return self.seen
    probe = hooks.mx_observer = Probe()

    def run(chunk: int | None = 512):
        stepper, hidden = rm.Stepper(model), []
        for start in range(0, len(ids), chunk or len(ids)):
            hidden.append(stepper(ids[start:start + (chunk or len(ids))].unsqueeze(0), start).float())
        return torch.cat(hidden)

    def compare(a: torch.Tensor, b: torch.Tensor) -> dict:
        scale = a.abs().amax(dim=-1).clamp_min(1e-30)
        return {"largest_relative_difference": float(((a - b).abs().amax(dim=-1) / scale).max()),
                "mean_relative_difference": float(((a - b).abs().mean(dim=-1) / a.abs().mean(dim=-1).clamp_min(1e-30)).mean()),
                "bitwise_equal": bool(torch.equal(a, b))}

    report = {"command": " ".join(sys.argv), "tokens": len(ids), "sequence": "development row 0", "started": time.strftime("%F %T"),
              "checkpoint": info, **rq.environment_record()}
    failures = []

    # --- INT4 run: real V of every layer -----------------------------------------------------------------------
    hooks.set_policy()
    hooks.mx_calls = {}
    probe.update(layer=9, seen=[])
    hidden_int4 = run()
    calls_int4, seen_int4 = hooks.mx_calls, probe["seen"]
    values = {layer: calls_int4[layer][-1][1] for layer in LAYERS}            # [1, kv, T, g], whole context
    report["int4_kinds"] = sorted({kind for calls in calls_int4.values() for kind, _, _ in calls})

    # --- 1. encoder against the reference on real V ---------------------------------------------------------------
    encoder = {}
    for layer in LAYERS:
        value = values[layer]
        x = value[0].cpu().numpy()                                           # [kv, T, g] float32
        rne_value, rne = pq_mxv.encode(value, torch.zeros((1, 2, 1, 4), dtype=torch.long), None, detail=True)
        rne_error = (rne_value - value).double()
        rne_block = rne_error.view(*value.shape[:-1], -1, pq_mxv.N).square().sum(-1)
        hadamard = pq_mxv.hadamard().double().to(value.device)
        per_policy = []
        for index in range(len(tables)):
            table = torch.tensor(tables[index]).view(1, 2, 1, 4)
            got, detail = pq_mxv.encode(value, table, 0.01, detail=True)
            mismatch = {"codes": 0, "scales": 0, "values": 0}
            for head in range(2):
                packed, sf = ref_encode(x[head], tables[index][head], 0.01)
                mismatch["codes"] += int((pq_mxv.pack(detail["codes"][0, head]).cpu().numpy() != packed).sum())
                mismatch["scales"] += int((detail["scale"][0, head].cpu().numpy() != sf).sum())
                mismatch["values"] += int((got[0, head].cpu().numpy() != ref.dequantize(packed, sf).astype(np.float32)).sum())
            error = (got - value).double()
            block = error.view(*value.shape[:-1], -1, pq_mxv.N)
            block_sse = block.square().sum(-1)
            signs = hadamard[(table.to(value.device) - 1).clamp_min(0)].expand(*block.shape)       # [1, kv, T, 4, 32]
            along = (block * signs).sum(-1).square().sum() / pq_mxv.N
            along_rne = (rne_error.view_as(block) * signs).sum(-1).square().sum() / pq_mxv.N
            entry = {"policy": index, "table": tables[index].tolist(), "mismatch_against_reference": mismatch,
                     "scale_bytes_equal_to_rne": bool(torch.equal(detail["scale"], rne["scale"])),
                     "largest_block_sse_over_rne": float((block_sse / rne_block.clamp_min(1e-300))[rne_block > 0].max()),
                     "blocks_over_cap": int((block_sse > (1.01 + 1e-10) * rne_block + 1e-30).sum()),
                     "sse_over_rne": float(block_sse.sum() / rne_block.sum()),
                     "codes_changed_share": float((detail["codes"] != rne["codes"]).double().mean()),
                     "error_along_sign_vector_over_rne": float(along / along_rne),
                     "head_mean_error_over_rne": float(error.sum(-1).square().sum() / rne_error.sum(-1).square().sum()),
                     "relative_sse": float(error.square().sum() / value.double().square().sum())}
            per_policy.append(entry)
            if any(mismatch.values()) or not entry["scale_bytes_equal_to_rne"] or entry["blocks_over_cap"]:
                failures.append(f"encoder layer {layer} policy {index}")
        int4_value, int4 = pq_vround.v_qdq(base, value, group, "nearest", detail=True)
        encoder[layer] = {"blocks": int(value.numel() // pq_mxv.N), "policies": per_policy,
                          "int4_relative_sse": float((int4_value - value).double().square().sum() / value.double().square().sum()),
                          "int4_scale_is_fp16": bool(torch.equal(int4["scale"], int4["scale"].half().float())),
                          "int4_offset_is_fp16": bool(torch.equal(int4["zero"], int4["zero"].half().float())),
                          "int4_codes_integer_0_15": bool(((int4["codes"] == int4["codes"].round()) & (int4["codes"] >= 0) & (int4["codes"] <= 15)).all())}
    report["encoder"] = encoder

    # --- 2 and 4. MX at layer 9 only ---------------------------------------------------------------------------------
    table9 = {9: tables[1].tolist()}
    hooks.set_policy(table9)
    hooks.mx_calls = {}
    probe.update(layer=9, seen=[])
    hidden_mx = run()
    calls_mx, seen_mx = hooks.mx_calls, probe["seen"]
    if not seen_mx or not seen_int4:
        failures.append("the probe saw no attention call")
    boundary = {str(age): 0.0 for age in (31, 32, 33)}
    scale_out = 0.0
    for weights, value, output, first in seen_mx:
        v = repeat_kv(value, weights.shape[1] // value.shape[1])
        vq = repeat_kv(pq_mxv.encode(value, torch.tensor(table9[9]).view(1, 2, 1, 4), 0.01), weights.shape[1] // value.shape[1])
        positions = first + torch.arange(weights.shape[2], device=value.device)
        age = positions.unsqueeze(1) - torch.arange(value.shape[2], device=value.device).unsqueeze(0)
        star = torch.matmul(weights, v)
        got = output.transpose(1, 2)                                         # [1, heads, Tq, g]
        scale_out = max(scale_out, float(got.abs().max()))
        for limit in (31, 32, 33):
            predicted = star + torch.matmul(weights * (age >= limit), vq - v)
            boundary[str(limit)] = max(boundary[str(limit)], float((got - predicted).abs().max()))
    report["window_boundary"] = {"largest_abs_difference_if_quantized_from_age": boundary, "largest_abs_output": scale_out,
                                 "rule": "sources of age >= 32 are read from the MX cache, ages 0..31 at full precision"}
    if not (boundary["32"] < 1e-4 * scale_out and boundary["31"] > 10 * boundary["32"] and boundary["33"] > 10 * boundary["32"]):
        failures.append("window boundary")
    untouched = {"layers_before_9_bitwise": True, "layer_9_input_bitwise": True, "layer_9_attention_weights_bitwise": True,
                 "kinds": {str(layer): sorted({kind for kind, _, _ in calls}) for layer, calls in calls_mx.items()},
                 "later_layers_int4_quantizer_bitwise": True}
    for layer in range(9):
        for (_, a_in, a_out), (_, b_in, b_out) in zip(calls_int4[layer], calls_mx[layer]):
            untouched["layers_before_9_bitwise"] &= bool(torch.equal(a_in, b_in) and torch.equal(a_out, b_out))
    for (_, a_in, _), (_, b_in, _) in zip(calls_int4[9], calls_mx[9]):
        untouched["layer_9_input_bitwise"] &= bool(torch.equal(a_in, b_in))
    for a, b in zip(seen_int4, seen_mx):
        untouched["layer_9_attention_weights_bitwise"] &= bool(torch.equal(a[0], b[0]))
    for layer in range(10, len(calls_mx)):
        for kind, v_in, v_out in calls_mx[layer]:
            untouched["later_layers_int4_quantizer_bitwise"] &= bool(kind == "int4" and torch.equal(v_out, base.dynamic_asym_int4(v_in, group)[0]))
    untouched["layer_10_input_differs"] = not torch.equal(calls_int4[10][-1][1], calls_mx[10][-1][1])
    untouched["only_layer_9_is_mx"] = all((kinds == ["mx"]) == (layer == "9") for layer, kinds in untouched["kinds"].items())
    untouched["hidden_state_change_against_int4"] = compare(hidden_int4, hidden_mx)
    del untouched["kinds"]
    report["untouched"] = untouched
    if not all(value for key, value in untouched.items() if isinstance(value, bool)):
        failures.append("untouched layers or K path")
    hooks.mx_calls = None
    probe.update(layer=None, seen=[])
    del calls_mx, seen_mx, seen_int4

    # V* at layer 9: the quantizer returns its input, the output is weights @ V
    hooks.set_policy(float_layers=[9])
    hooks.mx_calls = {}
    probe.update(layer=9, seen=[])
    run()
    float_ok, float_difference = True, 0.0
    for kind, v_in, v_out in hooks.mx_calls[9]:
        float_ok &= kind == "float" and v_out is v_in
    for weights, value, output, _ in probe["seen"]:
        star = torch.matmul(weights, repeat_kv(value, weights.shape[1] // value.shape[1]))
        float_difference = max(float_difference, float((output.transpose(1, 2) - star).abs().max()))
    report["float_layer"] = {"quantizer_returns_input": bool(float_ok), "largest_abs_output_minus_weights_times_v": float_difference}
    if not float_ok or float_difference != 0.0:
        failures.append("float layer")
    hooks.mx_calls = None
    probe.update(layer=None, seen=[])

    # --- 3. one call against chunks; cache on and off ---------------------------------------------------------------
    # Compared where the inputs are the same: the attention output of layer 0 (its V depends on the tokens only). The
    # final hidden states are given for information: later A4 rounding amplifies differences of floating-point order,
    # for the INT4 runtime as well, so they do not measure the MX path.
    def layer0(policy: dict, chunk):
        hooks.set_policy(**policy)
        hooks.mx_calls = {}
        probe.update(layer=0, seen=[])
        hidden = run(chunk)
        outputs = torch.cat([seen[2][0] for seen in probe["seen"]])           # [T, heads, g]
        quantized = hooks.mx_calls[0][-1][2]
        v_in = hooks.mx_calls[0][-1][1]
        hooks.mx_calls = None
        probe.update(layer=None, seen=[])
        return hidden, outputs, v_in, quantized

    def pair(policy: dict) -> dict:
        h_chunks, o_chunks, v_chunks, q_chunks = layer0(policy, 512)
        h_single, o_single, v_single, q_single = layer0(policy, None)
        scale = float(o_single.abs().max())
        return {"layer0_v_input_bitwise": bool(torch.equal(v_chunks, v_single)),
                "layer0_v_input_largest_abs_difference": float((v_chunks - v_single).abs().max()),
                "layer0_quantized_v_elements_differing": int((q_chunks != q_single).sum()),
                "layer0_quantized_v_differing_where_input_equal": int(((q_chunks != q_single) & (v_chunks == v_single)).sum()),
                "layer0_attention_output_largest_abs_difference_over_largest_abs": float((o_chunks - o_single).abs().max()) / scale,
                "final_hidden_states": compare(h_single, h_chunks)}
    yardstick = pair({})
    mx_pair = pair({"tables": {0: tables[3].tolist()}})
    hooks.set_policy({9: tables[3].tolist()})
    chunked = run()
    stats = dict(hooks.mx_stats)
    hooks.set_policy({9: tables[3].tolist()})
    hooks.mx_use_cache = False
    uncached = run()
    hooks.mx_use_cache = True
    hooks.set_policy()
    repeat = compare(run(), hidden_int4)
    report["one_call_against_chunks"] = {"int4_yardstick": yardstick, "mx_layer_0_table_3": mx_pair,
                                         "mx_layer_9_cache_on_against_off": compare(chunked, uncached), "encoder_counters": stats,
                                         "int4_same_chunks_again": repeat}
    if not report["one_call_against_chunks"]["mx_layer_9_cache_on_against_off"]["bitwise_equal"] or not repeat["bitwise_equal"]:
        failures.append("cache of encoded values or repeatability")
    if mx_pair["layer0_quantized_v_differing_where_input_equal"] or \
            mx_pair["layer0_attention_output_largest_abs_difference_over_largest_abs"] > max(
                3 * yardstick["layer0_attention_output_largest_abs_difference_over_largest_abs"], 1e-5):
        failures.append("one call against chunks")

    # --- 5. shapes and payload -----------------------------------------------------------------------------------
    value = values[9]
    got, detail = pq_mxv.encode(value, torch.tensor(tables[2]).view(1, 2, 1, 4), 0.01, detail=True)
    packed = pq_mxv.pack(detail["codes"])
    report["shapes"] = {"value": list(value.shape), "decoded": list(got.shape), "decoded_dtype": str(got.dtype), "codes": list(detail["codes"].shape),
                        "packed": list(packed.shape), "packed_dtype": str(packed.dtype), "scale": list(detail["scale"].shape),
                        "scale_dtype": str(detail["scale"].dtype),
                        "bytes_per_head_measured": (packed[0, 0, 0].numel() * packed.element_size() + detail["scale"][0, 0, 0].numel()),
                        "logical_payload": pq_mxv.payload_bytes(group)}
    if got.shape != value.shape or report["shapes"]["bytes_per_head_measured"] != 68:
        failures.append("shapes")
    # timing of the simulation on this GPU (not a statement about hardware decoding): quantize-dequantize of the same V
    def clock(function, repeats: int = 5) -> float:
        torch.cuda.synchronize()
        begin = time.time()
        for _ in range(repeats):
            function()
        torch.cuda.synchronize()
        return (time.time() - begin) / repeats
    table = torch.tensor(tables[1]).view(1, 2, 1, 4)
    report["timing_seconds_per_call"] = {
        "tokens": int(value.shape[2]), "blocks": int(value.numel() // pq_mxv.N),
        "int4_nearest": clock(lambda: pq_vround.v_qdq(base, value, group, "nearest")),
        "int4_joint": clock(lambda: pq_vround.v_qdq(base, value, group, "joint")),
        "mx_rne": clock(lambda: pq_mxv.encode(value, torch.zeros_like(table), None)),
        "mx_joint_dp": clock(lambda: pq_mxv.encode(value, table, 0.01)),
        "dp_temporary_bytes_per_block": "32 x (increments + 1 <= 129) booleans + two float64 rows of that width (about 6 kB)",
        "note": "torch float64 simulation of the encoder; no statement about decode speed or memory of a hardware MX path"}
    report["failures"] = failures
    report["passed"] = not failures
    report["finished"] = time.strftime("%F %T")
    out.write_text(json.dumps(report, indent=1, default=str))
    print(json.dumps({key: report[key] for key in ("window_boundary", "untouched", "float_layer", "one_call_against_chunks", "shapes", "failures")}, indent=1, default=str))
    for layer, entry in encoder.items():
        for row in entry["policies"]:
            print(f"[mx] layer {layer} policy {row['policy']}: mismatch {row['mismatch_against_reference']} sse/RNE {row['sse_over_rne']:.5f} "
                  f"max block {row['largest_block_sse_over_rne']:.5f} changed {row['codes_changed_share']:.4f} along-sign {row['error_along_sign_vector_over_rne']:.4f} "
                  f"rel sse {row['relative_sse']:.5f} (INT4 {entry['int4_relative_sse']:.5f})", flush=True)
    if not failures:
        out.with_suffix(".PASSED").write_text(time.strftime("%F %T"))
    else:
        sys.exit(1)


if __name__ == "__main__":
    main()
