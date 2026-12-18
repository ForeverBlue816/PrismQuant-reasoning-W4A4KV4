#!/usr/bin/env python3
"""Acceptance checks of the V rounding variants in the real runtime (one GPU, M1 C0), on development sequences.

1. nearest == pipeline. The V-rounding reference class in mode "nearest" against e14.RuntimeHooks.attention on
   identical inputs at every attention call (teacher forcing in 512-token chunks and step-by-step decoding): bitwise.
2. Two paths. For nearest (yardstick), joint and signed: the incremental decoding path against the reference path on
   identical inputs at every attention call (joint and signed within 3 times the differences of nearest), for prefill lengths 1, 31, 32, 33, 63, 64, 65 with a left-padded batch of three rows, one row
   dropped mid-way (cache compaction), and a reset between runs. Counters of both paths: groups written, codes
   changed against nearest, code range, the sum constraint, one changed-code example each.
3. Same inputs, three modes. Inside one attention call the attention weights (K path) are identical for nearest,
   joint and signed, and the outputs of query positions whose whole context is inside the 32-token full-precision
   window agree (the reference path adds and subtracts the quantized value there, so to float rounding).
4. Mode switch. After set_mode the cached quantized values are dropped: a decode after switching back to nearest
   reproduces a fresh nearest decode bit for bit.
5. Logits, for information: reference against incremental under joint, next to two reference runs (yardstick).
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import rq_common as rq  # noqa: E402

PREFILLS = (1, 31, 32, 33, 63, 64, 65)
OFFSETS = (0, 3, 7)        # row r starts with PREFILL - OFFSETS[r] tokens (at least 1): left padding


@torch.inference_mode()
def decode(model, sequences: list[list[int]], prefills: list[int], steps: int, drop_at: int | None, hooks):
    """Teacher-forced decoding: prefill row r with its first prefills[r] tokens (left-padded), then one token a step."""
    device = model.model.embed_tokens.weight.device
    batch, width = len(sequences), max(prefills)
    ids = torch.zeros((batch, width), dtype=torch.long)
    mask = torch.zeros((batch, width + steps), dtype=torch.long)
    for row, (sequence, length) in enumerate(zip(sequences, prefills)):
        ids[row, width - length:] = torch.tensor(sequence[:length])
        mask[row, width - length:] = 1
    ids, mask = ids.to(device), mask.to(device)
    position = (mask[:, :width].cumsum(-1) - 1).clamp_(min=0)
    logits, cache = rq._backbone_step(model, ids, mask[:, :width], position, rq._new_cache())
    next_position = position[:, -1] + 1
    alive = list(range(batch))
    out = {row: [logits[row].cpu()] for row in alive}
    for step in range(steps):
        if drop_at is not None and step == drop_at and len(alive) > 1:
            keep = [slot for slot in range(len(alive)) if slot != 1]
            index = torch.tensor(keep, device=device)
            cache.batch_select_indices(index)
            if hasattr(hooks, "select"):
                hooks.select(index)
            mask, next_position = mask[index], next_position[index]
            alive = [alive[slot] for slot in keep]
        tokens = torch.tensor([sequences[row][prefills[row] + step] for row in alive], device=device)
        logits, cache = rq._backbone_step(model, tokens.unsqueeze(1), mask[:, :width + step + 1],
                                          next_position.unsqueeze(1), cache)
        next_position = next_position + 1
        for slot, row in enumerate(alive):
            out[row].append(logits[slot].cpu())
    return {row: torch.stack(values) for row, values in out.items()}


@torch.inference_mode()
def teacher_force(model, sequence: list[int], chunk: int = 512):
    import r2_measure as rm
    step, out = rm.Stepper(model), []
    tensor = torch.tensor(sequence, dtype=torch.long)
    for start in range(0, len(sequence), chunk):
        out.append(model.lm_head(step(tensor[start:start + chunk].unsqueeze(0), start)).float().cpu())
    return torch.cat(out)


def compare(name, a, b):
    worst, agree, count = 0.0, 0, 0
    for row in a:
        steps = min(a[row].shape[0], b[row].shape[0])
        x, y = a[row][:steps].double(), b[row][:steps].double()
        worst = max(worst, float((x - y).abs().max()))
        agree += int((x.argmax(-1) == y.argmax(-1)).sum())
        count += steps
    result = {"pair": name, "positions": count, "max_abs_logit_diff": worst, "top1_agreement": agree / count}
    print(json.dumps(result), flush=True)
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="m1")
    parser.add_argument("--checkpoint", default="c0")
    parser.add_argument("--tokens", default="data/m1_c1_tokens_n32_l8192.pt", help="development sequences [N, L]")
    parser.add_argument("--steps", type=int, default=80)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    import pq_pipeline
    import pq_vround
    from nar import e14_w4a4kv4 as e14
    from nar import experiment as base

    exp_root = Path(__file__).resolve().parent.parent
    tokens = torch.load(exp_root / args.tokens, map_location="cpu", weights_only=True)
    sequences = [tokens[row].tolist() for row in (0, 1, 2)]
    os.environ["RQ_FAST_RUNTIME"] = "0"
    model, hooks, info = pq_pipeline.load_runtime(args.model, args.checkpoint, "w4a4kv4")
    settings = dict(activation_kind=hooks.activation_kind, quantize_kv=True)
    rotations = hooks.rotations
    hooks.close()
    results, started = {}, time.time()

    # 1. nearest against the pipeline's attention on identical inputs
    class NearestBoth(pq_vround.build(e14, base, "nearest")):
        calls = mismatches = 0

        def attention(self, module, query, key, value, attention_mask, **kwargs):
            mine, _ = super().attention(module, query, key, value, attention_mask, **kwargs)
            original, _ = e14.RuntimeHooks.attention(self, module, query, key, value, attention_mask, **kwargs)
            type(self).calls += 1
            type(self).mismatches += int(not torch.equal(mine, original))
            return original, None

    both = NearestBoth(model, rotations, **settings)
    both.install()
    forced = teacher_force(model, sequences[0][:1536])
    decode(model, sequences, [65, 62, 58], args.steps, args.steps // 2, both)
    both.close()
    original = e14.RuntimeHooks(model, rotations, **settings)
    original.install()
    forced_original = teacher_force(model, sequences[0][:1536])
    original.close()
    results["nearest_vs_pipeline"] = {
        "attention_calls": NearestBoth.calls, "calls_not_bitwise_identical": NearestBoth.mismatches,
        "teacher_forcing_logits_bitwise_identical": bool(torch.equal(forced, forced_original)),
        "passed": NearestBoth.mismatches == 0 and bool(torch.equal(forced, forced_original))}
    print(json.dumps(results["nearest_vs_pipeline"]), flush=True)

    # 2. incremental against reference on identical inputs, both modes, all prefill lengths
    # The two paths add the same terms in a different order (the reference path computes W Qv + W_recent (V - Qv) and
    # q Qk + q (K - Qk); the incremental path concatenates the quantized and the full-precision parts), so their
    # outputs differ by float32 rounding, amplified by the softmax, whatever the rounding of V. Nearest goes first as
    # the yardstick: it is the pipeline's own rounding in the accepted incremental path. Joint and signed pass if
    # their largest and mean differences are within 3 times those of nearest on the same calls.
    results["two_paths"] = {}
    yardstick = None
    for config in ("w4a4kv4_vnearest", "w4a4kv4_vjoint", "w4a4kv4_vsign"):
        mode, seed = pq_vround.CONFIGS[config]

        class Both(pq_vround.build(e14, base, mode, seed, incremental=True)):
            stats = None
            writes_inside_window = 0

            def attention(self, module, query, key, value, attention_mask, **kwargs):
                before = (self.v_audit or {}).get("incremental", {}).get("groups", 0)
                fast, _ = super().attention(module, query, key, value, attention_mask, **kwargs)
                if query.shape[-2] != 1:
                    return fast, None                 # multi-token call: this was the reference path itself
                if key.shape[-2] <= 32:               # every value is inside the full-precision window
                    type(self).writes_inside_window += self.v_audit["incremental"]["groups"] - before if "incremental" in self.v_audit else 0
                reference, _ = self._reference(module, query, key, value, attention_mask, **kwargs)
                stats = type(self).stats = type(self).stats or {"calls": 0, "max_rel": 0.0, "sum_rel": 0.0}
                relative = float((fast - reference).abs().max() / reference.abs().max().clamp_min(1e-30))
                stats["calls"] += 1
                stats["max_rel"] = max(stats["max_rel"], relative)
                stats["sum_rel"] += relative
                return reference, None

        entry = {"prefill_lengths": {}}
        both = Both(model, rotations, **settings)
        both.install()
        both.v_audit = {}
        for prefill in PREFILLS:
            Both.stats = None
            both.reset()
            lengths = [max(prefill - offset, 1) for offset in OFFSETS]
            decode(model, sequences, lengths, args.steps, args.steps // 2, both)
            stats = Both.stats
            entry["prefill_lengths"][prefill] = {
                "row_prefills": lengths, "single_token_attention_calls": stats["calls"],
                "max_relative_difference": stats["max_rel"], "mean_relative_difference": stats["sum_rel"] / stats["calls"]}
            print(config, prefill, json.dumps(entry["prefill_lengths"][prefill]), flush=True)
        both.close()
        audit = both.v_audit
        for path, counters in audit.items():
            counters["codes_changed_share"] = counters["codes_changed"] / max(counters["elements"], 1)
            counters["groups_changed_share"] = counters["groups_changed"] / max(counters["groups"], 1)
        entry["counters"] = audit
        entry["incremental_groups_written_while_context_within_window"] = Both.writes_inside_window
        worst = max(item["max_relative_difference"] for item in entry["prefill_lengths"].values())
        mean = max(item["mean_relative_difference"] for item in entry["prefill_lengths"].values())
        entry["largest_relative_difference"], entry["largest_mean_relative_difference"] = worst, mean
        if mode == "nearest":
            yardstick = (worst, mean)
            entry["passed"] = bool(mean < 1e-5 and worst < 1e-2 and all(audit[path]["codes_changed"] == 0 for path in audit)
                                   and Both.writes_inside_window == 0)
            results["two_paths"][config] = entry
            print(config, "passed", entry["passed"], json.dumps({"worst": worst, "mean": mean}), flush=True)
            continue
        entry["yardstick_nearest"] = {"largest_relative_difference": yardstick[0], "largest_mean_relative_difference": yardstick[1]}
        entry["passed"] = bool(
            worst <= 3 * yardstick[0] and mean <= 3 * yardstick[1]
            and all(path in audit and audit[path]["codes_changed"] > 0 and audit[path]["example"] for path in ("reference", "incremental"))
            and all(audit[path]["max_abs_protected_sum_error"] <= 0.5 + 1e-9 and audit[path]["code_min"] >= 0 and audit[path]["code_max"] <= 15
                    for path in audit) and Both.writes_inside_window == 0)
        results["two_paths"][config] = entry
        print(config, "passed", entry["passed"], json.dumps({p: {k: v for k, v in c.items() if k != "example"} for p, c in audit.items()}), flush=True)

    # 3. the three modes on identical inputs inside one attention call
    class ThreeModes(pq_vround.build(e14, base, "nearest")):
        record = {"calls": 0, "weights_not_identical": 0, "max_rel_window_output_difference": 0.0,
                  "max_rel_output_difference_outside_window": 0.0}

        def attention(self, module, query, key, value, attention_mask, **kwargs):
            outputs, weights = {}, {}
            self.v_keep_weights = True
            for name, (v_mode, v_seed) in (("nearest", ("nearest", None)), ("joint", ("joint", None)), ("signed", ("signed", 0))):
                self.v_mode, self.v_seed = v_mode, v_seed
                outputs[name], _ = super().attention(module, query, key, value, attention_mask, **kwargs)
                weights[name] = self.last_weights
            self.v_mode, self.v_seed = "nearest", None
            record = type(self).record
            record["calls"] += 1
            first_query = key.shape[-2] - query.shape[-2]
            inside = max(0, min(query.shape[-2], 32 - first_query))      # query positions with at most 32 context tokens
            scale = outputs["nearest"].abs().max().clamp_min(1e-30)
            for name in ("joint", "signed"):
                record["weights_not_identical"] += int(not torch.equal(weights[name], weights["nearest"]))
                difference = (outputs[name] - outputs["nearest"]).abs()
                if inside:
                    record["max_rel_window_output_difference"] = max(record["max_rel_window_output_difference"],
                                                                     float(difference[:, :inside].max() / scale))
                if inside < query.shape[-2]:
                    record["max_rel_output_difference_outside_window"] = max(
                        record["max_rel_output_difference_outside_window"], float(difference[:, inside:].max() / scale))
            return outputs["nearest"], None

    three = ThreeModes(model, rotations, **settings)
    three.install()
    teacher_force(model, sequences[0][:1024])
    decode(model, sequences, [20, 17, 13], 40, None, three)
    three.close()
    record = ThreeModes.record
    record["passed"] = record["weights_not_identical"] == 0 and record["max_rel_window_output_difference"] < 1e-5 \
        and record["max_rel_output_difference_outside_window"] > 0
    results["three_modes_same_inputs"] = record
    print(json.dumps(record), flush=True)

    # 4. mode switch drops the cached values
    switch = pq_vround.build(e14, base, "nearest", None, incremental=True)(model, rotations, **settings)
    switch.install()
    lengths = [65, 62, 58]
    fresh = decode(model, sequences, lengths, args.steps, None, switch)
    switch.set_mode("joint")
    joint_incremental = decode(model, sequences, lengths, args.steps, None, switch)
    switch.set_mode("nearest")
    back = decode(model, sequences, lengths, args.steps, None, switch)
    switch.close()
    results["mode_switch"] = {
        "nearest_after_switch_bitwise_identical_to_fresh": all(torch.equal(fresh[row], back[row]) for row in fresh),
        "joint_differs_from_nearest": any(not torch.equal(fresh[row], joint_incremental[row]) for row in fresh)}
    results["mode_switch"]["passed"] = all(results["mode_switch"].values())
    print(json.dumps(results["mode_switch"]), flush=True)

    # 5. logits under joint: reference path against incremental path, and the yardstick
    reference = pq_vround.build(e14, base, "joint")(model, rotations, **settings)
    reference.install()
    joint_reference = decode(model, sequences, lengths, args.steps, None, reference)
    joint_again = decode(model, sequences, lengths, args.steps, None, reference)
    joint_single = decode(model, sequences[:1], lengths[:1], args.steps, None, reference)
    reference.close()
    results["logits_for_information"] = [
        compare("joint: reference vs the same reference run again", joint_reference, joint_again),
        compare("joint: reference vs incremental", joint_reference, joint_incremental),
        compare("joint: reference batch 3 vs reference batch 1 (yardstick)", {0: joint_reference[0]}, joint_single)]

    passed = (results["nearest_vs_pipeline"]["passed"] and all(e["passed"] for e in results["two_paths"].values())
              and results["three_modes_same_inputs"]["passed"] and results["mode_switch"]["passed"])
    out = exp_root / args.out
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"command": " ".join(sys.argv), "passed": passed, "steps": args.steps, "prefills": PREFILLS,
                               "row_offsets": OFFSETS, "sequences": "rows 0-2 of " + args.tokens, "checkpoint": info,
                               "results": results, "seconds": time.time() - started, **rq.environment_record()},
                              indent=1, default=str))
    print("PASSED" if passed else "FAILED", flush=True)
    marker = out.with_suffix(".PASSED")
    if not passed:
        marker.unlink(missing_ok=True)
        raise SystemExit(1)
    marker.write_text(time.strftime("%F %T") + "\n")


if __name__ == "__main__":
    main()
