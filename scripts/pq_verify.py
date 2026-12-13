#!/usr/bin/env python3
"""Checks on a finished PrismQuant checkpoint before it is used for generation (Phase 1, M3).

1. Reload: every layer file is present with the pipeline's schema, and every stored weight lies on its 4-bit grid
   (at most 16 distinct values in each group of 128 input columns of each output row). Every logit of the reloaded
   model on the perplexity windows is finite, also on the incremental (cached) path the generation uses.
2. Quantization configuration: what the harness installs at run time (GPTQ protocol, activation and KV quantizers,
   ranks, effective bits, number of hooks).
3. Rotation-only equivalence: the pipeline's control from the quantization record and the fold audit of the checkpoint.
4. Perplexity after quantization, WikiText-2 test, 146 windows of 2048 tokens, float32 NLL: the float32 model, the
   weights-only row, W4A4KV4 through the pipeline's own evaluation, and W4A4KV4 through the harness loader that the
   generation runs use (a second, independent reload).

The result file carries one entry per check under "checks". <out without .json>.PASSED is written only if every check
passes; the driver submits the generation runs of the checkpoint only when that file exists. Tolerances of the reload
comparison are the ones the pipeline's rotation-only control uses (perplexity 0.01, per-window NLL 0.001).
"""
from __future__ import annotations

import argparse
import gc
import json
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import pq_pipeline as pq  # noqa: E402
import r2_measure as rm  # noqa: E402
import rq_common as rq  # noqa: E402

GROUP, LEVELS = 128, 16
PPL_TOLERANCE, NLL_TOLERANCE = 0.01, 0.001


def distinct_per_group(weight: torch.Tensor) -> torch.Tensor:
    """Number of distinct values in each group of GROUP input columns, per output row."""
    rows, columns = weight.shape
    ordered = weight.float().reshape(rows, columns // GROUP, GROUP).sort(dim=-1).values
    return (ordered[..., 1:] != ordered[..., :-1]).sum(-1) + 1


def grid_check(root: Path, layers: int, device: str) -> dict:
    worst, groups, over, matrices, missing = 0, 0, 0, 0, []
    names = None
    for index in range(layers):
        path = root / f"layer_{index:02d}.pt"
        if not path.exists():
            missing.append(path.name)
            continue
        payload = torch.load(path, map_location="cpu", weights_only=True)
        names = sorted(payload) if names is None else names
        if sorted(payload) != names:
            raise SystemExit(f"layer file with a different schema: {path}")
        for weight in payload.values():
            if weight.shape[1] % GROUP:
                raise SystemExit(f"{path}: {weight.shape[1]} input columns are not a multiple of {GROUP}")
            counts = distinct_per_group(weight.to(device))
            worst = max(worst, int(counts.max()))
            over += int((counts > LEVELS).sum())
            groups += counts.numel()
            matrices += 1
    return {"layer_files": layers - len(missing), "missing": missing, "matrices": matrices, "matrix_names": names,
            "groups_checked": groups, "max_distinct_values_in_a_group": worst, "groups_above_16_values": over,
            "passed": not missing and over == 0}


def release() -> None:
    gc.collect()
    torch.cuda.empty_cache()


class FiniteLogits:
    """Forward hook on the output head: counts values that are not finite, keeps the largest magnitude."""

    def __init__(self, head: torch.nn.Module):
        self.values, self.nonfinite, self.largest = 0, 0, 0.0
        self.handle = head.register_forward_hook(self)

    def __call__(self, module, inputs, output):
        finite = torch.isfinite(output)
        self.values += output.numel()
        self.nonfinite += int((~finite).sum())
        if finite.any():
            self.largest = max(self.largest, float(output[finite].abs().max()))

    def result(self) -> dict:
        self.handle.remove()
        return {"logit_values_checked": self.values, "nonfinite_logit_values": self.nonfinite,
                "max_abs_logit": self.largest, "passed": self.nonfinite == 0}


def cached_path(net, window: torch.Tensor, chunk: int = 512) -> dict:
    """One perplexity window through the incremental path (KV cache, 512-token chunks) that generation and teacher
    forcing use: finite logits and the NLL of the window."""
    step, total, count, nonfinite = rm.Stepper(net), 0.0, 0, 0
    for start in range(0, window.shape[0], chunk):
        piece = window[start:start + chunk].unsqueeze(0)
        logits = net.lm_head(step(piece, start)).float()
        nonfinite += int((~torch.isfinite(logits)).sum())
        targets = window[start + 1:start + 1 + logits.shape[0]].to(logits.device)
        total += float(torch.nn.functional.cross_entropy(logits[:targets.shape[0]], targets, reduction="sum"))
        count += targets.shape[0]
    return {"tokens_scored": count, "nonfinite_logit_values": nonfinite, "nll": total / count, "chunk": chunk}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True, choices=list(pq.KEYS))
    parser.add_argument("--tag", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--grid-only", action="store_true", help="only the 4-bit grid check of the layer files")
    cli = parser.parse_args()
    exp_root = Path(__file__).resolve().parent.parent
    if cli.grid_only:
        return run(cli, exp_root, None)
    resources = pq.ResourceLog((exp_root / cli.out).with_suffix(".resources.json"))
    try:
        run(cli, exp_root, resources)
    except BaseException as error:      # the stage and the memory at the failure stay on disk; no result file is written
        resources.close("failed", error=repr(error)[:2000])
        raise


@torch.inference_mode()
def run(cli, exp_root: Path, resources) -> None:
    clock = time.time()
    from nar import e14_w4a4kv4 as e14
    from nar import e19_qwen3_e2e as e19

    key, model_id, workdir, e22 = pq.setup(cli.model, cli.tag)
    rotation = pq.variant_of(workdir)["rotation"]
    row = pq.ROWS[rotation]
    args = pq.namespace(e22, key, workdir, ["evaluate", "--row", row, "--benchmark", "wikitext"])
    root = e14.checkpoint_dir(e22.artifact_root(), key, rotation, args.seed, e22.PROTOCOL)
    done = json.loads((root / "DONE.json").read_text())
    device = "cuda" if torch.cuda.is_available() else "cpu"
    if resources:
        resources.stage("layer files and 4-bit grid")
    out = {"command": " ".join(sys.argv), "model": cli.model, "model_id": model_id, "tag": cli.tag,
           "checkpoint": str(root.relative_to(pq.RQ_ROOT)), "started": time.strftime("%F %T"),
           "reload": grid_check(root, e19.EXPECTED["num_hidden_layers"], device)}
    print(json.dumps(out["reload"], indent=1), flush=True)
    if cli.grid_only:
        return

    # 3. rotation-only equivalence, as recorded when the checkpoint was made
    record_path = exp_root / f"runs/quantize/{cli.model}_prismquant_{cli.tag}.json"
    record = json.loads(record_path.read_text()) if record_path.exists() else {}
    out["rotation_only"] = {"control": record.get("rotation_only_control"),
                            "fold_drift_in_checkpoint": done.get("bf16_reparameterization_drift")}
    out["quantization_record"] = {name: record.get(name) for name in (
        "command", "protocol", "activation_kind", "calibration", "seconds", "peak_gpu_memory_gib", "gpu",
        "keep_model_on_gpu", "research_commit")}

    # 4. perplexity: the pipeline's own evaluation, one row at a time (each writes its JSON and frees the model)
    ppl = {}
    for name, pipeline_row in (("fp32", "bf16"), ("w4_only", "w_only_" + rotation), ("w4a4kv4_pipeline", row)):
        resources.stage(f"perplexity, pipeline evaluation: {name}")
        e22.evaluate_command(pq.namespace(e22, key, workdir, ["evaluate", "--row", pipeline_row, "--benchmark", "wikitext"]))
        result = json.loads((e22.result_dir(key) / f"{e22.PREFIX}_{pipeline_row}_wikitext.json").read_text())
        ppl[name] = result["ppl"]
        if name == "w4a4kv4_pipeline":
            pipeline_nll = [chunk["nll"] for chunk in result["chunks"]]
        out.setdefault("pipeline_rows", {})[name] = {
            field: result.get(field) for field in ("row", "gptq_protocol", "activation_kind", "kv_policy", "component",
                                                   "effective_bits", "chunks_evaluated", "sequence_length", "dataset",
                                                   "round_trip_max_relative_error", "ranks")}
        print(f"[verify] {name} PPL {ppl[name]:.4f}", flush=True)
        release()

    # 1 and 2. the harness loader used by the generation runs: second reload, its configuration, the same windows
    resources.stage("harness reload")
    net, hooks, info = pq.load_runtime(cli.model, cli.tag)
    out["harness_configuration"] = {**info, "hooks_installed": len(hooks.handles), "hooks_class": type(hooks).__name__,
                                    "weight_dtype": str(next(net.parameters()).dtype)}
    tokens = e19.eval_tokens(workdir, args.seq_len)
    resources.stage("perplexity and finite logits, harness reload")
    finite = FiniteLogits(net.lm_head)
    ppl["w4a4kv4_harness_reload"], rows = e19.evaluate_ppl_fp32(net, tokens, f"{key} harness reload")
    out["finite_logits"] = {"full_sequence_windows": finite.result()}
    resources.stage("incremental path, first window")
    out["finite_logits"]["incremental_path_first_window"] = {**cached_path(net, tokens[0]), "full_sequence_nll": rows[0]["nll"]}
    ppl["reload_abs_difference"] = abs(ppl["w4a4kv4_harness_reload"] - ppl["w4a4kv4_pipeline"])
    ppl["reload_max_abs_window_nll_difference"] = max(abs(row["nll"] - other) for row, other in zip(rows, pipeline_nll))
    out["perplexity"] = {**ppl, "windows": len(rows), "sequence_length": args.seq_len,
                         "dataset": "WikiText-2 raw test, first 146 windows at context 2048", "nll_dtype": "float32"}
    out["finished"] = time.strftime("%F %T")
    out["seconds"] = time.time() - clock
    out["peak_gpu_memory_gib"] = {"allocated": torch.cuda.max_memory_allocated() / 2 ** 30,
                                  "reserved": torch.cuda.max_memory_reserved() / 2 ** 30}
    control = (out["rotation_only"]["control"] or [{}])[0]
    drift = out["rotation_only"]["fold_drift_in_checkpoint"] or {}
    finite_full, finite_step = out["finite_logits"]["full_sequence_windows"], out["finite_logits"]["incremental_path_first_window"]
    out["checks"] = {
        "grid": {"passed": bool(out["reload"]["passed"]), "max_distinct_values_in_a_group": out["reload"]["max_distinct_values_in_a_group"],
                 "layer_files": out["reload"]["layer_files"]},
        "rotation_only_equivalence": {
            "passed": str(control.get("passed")) == "True" and drift.get("exceeds_previous_bf16_gate") is False,
            "control_passed": control.get("passed"), "max_abs_logit_difference": control.get("max_abs_logit_difference"),
            "ppl_abs_difference": control.get("ppl_abs_difference"), "max_round_trip_relative_error": control.get("max_round_trip_relative_error"),
            "fold_drift_max_abs_logit_error": drift.get("max_abs_logit_error")},
        "configuration": {
            "passed": info["gptq_protocol"] == e22.PROTOCOL and info["activation_kind"] == e22.ACTIVATION_KIND and info["quantize_kv"] is True
                      and len(hooks.handles) > 0 and info["round_trip_max_relative_error"] <= args.round_trip_tolerance,
            "gptq_protocol": info["gptq_protocol"], "activation_kind": info["activation_kind"], "kv_quantizer": info["kv_quantizer"],
            "hooks_installed": len(hooks.handles), "round_trip_max_relative_error": info["round_trip_max_relative_error"]},
        "finite_logits": {
            "passed": finite_full["passed"] and finite_step["nonfinite_logit_values"] == 0
                      and all(value == value and value != float("inf") for value in (ppl["fp32"], ppl["w4_only"], ppl["w4a4kv4_pipeline"],
                                                                                     ppl["w4a4kv4_harness_reload"])),
            "nonfinite_full_sequence": finite_full["nonfinite_logit_values"], "nonfinite_incremental": finite_step["nonfinite_logit_values"]},
        "reload_consistency": {
            "passed": ppl["reload_abs_difference"] <= PPL_TOLERANCE and ppl["reload_max_abs_window_nll_difference"] <= NLL_TOLERANCE,
            "ppl_abs_difference": ppl["reload_abs_difference"], "max_abs_window_nll_difference": ppl["reload_max_abs_window_nll_difference"],
            "ppl_tolerance": PPL_TOLERANCE, "nll_tolerance": NLL_TOLERANCE},
    }
    out["passed"] = all(check["passed"] for check in out["checks"].values())
    out["resources"] = resources.close("finished" if out["passed"] else "finished, checks failed")
    out.update(rq.environment_record())
    target = exp_root / cli.out
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(out, indent=1, default=str))
    print(json.dumps(out["perplexity"], indent=1), flush=True)
    print(json.dumps(out["checks"], indent=1), flush=True)
    marker = target.with_suffix(".PASSED")
    if out["passed"]:
        marker.write_text(out["finished"] + "\n")
    else:
        marker.unlink(missing_ok=True)
        raise SystemExit("checkpoint verification failed: " + ", ".join(name for name, check in out["checks"].items() if not check["passed"]))


if __name__ == "__main__":
    main()
