#!/usr/bin/env python3
"""Round 4, G2: can a calibration rule pick a better fixed R4 sign mask than C0's?

R4 at one layer is  x -> H_128-blocks( s * P G x ):  Householder maps G, permutation P, a +-1 sign vector s (the
"mask", seeded, never selected in C0), block Hadamard. This script keeps G, P and the group membership of the C0
factor, freezes the signs of the DC slots (first slot of every group, where the protected directions sit), and
replays C0's mask against seven seeded alternatives at four preselected layers.

Phases, one process, each resumable from its output file (all under runs/round4/g2):

  fp       masks.pt; full-precision equivalence of every mask (logits of the rotated, unquantized model with the
           mask mirrored in the down_proj weight basis, against the unrotated model); the unfused reference
           (W_orig x against the fused full-precision weight on R4 x, R1 undone).
  refit    GPTQ refit of down_proj in every candidate basis: the pipeline's GPTQ engine on the calibration stream
           of the C0 run (C0's 128 WikiText-2 windows, layers before L and the first three groups of L at their C0
           quantized weights), starting from the same full-precision weight expressed in the candidate basis.
           Mask 0 repeats C0's own fit and is compared with the checkpoint.
  replay   the C0 W4A4KV4 runtime reads each sequence (teacher forcing, 512-token chunks, its own KV cache); at
           each of the four layers the exact down_proj input x is taken before the rotation, and for every mask:
           group range, activation quantization error, MSE / step^2, and the down_proj output error
           (A4 only: full-precision weight in the mask's basis; W4A4: the refit matrix; W4 only).
           Calibration sets first; the selection is written before the held-out prompts are read.
  select   selection.json from the calibration statistics (rule in freeze.json), then the bundle checkpoints.

    python scripts/r4_g2.py --out runs/round4/g2
"""
from __future__ import annotations

import argparse
import gc
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import r2_measure as rm  # noqa: E402
import r4_rotations  # noqa: E402
import rq_common as rq  # noqa: E402

EXP = Path(__file__).resolve().parent.parent
LAYERS = (0, 9, 18, 27)
ALTERNATIVES = 7
MASKS = ALTERNATIVES + 1
GROUP = 128
TOKEN_KEYS = ("in_se", "se_a4", "se_w4a4", "se_w4", "range")       # per token, per layer and mask
BUNDLES = {"g2sel": "winner", "g2range": "range_only", "g2worst": "worst", "g2rand": "random", "g2c0refit": "c0_refit"}


def fwht(rows: torch.Tensor, act) -> torch.Tensor:
    n = rows.shape[-1]
    return act.ext._fast_walsh_hadamard(rows.reshape(-1, n // GROUP, GROUP)).reshape(rows.shape)


def fold_mask(weight: torch.Tensor, c0: torch.Tensor, mask: torch.Tensor, act) -> torch.Tensor:
    """down_proj weight rows from the C0 basis into the basis of `mask`: H( s_mask s_c0 * H(row) )."""
    return fwht(fwht(weight.float(), act) * (c0 * mask).to(weight.device), act)


def walsh_equivalent(masks: torch.Tensor, act) -> list[int]:
    """Masks whose product with C0's is a Walsh function in every group: the same rotation up to a permutation of
    the outputs inside each group, hence the same quantization error."""
    products = (masks[1:] * masks[:1]).double()
    spectrum = fwht(products, act).reshape(products.shape[0], -1, GROUP).abs().amax(-1)
    return [index + 1 for index, row in enumerate(spectrum) if bool((row > GROUP ** 0.5 - 1e-6).all())]


def pipeline():
    os.environ["RQ_FAST_RUNTIME"] = "0"
    import pq_pipeline
    from nar import activation_experiments as act
    from nar import e14_w4a4kv4 as e14
    from nar import e19_qwen3_e2e as e19
    from nar import experiment as base
    key, model_id, workdir, e22 = pq_pipeline.setup("m1", "c0")
    args = pq_pipeline.namespace(e22, key, workdir, ["--calibration-sequences", "128", "--seq-len", "2048",
                                                     "gptq", "--rotation", "nar_kmax"])
    return {"pq": pq_pipeline, "act": act, "e14": e14, "e19": e19, "e22": e22, "base": base, "key": key,
            "model_id": model_id, "workdir": workdir, "args": args}


def free() -> None:
    gc.collect()
    torch.cuda.empty_cache()


# ------------------------------------------------------------------------------------------------ fp ---

def phase_fp(out: Path, p: dict) -> None:
    if (out / "fp.json").exists():
        return
    e14, e19, act, args = p["e14"], p["e19"], p["act"], p["args"]
    started = time.time()
    tokens = e14._quarot_calibration_tokens(p["model_id"], p["workdir"], 128, 2048, args.calibration_seed)
    original = e19.load_model_fp32(p["workdir"])
    n = int(original.config.intermediate_size)
    masks = r4_rotations.build_masks(e14, list(LAYERS), n, GROUP, ALTERNATIVES)
    removed = {layer: walsh_equivalent(masks[layer], act) for layer in LAYERS}
    if any(removed.values()):
        raise SystemExit(f"masks equivalent to an output permutation: {removed}; choose other seeds")
    distinct = {layer: [float((masks[layer][j] != masks[layer][0]).float().mean()) for j in range(MASKS)] for layer in LAYERS}
    probe = tokens[:1, :args.verify_tokens].cuda()
    with torch.inference_mode():
        reference = original(input_ids=probe, use_cache=False).logits.float()
    w_orig = {layer: original.model.layers[layer].mlp.down_proj.weight.detach().float().clone() for layer in LAYERS}
    del original
    free()
    model, rotations, _ = e14._prepare_rotated_model(p["workdir"], p["key"], "nar_kmax", args.seed, args.weight_row_batch)
    w_fp = {layer: model.model.layers[layer].mlp.down_proj.weight.detach().float().clone() for layer in LAYERS}
    for layer in LAYERS:
        assert torch.equal(rotations.signs("r4", layer, n).cpu(), masks[layer][0]), "mask 0 is not the C0 sign vector"
    unfused, equivalence = [], []
    generator = torch.Generator(device="cpu").manual_seed(0)
    with torch.inference_mode():
        for layer in LAYERS:
            x = torch.randn((64, n), generator=generator).cuda()
            fused = rotations.apply("r4", layer, x) @ w_fp[layer].T
            back = e19.apply_transpose(rotations, "r1", 0, fused)
            direct = x @ w_orig[layer].T
            unfused.append({"layer": layer, "relative_error": float((back - direct).norm() / direct.norm())})
        for index in range(MASKS):
            for layer in LAYERS:
                rotations.sign_cache[("r4", layer)] = masks[layer][index].cuda()
                weight = model.model.layers[layer].mlp.down_proj.weight
                weight.data.copy_(fold_mask(w_fp[layer], masks[layer][0], masks[layer][index], act).to(weight.dtype))
            audit = e14._fold_invariance(p["model_id"], model, rotations, probe, reference)
            equivalence.append({"mask": index, "layers": list(LAYERS), **audit})
            print(f"[fp] mask {index} at layers {LAYERS}: {audit}", flush=True)
    torch.save({layer: masks[layer] for layer in LAYERS}, out / "masks.pt")
    torch.save({layer: w_fp[layer].cpu() for layer in LAYERS}, out / "w_fp.pt")
    del model, rotations
    free()
    (out / "fp.json").write_text(json.dumps({
        "layers": list(LAYERS), "width": n, "group": GROUP,
        "masks": "row 0: C0 (pipeline sign seed, base seed 0); row j: pipeline sign seed for base seed j, DC slots copied from C0",
        "mask_seeds": {layer: [r4_rotations.mask_seed(e14, j, layer) for j in range(MASKS)] for layer in LAYERS},
        "share_of_signs_different_from_c0": distinct, "removed_as_output_permutations": removed,
        "full_precision_equivalence": equivalence, "unfused_reference": unfused,
        "probe_tokens": int(probe.numel()), "seconds": time.time() - started}, indent=1))


# --------------------------------------------------------------------------------------------- refit ---

def phase_refit(out: Path, p: dict) -> None:
    if (out / "refit.json").exists():
        return
    e14, e22, act, args = p["e14"], p["e22"], p["act"], p["args"]
    started = time.time()
    masks = torch.load(out / "masks.pt", weights_only=True)
    w_fp = torch.load(out / "w_fp.pt", weights_only=True)
    settings = e14.WEIGHT_PROTOCOLS[e22.PROTOCOL]
    tokens = e14._quarot_calibration_tokens(p["model_id"], p["workdir"], 128, 2048, args.calibration_seed)
    model, rotations = e14.load_quantized_model(p["workdir"], e22.artifact_root(), p["key"], "nar_kmax", args.seed,
                                                args.weight_row_batch, protocol=e22.PROTOCOL)
    # from here on: the layer loop of the pipeline's gptq_quantize, with every layer file already present
    runtime = e14.RuntimeHooks(model, rotations, activation_kind=None, quantize_kv=False)
    runtime.install()
    model.cpu()
    rotary = model.model.rotary_emb.cuda()
    layers = model.model.layers
    dtype = model.model.embed_tokens.weight.dtype
    hidden = torch.empty((tokens.shape[0], args.seq_len, model.config.hidden_size), dtype=dtype)
    with torch.inference_mode():
        for index in range(tokens.shape[0]):
            hidden[index] = model.model.embed_tokens(tokens[index:index + 1]).squeeze(0)
    scratch = torch.empty_like(hidden)
    position_ids = torch.arange(args.seq_len, device="cuda").unsqueeze(0)
    position_embeddings = rotary(torch.zeros((1, args.seq_len, model.config.hidden_size), device="cuda", dtype=dtype), position_ids)
    refit, rows = {}, []
    for layer_index, layer in enumerate(layers):
        if layer_index > max(LAYERS):
            break
        layer.cuda()
        if layer_index in LAYERS:
            down = layer.mlp.down_proj
            checkpoint = down.weight.data.clone()
            refit[layer_index] = []
            for index in range(MASKS):
                rotations.sign_cache[("r4", layer_index)] = masks[layer_index][index].cuda()
                start_weight = fold_mask(w_fp[layer_index].cuda(), masks[layer_index][0], masks[layer_index][index], act)
                down.weight.data.copy_(start_weight.to(down.weight.dtype))
                engine = e14.GPTQ(down, sym=settings["weight_sym"], hessian_dtype=e14.HESSIAN_DTYPE,
                                  product_dtype=e14.HESSIAN_PRODUCT_DTYPE)
                handle = down.register_forward_hook(lambda _m, inputs, _o, engine=engine: engine.add_batch(inputs[0].detach()))
                with torch.inference_mode():
                    for sequence in range(tokens.shape[0]):
                        e14._layer_forward(layer, hidden[sequence:sequence + 1].cuda(), position_ids, position_embeddings)
                handle.remove()
                audit = engine.fasterquant(blocksize=128, percdamp=0.01, groupsize=settings["weight_groupsize"],
                                           act_order=settings["act_order"])
                fitted = down.weight.data.float().clone()
                refit[layer_index].append(fitted.cpu())
                row = {"layer": layer_index, "mask": index,
                       "weight_error_relative": float((fitted - start_weight).norm() / start_weight.norm()),
                       **{k: v for k, v in audit.__dict__.items() if isinstance(v, (int, float, bool, str))}}
                if index == 0:
                    row["c0_checkpoint_max_abs_difference"] = float((fitted - checkpoint.float()).abs().max())
                    row["c0_checkpoint_relative_difference"] = float((fitted - checkpoint.float()).norm() / checkpoint.float().norm())
                    row["c0_checkpoint_identical_entries"] = float((fitted == checkpoint.float()).float().mean())
                rows.append(row)
                print(f"[refit] layer {layer_index} mask {index}: {row}", flush=True)
                del engine
                torch.cuda.empty_cache()
            rotations.sign_cache[("r4", layer_index)] = masks[layer_index][0].cuda()
            down.weight.data.copy_(checkpoint)
        with torch.inference_mode():
            for sequence in range(tokens.shape[0]):
                value = e14._layer_forward(layer, hidden[sequence:sequence + 1].cuda(), position_ids, position_embeddings)
                scratch[sequence].copy_(value.squeeze(0).cpu())
        layer.cpu()
        hidden, scratch = scratch, hidden
    runtime.close()
    torch.save({layer: torch.stack(refit[layer]) for layer in LAYERS}, out / "refit.pt")
    del model, rotations, hidden, scratch, layers, layer, rotary
    free()
    (out / "refit.json").write_text(json.dumps({
        "gptq": {"blocksize": 128, "percdamp": 0.01, **settings, "calibration": "C0's 128 WikiText-2 windows of 2048 tokens",
                 "stream": "layers before L and the q/k/v, o, up/gate groups of L at their C0 quantized weights"},
        "rows": rows, "seconds": time.time() - started}, indent=1))


# -------------------------------------------------------------------------------------------- replay ---

class Replay:
    """Forward pre-hooks on the four down_proj modules, ahead of the runtime's own rotation hook."""

    def __init__(self, p: dict, rotations, masks, w_fp, refit):
        self.p, self.rotations = p, rotations
        self.masks = {layer: masks[layer].cuda() for layer in LAYERS}
        self.w_fp = {layer: torch.stack([fold_mask(w_fp[layer].cuda(), masks[layer][0], masks[layer][j], p["act"])
                                         for j in range(MASKS)]) for layer in LAYERS}
        self.w_q = {layer: refit[layer].cuda() for layer in LAYERS}
        self.keep = None
        self.reset()

    def reset(self) -> None:
        self.tokens = {layer: {key: [[] for _ in range(MASKS)] for key in TOKEN_KEYS} for layer in LAYERS}
        self.reference = {layer: [] for layer in LAYERS}
        self.groups = {layer: np.zeros((MASKS, 5)) for layer in LAYERS}   # groups, zero range, underflow, nondegenerate, sum mse/step^2
        self.checks = {layer: {"group_mean": 0.0, "energy": 0.0, "inverse": None} for layer in LAYERS}

    def install(self, model) -> list:
        return [model.model.layers[layer].mlp.down_proj.register_forward_pre_hook(self.hook(layer), prepend=True)
                for layer in LAYERS]

    def hook(self, layer: int):
        def pre(_module, inputs):
            if self.keep is not None and self.keep[1] > self.keep[0]:
                self.consume(layer, inputs[0][0, self.keep[0]:self.keep[1]].float())
            return None
        return pre

    @torch.inference_mode()
    def consume(self, layer: int, x: torch.Tensor) -> None:
        base, e19 = self.p["base"], self.p["e19"]
        wy = self.rotations.r4_wy[layer]
        count = x.shape[0]
        first_call = self.checks[layer]["inverse"] is None
        inverse = []
        y_ref = c0_mean = None
        energy = x.square().sum(-1).double()
        for index in range(MASKS):
            rotated = wy.apply(x, self.masks[layer][index])
            grouped = rotated.reshape(count, -1, GROUP)
            if index == 0:
                y_ref = rotated @ self.w_fp[layer][0].T
                self.reference[layer].append(y_ref.square().sum(-1).double().cpu())
                c0_mean = grouped.mean(-1)
            else:
                scale = c0_mean.abs().amax().clamp_min(1e-30)
                self.checks[layer]["group_mean"] = max(self.checks[layer]["group_mean"],
                                                       float((grouped.mean(-1) - c0_mean).abs().amax() / scale))
            self.checks[layer]["energy"] = max(self.checks[layer]["energy"], float(
                ((rotated.square().sum(-1).double() - energy).abs() / energy.clamp_min(1e-30)).amax()))
            dequantized, scale16, _zero16, _q = base.dynamic_asym_int4(rotated, GROUP)
            error = dequantized - rotated
            low, high = grouped.amin(-1), grouped.amax(-1)
            raw = (high - low) / base.QMAX
            zero_range = raw == 0
            underflow = (raw > 0) & (raw.to(torch.float16) == 0)
            regular = ~(zero_range | underflow)
            step = scale16.float().reshape(count, -1)
            ratio = error.reshape(count, -1, GROUP).square().mean(-1) / step.square()
            self.groups[layer][index] += np.array([regular.numel(), int(zero_range.sum()), int(underflow.sum()),
                                                   int(regular.sum()), float(ratio[regular].double().sum())])
            store = self.tokens[layer]
            store["in_se"][index].append(error.square().sum(-1).double().cpu())
            store["se_a4"][index].append((error @ self.w_fp[layer][index].T).square().sum(-1).double().cpu())
            store["se_w4a4"][index].append((dequantized @ self.w_q[layer][index].T - y_ref).square().sum(-1).double().cpu())
            store["se_w4"][index].append((rotated @ self.w_q[layer][index].T - y_ref).square().sum(-1).double().cpu())
            store["range"][index].append((high - low).mean(-1).double().cpu())
            if first_call:      # MSE after the inverse rotation against MSE in the rotated basis
                self.rotations.sign_cache[("r4", layer)] = self.masks[layer][index]
                back = e19.apply_transpose(self.rotations, "r4", layer, dequantized)
                inverse.append(float((back - x).square().sum() / error.square().sum().clamp_min(1e-30)))
        if first_call:
            self.rotations.sign_cache[("r4", layer)] = self.masks[layer][0]
            self.checks[layer]["inverse"] = inverse

    def arrays(self) -> dict:
        data = {key: np.stack([np.stack([torch.cat(self.tokens[layer][key][j]).numpy() for j in range(MASKS)])
                               for layer in LAYERS]).astype(np.float32) for key in TOKEN_KEYS}
        data["reference"] = np.stack([torch.cat(self.reference[layer]).numpy() for layer in LAYERS]).astype(np.float32)
        data["groups"] = np.stack([self.groups[layer] for layer in LAYERS])
        data["check_group_mean"] = np.array([self.checks[layer]["group_mean"] for layer in LAYERS])
        data["check_energy"] = np.array([self.checks[layer]["energy"] for layer in LAYERS])
        data["check_inverse"] = np.array([self.checks[layer]["inverse"] for layer in LAYERS])
        return data


def sequence_sets(p: dict, freeze: dict) -> dict[str, list[dict]]:
    """Calibration sets (every position) and the held-out prompts (the measured positions of the KL pass)."""
    c1 = torch.load(EXP / freeze["selection"]["primary"]["tokens"], weights_only=True)
    ids = freeze["selection"]["primary"]["pool_idx"]
    assert len(ids) == c1.shape[0]
    wiki = p["e14"]._quarot_calibration_tokens(p["model_id"], p["workdir"], 128, 2048, p["args"].calibration_seed)
    count = freeze["selection"]["secondary"]["sequences"]
    held = {row["id"]: row for row in map(json.loads, open(EXP / freeze["heldout"]["file"]))}
    return {
        "calib_c1": [{"id": f"c1_{pool}", "ids": c1[i].tolist(), "first": 1} for i, pool in enumerate(ids)],
        "calib_wiki": [{"id": f"wiki_{i}", "ids": wiki[i].tolist(), "first": 1} for i in range(count)],
        "heldout": [{"id": name, "ids": held[name]["ids"], "first": held[name]["measure_start"]} for name in freeze["heldout"]["ids"]],
    }


@torch.inference_mode()
def replay_set(out: Path, name: str, rows: list[dict], model, replay: Replay, chunk: int) -> None:
    directory = out / "replay" / name
    directory.mkdir(parents=True, exist_ok=True)
    started = time.time()
    for count, row in enumerate(rows):
        target = directory / f"{row['id']}.npz"
        if target.exists():
            continue
        ids, first = row["ids"], row["first"]
        tensor = torch.tensor(ids, dtype=torch.long)
        stepper = rm.Stepper(model)
        replay.reset()
        for start in range(0, len(ids), chunk):
            piece = tensor[start:start + chunk].unsqueeze(0)
            replay.keep = (max(first - 1 - start, 0), min(piece.shape[1], len(ids) - 1 - start))
            stepper(piece, start)
        replay.keep = None
        data = replay.arrays()
        assert data["reference"].shape[1] == len(ids) - first, (data["reference"].shape, len(ids), first)
        np.savez_compressed(target, **data)
        del stepper
        torch.cuda.empty_cache()
        relative = data["se_a4"].sum(-1) / data["reference"].sum(-1, keepdims=True)
        print(f"[replay] {name} {count + 1}/{len(rows)} {row['id']} A4-only relative output error, mask 0 per layer: "
              f"{np.round(relative[:, 0], 5).tolist()} {(time.time() - started) / 60:.1f} min", flush=True)
    (directory / "DONE").write_text(time.strftime("%F %T"))


# ----------------------------------------------------------------------------------------- selection ---

def prompt_table(directory: Path, ids: list[str]) -> dict[str, np.ndarray]:
    """Per prompt, layer and mask: relative down_proj output error (three kinds), mean range, activation MSE."""
    table = {key: [] for key in ("a4", "w4a4", "w4", "range", "in_mse", "tokens", "ratio", "zero_range", "underflow")}
    for name in ids:
        data = np.load(directory / f"{name}.npz")
        reference = data["reference"].astype(np.float64).sum(-1)[:, None]
        table["a4"].append(data["se_a4"].astype(np.float64).sum(-1) / reference)
        table["w4a4"].append(data["se_w4a4"].astype(np.float64).sum(-1) / reference)
        table["w4"].append(data["se_w4"].astype(np.float64).sum(-1) / reference)
        table["range"].append(data["range"].astype(np.float64).mean(-1))
        table["in_mse"].append(data["in_se"].astype(np.float64).mean(-1))
        table["tokens"].append(data["reference"].shape[1])
        groups = data["groups"]
        table["ratio"].append(groups[..., 4] / np.maximum(groups[..., 3], 1))
        table["zero_range"].append(groups[..., 1])
        table["underflow"].append(groups[..., 2])
    return {key: np.array(value) for key, value in table.items()}


def choose(table: dict[str, np.ndarray], prompts: np.ndarray | None = None) -> dict[str, list[int]]:
    """The frozen rule. winner: minimum over masks of the mean over prompts of the A4-only relative down_proj output
    squared error; worst: the maximum; range_only: minimum mean group range. Ties go to the lower index (C0 first)."""
    a4 = table["a4"] if prompts is None else table["a4"][prompts]
    width = table["range"] if prompts is None else table["range"][prompts]
    return {"winner": a4.mean(0).argmin(1).tolist(), "worst": a4.mean(0).argmax(1).tolist(),
            "range_only": width.mean(0).argmin(1).tolist()}


def phase_select(out: Path, p: dict, freeze: dict, sets: dict) -> dict:
    path = out / "selection.json"
    if path.exists():
        return json.loads(path.read_text())
    primary = prompt_table(out / "replay" / "calib_c1", [row["id"] for row in sets["calib_c1"]])
    secondary = prompt_table(out / "replay" / "calib_wiki", [row["id"] for row in sets["calib_wiki"]])
    chosen = choose(primary)
    selection = {
        "layers": list(LAYERS), "rule": freeze["selection"]["rule"], **chosen,
        "random": [freeze["selection"]["random_control_mask"]] * len(LAYERS), "c0_refit": [0] * len(LAYERS),
        "calibration_scores_a4": primary["a4"].mean(0).tolist(), "calibration_range": primary["range"].mean(0).tolist(),
        "secondary_wikitext": {**choose(secondary), "calibration_scores_a4": secondary["a4"].mean(0).tolist(),
                               "calibration_range": secondary["range"].mean(0).tolist()},
        "written": time.strftime("%F %T"), "heldout_read": (out / "replay" / "heldout").exists()}
    path.write_text(json.dumps(selection, indent=1))
    print(f"[select] {json.dumps({k: selection[k] for k in ('winner', 'range_only', 'worst', 'random')})}", flush=True)
    return selection


def build_bundles(out: Path, p: dict, selection: dict) -> None:
    """One checkpoint per bundle: C0's layer files, with down_proj of the four layers replaced where the mask differs."""
    pq, e14, e22 = p["pq"], p["e14"], p["e22"]
    refit = torch.load(out / "refit.pt", weights_only=True)
    source = e14.checkpoint_dir(e22.artifact_root(), p["key"], "nar_kmax", p["args"].seed, e22.PROTOCOL)
    relative = source.relative_to(p["workdir"])
    record = {}
    for tag, kind in BUNDLES.items():
        choice = dict(zip(LAYERS, selection[kind]))
        workdir = pq.workdir_for("m1", tag)
        pq.share_factors("m1", tag, "c0")
        target = workdir / relative
        if not (target / "DONE.json").exists():
            target.mkdir(parents=True, exist_ok=True)
            for path in sorted(source.glob("layer_*.pt")):
                layer = int(path.stem.split("_")[1])
                link = target / path.name
                link.unlink(missing_ok=True)
                if layer in choice and (choice[layer] != 0 or kind == "c0_refit"):
                    payload = torch.load(path, map_location="cpu", weights_only=True)
                    payload["mlp.down_proj"] = refit[layer][choice[layer]].to(payload["mlp.down_proj"].dtype)
                    torch.save(payload, link)
                else:
                    link.symlink_to(path)
            done = json.loads((source / "DONE.json").read_text())
            done["round4_bundle"] = {"tag": tag, "kind": kind, "r4_mask_per_layer": {str(k): v for k, v in choice.items()},
                                     "down_proj": "GPTQ refit in the mask's basis where the mask differs from C0"
                                                  + (" (and at mask 0: the repeat of C0's fit)" if kind == "c0_refit" else "")}
            (target / "DONE.json").write_text(json.dumps(done, indent=1, default=str))
        variant = {"rotation": "nar_kmax", "weights": "gptq",
                   "rotation_set": {"r4_masks": {"file": str((out / "masks.pt").resolve()),
                                                 "choice": {str(k): v for k, v in choice.items()}}}}
        (workdir / "RQ_VARIANT.json").write_text(json.dumps(variant))
        record[tag] = {"kind": kind, "choice": {str(k): v for k, v in choice.items()}, "workdir": str(workdir)}
    (out / "bundles.json").write_text(json.dumps(record, indent=1))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", default="runs/round4/g2")
    parser.add_argument("--freeze", default="configs/round4/freeze.json")
    parser.add_argument("--chunk", type=int, default=512)
    cli = parser.parse_args()
    out = EXP / cli.out
    out.mkdir(parents=True, exist_ok=True)
    freeze = json.loads((EXP / cli.freeze).read_text())
    assert tuple(freeze["g2"]["layers"]) == LAYERS and freeze["g2"]["alternatives"] == ALTERNATIVES
    started = time.time()
    meta = {"command": " ".join(sys.argv), "args": vars(cli), "started": time.strftime("%F %T"), **rq.environment_record()}
    (out / "meta.json").write_text(json.dumps(meta, indent=1, default=str))
    p = pipeline()
    phase_fp(out, p)
    phase_refit(out, p)
    sets = sequence_sets(p, freeze)
    if not all((out / "replay" / name / "DONE").exists() for name in sets):
        model, hooks, info = p["pq"].load_runtime("m1", "c0", "w4a4kv4")
        (out / "runtime.json").write_text(json.dumps(info, indent=1, default=str))
        replay = Replay(p, hooks.rotations, torch.load(out / "masks.pt", weights_only=True),
                        torch.load(out / "w_fp.pt", weights_only=True), torch.load(out / "refit.pt", weights_only=True))
        handles = replay.install(model)
        for name in ("calib_c1", "calib_wiki"):
            replay_set(out, name, sets[name], model, replay, cli.chunk)
        selection = phase_select(out, p, freeze, sets)      # frozen before any held-out prompt is read
        replay_set(out, "heldout", sets["heldout"], model, replay, cli.chunk)
        for handle in handles:
            handle.remove()
    selection = phase_select(out, p, freeze, sets)
    build_bundles(out, p, selection)
    meta.update({"finished": time.strftime("%F %T"), "seconds": time.time() - started})
    (out / "meta.json").write_text(json.dumps(meta, indent=1, default=str))
    (out / "DONE").write_text(time.strftime("%F %T"))


if __name__ == "__main__":
    main()
