#!/usr/bin/env python3
"""Future effect of one activation-quantization error (task of 2026-12-21, section 5).

Backbone: the original model in float32, default attention, nothing quantized. At one position t and one layer L the
real A4 error of a candidate rotation R is applied once, at one entry of the activation quantizer (--site):

  down     input of down_proj, R = R4 of the layer. e(t, R) = W [R^T Q(R x_t) - x_t] is added to the down_proj output
           (x_t the layer's clean MLP activation, W the down_proj weight).
  gateup   input shared by gate_proj and up_proj, R = R1. The quantizer of the pipeline sees R1 u_t, u_t the RMSNorm
           output before its weight g (the weight is fused into the consumers), so the MLP is fed g * R1^T Q(R1 u_t).
  qkv      input shared by q_proj, k_proj, v_proj, R = R1, the same construction at input_layernorm.

Q = the pipeline's dynamic asymmetric INT4 in groups of 128. The prefix up to t - 1 is the clean one; from t every row
of a batch has its own KV cache and is fed the same tokens. Logits at t + k predict token t + k + 1:

    d_k = KL(p_clean(. | u_<=t+k) || p_perturbed(. | u_<=t+k)),   D0 = d_0,   D+ = mean(d_1 .. d_64)

Rows of a batch (same layer, same position), in this order: clean, blank (a second clean row), the candidates at their
real error; with --controls the C0 error at 0.5, +0.1, -0.1, -1 times, every other candidate rescaled to the norm of
the C0 error (auxiliary), and one real K4 error (the last completed 32-token chunk of this layer's keys quantized as
the runtime does, seen from t on). Outside the batch with --controls: the C0 row replayed alone, the clean row alone,
the batch repeated. --replace-check N: for N positions per sequence the rotated model of the pipeline (float weights,
no other quantizer) with the real A4 at that one position of that entry (configs/dar/amendment_1.json).
--shuffle-from DIR --shift s: the errors stored by an earlier run for sequence (i + s) mod n are applied to sequence i
at the position of the same rank (the Shuffle control of section 6.1).

Candidates: c0 | identity | haar | mask<j> (down only: C0 with the sign mask j of round 4) | f:<name> (factor file
runs/dar/candidates/<model>/<name>/down_layer_XX.pt or r1.pt, C0 signs).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import pq_pipeline  # noqa: E402
import rq_common as rq  # noqa: E402

SEED = 20261221
H_MAIN, H_LONG = 64, 256
AMPS = (0.5, 0.1, -0.1, -1.0)
SITES = {"down": "r4", "gateup": "r1", "qkv": "r1"}


def positions_for(row_id: str, first: int, length: int, count: int) -> tuple[list[int], list[int]]:
    """count positions, one per equal stratum of the usable range (seeded by the id); three fixed quartile points."""
    low, high = first + 32, length - H_LONG - 2
    if high - low < 8 * count:
        raise ValueError(f"{row_id}: usable range {low}..{high} too short")
    rng = np.random.default_rng(int(hashlib.sha256(f"dar-{SEED}-{row_id}".encode()).hexdigest()[:16], 16))
    edges = np.linspace(low, high, count + 1).astype(int)
    main = [int(rng.integers(edges[i], edges[i + 1])) for i in range(count)]
    long = [int(low + q * (high - low)) for q in (0.25, 0.5, 0.75)]
    return main, long


class Rotations:
    """R and R^T of every candidate, for R4 (per layer) and R1 (global)."""

    def __init__(self, model_key: str, tag: str, config, exp_root: Path):
        from nar import activation_experiments as act
        from nar import e14_w4a4kv4 as e14
        from nar import e19_qwen3_e2e as e19
        from nar import experiment as base
        import r4_rotations
        self.e14, self.e19, self.base, self.act, self.r4r = e14, e19, base, act, r4_rotations
        key, _model_id, workdir, e22 = pq_pipeline.setup(model_key, tag)
        variant = pq_pipeline.variant_of(workdir)
        args = pq_pipeline.namespace(e22, key, workdir, ["evaluate", "--row", pq_pipeline.ROWS[variant["rotation"]], "--benchmark", "wikitext"])
        _id, canonical = act.model_id_and_key(key)
        self.set = (e14.ROTATION_SET or e14.RotationSet)(workdir, canonical, variant["rotation"], args.seed, config, torch.device("cuda"))
        self.transpose = getattr(e19, "_rq_original_apply_transpose", e19.apply_transpose)
        self.n = self.set.intermediate
        self.size = {"r4": self.set.intermediate, "r1": self.set.hidden}
        self.root = exp_root / "runs/dar/candidates" / model_key
        self.cache: dict = {}

    def pair(self, name: str, layer: int, label: str = "r4"):
        layer = 0 if label == "r1" else layer
        key = (name, layer, label)
        if key in self.cache:
            return self.cache[key]
        n = self.size[label]
        if name == "c0":
            pair = (lambda x: self.set.apply(label, layer, x), lambda y: self.transpose(self.set, label, layer, y))
        elif name == "identity":
            pair = (lambda x: x.float(), lambda y: y.float())
        elif name == "haar":
            q = self.r4r.haar(n, self.r4r.HAAR_OFFSET + self.e14._seed(0, label, layer), torch.device("cuda"))
            pair = (lambda x: x.float() @ q.T, lambda y: y.float() @ q)
        else:
            if name.startswith("mask") and label == "r4":
                factor = self.set.r4[layer]
                signs = self.r4r.build_masks(self.e14, [layer], n, self.e14.GROUP)[layer][int(name[4:])].float().cuda()
            elif name.startswith("f:"):
                path = self.root / name[2:] / ("r1.pt" if label == "r1" else f"down_layer_{layer:02d}.pt")
                factor = self.act.RotationFactor.load(path, torch.device("cuda"))
                signs = self.set.signs(label, layer, n)
            else:
                raise ValueError(name)
            shim = type("Shim", (), {"method": "nar_kmax", "r1": factor, "r4": {layer: factor}, "signs": lambda _self, _label, _layer, _n: signs})()
            pair = (lambda x: factor.apply(x, signs), lambda y: self.transpose(shim, label, layer, y))
        self.cache[key] = pair
        return pair

    def qdq(self, name: str, layer: int, x: torch.Tensor, label: str = "r4"):
        """x [n] in the original basis. Returns R^T Q(R x), the mean group range of R x, the round-trip error of R."""
        forward, inverse = self.pair(name, layer, label)
        rotated = forward(x.unsqueeze(0))
        quantized, _, _, _ = self.base.dynamic_asym_int4(rotated, self.e14.GROUP)
        groups = rotated.reshape(-1, self.e14.GROUP)
        spread = float((groups.amax(-1) - groups.amin(-1)).mean())
        trip = float((inverse(rotated)[0] - x).norm() / x.norm())
        return inverse(quantized.float())[0], spread, trip


def branch_cache(base_cache, batch: int, key_edit=None):
    """A cache whose layers are the prefix expanded to `batch` rows (not copied; the forward pass concatenates into new
    tensors). key_edit = (layer, row, start, quantized keys [kv_heads, 32, head_dim]) replaces one chunk in one row."""
    from transformers import DynamicCache
    cache = DynamicCache()
    for index, layer in enumerate(base_cache.layers):
        keys = layer.keys.expand(batch, -1, -1, -1)
        if key_edit is not None and key_edit[0] == index:
            keys = keys.clone()
            keys[key_edit[1], :, key_edit[2]:key_edit[2] + 32] = key_edit[3]
        cache.update(keys, layer.values.expand(batch, -1, -1, -1), index)
    return cache


def window(model, base_cache, tokens: torch.Tensor, t: int, batch: int, key_edit=None):
    """Hidden states [batch, len(tokens), hidden] of the window fed after the prefix."""
    ids = tokens.unsqueeze(0).expand(batch, -1).to("cuda")
    positions = torch.arange(t, t + tokens.shape[0], device="cuda").unsqueeze(0).expand(batch, -1)
    out = model.model(input_ids=ids, position_ids=positions, past_key_values=branch_cache(base_cache, batch, key_edit), use_cache=True)
    return out.last_hidden_state


def log_probs(model, hidden: torch.Tensor) -> torch.Tensor:
    return torch.log_softmax(model.lm_head(hidden).double(), dim=-1)


def divergence(lp_clean: torch.Tensor, lp: torch.Tensor):
    return (lp_clean.exp() * (lp_clean - lp)).sum(-1), lp_clean.argmax(-1) != lp.argmax(-1)


def site_modules(block, site: str):
    """(module whose value at position t is captured and changed, capture its input?, module whose output at t is the
    error in residual coordinates, the fused norm weight or None)."""
    if site == "down":
        return block.mlp.down_proj, True, block.mlp.down_proj, None
    if site == "gateup":
        return block.post_attention_layernorm, False, block.mlp.down_proj, block.post_attention_layernorm.weight
    return block.input_layernorm, False, block.self_attn.o_proj, block.input_layernorm.weight


@torch.inference_mode()
def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="m1")
    parser.add_argument("--tag", default="c0")
    parser.add_argument("--site", default="down", choices=list(SITES))
    parser.add_argument("--sequences", help="jsonl with id, ids, measure_start (default: the 32 M1 development sequences)")
    parser.add_argument("--rows", type=int, nargs="*")
    parser.add_argument("--layers", type=int, nargs="+", required=True)
    parser.add_argument("--candidates", nargs="+", default=["c0", "haar"])
    parser.add_argument("--positions", type=int, default=8)
    parser.add_argument("--controls", action="store_true")
    parser.add_argument("--replace-check", type=int, default=0, help="positions per sequence checked against the rotated model")
    parser.add_argument("--no-long", action="store_true", help="skip the 256-step quartile points")
    parser.add_argument("--shuffle-from", help="directory of an earlier run of the same set, site, layers and candidates")
    parser.add_argument("--shift", type=int, default=0)
    parser.add_argument("--out", required=True)
    cli = parser.parse_args()
    exp_root = HERE.parent
    out = exp_root / cli.out
    out.mkdir(parents=True, exist_ok=True)
    from transformers import AutoModelForCausalLM, DynamicCache
    import dar_wak
    model = AutoModelForCausalLM.from_pretrained(rq.snapshot_path(rq.MODELS[cli.model]["id"]), torch_dtype=torch.float32).cuda().eval()
    rotations = Rotations(cli.model, cli.tag, model.config, exp_root)
    base, e14, label = rotations.base, rotations.e14, SITES[cli.site]
    runtime = None
    if cli.replace_check:
        import dar_runtime
        rt_model, rt_hooks, _rt_info = dar_runtime.load(cli.model, cli.tag)
        rt_hooks.set_policy(float_layers=list(range(len(rt_model.model.layers))))
        rt_hooks.set_switches(w=False, a=False, k=False)
        rt_hooks.w_bank.clear()          # the float weights are in the model now and stay there; the two banks are not needed again
        torch.cuda.empty_cache()
        runtime = (rt_model, rt_hooks)
    blocks = model.model.layers
    candidates = list(cli.candidates)
    if candidates[0] != "c0":
        raise ValueError("the first candidate must be c0")
    if cli.shuffle_from and (cli.controls or cli.replace_check):
        raise ValueError("the shuffle control has no other controls")
    names = ["clean", "blank"] + candidates
    amps = [0.0, 0.0] + [1.0] * len(candidates)
    if cli.controls:
        names += [f"c0x{a:+g}" for a in AMPS] + [f"{c}@c0norm" for c in candidates[1:]] + ["K4chunk"]
        amps += list(AMPS) + [None] * (len(candidates) - 1) + [0.0]
    rows = dar_wak.load_rows(cli, exp_root)
    meta = {"command": " ".join(sys.argv), "args": vars(cli), "rows": names, "amplitudes": amps, "layers": cli.layers, "site": cli.site,
            "backbone": "original weights, float32, default attention", "H": [H_MAIN, H_LONG], "seed": SEED,
            "sequences": [row["id"] for row in rows], "started": time.strftime("%F %T"), **rq.environment_record()}
    (out / "meta.json").write_text(json.dumps(meta, indent=1, default=str))
    state = {"capture": None, "apply": None, "error": None}
    spec = {layer: site_modules(blocks[layer], cli.site) for layer in cli.layers}

    def enter(layer):                      # down: capture the input of down_proj
        def hook(_module, inputs):
            if state["capture"] is not None:
                state["capture"][layer] = inputs[0][:, 0, :].detach().clone()
        return hook

    def leave(layer):                      # down: add e to the output. gateup, qkv: capture / replace the norm output
        def hook(_module, _inputs, output):
            if cli.site != "down" and state["capture"] is not None:
                state["capture"][layer] = output[:, 0, :].detach().clone()
            if state["apply"] is not None and state["apply"][0] == layer:
                output = output.clone()
                if cli.site == "down":
                    output[:, 0, :] += state["apply"][1].to(output.dtype)
                else:
                    output[:, 0, :] = state["apply"][1].to(output.dtype)
                return output
        return hook

    def measure(layer):                    # the module output at t: the error in residual coordinates
        def hook(_module, _inputs, output):
            if state["error"] is not None and state["error"][0] == layer:
                state["error"][1].append(output[:, 0, :].detach().float().clone())
        return hook

    for layer in cli.layers:
        module, on_input, where, _weight = spec[layer]
        if on_input:
            module.register_forward_pre_hook(enter(layer))
        module.register_forward_hook(leave(layer))
        if cli.site != "down":
            where.register_forward_hook(measure(layer))
    started = time.time()
    for count, row in enumerate(rows):
        target = out / f"{row['id']}.npz"
        if target.exists():
            continue
        ids = torch.tensor(row["ids"], dtype=torch.long)
        main_pos, long_pos = positions_for(row["id"], row["measure_start"], len(ids), cli.positions)
        plan = sorted([(t, H_MAIN) for t in main_pos] + ([] if cli.no_long else [(t, H_LONG) for t in long_pos]))
        source = None
        if cli.shuffle_from:
            other = rows[(count + cli.shift) % len(rows)]
            source = np.load(exp_root / cli.shuffle_from / f"{other['id']}.npz")
            plan = [(t, H_MAIN) for t in sorted(main_pos)]
        cache, done = DynamicCache(), 0
        rt_cache = DynamicCache() if runtime else None
        store = {H_MAIN: [], H_LONG: []}
        extra = []
        checked = 0
        ranks = {t: i for i, t in enumerate(sorted(main_pos))}
        for t, horizon in plan:
            while done < t:                                   # clean prefix, the cache is extended in place
                piece = ids[done:min(done + 512, t)].unsqueeze(0).to("cuda")
                positions = torch.arange(done, done + piece.shape[1], device="cuda").unsqueeze(0)
                cache = model.model(input_ids=piece, position_ids=positions, past_key_values=cache, use_cache=True).past_key_values
                if runtime:
                    rt_cache = runtime[0].model(input_ids=piece, position_ids=positions, past_key_values=rt_cache, use_cache=True).past_key_values
                done += piece.shape[1]
            tokens = ids[t:t + horizon + 1]
            state["capture"] = {}
            lp_single = log_probs(model, window(model, cache, tokens, t, 1)[0])
            x_clean, state["capture"] = state["capture"], None
            record = {"t": t, "d": [], "flip": [], "sse": [], "e2": [], "x2": [], "spread": [], "trip": [], "delta": []}
            for index, layer in enumerate(cli.layers):
                x = x_clean[layer][0].float()
                _module, _on_input, where, norm_weight = spec[layer]
                scale = torch.ones_like(x) if norm_weight is None else norm_weight.float()
                deltas, sse, spread, trip = [], [], [], []           # delta = change of the captured value (x_hat - x)
                for c, name in enumerate(candidates):
                    if source is not None:
                        deltas.append(torch.tensor(source["delta_main"][ranks[t], index, c], device="cuda"))
                        s, r = float("nan"), float("nan")
                    else:
                        x_hat, s, r = rotations.qdq(name, layer, x / scale, label)
                        deltas.append(x_hat * scale - x)
                    sse.append(float(deltas[-1].square().sum()))
                    spread.append(s)
                    trip.append(r)
                changes = [torch.zeros_like(x), torch.zeros_like(x)] + deltas
                key_edit = None
                if cli.controls:
                    changes += [deltas[0] * a for a in AMPS]
                    changes += [d * (deltas[0].norm() / d.norm()) for d in deltas[1:]]
                    changes.append(torch.zeros_like(x))
                    start = (t // 32) * 32 - 32                 # last completed chunk; the runtime quantizes it for queries >= t
                    keys = cache.layers[layer].keys[0, :, start:start + 32]
                    quantized, _, _, _ = base.dynamic_asym_int4(keys.transpose(-1, -2).contiguous(), e14.K_TOKEN_GROUP)
                    key_edit = (layer, len(changes) - 1, start, quantized.transpose(-1, -2).to(keys.dtype))
                changes = torch.stack(changes)
                if cli.site == "down":                           # e = W delta, added to the output
                    batch = changes @ where.weight.float().T
                    errors = batch
                else:                                            # the changed input replaces the clean one
                    batch = x.unsqueeze(0) + changes
                    state["error"] = (layer, [])
                state["apply"] = (layer, batch)
                lp = log_probs(model, window(model, cache, tokens, t, batch.shape[0], key_edit))
                state["apply"] = None
                if cli.site != "down":
                    outputs, state["error"] = state["error"][1][0], None
                    errors = outputs - outputs[0:1]
                pairs = [divergence(lp[0], lp[i]) for i in range(batch.shape[0])]
                record["d"].append(torch.stack([p[0] for p in pairs]).cpu())
                record["flip"].append(torch.stack([p[1] for p in pairs]).cpu())
                record["sse"].append(sse)
                record["e2"].append(errors.square().sum(-1).tolist())
                record["x2"].append(float(x.square().sum()))
                record["spread"].append(spread)
                record["trip"].append(trip)
                record["delta"].append(torch.stack(deltas).cpu())
                if cli.controls:
                    item = {"id": row["id"], "t": t, "layer": layer, "H": horizon}
                    item["blank_single_vs_batch"] = float(divergence(lp[0], lp_single)[0].max())
                    state["apply"] = (layer, batch[2:3])
                    lp_one = log_probs(model, window(model, cache, tokens, t, 1)[0])
                    d_one = divergence(lp_single, lp_one)[0]
                    d_batch = pairs[2][0]
                    item["single_replay"] = {"D0": float(d_one[0]), "Dplus": float(d_one[1:H_MAIN + 1].mean()),
                                             "batch_D0": float(d_batch[0]), "batch_Dplus": float(d_batch[1:H_MAIN + 1].mean())}
                    state["apply"] = (layer, batch)
                    lp_again = log_probs(model, window(model, cache, tokens, t, batch.shape[0], key_edit))
                    state["apply"] = None
                    item["batch_repeat_max_abs_difference"] = float((lp_again - lp).abs().max())
                    del lp_again, lp_one
                    if runtime and checked < cli.replace_check and horizon == H_MAIN:
                        rt_model, rt_hooks = runtime
                        rt_block = rt_model.model.layers[layer]
                        rt_where = site_modules(rt_block, cli.site)[2]
                        rt_entry = {"down": rt_block.mlp.down_proj, "gateup": rt_block.mlp.gate_proj, "qkv": rt_block.self_attn.q_proj}[cli.site]
                        grabbed, seen = [], []
                        handle = rt_where.register_forward_hook(lambda _m, _i, o: grabbed.append(o[:, 0, :].detach().float().clone()))
                        handle_in = rt_entry.register_forward_pre_hook(      # registered last: sees the input after rotation and quantizer
                            lambda _m, inputs: seen.append(inputs[0][:, 0, :].detach().float().clone()))
                        rt_hooks.a_single = None
                        lp_rt_clean = log_probs(rt_model, window(rt_model, rt_cache, tokens, t, 1)[0])
                        rt_hooks.a_single = (layer, cli.site, t, t)
                        lp_rt = log_probs(rt_model, window(rt_model, rt_cache, tokens, t, 1)[0])
                        rt_hooks.a_single = None
                        handle.remove()
                        handle_in.remove()
                        d_rt = divergence(lp_rt_clean, lp_rt)[0]
                        delta_rt = rotations.transpose(rt_hooks.rotations, "r1", 0, grabbed[1] - grabbed[0])[0]     # residual coordinates
                        forward_c0, inverse_c0 = rotations.pair("c0", layer, label)
                        rotated_rt, quantized_rt = seen[0], seen[1]
                        own_q, _, _, _ = base.dynamic_asym_int4(rotated_rt, e14.GROUP)
                        rotated_plain = forward_c0((x / scale).unsqueeze(0))
                        plain_q, _, _, _ = base.dynamic_asym_int4(rotated_plain, e14.GROUP)
                        groups = rotated_rt.reshape(-1, e14.GROUP)
                        step = ((groups.amax(-1) - groups.amin(-1)) / 15).repeat_interleave(e14.GROUP).reshape(1, -1)
                        check = {"quantizer_output_equal": bool(torch.equal(own_q.float(), quantized_rt)),
                                 "two_float_models": {
                                     "rotated_input_relative_l2": float((rotated_plain - rotated_rt).norm() / rotated_rt.norm()),
                                     "rotated_input_max_abs_difference_in_steps": float(((rotated_plain - rotated_rt).abs() / step).max()),
                                     "share_of_values_quantized_to_another_level": float((((plain_q.float() - quantized_rt).abs() / step) > 0.5).float().mean()),
                                     "e_relative_l2": float((delta_rt - errors[2]).norm() / errors[2].norm())},
                                 "runtime_D0": float(d_rt[0]), "runtime_Dplus": float(d_rt[1:H_MAIN + 1].mean()),
                                 "injected_D0": float(d_one[0]), "injected_Dplus": float(d_one[1:H_MAIN + 1].mean()),
                                 "clean_KL_plain_vs_runtime_max": float(divergence(lp_single, lp_rt_clean)[0].max())}
                        if cli.site == "down":      # same path: the error rebuilt from the runtime's own rotated input
                            e_path = ((inverse_c0(quantized_rt) - inverse_c0(rotated_rt)) @ where.weight.float().T)[0]
                            check["same_path_e_relative_l2"] = float((delta_rt - e_path).norm() / e_path.norm())
                        item["replace_check"] = check
                        del lp_rt, lp_rt_clean
                    extra.append(item)
                del lp
            if runtime and horizon == H_MAIN:
                checked += 1
            store[horizon].append(record)
            del lp_single
        arrays = {}
        for horizon, tag in ((H_MAIN, "main"), (H_LONG, "long")):
            records = store[horizon]
            if not records:
                continue
            arrays[f"t_{tag}"] = np.array([r["t"] for r in records])
            arrays[f"d_{tag}"] = torch.stack([torch.stack(r["d"]) for r in records]).numpy()                 # [position, layer, row, k]
            arrays[f"flip_{tag}"] = torch.stack([torch.stack(r["flip"]) for r in records]).numpy()
            for key in ("sse", "e2", "x2", "spread", "trip"):
                arrays[f"{key}_{tag}"] = np.array([r[key] for r in records], dtype=np.float64)
            if tag == "main":
                arrays["delta_main"] = torch.stack([torch.stack(r["delta"]) for r in records]).numpy().astype(np.float32)   # [position, layer, candidate, n]
        np.savez_compressed(target, **arrays)
        if extra:
            (out / f"{row['id']}.controls.json").write_text(json.dumps(extra, indent=1))
        d = arrays["d_main"]
        line = " ".join(f"L{layer}: D0 {np.median(d[:, i, 2, 0]):.2e} D+ {np.median(d[:, i, 2, 1:].mean(-1)):.2e} blank {d[:, i, 1].max():.1e}"
                        for i, layer in enumerate(cli.layers))
        print(f"[dar_perturb] {count + 1}/{len(rows)} {row['id']} c0 medians {line} {(time.time() - started) / 60:.1f} min", flush=True)
        del cache, rt_cache
        torch.cuda.empty_cache()
    (out / "DONE").write_text(time.strftime("%F %T"))


if __name__ == "__main__":
    main()
