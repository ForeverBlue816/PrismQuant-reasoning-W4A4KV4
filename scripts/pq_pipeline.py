#!/usr/bin/env python3
"""PrismQuant W4A4KV4 on the two reasoning models, through the research pipeline.

The public PrismQuant package loads released checkpoints only; calibration and
GPTQ live in the research pipeline (``nar/``, cloned at a pinned commit under
$RQ_ROOT/research). This driver calls that pipeline's own commands
(E22 calibrate -> control -> gptq) with its default hyperparameters and the
Qwen-family default configuration:

  rotations   nar_kmax (R1 global, R2 per-layer V, R4 per-layer down-input), seed 0
  weights     GPTQ, asymmetric per-group-128 ("g128_asym"), fp32 containers
  activations asymmetric group-128 INT4 at the seven linear inputs
  KV cache    KIVI-style INT4, 32-token residual
  calibration 128 WikiText-2 train sequences of 2048 tokens (rotations: the
              first 128 BOS-prefixed chunks; GPTQ: 128 random windows, seed 0)

No file of the pipeline is edited. What this driver adds, all of it plumbing:

  * the two model ids are registered in the pipeline's model tables;
  * for M1 (Qwen2.5 architecture) the pipeline's Qwen3 architecture audit is
    replaced by the same audit with two checks waived: biased q/k/v
    projections and the absence of q_norm/k_norm. Neither changes the method:
    R1 folds into the input axis of q/k/v (bias untouched), R2 is applied
    online to the v_proj output (bias included) and folded into o_proj, which
    has no bias. The pipeline's rotation-only control (rotated, unquantized
    model must reproduce the fp32 reference) must pass before GPTQ runs;
  * calibration sequences can be replaced (E3) by pre-writing the token caches
    the pipeline reads, so nothing but the sequences changes.

Ablation variants (one change each against the default; see ABLATIONS below):

  quantize --rotation hadamard   the pipeline's own Hadamard (QuaRot-style) rotation row
  quantize --weights rtn         round-to-nearest on the same weight grid: the GPTQ engine
                                 is given an identity Hessian, so no error is propagated
  runtime  w4a4kv4_acttoken      activations: symmetric per-token INT4 (the pipeline's
                                 "quarot_symmetric_token" quantizer) instead of asymmetric group-128
  runtime  w4a4kv4_kvtoken       KV cache: every key and value quantized per token and head
                                 (asymmetric INT4, one group of head_dim), no full-precision
                                 window, instead of KIVI-style with a 32-token window
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import torch

RQ_ROOT = Path(os.environ.get("RQ_ROOT", "/projects/nar/nar-validation/reasoning-w4a4kv4"))
RESEARCH = RQ_ROOT / "research"
SHARED_CACHE = Path("/projects/nar/nar-validation/cache")
sys.path.insert(0, str(RESEARCH))
sys.path.insert(0, str(Path(__file__).resolve().parent))

KEYS = {"m1": "r1_distill_qwen_1.5b", "m2": "qwen3_4b_thinking_2507", "m3": "r1_distill_qwen_7b"}
ROTATION = "nar_kmax"
ROWS = {"nar_kmax": "nar_kmax_asym_g128", "hadamard": "hadamard_asym_g128"}
RUNTIME_CONFIGS = ("w4a4kv4", "w4a4kv16", "w4a16kv4", "w4a4kv4_acttoken", "w4a4kv4_kvtoken",
                   # V-only rounding variants (scripts/pq_vround.py): everything else as in w4a4kv4
                   "w4a4kv4_vnearest", "w4a4kv4_vjoint", "w4a4kv4_vsign", "w4a4kv4_vsign1", "w4a4kv4_vsign2")


def variant_of(workdir: Path) -> dict:
    """Rotation and weight algorithm of the checkpoint in this workdir (default: nar_kmax, GPTQ)."""
    path = workdir / "RQ_VARIANT.json"
    return json.loads(path.read_text()) if path.exists() else {"rotation": ROTATION, "weights": "gptq"}
WAIVED_FOR_QWEN2 = ("biased linear modules present", "q_norm/k_norm")


def workdir_for(model: str, tag: str) -> Path:
    """One pipeline workdir per (model, calibration setting); shared model/dataset caches."""
    root = RQ_ROOT / "pq_work" / f"{model}_{tag}"
    cache = root / "cache"
    (cache / "tokenized").mkdir(parents=True, exist_ok=True)
    for name in ("huggingface", "datasets"):
        link = cache / name
        if not link.exists():
            link.symlink_to(SHARED_CACHE / name)
    return root


def setup(model: str, tag: str):
    """Register the model and point the pipeline at its workdir."""
    import rq_common as rq
    from nar import activation_experiments as act
    from nar import e19_qwen3_e2e as e19
    from nar import e22_qwen3_family as e22
    from nar import experiment as base

    key, model_id = KEYS[model], rq.MODELS[model]["id"]
    act.MODEL_IDS[key] = model_id
    base.MODEL_IDS[key] = model_id
    if key not in e22.FAMILY:
        e22.FAMILY = e22.FAMILY + (key,)
    workdir = workdir_for(model, tag)
    e22.WORKDIR = workdir
    e22.configure(key)
    original_audit = e19.architecture_audit

    def audit_with_waivers(loaded):
        """The pipeline's audit; on a Qwen2 model the two documented checks are waived."""
        try:
            return original_audit(loaded)
        except AssertionError as error:
            if loaded.config.model_type != "qwen2":
                raise
            problems = [line.strip() for line in str(error).splitlines()[1:] if line.strip()]
            remaining = [p for p in problems if not any(w in p for w in WAIVED_FOR_QWEN2)]
            biased = [name for name, module in loaded.named_modules()
                      if isinstance(module, torch.nn.Linear) and module.bias is not None]
            unexpected = [name for name in biased if not name.endswith(("q_proj", "k_proj", "v_proj"))]
            if remaining or unexpected:
                raise AssertionError(f"audit problems beyond the waived ones: {remaining} {unexpected}") from error
            shapes = e19.EXPECTED
            return {"model_id": e19.MODEL_ID, "architecture": loaded.config.architectures[0], "shapes": shapes,
                    "waived_problems": problems, "linear_modules_with_bias": len(biased),
                    "kv_group_counts": {
                        "k_per_channel_groups": shapes["head_dim"] // 32,
                        "v_per_token_group_size": shapes["head_dim"],
                        "kv_heads": shapes["num_key_value_heads"],
                        "num_key_value_groups": shapes["num_attention_heads"] // shapes["num_key_value_heads"]},
                    "problems": []}

    e19.architecture_audit = audit_with_waivers
    # Round 4: a workdir whose RQ_VARIANT.json carries "rotation_set" replaces the pipeline's rotation set (controls
    # on the rotation: Haar, identity, alternative R4 sign masks; scripts/r4_rotations.py).
    spec = variant_of(workdir).get("rotation_set")
    if spec:
        import r4_rotations
        from nar import e14_w4a4kv4 as e14
        r4_rotations.install(spec, e14, e19)
    elif hasattr(e19, "_rq_original_rotation_set"):
        e19.Qwen3RotationSet = e19._rq_original_rotation_set
        e19.apply_transpose = e19._rq_original_apply_transpose
        e19.install_extension_hooks()
    return key, model_id, workdir, e22


def namespace(e22, key: str, workdir: Path, extra: list[str]):
    args = e22.parser().parse_args(["--workdir", str(workdir), "--model", key, *extra])
    args.artifact_root = str(e22.artifact_root())
    return args


def inject_calibration(workdir: Path, key: str, tokens: torch.Tensor, calibration_seed: int = 0) -> dict:
    """Pre-write the two token caches the pipeline reads (rotations and GPTQ)."""
    count, length = tokens.shape
    names = [f"{key}-train-o0-n{count}-l{length}.pt",
             f"{key}-quarot-wikitext2-train-seed{calibration_seed}-n{count}-l{length}.pt"]
    for name in names:
        torch.save(tokens.long().cpu(), workdir / "cache" / "tokenized" / name)
    return {"files": names, "sequences": count, "sequence_length": length, "tokens": count * length}


def use_rtn_weights() -> None:
    """Ablation: the pipeline's GPTQ engine with an identity Hessian.

    With H = I the inverse Cholesky factor is diagonal, so the column-by-column update
    propagates no error: every weight is rounded to the nearest point of the same grid
    (same group size, asymmetry and clipping search) that GPTQ would have used.
    """
    from nar import e14_w4a4kv4 as e14

    def identity_hessian(self, inp):
        if self.nsamples == 0:
            # in place: this hook runs in inference mode, and fasterquant edits the Hessian outside it
            self.hessian.zero_().fill_diagonal_(1)
        self.nsamples += 1

    e14.GPTQ.add_batch = identity_hessian


def use_token_weights(tokens: torch.Tensor, weights: torch.Tensor, lam: float, scope: str) -> dict:
    """Round 3, W1: decision-weighted calibration statistics.

    v_t = (1 - lam) + lam * w_t / mean(w). In every statistics pass the activation rows of token t are multiplied
    by sqrt(v_t) before they enter the accumulator; the forward pass itself is not touched, and nothing else of the
    method changes. scope "both": the rotation statistics (R1 sketch and permutation energies, per-head V second
    moments, R4 sketch and permutation energies) and the GPTQ Hessian; scope "gptq": the GPTQ Hessian only.

    The pipeline feeds one calibration sequence at a time. Rotation passes run the whole model, so the sequence is
    recognised from the input ids at the embedding; the GPTQ loop calls the layer on the sequences in order.
    """
    from nar import activation_experiments as act
    from nar import e14_w4a4kv4 as e14
    from nar import e18_70b as e18

    count, length = tokens.shape
    assert weights.shape == tokens.shape, (weights.shape, tokens.shape)
    v = (1 - lam) + lam * weights.double() / weights.double().mean()
    root = v.sqrt().float()
    lookup = {tokens[row].numpy().tobytes(): row for row in range(count)}
    state = {"row": None, "layer_calls": 0}
    calls = {name: 0 for name in ("r1_sketch", "r2_v_moment", "r1_energy", "r4_sketch", "r4_energy", "gptq_hessian")}

    def scaled(value: torch.Tensor, name: str) -> torch.Tensor:
        row = state["row"]
        if row is None or value.shape[0] != 1 or value.shape[-2] != length:
            raise RuntimeError(f"{name}: statistics for an input that is not one calibration sequence {tuple(value.shape)}")
        calls[name] += 1
        return value * root[row].to(value.device, value.dtype).view(1, length, 1)

    def embedding_hook(module, inputs):
        if isinstance(module, torch.nn.Embedding) and inputs and torch.is_tensor(inputs[0]) and inputs[0].dtype == torch.long:
            ids = inputs[0]
            state["row"] = lookup.get(ids[0].cpu().numpy().tobytes()) if tuple(ids.shape) == (1, length) else None

    torch.nn.modules.module.register_module_forward_pre_hook(embedding_hook)

    if scope == "both":
        consume_r1 = e14.RotationCalibrationCollector.consume_r1
        e14.RotationCalibrationCollector.consume_r1 = lambda self, value: consume_r1(self, scaled(value, "r1_sketch"))
        v_hook = e14.RotationCalibrationCollector.v_hook

        def weighted_v_hook(self, layer):
            inner = v_hook(self, layer)

            def hook(module, inputs, output):
                inner(module, inputs, scaled(output, "r2_v_moment"))     # returns nothing: the output stays as it is
            return hook
        e14.RotationCalibrationCollector.v_hook = weighted_v_hook
        energy_hook = e14.RotationEnergyCollector.hook

        def weighted_energy_hook(self, module, inputs, output):
            energy_hook(self, module, inputs, scaled(output, "r1_energy"))
        e14.RotationEnergyCollector.hook = weighted_energy_hook
        sketch = act.SketchCollector.consume
        act.SketchCollector.consume = lambda self, site, layer, value: sketch(self, site, layer, scaled(value, "r4_sketch"))
        energy = e18.MultiRankEnergyCollector.consume
        e18.MultiRankEnergyCollector.consume = (
            lambda self, site, layer, value: energy(self, site, layer, scaled(value, "r4_energy")))

    layer_forward = e14._layer_forward

    def counted_layer_forward(*args, **kwargs):
        state["row"] = state["layer_calls"] % count        # every loop of the GPTQ stage visits the sequences in order
        state["layer_calls"] += 1
        return layer_forward(*args, **kwargs)
    e14._layer_forward = counted_layer_forward
    add_batch = e14.GPTQ.add_batch
    e14.GPTQ.add_batch = lambda self, inp: add_batch(self, scaled(inp, "gptq_hessian"))
    return {"lambda": lam, "scope": scope, "v_min": float(v.min()), "v_max": float(v.max()), "v_mean": float(v.mean()),
            "weight_share_top_15pct": float(v.flatten().sort(descending=True).values[: int(0.15 * v.numel())].sum() / v.sum()),
            "calls": calls, "state": state, "sequences": count}


def share_factors(model: str, tag: str, source_tag: str) -> dict:
    """Round 4 controls reuse a finished calibration: the factor directory is linked, the token caches copied."""
    import shutil
    workdir, source = workdir_for(model, tag), workdir_for(model, source_tag)
    link = workdir / "activations"
    if not link.exists():
        link.symlink_to(source / "activations")
    copied = []
    for path in sorted((source / "cache" / "tokenized").glob("*.pt")):
        target = workdir / "cache" / "tokenized" / path.name
        if not target.exists():
            shutil.copy2(path, target)
        copied.append(path.name)
    return {"factors_from": source_tag, "activations": str(link.resolve()), "token_caches": copied}


class ResourceLog:
    """Stage and memory of a job, rewritten every 20 s to <path>: if the job is killed (host out-of-memory leaves no
    Python traceback), the file names the stage it was in and the peak host and GPU memory up to then."""

    def __init__(self, path: Path):
        import threading
        self.path, self.stage_name, self.stages, self.clock = Path(path), "start", [], time.time()
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.stop = threading.Event()
        self.thread = threading.Thread(target=self._loop, daemon=True)
        self.thread.start()

    @staticmethod
    def host_gib() -> dict:
        fields = dict(line.split(":", 1) for line in open("/proc/self/status") if line.startswith(("VmRSS", "VmHWM")))
        return {"rss": int(fields["VmRSS"].split()[0]) / 2 ** 20, "peak_rss": int(fields["VmHWM"].split()[0]) / 2 ** 20}

    def snapshot(self, state: str = "running") -> dict:
        gpu = ({"allocated_peak": torch.cuda.max_memory_allocated() / 2 ** 30, "reserved_peak": torch.cuda.max_memory_reserved() / 2 ** 30}
               if torch.cuda.is_available() and torch.cuda.is_initialized() else None)
        return {"state": state, "stage": self.stage_name, "stages_entered": self.stages, "seconds": time.time() - self.clock,
                "host_memory_gib": self.host_gib(), "gpu_memory_gib": gpu, "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
                "written": time.strftime("%F %T")}

    def write(self, state: str = "running", **extra) -> dict:
        record = {**self.snapshot(state), **extra}
        scratch = self.path.with_suffix(".tmp")
        scratch.write_text(json.dumps(record, indent=1))
        scratch.replace(self.path)
        return record

    def _loop(self) -> None:
        while not self.stop.wait(20):
            self.write()

    def stage(self, name: str) -> None:
        self.stage_name = name
        self.stages.append({"stage": name, "at_seconds": time.time() - self.clock, **self.host_gib()})
        self.write()
        print(f"[stage] {name}", flush=True)

    def close(self, state: str, **extra) -> dict:
        self.stop.set()
        return self.write(state, **extra)


def keep_model_on_gpu(record: dict) -> None:
    """The GPTQ stage moves the whole model to the CPU and one layer at a time back to the GPU. A float32 7B model
    (30 GB) does not fit in the host memory of a one-GPU job here, so the moves to the CPU are switched off: every
    module stays on the GPU it was loaded to. The embedding then needs its token ids on that GPU. The arithmetic is
    the same; only where idle layers wait differs."""
    torch.nn.Module.cpu = lambda self: self

    def ids_to_weight_device(module, inputs):
        if isinstance(module, torch.nn.Embedding) and inputs and torch.is_tensor(inputs[0]) \
                and inputs[0].device != module.weight.device:
            return (inputs[0].to(module.weight.device),) + tuple(inputs[1:])
        return None

    torch.nn.modules.module.register_module_forward_pre_hook(ids_to_weight_device)
    record["keep_model_on_gpu"] = "GPTQ stage: no module is moved to the CPU (host memory of the job is below the model size)"


def quantize(cli) -> None:
    clock = time.time()
    resources = ResourceLog(Path(cli.record).with_suffix(".resources.json"))
    try:
        _quantize(cli, clock, resources)
    except BaseException as error:      # the stage and the memory at the failure stay on disk
        resources.close("failed", error=repr(error)[:2000])
        raise


def _quantize(cli, clock: float, resources: ResourceLog) -> None:
    rotation = cli.rotation
    rotation_set = json.loads(cli.rotation_set) if cli.rotation_set else None
    shared = None
    variant = {"rotation": rotation, "weights": cli.weights}
    if rotation_set:
        if not cli.factors_from:
            raise SystemExit("--rotation-set needs --factors-from: the sites it keeps read that calibration's factors")
        shared = share_factors(cli.model, cli.tag, cli.factors_from)
        variant["rotation_set"] = rotation_set
    (workdir_for(cli.model, cli.tag) / "RQ_VARIANT.json").write_text(json.dumps(variant))
    key, model_id, workdir, e22 = setup(cli.model, cli.tag)
    if cli.weights == "rtn":
        use_rtn_weights()
    record = {"command": " ".join(sys.argv), "model": cli.model, "model_key": key, "model_id": model_id,
              "tag": cli.tag, "workdir": str(workdir), "rotation": rotation, "protocol": e22.PROTOCOL,
              "weights": cli.weights,
              "activation_kind": e22.ACTIVATION_KIND, "started": time.strftime("%F %T"),
              "rotation_set": rotation_set, "shared_calibration": shared}
    sequences, length = 128, 2048
    if cli.calib_tokens:
        tokens = torch.load(cli.calib_tokens, map_location="cpu", weights_only=True)
        record["calibration_override"] = {"source": cli.calib_tokens, **inject_calibration(workdir, key, tokens)}
        sequences, length = tokens.shape
        (workdir / "CALIBRATION_OVERRIDE.json").write_text(json.dumps(record["calibration_override"], indent=2))
    else:
        record["calibration_override"] = None
    weighting = None
    if cli.token_weights:
        if not cli.calib_tokens:
            raise SystemExit("--token-weights needs --calib-tokens: the weights belong to those sequences")
        loaded = torch.load(cli.token_weights, map_location="cpu", weights_only=True)
        weighting = use_token_weights(tokens.long().cpu(), loaded["w"], cli.weight_lambda, cli.weight_scope)
        record["token_weighting"] = {"file": cli.token_weights, **{k: v for k, v in weighting.items() if k not in ("calls", "state")}}
        (workdir / "TOKEN_WEIGHTING.json").write_text(json.dumps(record["token_weighting"], indent=2))
    calib = ["--calibration-sequences", str(sequences), "--seq-len", str(length)]
    record["calibration"] = {"sequences": sequences, "sequence_length": length, "tokens": sequences * length}
    from nar import e19_qwen3_e2e as e19
    record["research_commit"] = e19.git_commit()

    if rotation_set is None:     # a control on the rotation reuses the linked factors: nothing is calibrated again
        resources.stage("rotation calibration")
        e22.calibrate_command(namespace(e22, key, workdir, [*calib, "calibrate"]))
    # The control evaluates on WikiText-2 test windows; it keeps the default 2048 length.
    resources.stage("rotation-only control")
    e22.control_command(namespace(e22, key, workdir, ["control", "--rotations", rotation]))
    control = json.loads((workdir / "results" / key / "e22_control.json").read_text())
    record["rotation_only_control"] = [row for row in control["rows"] if row["rotation"] == rotation]
    if cli.keep_model_on_gpu:
        keep_model_on_gpu(record)
    resources.stage("GPTQ")
    e22.gptq_command(namespace(e22, key, workdir, [*calib, "gptq", "--rotation", rotation]))
    if weighting is not None:
        record["token_weighting"]["weighted_statistics_calls"] = weighting["calls"]
        record["token_weighting"]["layer_forward_calls"] = weighting["state"]["layer_calls"]
        if weighting["state"]["layer_calls"] % weighting["sequences"]:
            raise SystemExit("the GPTQ stage did not visit the sequences in whole rounds: weights may be misaligned")
    record["finished"] = time.strftime("%F %T")
    record["seconds"] = time.time() - clock
    record["peak_gpu_memory_gib"] = {"allocated": torch.cuda.max_memory_allocated() / 2 ** 30,
                                     "reserved": torch.cuda.max_memory_reserved() / 2 ** 30}
    record["gpu"] = torch.cuda.get_device_name(0)
    record["resources"] = resources.close("finished")
    out = Path(cli.record)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(record, indent=2, default=str))
    print(json.dumps(record, indent=2, default=str))


def per_token_kv_hooks(e14, base):
    """Ablation runtime: the pipeline's hooks with the KV quantizer swapped.

    Every key and value, the current token's included, is quantized per token and head
    (asymmetric INT4 over the head_dim values, the quantizer the default applies to values
    older than its window); there is no full-precision window. Queries stay unquantized.
    """
    from transformers.models.llama.modeling_llama import repeat_kv

    class PerTokenKV(e14.RuntimeHooks):
        def attention(self, module, query, key, value, attention_mask, **kwargs):
            head_dim = self.rotations.head_dim
            scaling = kwargs.get("scaling", getattr(module, "scaling", head_dim ** -0.5))
            if attention_mask is not None and attention_mask.dtype == torch.bool:
                attention_mask = torch.zeros(attention_mask.shape, dtype=query.dtype, device=query.device
                                             ).masked_fill_(~attention_mask, torch.finfo(query.dtype).min)
            key, _, _, _ = base.dynamic_asym_int4(key, head_dim)
            value, _, _, _ = base.dynamic_asym_int4(value, head_dim)
            key = repeat_kv(key.to(query.dtype), module.num_key_value_groups)
            value = repeat_kv(value.to(query.dtype), module.num_key_value_groups)
            weights = torch.matmul(query, key.transpose(-1, -2)).mul_(scaling)
            causal = torch.arange(key.shape[-2], device=query.device).unsqueeze(0) <= torch.arange(
                key.shape[-2] - query.shape[-2], key.shape[-2], device=query.device).unsqueeze(1)
            weights.masked_fill_(~causal.unsqueeze(0).unsqueeze(0), torch.finfo(weights.dtype).min)
            if attention_mask is not None:
                weights.add_(attention_mask[..., : key.shape[-2]])
            weights = torch.nn.functional.softmax(weights, dim=-1, dtype=torch.float32).to(query.dtype)
            return torch.matmul(weights, value).transpose(1, 2).contiguous(), None

    return PerTokenKV


def load_runtime(model: str, tag: str, quant_config: str = "w4a4kv4"):
    """The quantized model with the reference runtime hooks installed."""
    from nar import e14_w4a4kv4 as e14
    from nar import e19_qwen3_e2e as e19
    from nar import experiment as base
    key, model_id, workdir, e22 = setup(model, tag)
    mx_name = None
    if quant_config.startswith("mxwa_"):      # MXFP4 weights and inputs (scripts/dar_mx.py); K, V, rotations and window as w4a4kv4
        mx_name, quant_config = quant_config[len("mxwa_"):], "w4a4kv4"
    first_mode = None
    if quant_config.startswith("w4a4kv4_first"):      # first-position study (scripts/pq_first.py): mode A-D, then the position
        first_mode, quant_config = quant_config[len("w4a4kv4_first"):], "w4a4kv4"
    fit = quant_config == "w4a4kv4_fit"        # A4 with fitted range (scripts/gq_core.py): same codes and metadata, everything else as w4a4kv4
    if fit:
        quant_config = "w4a4kv4"
    if quant_config not in RUNTIME_CONFIGS:
        raise ValueError(quant_config)
    variant = variant_of(workdir)
    rotation = variant["rotation"]
    args = namespace(e22, key, workdir, ["evaluate", "--row", ROWS[rotation], "--benchmark", "wikitext"])
    activation_kind = {"w4a16kv4": None, "w4a4kv4_acttoken": "quarot_symmetric_token"}.get(
        quant_config, e22.ACTIVATION_KIND)
    quantize_kv = quant_config != "w4a4kv16"
    kv_kind = "token" if quant_config == "w4a4kv4_kvtoken" else "kivi"
    reference_runtime = os.environ.get("RQ_FAST_RUNTIME") != "1"   # incremental runtime is opt-in
    v_rounding = None
    if quant_config.startswith("w4a4kv4_v"):      # V-only rounding: the same quantizers, another choice of the V codes
        import pq_vround
        v_mode, v_seed = pq_vround.CONFIGS[quant_config]
        hooks_class = pq_vround.build(e14, base, v_mode, v_seed, incremental=not reference_runtime)
        v_rounding = {"mode": v_mode, "sign_seed": v_seed, "scope": "values outside the 32-token full-precision window",
                      "group": "one token and KV head (head_dim values)"}
    elif reference_runtime:      # the pipeline's own hooks: every step quantizes the whole KV cache again
        hooks_class = per_token_kv_hooks(e14, base) if kv_kind == "token" else e14.RuntimeHooks
    else:                      # same quantizers, quantized prefix kept between steps (pq_fast_runtime.py)
        import pq_fast_runtime
        hooks_class = pq_fast_runtime.build(e14, base, kv_kind)
    if mx_name is not None:
        import dar_mx
        hooks_class = dar_mx.wrap(hooks_class)
    if first_mode is not None:
        import pq_first
        hooks_class = pq_first.wrap(hooks_class, e14)
    if fit:
        import gq_core
        hooks_class = gq_core.runtime(hooks_class)
    lean = os.environ.get("RQ_LEAN_KV") == "1"      # same attention, no full-precision copy of old tokens (gen_eval.py --lean-kv)
    if lean:
        if reference_runtime or kv_kind != "kivi" or v_rounding is not None or first_mode is not None or not quantize_kv:
            raise ValueError("RQ_LEAN_KV needs the incremental runtime with the KV4 of C0")
        import pq_lean_runtime
        hooks_class = pq_lean_runtime.wrap(hooks_class, e14)
        if os.environ.get("RQ_SECOND_LOOK"):           # gen_resume.py --second-look
            import pq_second_look
            hooks_class = pq_second_look.wrap(hooks_class)
    net, rotations = e14.load_quantized_model(workdir, e22.artifact_root(), key, rotation, args.seed,
                                              args.weight_row_batch, protocol=e22.PROTOCOL)
    e22._clear_generation_limits(net)
    trip = e19.round_trip_audit(rotations, rotations.layers, tolerance=args.round_trip_tolerance)
    hooks = hooks_class(net, rotations, activation_kind=activation_kind, quantize_kv=quantize_kv)
    hooks.install()
    if first_mode is not None:
        hooks.set_first(first_mode[0], int(first_mode[1:] or 0))
    mx_info = dar_mx.load_weights(net, model, mx_name, tag) if mx_name is not None else None
    done = json.loads((e14.checkpoint_dir(e22.artifact_root(), key, rotation, args.seed, e22.PROTOCOL)
                       / "DONE.json").read_text())
    info = {"model_key": key, "tag": tag, "workdir": str(workdir), "rotation": rotation,
            "weights": variant["weights"],
            "gptq_protocol": e22.PROTOCOL, "activation_kind": activation_kind, "quantize_kv": quantize_kv,
            "kv_quantizer": ("per-token asymmetric INT4, no window" if quant_config == "w4a4kv4_kvtoken"
                             else "KIVI-style INT4, 32-token window" if quantize_kv else None),
            "kv_runtime": "reference" if reference_runtime else "incremental, tail cache" if lean else "incremental",
            "quant_config": "w4a4kv4_fit" if fit else quant_config if mx_name is None else f"mxwa_{mx_name}", "mx": mx_info,
            "first_position": (None if first_mode is None else {"mode": first_mode[0], "position": int(first_mode[1:] or 0),
                                                                "a4_bypass_at_qkv_input": hooks.first_a, "kv_kept": hooks.first_kv}), "v_rounding": v_rounding, "compute_dtype": "float32", "research_commit": e19.git_commit(),
            "rotation_set": variant.get("rotation_set"),
            "round_trip_max_relative_error": max(e["round_trip_relative_error"] for e in trip),
            "ranks": rotations.ranks(), "gptq": done["gptq"],
            "calibration_override": (json.loads((workdir / "CALIBRATION_OVERRIDE.json").read_text())
                                     if (workdir / "CALIBRATION_OVERRIDE.json").exists() else None)}
    return net.eval(), hooks, info


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True, choices=list(KEYS))
    parser.add_argument("--tag", required=True, help="calibration setting, e.g. c0")
    parser.add_argument("--calib-tokens", help="[N, L] LongTensor replacing the default calibration sequences")
    parser.add_argument("--record", required=True)
    parser.add_argument("--rotation", default=ROTATION, choices=list(ROWS), help="ablation: hadamard")
    parser.add_argument("--weights", default="gptq", choices=["gptq", "rtn"], help="ablation: rtn")
    parser.add_argument("--token-weights", help="round 3: .pt with 'w' [N, L], one weight per calibration token")
    parser.add_argument("--weight-lambda", type=float, default=0.5, help="v_t = (1 - lambda) + lambda * w_t / mean(w)")
    parser.add_argument("--weight-scope", default="both", choices=["both", "gptq"],
                        help="both: rotation statistics and GPTQ Hessian; gptq: GPTQ Hessian only")
    parser.add_argument("--rotation-set", help="round 4: JSON specification of a rotation control (r4_rotations.py)")
    parser.add_argument("--keep-model-on-gpu", action="store_true",
                        help="GPTQ stage without the pipeline's moves to the CPU, for a model larger than the host memory")
    parser.add_argument("--factors-from", help="round 4: tag whose calibrated factors and token caches are reused")
    quantize(parser.parse_args())
