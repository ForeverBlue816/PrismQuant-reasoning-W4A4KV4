"""FlatQuant driver: the official main.py flow, pointed at a model its CLI does not list.

Nothing in the FlatQuant checkout is edited. Two pieces of plumbing differ from
running ``python main.py`` directly, because upstream cannot be pointed at
DeepSeek-R1-Distill-Qwen-1.5B as shipped:

  * ``args_utils.supported_models`` is an argparse whitelist of local paths; the
    model path is appended to it at run time.
  * ``model_utils.get_model`` dispatches on the substring 'qwen-2.5' (which the
    listed './modelzoo/Qwen/Qwen2.5-7B-Instruct' does not contain either); the
    Qwen2 loader ``get_qwen2`` is called directly.
  * the tokenizer is loaded with the fast implementation (this checkpoint ships
    no slow tokenizer; main.py asks for use_fast=False).
  * Qwen3 (M2) has no upstream adapter; fq_qwen3_adapter.py ports the Qwen2.5 one.

Flags are the repository's own W4A4KV4 script for the Qwen2.5 architecture,
scripts/qwen-2.5-instruct/qwen-2.5-instruct-7b/w4a4kv4.sh, unchanged:
RTN weights, 128 WikiText-2 windows of 2048 tokens, 15 epochs, lr 5e-3,
--lwc --lac --cali_trans --add_diag --deactive_amp --direct_inv.
"""
from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

FQ_ROOT = Path(os.environ.get("RQ_ROOT", "/projects/nar/nar-validation/reasoning-w4a4kv4")) / "FlatQuant"
SCRIPT_FLAGS = ("--w_bits 4 --a_bits 4 --k_bits 4 --k_asym --k_groupsize 128 --v_bits 4 --v_asym --v_groupsize 128 "
                "--cali_bsz 4 --epoch 15 --flat_lr 5e-3 --lwc --lac --cali_trans --add_diag "
                "--deactive_amp --direct_inv").split()


def fq_commit() -> str:
    return subprocess.run(["git", "-C", str(FQ_ROOT), "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()


def link_inputs(model_path: str, model_id: str) -> str:
    """The README layout: ./modelzoo/<org>/<name> and ./datasets/wikitext, as symlinks."""
    import glob
    local = FQ_ROOT / "modelzoo" / model_id
    local.parent.mkdir(parents=True, exist_ok=True)
    if not local.exists():
        local.symlink_to(model_path)
    wikitext = FQ_ROOT / "datasets" / "wikitext"
    wikitext.parent.mkdir(parents=True, exist_ok=True)
    if not wikitext.exists():
        cache = os.environ.get("RQ_HF_CACHE", "/projects/nar/nar-validation/cache/huggingface")
        snapshot = sorted(glob.glob(f"{cache}/hub/datasets--Salesforce--wikitext/snapshots/*")
                          + glob.glob(f"{cache}/datasets--Salesforce--wikitext/snapshots/*"))[-1]
        wikitext.symlink_to(snapshot)
    return f"./modelzoo/{model_id}"


def build(model_path: str, model_id: str, extra_flags: list[str], output_dir: str):
    """Everything main.py does up to (and excluding) calibration."""
    os.chdir(FQ_ROOT)
    sys.path.insert(0, str(FQ_ROOT))
    import transformers
    import flatquant.args_utils as args_utils
    import flatquant.data_utils as data_utils
    import flatquant.model_utils as model_utils
    import flatquant.utils as utils

    local = link_inputs(model_path, model_id)
    args_utils.supported_models.append(local)
    saved = sys.argv
    sys.argv = ["main.py", "--model", local, *SCRIPT_FLAGS, "--output_dir", output_dir, *extra_flags]
    try:
        args, logger = args_utils.parser_gen()
    finally:
        sys.argv = saved
    utils.seed_everything(seed=args.seed)
    import json
    if json.load(open(os.path.join(model_path, "config.json")))["model_type"] == "qwen3":
        import fq_qwen3_adapter   # port of the Qwen2.5 adapter; upstream has no Qwen3 support
        model, apply_flatquant = fq_qwen3_adapter.get_qwen3(args.model, args.hf_token)
    else:
        model, apply_flatquant = model_utils.get_qwen2(args.model, args.hf_token)
    model.eval()
    tokenizer = transformers.AutoTokenizer.from_pretrained(args.model, use_fast=True)
    trainloader = data_utils.get_loaders(args, args.cali_dataset, tokenizer, nsamples=args.nsamples,
                                         seqlen=model.seqlen, eval_mode=False)
    logger.info("Finished loading training data.")
    return args, logger, model, apply_flatquant, tokenizer, trainloader


def finish(args, logger, model):
    """main.py after calibration/reload: reparameterize, RTN weights, move to the GPU."""
    import flatquant.flat_utils as flat_utils
    import flatquant.utils as utils
    import gptq_utils
    flat_utils.reparameterize_model(model)
    logger.info("Finished reparameterize model.")
    if args.gptq:
        raise NotImplementedError("this driver follows the script's RTN default")
    gptq_utils.rtn_fwrd(model, utils.DEV, args)
    model.to(utils.DEV)
    return model


VARIANTS = {  # round 2, P2: quantizers switched off at run time; calibrated matrices and W4 weights unchanged
    "kv16": ("k_cache_quantizer", "v_cache_quantizer"),     # W4 A4, KV cache full precision
    "k16v4": ("k_cache_quantizer",),
    "k4v16": ("v_cache_quantizer",),
    "a16": ("act_quantizer",),                              # W4 A16 KV4
    "fp32": (),      # no quantizer switched off; the model computes in float32 instead of the checkpoint's bfloat16
}


def apply_variant(model, variant: str) -> dict:
    """Disable some of FlatQuant's activation-side quantizers through their own `enable` switch."""
    from flatquant.quant_utils import ActivationQuantizer
    names = VARIANTS[variant]
    if variant == "fp32":
        model.float()
        return {"compute_dtype": "float32"}
    counts = {name: 0 for name in names}
    for module_name, module in model.named_modules():
        if isinstance(module, ActivationQuantizer) and module_name.rsplit(".", 1)[-1] in names:
            module.enable = False
            counts[module_name.rsplit(".", 1)[-1]] += 1
    if not all(counts.values()):
        raise RuntimeError(f"variant {variant}: quantizers not found: {counts}")
    return counts


def load(run_args, model_path: str):
    """Backend entry for gen_eval.py: rebuild the fake-quant model from saved matrices."""
    import flatquant.flat_utils  # noqa: F401  (import check before the long build)
    from rq_common import MODELS
    model_id = MODELS[run_args.model]["id"]
    matrix_dir = str(Path(run_args.checkpoint).resolve())
    args, logger, model, apply_flatquant, _tokenizer, _loader = build(
        model_path, model_id, ["--reload_matrix", "--matrix_path", matrix_dir, "--exp_name", "eval"],
        str(Path(matrix_dir).parent / "_eval_logs"))
    import flatquant.flat_utils as flat_utils
    model = apply_flatquant(args, model)
    flat_utils.load_flat_matrices(args, model, path=args.matrix_path)
    model = finish(args, logger, model)
    model.eval()
    variant = getattr(run_args, "fq_variant", None)
    native_dtype = str(next(model.parameters()).dtype)
    disabled = apply_variant(model, variant) if variant else None
    return model, {"flatquant_commit": fq_commit(), "flatquant_flags": " ".join(SCRIPT_FLAGS),
                   "matrix_path": matrix_dir, "weights": "RTN", "compute_dtype": str(next(model.parameters()).dtype),
                   "checkpoint_dtype": native_dtype,
                   "variant": variant, "quantizers_disabled": disabled}


sys.path.insert(0, str(FQ_ROOT))
