#!/usr/bin/env python3
"""FlatQuant W4A4KV4 calibration with the repository's Qwen2.5 script flags.

Runs main.py's flow (see fq_backend.py for the plumbing that differs), saves
the matrices, then reports WikiText-2 perplexity of the calibrated fake-quant
model as a sanity number.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import fq_backend  # noqa: E402
import rq_common as rq  # noqa: E402


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True, choices=list(rq.MODELS))
    parser.add_argument("--out", required=True)
    cli = parser.parse_args()
    out = Path(cli.out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    model_id = rq.MODELS[cli.model]["id"]
    model_path = rq.snapshot_path(model_id)
    started = time.time()
    args, logger, model, apply_flatquant, tokenizer, trainloader = fq_backend.build(
        model_path, model_id, ["--save_matrix", "--exp_name", "calib"], str(out))
    import flatquant.data_utils as data_utils
    import flatquant.eval_utils as eval_utils
    import flatquant.flat_utils as flat_utils
    import flatquant.train_utils as train_utils
    import flatquant.utils as utils

    model = apply_flatquant(args, model)
    logger.info("Finished applying FlatQuant to model.")
    train_utils.cali_flat_quant(args, model, trainloader, utils.DEV, logger=logger)
    import torch
    calibration_minutes = (time.time() - started) / 60        # without the perplexity check that follows
    peak = {"allocated": torch.cuda.max_memory_allocated() / 2 ** 30, "reserved": torch.cuda.max_memory_reserved() / 2 ** 30}
    flat_utils.save_flat_matrices(args, model)
    model = fq_backend.finish(args, logger, model)
    testloader = data_utils.get_loaders(args, "wikitext2", tokenizer, seqlen=model.seqlen, eval_mode=True)
    ppl = eval_utils.ppl_eval(model, testloader)
    logger.info(f"wikitext2 ppl {ppl}")
    record = {"command": " ".join(sys.argv), "model_id": model_id, "model_path": model_path,
              "flatquant_commit": fq_backend.fq_commit(), "flatquant_flags": " ".join(fq_backend.SCRIPT_FLAGS),
              "args": {key: value for key, value in vars(args).items() if isinstance(value, (int, float, str, bool, type(None)))},
              "matrix_dir": args.exp_dir, "wikitext2_ppl": ppl, "minutes": (time.time() - started) / 60,
              "calibration_minutes": calibration_minutes, "peak_gpu_memory_gib": peak,
              **rq.environment_record()}
    (out / "calibration.json").write_text(json.dumps(record, indent=2))
    print(json.dumps(record, indent=2))


if __name__ == "__main__":
    main()
