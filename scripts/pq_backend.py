"""gen_eval.py backend: PrismQuant reference runtime on a calibrated checkpoint."""
from __future__ import annotations

import pq_pipeline


def load(run_args, model_path: str):
    model, hooks, info = pq_pipeline.load_runtime(run_args.model, run_args.checkpoint, run_args.quant_config)
    model._rq_hooks = hooks  # keep the hooks alive for the life of the model
    return model, info
