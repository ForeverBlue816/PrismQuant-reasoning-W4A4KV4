#!/usr/bin/env python3
"""Any script of the study with the quantized model computed in bfloat16 instead of float32:
bf16_run.py scripts/gen_resume.py --backend prismquant --model m2 --checkpoint c0 ...

The reference runtime keeps weights, activations and KV cache in float32 (M2: 16 GB of weights, 295 KB of cache per
token); BF16, the model it is compared with, computes in bfloat16. Here the checkpoint is loaded and rotated in float32 as
before, then the parameters are cast. Codes and scales of W4 are those of the checkpoint; the quantizers of A4 and KV4,
the rotations and the softmax still compute in float32 and return the data type of their input. Buffers are not cast: the
frequencies of the rotary embedding have to stay in float32. Check: configs/gq/bf16_runtime.json.
Also loads straight to the GPU, and loads the BF16 reference after the quantized model: 24 GB cards with little host
memory are enough for M2."""
import contextlib
import functools
import os
import runpy
import sys
from pathlib import Path

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
import torch  # noqa: E402

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import pq_pipeline  # noqa: E402
import r2_measure  # noqa: E402


@contextlib.contextmanager
def straight_to_gpu():
    from transformers import AutoModelForCausalLM as auto
    original = auto.__dict__.get("from_pretrained")
    bound = auto.from_pretrained
    auto.from_pretrained = functools.partial(bound, device_map={"": 0})
    try:
        yield
    finally:
        if original is None:
            del auto.from_pretrained
        else:
            auto.from_pretrained = original


load_runtime, load_reference = pq_pipeline.load_runtime, r2_measure.load_reference


def load_bf16(*args, **kwargs):
    with straight_to_gpu():
        net, hooks, info = load_runtime(*args, **kwargs)
    cast = 0
    for p in net.parameters():
        if p.dtype == torch.float32:
            p.data, cast = p.data.to(torch.bfloat16), cast + 1
    torch.cuda.empty_cache()
    info["compute_dtype"] = "bfloat16 parameters, activations and KV cache (scripts/bf16_run.py)"
    print(f"[bf16_run] {cast} parameters cast, {torch.cuda.memory_allocated() / 2**30:.1f} GiB", flush=True)
    return net, hooks, info


class Later:
    """The BF16 reference, loaded when it is used for the first time."""

    def __init__(self, *args):
        self.__dict__["_args"], self.__dict__["_model"] = args, None

    def _get(self):
        if self._model is None:
            with straight_to_gpu():
                self.__dict__["_model"] = load_reference(*self._args)
        return self._model

    def __getattr__(self, name):
        return getattr(self._get(), name)

    def __call__(self, *args, **kwargs):
        return self._get()(*args, **kwargs)


pq_pipeline.load_runtime, r2_measure.load_reference = load_bf16, lambda *a: Later(*a)
sys.argv = sys.argv[1:]
runpy.run_path(sys.argv[0], run_name="__main__")
