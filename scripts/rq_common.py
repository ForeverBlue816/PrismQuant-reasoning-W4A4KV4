"""Shared evaluation harness: MATH-500 prompts and one sampling loop for every method.

The same loop drives the BF16 model, the FlatQuant fake-quant model and the
PrismQuant reference runtime, so every method sees the same prompts, the same
sampling rule and the same per-problem random stream.

Sampling: temperature, then top-k (optional), then nucleus top-p, then one
inverse-CDF draw per row from that row's own numpy generator, seeded by
(seed, problem index). A row's random stream therefore does not depend on which
other problems share its batch. Finished rows are dropped from the batch
(KV-cache rows are selected), so a runaway sequence does not hold the others.
"""
from __future__ import annotations

import glob
import json
import os
import time
from pathlib import Path

import numpy as np
import torch

HF_CACHE = os.environ.get("RQ_HF_CACHE", "/projects/nar/nar-validation/cache/huggingface")
MATH_SUFFIX = "Please reason step by step, and put your final answer within \\boxed{}."

MODELS = {
    "m1": {"id": "deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B",
           "sampling": {"temperature": 0.6, "top_p": 0.95, "top_k": 0}},
    "m2": {"id": "Qwen/Qwen3-4B-Thinking-2507",
           "sampling": {"temperature": 0.6, "top_p": 0.95, "top_k": 20}},
}


def snapshot_path(model_id: str) -> str:
    pattern = f"{HF_CACHE}/models--{model_id.replace('/', '--')}/snapshots/*"
    hits = sorted(glob.glob(pattern))
    if not hits:
        raise FileNotFoundError(pattern)
    return hits[-1]


def load_math500() -> list[dict]:
    path = sorted(glob.glob(f"{HF_CACHE}/datasets--HuggingFaceH4--MATH-500/snapshots/*/test.jsonl"))[-1]
    rows = [json.loads(line) for line in open(path)]
    assert len(rows) == 500
    for index, row in enumerate(rows):
        row["idx"] = index
    return rows


def build_prompt(tokenizer, problem: str) -> str:
    """Model-card chat template, no system prompt, the model card's math instruction."""
    messages = [{"role": "user", "content": f"{problem}\n{MATH_SUFFIX}"}]
    return tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)


def eos_ids(model, tokenizer) -> set[int]:
    ids = getattr(model.generation_config, "eos_token_id", None)
    if ids is None:
        ids = tokenizer.eos_token_id
    return set(ids) if isinstance(ids, (list, tuple)) else {int(ids)}


def _new_cache():
    from transformers import DynamicCache
    return DynamicCache()


def _backbone_step(model, input_ids, attention_mask, position_ids, cache):
    """Decoder stack, then the head on the last position only."""
    out = model.model(input_ids=input_ids, attention_mask=attention_mask, position_ids=position_ids,
                      past_key_values=cache, use_cache=True)
    hidden = out.last_hidden_state[:, -1, :]
    head = model.lm_head
    logits = head(hidden.to(head.weight.device))
    return logits.float(), out.past_key_values


def _sample(logits, uniforms, temperature, top_p, top_k):
    logits = logits / temperature
    if top_k and top_k > 0:
        kth = torch.topk(logits, top_k, dim=-1).values[:, -1:]
        logits = logits.masked_fill(logits < kth, float("-inf"))
    probs = torch.softmax(logits.double(), dim=-1)
    sorted_probs, sorted_index = probs.sort(dim=-1, descending=True)
    before = sorted_probs.cumsum(-1) - sorted_probs
    sorted_probs = sorted_probs.masked_fill(before >= top_p, 0.0)   # nucleus: smallest set reaching top_p
    cdf = sorted_probs.cumsum(-1)
    cdf = cdf / cdf[:, -1:]
    pick = torch.searchsorted(cdf, uniforms.unsqueeze(1).to(cdf)).clamp_(max=cdf.shape[1] - 1)
    return sorted_index.gather(1, pick).squeeze(1)


@torch.inference_mode()
def generate_batch(model, tokenizer, prompts: list[list[int]], seeds: list[int], *, max_new_tokens: int,
                   temperature: float, top_p: float, top_k: int, stop: set[int], on_done, log=None):
    """Sample one batch; call on_done(row, token_ids, hit_max) as each row ends."""
    device = model.model.embed_tokens.weight.device
    batch, width = len(prompts), max(len(p) for p in prompts)
    pad = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else 0
    ids = torch.full((batch, width), pad, dtype=torch.long)
    mask = torch.zeros((batch, width + max_new_tokens), dtype=torch.long)
    for row, prompt in enumerate(prompts):
        ids[row, width - len(prompt):] = torch.tensor(prompt)
        mask[row, width - len(prompt):] = 1
    ids, mask = ids.to(device), mask.to(device)
    position = (mask[:, :width].cumsum(-1) - 1).clamp_(min=0)
    rngs = [np.random.default_rng([seed_part for seed_part in key]) for key in seeds]
    alive = list(range(batch))
    outputs: list[list[int]] = [[] for _ in range(batch)]
    logits, cache = _backbone_step(model, ids, mask[:, :width], position, _new_cache())
    next_position = position[:, -1] + 1
    started = time.time()
    for step in range(max_new_tokens):
        uniforms = torch.tensor([rngs[row].random() for row in alive], dtype=torch.float64, device=logits.device)
        tokens = _sample(logits, uniforms, temperature, top_p, top_k)
        token_list = tokens.tolist()
        keep = []
        for slot, row in enumerate(alive):
            outputs[row].append(token_list[slot])
            if token_list[slot] in stop:
                on_done(row, outputs[row], False)
            elif len(outputs[row]) >= max_new_tokens:
                on_done(row, outputs[row], True)
            else:
                keep.append(slot)
        if not keep:
            break
        if len(keep) != len(alive):
            index = torch.tensor(keep, device=device)
            cache.batch_select_indices(index)
            mask, next_position, tokens = mask[index], next_position[index], tokens[index.to(tokens.device)]
            alive = [alive[slot] for slot in keep]
        length = width + step + 1
        logits, cache = _backbone_step(model, tokens.to(device).unsqueeze(1), mask[:, :length],
                                       next_position.unsqueeze(1), cache)
        next_position = next_position + 1
        if log is not None and (step + 1) % 500 == 0:
            log(f"  step {step + 1} alive {len(alive)}/{batch} {(time.time() - started) / (step + 1) * 1000:.0f} ms/step")
    del cache
    torch.cuda.empty_cache()


def run_generation(model, tokenizer, items: list[dict], out_path: Path, *, seed: int, batch_size: int,
                   max_new_tokens: int, temperature: float, top_p: float, top_k: int, extra: dict | None = None):
    """Generate for every item not yet in out_path; append one JSON line per finished trace."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    done = set()
    if out_path.exists():
        for line in open(out_path):
            if line.strip():
                done.add(json.loads(line)["idx"])
    todo = [item for item in items if item["idx"] not in done]
    for item in todo:
        item["prompt"] = build_prompt(tokenizer, item["problem"])
        item["prompt_ids"] = tokenizer(item["prompt"], add_special_tokens=False)["input_ids"]
    todo.sort(key=lambda item: (len(item["prompt_ids"]), item["idx"]))
    stop = eos_ids(model, tokenizer)
    print(f"[gen] {len(todo)} to do, {len(done)} done, stop ids {sorted(stop)}", flush=True)
    handle = open(out_path, "a")
    started = time.time()
    for start in range(0, len(todo), batch_size):
        chunk = todo[start:start + batch_size]

        def on_done(row, token_ids, hit_max, chunk=chunk):
            item = chunk[row]
            record = {"idx": item["idx"], "unique_id": item.get("unique_id"), "subject": item.get("subject"),
                      "level": item.get("level"), "problem": item["problem"], "answer": item.get("answer"),
                      "prompt": item["prompt"], "output": tokenizer.decode(token_ids, skip_special_tokens=False),
                      "n_prompt_tokens": len(item["prompt_ids"]), "n_tokens": len(token_ids),
                      "hit_max_new_tokens": bool(hit_max), "seed": seed, "output_ids": list(token_ids)}
            if extra:
                record.update(extra)
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")
            handle.flush()

        generate_batch(model, tokenizer, [item["prompt_ids"] for item in chunk],
                       [(seed, item["idx"]) for item in chunk], max_new_tokens=max_new_tokens,
                       temperature=temperature, top_p=top_p, top_k=top_k, stop=stop, on_done=on_done,
                       log=lambda text: print(text, flush=True))
        print(f"[gen] {min(start + batch_size, len(todo))}/{len(todo)} traces, {(time.time() - started) / 60:.1f} min",
              flush=True)
    handle.close()


def environment_record() -> dict:
    import platform
    import subprocess
    import transformers
    record = {"python": platform.python_version(), "torch": torch.__version__,
              "transformers": transformers.__version__, "host": platform.node(),
              "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
              "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None}
    here = Path(__file__).resolve().parent
    try:
        record["harness_commit"] = subprocess.run(["git", "-C", str(here), "rev-parse", "HEAD"],
                                                  capture_output=True, text=True).stdout.strip()
    except Exception:  # noqa: BLE001
        record["harness_commit"] = None
    return record
