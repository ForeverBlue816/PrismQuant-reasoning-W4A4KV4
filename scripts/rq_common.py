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
    "m3": {"id": "deepseek-ai/DeepSeek-R1-Distill-Qwen-7B",          # generalization phase 1; M1's settings
           "sampling": {"temperature": 0.6, "top_p": 0.95, "top_k": 0}},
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
    if hasattr(model, "rq_step"):      # a wrapper that runs more than one model on the same prefix (scripts/r2_swap.py)
        return model.rq_step(input_ids, attention_mask, position_ids, cache)
    out = model.model(input_ids=input_ids, attention_mask=attention_mask, position_ids=position_ids,
                      past_key_values=cache, use_cache=True)
    hidden = out.last_hidden_state[:, -1, :]
    head = model.lm_head
    logits = head(hidden.to(head.weight.device))
    return logits.float(), out.past_key_values


def _select_side(model, index) -> None:
    """Runtimes that keep per-row state next to the KV cache follow its compaction."""
    hooks = getattr(model, "_rq_hooks", None)
    if hooks is not None and hasattr(hooks, "select"):
        hooks.select(index)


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


GUARD_EVERY = 64      # steps between memory checks
GUARD_HIGH = float(os.environ.get("RQ_GUARD_HIGH", 0.75))   # peak share of GPU memory that triggers the guard
GUARD_LOW = float(os.environ.get("RQ_GUARD_LOW", 0.55))     # share it shrinks the batch back to


@torch.inference_mode()
def generate_batch(model, tokenizer, prompts: list[list[int]], seeds: list[int], *, max_new_tokens: int,
                   temperature: float, top_p: float, top_k: int, stop: set[int], on_done, log=None):
    """Sample one batch; call on_done(row, token_ids, hit_max) as each row ends.

    Memory guard: KV memory grows with (rows alive) x (context). Every GUARD_EVERY steps the
    peak GPU memory is read; above GUARD_HIGH of the card, the last rows are abandoned
    (nothing is written for them) until the batch is back at GUARD_LOW, and returned to be
    regenerated from scratch in a batch that fits at full length. A row's random numbers
    depend only on (seed, problem index), so a regenerated row follows the same rule.
    Returns (abandoned_rows, rows_that_fit_at_full_length).
    """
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
    cuda = device.type == "cuda"
    base_memory = torch.cuda.memory_allocated(device) if cuda else 0
    total_memory = torch.cuda.get_device_properties(device).total_memory if cuda else 0
    if cuda:
        torch.cuda.reset_peak_memory_stats(device)
    abandoned: list[int] = []
    fit = batch
    logits, cache = _backbone_step(model, ids, mask[:, :width], position, _new_cache())
    if cuda:
        torch.cuda.reset_peak_memory_stats(device)   # the guard watches decoding, not the prompt pass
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
            _select_side(model, index)
            mask, next_position, tokens = mask[index], next_position[index], tokens[index.to(tokens.device)]
            alive = [alive[slot] for slot in keep]
        length = width + step + 1
        try:
            logits, cache = _backbone_step(model, tokens.to(device).unsqueeze(1), mask[:, :length],
                                           next_position.unsqueeze(1), cache)
        except torch.cuda.OutOfMemoryError:   # last resort: the whole batch goes back, to be run half as wide
            abandoned.extend(alive)
            fit = max(len(alive) // 2, 1)
            if log is not None:
                log(f"  step {step + 1}: out of memory with {len(alive)} rows at context {length}; all go back to the queue")
            break
        next_position = next_position + 1
        if cuda and (step + 1) % GUARD_EVERY == 0:
            peak = torch.cuda.max_memory_allocated(device)
            torch.cuda.reset_peak_memory_stats(device)
            if torch.cuda.memory_reserved(device) > GUARD_HIGH * total_memory:
                torch.cuda.empty_cache()
            if len(alive) > 1 and peak > GUARD_HIGH * total_memory:
                per_row = (peak - base_memory) / len(alive)                      # at the current context
                room = max(int((GUARD_LOW * total_memory - base_memory) / per_row), 1)
                full = max(int((GUARD_HIGH * total_memory - base_memory)
                               / (per_row * (width + max_new_tokens) / (length + 1))), 1)
                if len(alive) > room:
                    abandoned.extend(alive[room:])
                    fit = min(fit, full)
                    if log is not None:
                        log(f"  step {step + 1}: peak {peak / 2 ** 30:.1f} GB, keeping {room} of {len(alive)} rows; "
                            f"{len(alive) - room} go back to the queue ({full} fit at full length)")
                    index = torch.arange(room, device=device)
                    cache.batch_select_indices(index)
                    _select_side(model, index)
                    mask, next_position, logits = mask[index], next_position[index], logits[index.to(logits.device)]
                    alive = alive[:room]
                    torch.cuda.empty_cache()
        if log is not None and (step + 1) % 500 == 0:
            log(f"  step {step + 1} alive {len(alive)}/{batch} {(time.time() - started) / (step + 1) * 1000:.0f} ms/step")
    del cache
    torch.cuda.empty_cache()
    return abandoned, fit


def run_generation(model, tokenizer, items: list[dict], out_path: Path, *, seed: int, batch_size: int,
                   max_new_tokens: int, temperature: float, top_p: float, top_k: int, extra: dict | None = None):
    """Generate for every item not yet in out_path; append one JSON line per finished trace."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    done = set()
    for path in sorted(out_path.parent.glob("traces*.jsonl")):   # any shard layout of this run
        for line in open(path):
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
    queue, finished = list(todo), 0
    while queue:
        chunk, queue = queue[:batch_size], queue[batch_size:]

        def on_done(row, token_ids, hit_max, chunk=chunk):
            item = chunk[row]
            record = {"idx": item["idx"], "unique_id": item.get("unique_id"), "subject": item.get("subject"),
                      "level": item.get("level"), "problem": item["problem"], "answer": item.get("answer"),
                      "prompt": item["prompt"], "output": tokenizer.decode(token_ids, skip_special_tokens=False),
                      "n_prompt_tokens": len(item["prompt_ids"]), "n_tokens": len(token_ids),
                      "hit_max_new_tokens": bool(hit_max), "seed": seed, "output_ids": list(token_ids)}
            if extra:
                record.update(extra)
            if hasattr(model, "rq_row_record"):     # per-trace fields kept by a wrapper model
                record.update(model.rq_row_record(row))
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")
            handle.flush()

        abandoned, fit = generate_batch(
            model, tokenizer, [item["prompt_ids"] for item in chunk],
            [(seed, item["idx"]) for item in chunk], max_new_tokens=max_new_tokens,
            temperature=temperature, top_p=top_p, top_k=top_k, stop=stop, on_done=on_done,
            log=lambda text: print(text, flush=True))
        if abandoned:   # long rows that did not fit together: again, at most `fit` at a time
            queue.extend(chunk[row] for row in abandoned)
            batch_size = min(batch_size, fit)
        finished += len(chunk) - len(abandoned)
        print(f"[gen] {finished}/{len(todo)} traces, {(time.time() - started) / 60:.1f} min", flush=True)
    handle.close()


def environment_record() -> dict:
    import platform
    import subprocess
    import transformers
    record = {"python": platform.python_version(), "torch": torch.__version__,
              "transformers": transformers.__version__,
              "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
              "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None}
    here = Path(__file__).resolve().parent
    try:
        record["harness_commit"] = subprocess.run(["git", "-C", str(here), "rev-parse", "HEAD"],
                                                  capture_output=True, text=True).stdout.strip()
    except Exception:  # noqa: BLE001
        record["harness_commit"] = None
    return record
