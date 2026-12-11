#!/usr/bin/env python3
"""Round 2, decision-point swap test.

BF16 and a quantized model run in parallel on the same prefix, each with its own KV cache. A step is "uncertain"
when the top probability of BF16's next-token distribution (temperature 1, whole vocabulary) is below a threshold.

  U  the token is sampled from the quantized model's distribution at uncertain steps, from BF16's otherwise
  V  the reverse

The chosen distribution goes through the same sampling rule as every other run (temperature, nucleus, the row's
own random stream), and the sampled token is fed to both models.

  r2_swap.py threshold --model m1 --traces runs/e1/m1_bf16 --exclude <subset json> --share 0.15 --out <json>

teacher-forces BF16 over its own round-1 traces and writes the threshold below which that share of steps falls.
"""
from __future__ import annotations

import argparse
import glob
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import rq_common as rq  # noqa: E402


def load_bf16(model_key: str):
    from transformers import AutoModelForCausalLM
    path = rq.snapshot_path(rq.MODELS[model_key]["id"])
    return AutoModelForCausalLM.from_pretrained(path, torch_dtype=torch.bfloat16).cuda().eval()


class PairCache:
    """The two models' KV caches; the generation loop drops finished rows from both."""
    def __init__(self):
        self.reference, self.quantized = rq._new_cache(), rq._new_cache()

    def batch_select_indices(self, index):
        self.reference.batch_select_indices(index)
        self.quantized.batch_select_indices(index)


class SwapModel:
    def __init__(self, reference, quantized, mode: str, threshold: float):
        assert mode in ("U", "V")
        self.reference, self.quantized, self.mode, self.threshold = reference, quantized, mode, float(threshold)
        self.model = quantized.model                       # the loop reads the embedding device from here
        self.config = quantized.config
        self.generation_config = reference.generation_config
        self._rq_hooks = self                              # the loop calls select() when it compacts the batch
        self.alive: list[int] = []
        self.flags: list[list[int]] = []
        self.steps: list[int] = []

    def select(self, index) -> None:
        hooks = getattr(self.quantized, "_rq_hooks", None)
        if hooks is not None and hasattr(hooks, "select"):
            hooks.select(index)
        self.alive = [self.alive[slot] for slot in index.tolist()]

    def rq_step(self, input_ids, attention_mask, position_ids, cache):
        if not isinstance(cache, PairCache):               # first call of a batch: the prompt pass
            cache = PairCache()
            self.alive = list(range(input_ids.shape[0]))
            self.flags = [[] for _ in self.alive]
            self.steps = [0 for _ in self.alive]
        z_ref, cache.reference = rq._backbone_step(self.reference, input_ids, attention_mask, position_ids, cache.reference)
        z_q, cache.quantized = rq._backbone_step(self.quantized, input_ids, attention_mask, position_ids, cache.quantized)
        z_q = z_q.to(z_ref.device)
        uncertain = torch.softmax(z_ref, dim=-1).max(dim=-1).values < self.threshold
        from_quantized = uncertain if self.mode == "U" else ~uncertain
        for slot, flag in enumerate(uncertain.tolist()):
            row = self.alive[slot]
            if flag:
                self.flags[row].append(self.steps[row])
            self.steps[row] += 1
        return torch.where(from_quantized.unsqueeze(1), z_q, z_ref), cache

    def rq_row_record(self, row: int) -> dict:
        """Steps (0-based index of the generated token) at which BF16 was uncertain."""
        return {"swap_mode": self.mode, "n_uncertain_steps": len(self.flags[row]), "uncertain_steps": list(self.flags[row])}


@torch.inference_mode()
def top_probabilities(model, ids: list[int], first: int, chunk: int = 512) -> np.ndarray:
    """Top probability of the distribution each generated token (ids[first:]) was sampled from."""
    from transformers import DynamicCache
    cache, parts = DynamicCache(), []
    tensor = torch.tensor(ids[:-1], dtype=torch.long)       # the last token predicts nothing that was generated
    for start in range(0, len(tensor), chunk):
        piece = tensor[start:start + chunk].unsqueeze(0).cuda()
        positions = torch.arange(start, start + piece.shape[1]).unsqueeze(0).cuda()
        out = model.model(input_ids=piece, position_ids=positions, past_key_values=cache, use_cache=True)
        cache = out.past_key_values
        low = max(first - 1 - start, 0)
        if low < piece.shape[1]:
            logits = model.lm_head(out.last_hidden_state[0, low:]).float()
            parts.append(torch.softmax(logits, dim=-1).max(dim=-1).values.cpu())
    return torch.cat(parts).numpy()


def threshold_main(cli):
    from transformers import AutoTokenizer
    exp_root = Path(__file__).resolve().parent.parent
    tokenizer = AutoTokenizer.from_pretrained(rq.snapshot_path(rq.MODELS[cli.model]["id"]))
    model = load_bf16(cli.model)
    excluded = set(json.loads((exp_root / cli.exclude).read_text())["indices"]) if cli.exclude else set()
    rows = {}
    for path in sorted(glob.glob(str(exp_root / cli.traces / "traces*.jsonl"))):
        for line in open(path):
            if line.strip():
                row = json.loads(line)
                rows[row["idx"]] = row
    groups = {"calibration": [], "held_out_subset": []}
    started = time.time()
    for count, idx in enumerate(sorted(rows)):
        row = rows[idx]
        prompt = tokenizer(row["prompt"], add_special_tokens=False)["input_ids"]
        assert len(prompt) == row["n_prompt_tokens"]
        tops = top_probabilities(model, prompt + row["output_ids"], len(prompt))
        assert tops.shape[0] == row["n_tokens"], (tops.shape, row["n_tokens"])
        groups["held_out_subset" if idx in excluded else "calibration"].append(tops)
        if (count + 1) % 50 == 0:
            print(f"[threshold] {count + 1}/{len(rows)} traces {(time.time() - started) / 60:.1f} min", flush=True)
    calibration = np.concatenate(groups["calibration"])
    threshold = round(float(np.quantile(calibration, cli.share)), 4)
    report = {"model": cli.model, "traces": cli.traces, "excluded": cli.exclude, "target_share": cli.share,
              "threshold": threshold, "definition": "top probability of BF16's next-token distribution, temperature 1",
              "calibration": {"traces": len(groups["calibration"]), "steps": int(calibration.shape[0]),
                              "share_below_threshold": float((calibration < threshold).mean())},
              "share_below": {f"{value:.2f}": float((calibration < value).mean()) for value in np.arange(0.3, 1.0, 0.05)},
              "command": " ".join(sys.argv), **rq.environment_record()}
    if groups["held_out_subset"]:
        held = np.concatenate(groups["held_out_subset"])
        report["subset"] = {"traces": len(groups["held_out_subset"]), "steps": int(held.shape[0]),
                            "share_below_threshold": float((held < threshold).mean())}
    out = exp_root / cli.out
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=1))
    print(json.dumps({key: report[key] for key in ("threshold", "calibration", "subset") if key in report}))


@torch.inference_mode()
def neff_main(cli):
    """Addendum T2: N_eff = sum_t (1 - p_max,t) of every BF16 trace of a run (teacher forcing BF16 on its own trace)."""
    from transformers import AutoTokenizer
    exp_root = Path(__file__).resolve().parent.parent
    tokenizer = AutoTokenizer.from_pretrained(rq.snapshot_path(rq.MODELS[cli.model]["id"]))
    model = load_bf16(cli.model)
    rows = {}
    for path in sorted(glob.glob(str(exp_root / cli.traces / "traces*.jsonl"))):
        for line in open(path):
            if line.strip():
                row = json.loads(line)
                rows[row["idx"]] = row
    report, started = {}, time.time()
    for count, idx in enumerate(sorted(rows)):
        row = rows[idx]
        prompt = tokenizer(row["prompt"], add_special_tokens=False)["input_ids"]
        tops = top_probabilities(model, prompt + row["output_ids"], len(prompt), cli.chunk).astype(np.float64)
        assert tops.shape[0] == row["n_tokens"]
        report[str(idx)] = {"n_tokens": row["n_tokens"], "n_eff": float((1 - tops).sum()),
                            "steps_p_max_below_0.5": int((tops < 0.5).sum()), "mean_p_max": float(tops.mean())}
        if (count + 1) % 50 == 0:
            print(f"[neff] {count + 1}/{len(rows)} traces {(time.time() - started) / 60:.1f} min", flush=True)
    out = exp_root / cli.out
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"model": cli.model, "traces": cli.traces, "command": " ".join(sys.argv),
                               "definition": "n_eff = sum over generated tokens of 1 - p_max (BF16, temperature 1)",
                               **rq.environment_record(), "per_problem": report}))
    print(f"[neff] wrote {len(report)} traces")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="action", required=True)
    part = sub.add_parser("neff")
    part.add_argument("--model", required=True, choices=list(rq.MODELS))
    part.add_argument("--traces", required=True)
    part.add_argument("--chunk", type=int, default=512)
    part.add_argument("--out", required=True)
    part = sub.add_parser("threshold")
    part.add_argument("--model", required=True, choices=list(rq.MODELS))
    part.add_argument("--traces", required=True, help="run directory with the BF16 traces")
    part.add_argument("--exclude", help="JSON with an 'indices' list: problems kept out of the threshold choice")
    part.add_argument("--share", type=float, default=0.15)
    part.add_argument("--out", required=True)
    arguments = parser.parse_args()
    (neff_main if arguments.action == "neff" else threshold_main)(arguments)
