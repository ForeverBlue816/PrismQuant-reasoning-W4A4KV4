#!/usr/bin/env python3
"""Wrong-answer candidates for questions without one from earlier runs (task of 2026-12-18, section 4).

BF16 M1 (the frozen baseline, none of the tested V policies) reads the question's 1,024-token thinking prefix followed
by the answer template and samples a short answer, at most twice, with seeds 901 and 902 (temperature 0.6, top-p 0.95,
at most 24 tokens, until the brace of \\boxed{ closes). The samples are stored as they come; scripts/mx_sets.py
--finalize (grader environment) keeps the first one that is closed, not equivalent to the answer and of its format,
and writes configs/mx_v/candidates.json. Done for the calibration, test and continuation sets alike.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import r2_measure as rm  # noqa: E402
import rq_common as rq  # noqa: E402

TEMPLATE = "\n\n**Final Answer**\n\\boxed{"
CLOSE = "}"
SEEDS = (901, 902)
MAX_NEW, TEMPERATURE, TOP_P = 24, 0.6, 0.95
GRADER_PYTHON = "/projects/river/envs/fq-reason/bin/python"


def load_traces(exp_root: Path) -> dict:
    traces = {}
    for path in sorted((exp_root / "runs/e3/m1_pool_bf16").glob("traces*.jsonl")):
        for line in open(path):
            if line.strip():
                row = json.loads(line)
                traces[int(row["idx"])] = row
    return traces


def prefix_ids(tokenizer, trace: dict, tokens: int) -> list[int]:
    prompt = tokenizer(trace["prompt"], add_special_tokens=False)["input_ids"]
    assert len(prompt) == trace["n_prompt_tokens"]
    return prompt + list(trace["output_ids"][:tokens])


def closed_content(text: str) -> str | None:
    depth = 1
    for index, char in enumerate(text):
        depth += (char == "{") - (char == "}")
        if depth == 0:
            return text[:index]
    return None


@torch.inference_mode()
def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--sets", default="configs/mx_v/sets.json")
    parser.add_argument("--out", default="runs/mx_v/layer9/wrong_samples.json")
    cli = parser.parse_args()
    exp_root = HERE.parent
    out = exp_root / cli.out
    out.parent.mkdir(parents=True, exist_ok=True)
    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(rq.snapshot_path(rq.MODELS["m1"]["id"]))
    template = tokenizer(TEMPLATE, add_special_tokens=False)["input_ids"]
    sets = json.loads((exp_root / cli.sets).read_text())
    traces = load_traces(exp_root)
    model = rm.load_reference(argparse.Namespace(model="m1"), "default")
    samples, started = {}, time.time()
    for name, spec in sets["sets"].items():
        for question in spec["questions"]:
            if question["wrong"] is not None or not question["conforming"]:
                continue
            idx = question["pool_idx"]
            ids = prefix_ids(tokenizer, traces[idx], question["prefix_tokens"]) + template
            rows = []
            for seed in SEEDS:
                rng = np.random.default_rng([seed, idx])
                stepper = rm.Stepper(model)
                hidden = stepper(torch.tensor(ids).unsqueeze(0), 0)
                tokens, content = [], None
                for step in range(MAX_NEW):
                    logits = model.lm_head(hidden[-1:]).float()
                    token = int(rq._sample(logits, torch.tensor([rng.random()], dtype=torch.float64, device=logits.device), TEMPERATURE, TOP_P, 0)[0])
                    tokens.append(token)
                    content = closed_content(tokenizer.decode(tokens))
                    if content is not None or token == tokenizer.eos_token_id:
                        break
                    hidden = stepper(torch.tensor([[token]]), len(ids) + step)
                rows.append({"seed": seed, "tokens": tokens, "text": content if content is not None else tokenizer.decode(tokens),
                             "closed": content is not None})
                del stepper
            samples[str(idx)] = rows
            print(f"[mx_wrong] {name} pool {idx} answer {question['correct_stripped']!r}: " + " | ".join(repr(row["text"]) for row in rows)
                  + f" {(time.time() - started) / 60:.1f} min", flush=True)
    out.write_text(json.dumps({"written": time.strftime("%F %T"), "command": " ".join(sys.argv), "model": "M1 BF16, default attention",
                               "template": TEMPLATE, "close": CLOSE, "template_ids": template, "seeds": SEEDS, "max_new_tokens": MAX_NEW,
                               "temperature": TEMPERATURE, "top_p": TOP_P, "rng": "numpy default_rng([seed, pool_idx]), one uniform a token",
                               "samples": samples, **rq.environment_record()}, indent=1, default=str))
    subprocess.run([GRADER_PYTHON, str(HERE / "mx_sets.py"), "--finalize", "--out", cli.sets, "--samples", cli.out], check=True, cwd=exp_root)
    (out.parent / "wrong.DONE").write_text(time.strftime("%F %T"))


if __name__ == "__main__":
    main()
