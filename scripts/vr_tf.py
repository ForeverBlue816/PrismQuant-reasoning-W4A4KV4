#!/usr/bin/env python3
"""V rounding, end-to-end replay on fixed prefixes (L3 of configs/v_rounding/freeze.json).

One job, one GPU: the BF16 reference and the C0 model under A, A again (run-to-run scale), B and C are teacher-forced
over the same token sequences in the same 512-token chunks, each variant with its own KV cache. Per measured position:
full-vocabulary KL(BF16 || variant) at T=1, top-1 agreement, the variant's NLL of the observed next token, and BF16's
p_max, p_next and NLL. For the answer set also the positions of the tokens inside the final \\boxed{} of the BF16 trace.
One file per sequence: <out>/<set>/<id>.npz
"""
from __future__ import annotations

import argparse
import gzip
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import r2_measure as rm  # noqa: E402
import rq_common as rq  # noqa: E402

PASSES = (("A", "nearest", None), ("A_repeat", "nearest", None), ("B", "joint", None), ("C", "signed", 0))


def answer_span(tokenizer, ids: list[int], start: int) -> tuple[list[int], str]:
    """Positions (in the sequence) of the tokens overlapping the content of the last \\boxed{...} after `start`."""
    pieces = [tokenizer.decode([token]) for token in ids[start:]]
    text = "".join(pieces)
    open_at = text.rfind("\\boxed{")
    if open_at < 0:
        return [], ""
    begin, depth, end = open_at + len("\\boxed{"), 1, None
    for index in range(begin, len(text)):
        depth += (text[index] == "{") - (text[index] == "}")
        if depth == 0:
            end = index
            break
    if end is None or end == begin:
        return [], ""
    positions, cursor = [], 0
    for offset, piece in enumerate(pieces):
        if cursor < end and cursor + len(piece) > begin:
            positions.append(start + offset)
        cursor += len(piece)
    return positions, text[begin:end]


def load_sequences(cli, exp_root: Path, freeze: dict, tokenizer) -> list[dict]:
    if cli.set == "heldout":
        wanted = set(freeze["sets"]["heldout_diagnostic"]["ids"])
        rows = [json.loads(line) for line in open(exp_root / freeze["sets"]["heldout_diagnostic"]["file"]) if line.strip()]
        return [{"id": row["id"], "ids": row["ids"], "measure_start": row["measure_start"]} for row in rows if row["id"] in wanted]
    if cli.set == "development":
        development = freeze["sets"]["development"]
        tokens = torch.load(exp_root / development["tokens"], map_location="cpu", weights_only=True)
        prompts = {}
        with gzip.open(exp_root / "runs/e3/m1_pool_bf16/graded_traces.jsonl.gz", "rt") as handle:
            for line in handle:
                row = json.loads(line)
                prompts[row["idx"]] = row["n_prompt_tokens"]
        rows = cli.rows if cli.rows is not None else development["small_sample_rows"]
        return [{"id": f"dev{development['pool_idx'][row]}", "ids": tokens[row].tolist(),
                 "measure_start": prompts[development["pool_idx"][row]]} for row in rows]
    wanted = freeze["sets"][cli.set]["pool_idx"]                  # answer_set or reserved_confirmation: pool traces
    traces = {}
    for path in sorted((exp_root / "runs/e3/m1_pool_bf16").glob("traces*.jsonl")):
        for line in open(path):
            if line.strip():
                row = json.loads(line)
                traces[row["idx"]] = row
    out = []
    for idx in wanted:
        row = traces[idx]
        prompt = tokenizer(row["prompt"], add_special_tokens=False)["input_ids"]
        assert len(prompt) == row["n_prompt_tokens"]
        ids = prompt + list(row["output_ids"])
        span, text = answer_span(tokenizer, ids, len(prompt))
        out.append({"id": f"pool{idx}", "ids": ids, "measure_start": len(prompt), "answer_positions": span, "answer_text": text,
                    "reference_answer": row["answer"]})
    return out


@torch.inference_mode()
def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--set", required=True, choices=["development", "heldout", "answer_set", "reserved_confirmation"])
    parser.add_argument("--rows", type=int, nargs="*")
    parser.add_argument("--limit", type=int, help="truncate every sequence to this many tokens (tests)")
    parser.add_argument("--chunk", type=int, default=512)
    parser.add_argument("--out", required=True)
    cli = parser.parse_args()
    exp_root = Path(__file__).resolve().parent.parent
    freeze = json.loads((exp_root / "configs/v_rounding/freeze.json").read_text())
    out = exp_root / cli.out / cli.set
    out.mkdir(parents=True, exist_ok=True)
    from transformers import AutoTokenizer
    import pq_pipeline
    tokenizer = AutoTokenizer.from_pretrained(rq.snapshot_path(rq.MODELS["m1"]["id"]))
    os.environ["RQ_FAST_RUNTIME"] = "0"       # every call through the reference path, as in the earlier teacher-forcing passes
    quantized, hooks, info = pq_pipeline.load_runtime("m1", "c0", "w4a4kv4_vnearest")
    reference = rm.load_reference(argparse.Namespace(model="m1"), "default")
    meta = {"command": " ".join(sys.argv), "args": vars(cli), "quantized": info, "passes": [name for name, _, _ in PASSES],
            "reference": "BF16, default attention", "started": time.strftime("%F %T"), **rq.environment_record()}
    (out / "meta.json").write_text(json.dumps(meta, indent=1, default=str))
    started = time.time()
    spans = {}
    for count, row in enumerate(load_sequences(cli, exp_root, freeze, tokenizer)):
        target = out / f"{row['id']}.npz"
        ids = row["ids"][:cli.limit] if cli.limit else row["ids"]
        first = row["measure_start"]
        if "answer_positions" in row:
            spans[row["id"]] = {"positions": row["answer_positions"], "text": row["answer_text"], "reference_answer": row["reference_answer"]}
        if target.exists():
            continue
        tensor = torch.tensor(ids, dtype=torch.long)
        ref_step = rm.Stepper(reference)
        steppers = {name: rm.Stepper(quantized) for name, _, _ in PASSES}
        store = {key: [] for key in ("p_max", "p_next", "nll_bf16")}
        for name, _, _ in PASSES:
            store.update({f"kl_{name}": [], f"agree_{name}": [], f"nll_{name}": []})
        for start in range(0, len(ids), cli.chunk):
            piece = tensor[start:start + cli.chunk].unsqueeze(0)
            hidden_ref = ref_step(piece, start)
            low = max(first - 1 - start, 0)                    # logits at input position j predict token j + 1
            high = min(piece.shape[1], len(ids) - 1 - start)
            keep = high > low
            if keep:
                a = torch.log_softmax(reference.lm_head(hidden_ref[low:high]).float(), dim=-1)
                p_full = a.exp()
                nxt = tensor[start + low + 1:start + high + 1].to("cuda").unsqueeze(1)
                store["p_max"].append(p_full.max(-1).values)
                store["p_next"].append(p_full.gather(1, nxt).squeeze(1))
                store["nll_bf16"].append(-a.gather(1, nxt).squeeze(1))
            for name, mode, seed in PASSES:
                hooks.v_mode, hooks.v_seed = mode, seed        # the reference path keeps no state between calls
                hidden = steppers[name](piece, start)
                if not keep:
                    continue
                c = torch.log_softmax(quantized.lm_head(hidden[low:high]).float().to("cuda"), dim=-1)
                store[f"kl_{name}"].append((p_full * (a - c)).sum(-1))
                store[f"agree_{name}"].append(a.argmax(-1) == c.argmax(-1))
                store[f"nll_{name}"].append(-c.gather(1, nxt).squeeze(1))
                del c
            if keep:
                del a, p_full
        arrays = {key: torch.cat(parts).double().cpu().numpy() for key, parts in store.items()}
        assert arrays["kl_A"].shape[0] == len(ids) - first
        if "answer_positions" in row:                          # index into the measured positions: token j is predicted at j - 1
            arrays["answer_index"] = np.array([position - first for position in row["answer_positions"] if position < len(ids)], dtype=np.int64)
        np.savez_compressed(target, **arrays)
        del ref_step, steppers
        torch.cuda.empty_cache()
        print(f"[vr_tf] {cli.set} {count + 1} {row['id']} {len(ids)} tokens KL A {arrays['kl_A'].mean():.4f} A' {arrays['kl_A_repeat'].mean():.4f} "
              f"B {arrays['kl_B'].mean():.4f} C {arrays['kl_C'].mean():.4f} {(time.time() - started) / 60:.1f} min", flush=True)
    if spans:
        (out / "answer_spans.json").write_text(json.dumps(spans, indent=1))
    hooks.v_mode, hooks.v_seed = "nearest", None
    (out / "DONE").write_text(time.strftime("%F %T"))


if __name__ == "__main__":
    main()
