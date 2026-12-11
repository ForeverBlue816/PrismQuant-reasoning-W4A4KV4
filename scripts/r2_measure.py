#!/usr/bin/env python3
"""Round 2, P1 / P3 / P4: teacher-forcing measurements of a quantized model against BF16.

Both models read the same token sequence in chunks, each with its own KV cache.

  --mode logits     per measured position: KL(p_BF16 || p_quant), top-1 agreement, both entropies, the BF16
                    probability of the token that follows, the probability mass on hesitation-word tokens,
                    and (with --tau) KL(p_BF16 || softmax(tau * z_quant)) on a grid of tau.
  --mode attention  at sampled query positions: pre-softmax attention scores of both models (regression
                    slope, residual variance, entropies, mass on BF16's top-8 keys), the norm of the
                    attention output, and the inputs of every normalization layer (cosine, orthogonal error).

    python scripts/r2_measure.py --model m1 --backend flatquant --checkpoint <matrix dir> \
        --inputs data/round2/m1_p1a.jsonl --mode logits --tau --out runs/round2/p1/m1_flatquant_a
"""
from __future__ import annotations

import argparse
import json
import os
import random
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import rq_common as rq  # noqa: E402

TAUS = [round(0.5 + 0.05 * step, 2) for step in range(21)]             # 0.50 ... 1.50
HESITATION_WORDS = ["wait", "but", "maybe", "hmm", "alternatively", "actually", "perhaps", "however"]
CENTERS = [1000, 2000, 4000, 8000, 12000]                               # P3 query bins: center +- 256 generated tokens
HALF_WIDTH, QUERIES = 256, 64
ATTENTION_STATS = ["rho", "sigma2", "var_fp", "entropy_fp", "entropy_q", "top8_mass_q", "top8_mass_fp"]
NORM_STATS = ["n", "cos", "slope", "r", "y", "rr", "ry"]


def hesitation_ids(tokenizer) -> list[int]:
    """Single-token forms of the hesitation words: three casings, with and without a leading space."""
    ids = set()
    for word in HESITATION_WORDS:
        for form in (word, word.capitalize(), word.upper()):
            for text in (form, " " + form):
                pieces = tokenizer(text, add_special_tokens=False)["input_ids"]
                if len(pieces) == 1:
                    ids.add(pieces[0])
    return sorted(ids)


def load_reference(cli, kind: str):
    """'default': the BF16 model as evaluated in round 1. 'fp32-eager': the same weights in float32 with eager
    attention, for the attention pass (pre-softmax scores are only exposed by eager attention, and eager attention
    in bfloat16 rounds the scores: scripts/checks/bf16_reference.py)."""
    from transformers import AutoModelForCausalLM
    model_path = rq.snapshot_path(rq.MODELS[cli.model]["id"])
    if kind == "default":
        return AutoModelForCausalLM.from_pretrained(model_path, torch_dtype=torch.bfloat16).cuda().eval()
    return AutoModelForCausalLM.from_pretrained(model_path, torch_dtype=torch.float32,
                                                attn_implementation="eager").cuda().eval()


def load_quantized(cli):
    from transformers import AutoModelForCausalLM, AutoTokenizer
    model_path = rq.snapshot_path(rq.MODELS[cli.model]["id"])
    tokenizer = AutoTokenizer.from_pretrained(model_path)
    unrotate = lambda value: value                                       # noqa: E731
    if cli.backend == "bf16":            # control without quantization: BF16 weights, eager attention in bfloat16
        quantized = AutoModelForCausalLM.from_pretrained(model_path, torch_dtype=torch.bfloat16,
                                                         attn_implementation="eager").cuda().eval()
        info = {"weights": "BF16, not quantized", "attention": "eager", "compute_dtype": "torch.bfloat16"}
    elif cli.backend == "flatquant":
        import fq_backend
        run_args = SimpleNamespace(model=cli.model, checkpoint=str(Path(cli.checkpoint).resolve()), fq_variant=cli.variant)
        quantized, info = fq_backend.load(run_args, model_path)
    else:
        os.environ["RQ_FAST_RUNTIME"] = "0"       # the pipeline's reference hooks: every call goes through one code path
        import pq_pipeline
        quantized, hooks, info = pq_pipeline.load_runtime(cli.model, cli.checkpoint, cli.variant or "w4a4kv4")
        from nar import e19_qwen3_e2e as e19
        unrotate = lambda value: e19.apply_transpose(hooks.rotations, "r1", 0, value.float())   # noqa: E731
    return tokenizer, quantized.eval(), info, unrotate


class Stepper:
    """Feeds one sequence to a model chunk by chunk."""
    def __init__(self, model):
        from transformers import DynamicCache
        self.model, self.cache = model, DynamicCache()
        self.device = model.model.embed_tokens.weight.device

    def __call__(self, piece: torch.Tensor, start: int) -> torch.Tensor:
        positions = torch.arange(start, start + piece.shape[1]).unsqueeze(0).to(self.device)
        out = self.model.model(input_ids=piece.to(self.device), position_ids=positions,
                               past_key_values=self.cache, use_cache=True)
        self.cache = out.past_key_values
        return out.last_hidden_state[0]


# ------------------------------------------------------------------ logits ---

@torch.inference_mode()
def logits_pass(cli, tokenizer, reference, quantized, rows, out_dir: Path):
    hesitation = torch.tensor(hesitation_ids(tokenizer), device="cuda")
    ends_blank = {}

    def after_blank_line(ids, position):       # the text before `position` ends with a blank line
        key = (ids[position - 2] if position >= 2 else -1, ids[position - 1])
        if key not in ends_blank:
            ends_blank[key] = tokenizer.decode([token for token in key if token >= 0]).endswith("\n\n")
        return ends_blank[key]

    taus = torch.tensor(TAUS, device="cuda") if cli.tau_on else None
    started = time.time()
    for count, row in enumerate(rows):
        target = out_dir / f"{row['id']}.npz"
        if target.exists():
            continue
        ids, first = row["ids"], row["measure_start"]
        tensor = torch.tensor(ids, dtype=torch.long)
        ref_step, q_step = Stepper(reference), Stepper(quantized)
        store = {key: [] for key in ("kl", "agree", "entropy_bf16", "entropy_quant", "p_bf16_next", "nll_quant",
                                     "hesitation_bf16", "hesitation_quant", "kl_tau")}
        for start in range(0, len(ids), cli.chunk):
            piece = tensor[start:start + cli.chunk].unsqueeze(0)
            hidden_ref = ref_step(piece, start)
            hidden_q = q_step(piece, start)
            low = max(first - 1 - start, 0)                    # logits at input position j predict token j + 1
            high = min(piece.shape[1], len(ids) - 1 - start)
            if high <= low:
                continue
            z_q = quantized.lm_head(hidden_q[low:high]).float().to("cuda")
            a = torch.log_softmax(reference.lm_head(hidden_ref[low:high]).float(), dim=-1)
            b = torch.log_softmax(z_q, dim=-1)
            p = a.exp()
            nxt = tensor[start + low + 1:start + high + 1].to("cuda").unsqueeze(1)
            store["kl"].append((p * (a - b)).sum(-1))
            store["agree"].append(a.argmax(-1) == b.argmax(-1))
            store["entropy_bf16"].append(-(p * a).sum(-1))
            store["entropy_quant"].append(-(b.exp() * b).sum(-1))
            store["p_bf16_next"].append(a.gather(1, nxt).squeeze(1).exp())
            store["nll_quant"].append(-b.gather(1, nxt).squeeze(1))
            store["hesitation_bf16"].append(p[:, hesitation].sum(-1))
            store["hesitation_quant"].append(b.exp()[:, hesitation].sum(-1))
            if taus is not None:
                store["kl_tau"].append(torch.stack(
                    [(p * (a - torch.log_softmax(tau * z_q, dim=-1))).sum(-1) for tau in taus], dim=1))
            del a, b, p, z_q, hidden_ref, hidden_q
        arrays = {key: torch.cat(parts).cpu().numpy() for key, parts in store.items() if parts}
        arrays["after_blank_line"] = np.array([after_blank_line(ids, position) for position in range(first, len(ids))])
        assert arrays["kl"].shape[0] == len(ids) - first == arrays["after_blank_line"].shape[0]
        np.savez_compressed(target, **{key: (value.astype(np.float32) if value.dtype.kind == "f" else value)
                                       for key, value in arrays.items()})
        del ref_step, q_step
        torch.cuda.empty_cache()
        print(f"[logits] {count + 1}/{len(rows)} {row['id']} tokens {len(ids)} mean KL {arrays['kl'].mean():.4f} "
              f"{(time.time() - started) / 60:.1f} min", flush=True)


# --------------------------------------------------------------- attention ---

class Tap:
    """Captures, for the rows of interest, the input of every attention softmax, the attention module's
    output and the input of every normalization layer; first for BF16, then for the quantized model."""
    def __init__(self, layers: int, heads: int, unrotate):
        self.layers, self.heads, self.unrotate = layers, heads, unrotate
        self.attention = torch.zeros(len(CENTERS), layers, heads, len(ATTENTION_STATS), dtype=torch.float64, device="cuda")
        self.output_ratio = torch.zeros(len(CENTERS), layers, dtype=torch.float64, device="cuda")
        self.norms = torch.zeros(len(CENTERS), 2 * layers + 1, len(NORM_STATS), dtype=torch.float64, device="cuda")
        self.queries = torch.zeros(len(CENTERS), dtype=torch.float64, device="cuda")
        self.perp_channel = None      # [norms, width]: per-channel sum of squares of the orthogonal error, unit-rms states
        self.perp_count = torch.zeros(2 * layers + 1, dtype=torch.float64, device="cuda")
        self.mean_error = None        # [norms, width]: per-channel sum of (quantized - BF16), unit-rms states
        self.role = self.layer = self.rows = None
        self.kept = {}

    def arm(self, role, rows=None, positions=None, bins=None):
        self.role, self.rows, self.positions, self.bins = role, rows, positions, bins

    def install(self, model, role):
        import torch.nn.functional as F
        handles = []

        def mark(function):
            function._rq_tap = True
            return function
        for index, block in enumerate(model.model.layers):
            handles.append(block.self_attn.register_forward_pre_hook(mark(lambda *_a, index=index: self.enter(role, index))))
            handles.append(block.self_attn.register_forward_hook(
                mark(lambda _m, _i, output, index=index: self.attention_output(role, index, output))))
            handles.append(block.input_layernorm.register_forward_pre_hook(
                mark(lambda _m, inputs, index=index: self.norm_input(role, 2 * index, inputs[0]))))
            handles.append(block.post_attention_layernorm.register_forward_pre_hook(
                mark(lambda _m, inputs, index=index: self.norm_input(role, 2 * index + 1, inputs[0]))))
        handles.append(model.model.norm.register_forward_pre_hook(
            mark(lambda _m, inputs: self.norm_input(role, 2 * self.layers, inputs[0]))))
        if not hasattr(F, "_rq_original_softmax"):
            F._rq_original_softmax = F.softmax
            tap = self

            def softmax(input, *args, **kwargs):
                if tap.layer is not None and tap.rows is not None and input.dim() == 4:
                    tap.scores(input)
                return F._rq_original_softmax(input, *args, **kwargs)
            F.softmax = softmax
        return handles

    def enter(self, role, index):
        self.layer = index if (self.role == role and self.rows is not None) else None

    def scores(self, scores):
        layer, self.layer = self.layer, None
        picked = scores[0][:, self.rows, :].float()                         # [heads, queries, keys]
        if self.role == "bf16":
            self.kept[("s", layer)] = picked
            return
        fp = self.kept.pop(("s", layer))
        keys = picked.shape[-1]
        valid = torch.arange(keys, device=picked.device).unsqueeze(0) <= self.positions.unsqueeze(1)   # [queries, keys]
        count = valid.sum(-1).double()
        fp64 = torch.where(valid, fp, 0).double()
        q64 = torch.where(valid, picked, 0).double()
        fp64 = torch.where(valid, fp64 - fp64.sum(-1, keepdim=True) / count.unsqueeze(-1), 0)
        q64 = torch.where(valid, q64 - q64.sum(-1, keepdim=True) / count.unsqueeze(-1), 0)
        power = (fp64 * fp64).sum(-1)
        rho = (q64 * fp64).sum(-1) / power.clamp_min(1e-30)
        sigma2 = ((q64 - rho.unsqueeze(-1) * fp64) ** 2).sum(-1) / count
        log_fp = torch.log_softmax(torch.where(valid, fp, float("-inf")).double(), dim=-1)
        log_q = torch.log_softmax(torch.where(valid, picked, float("-inf")).double(), dim=-1)
        p_fp, p_q = log_fp.exp(), log_q.exp()
        entropy_fp = -(p_fp * torch.where(valid, log_fp, 0)).sum(-1)
        entropy_q = -(p_q * torch.where(valid, log_q, 0)).sum(-1)
        top = p_fp.topk(8, dim=-1)
        stats = torch.stack([rho, sigma2, power / count, entropy_fp, entropy_q,
                             p_q.gather(-1, top.indices).sum(-1), top.values.sum(-1)], dim=-1)    # [heads, queries, stats]
        self.attention[:, layer].index_add_(0, self.bins, stats.transpose(0, 1))

    def attention_output(self, role, index, output):
        if self.role != role or self.rows is None:
            return
        norms = output[0][0][self.rows].float().norm(dim=-1)
        if role == "bf16":
            self.kept[("o", index)] = norms
        else:
            self.output_ratio[:, index].index_add_(0, self.bins, (norms / self.kept.pop(("o", index))).double())

    def norm_input(self, role, index, value):
        if self.role != role or self.rows is None:
            return
        picked = value[0][self.rows].float()
        if role == "bf16":
            self.kept[("n", index)] = picked.double()
            return
        fp = self.kept.pop(("n", index))
        q = self.unrotate(picked).double()
        width = fp.shape[-1]
        slope = (q * fp).sum(-1) / (fp * fp).sum(-1)
        cosine = torch.nn.functional.cosine_similarity(q, fp, dim=-1)
        r = (fp * fp).sum(-1) / width
        y = ((q - slope.unsqueeze(-1) * fp) ** 2).sum(-1) / width
        stats = torch.stack([torch.ones_like(r), cosine, slope, r, y, r * r, r * y], dim=-1)
        self.norms[:, index].index_add_(0, self.bins, stats)
        # the same error after normalization (what the next sublayer reads): both states at unit rms
        unit_fp = fp / fp.pow(2).mean(-1, keepdim=True).sqrt()
        unit_q = q / q.pow(2).mean(-1, keepdim=True).sqrt()
        error = unit_q - ((unit_q * unit_fp).sum(-1, keepdim=True) / width) * unit_fp
        if self.perp_channel is None:
            self.perp_channel = torch.zeros(2 * self.layers + 1, width, dtype=torch.float64, device="cuda")
        self.perp_channel[index] += error.pow(2).sum(0)
        self.perp_count[index] += error.shape[0]
        # the mean error per channel of the unit-rms state (the systematic part; B5 adds only this to BF16)
        if self.mean_error is None:
            self.mean_error = torch.zeros(2 * self.layers + 1, width, dtype=torch.float64, device="cuda")
        self.mean_error[index] += (unit_q - unit_fp).sum(0)


@torch.inference_mode()
def attention_pass(cli, reference, quantized, unrotate, rows, out_dir: Path):
    config = reference.config
    tap = Tap(config.num_hidden_layers, config.num_attention_heads, unrotate)
    handles = tap.install(reference, "bf16") + tap.install(quantized, "quant")
    started = time.time()
    for count, row in enumerate(rows):
        ids, first = row["ids"], row["measure_start"]
        rng = random.Random(f"{row['id']}")
        wanted = {}                                   # absolute position -> bin
        for bin_index, center in enumerate(CENTERS):
            window = [first + position for position in range(center - HALF_WIDTH, center + HALF_WIDTH)
                      if first + position < len(ids)]
            for position in rng.sample(window, min(QUERIES, len(window))):
                wanted[position] = bin_index
        tensor = torch.tensor(ids, dtype=torch.long)
        ref_step, q_step = Stepper(reference), Stepper(quantized)
        for start in range(0, max(wanted) + 1, cli.chunk):     # nothing is measured after the last query
            piece = tensor[start:start + cli.chunk].unsqueeze(0)
            inside = sorted(position for position in wanted if start <= position < start + piece.shape[1])
            if inside:
                local = torch.tensor([position - start for position in inside], device="cuda")
                absolute = torch.tensor(inside, device="cuda")
                bins = torch.tensor([wanted[position] for position in inside], device="cuda")
                tap.arm("bf16", local, absolute, bins)
                ref_step(piece, start)
                tap.arm("quant", local, absolute, bins)
                q_step(piece, start)
                tap.arm(None)
                tap.queries.index_add_(0, bins, torch.ones(len(inside), dtype=torch.float64, device="cuda"))
                if tap.kept:
                    raise RuntimeError(f"unmatched captures: {list(tap.kept)[:4]}")
            else:
                ref_step(piece, start)
                q_step(piece, start)
        del ref_step, q_step
        torch.cuda.empty_cache()
        print(f"[attention] {count + 1}/{len(rows)} {row['id']} queries {tap.queries.tolist()} "
              f"{(time.time() - started) / 60:.1f} min", flush=True)
    import torch.nn.functional as F
    for handle in handles:                       # the tap is only for this pass
        handle.remove()
    F.softmax = F._rq_original_softmax
    del F._rq_original_softmax
    queries = tap.queries.clamp_min(1)
    np.savez_compressed(
        out_dir / "attention.npz",
        attention=(tap.attention / queries.view(-1, 1, 1, 1)).cpu().numpy(), attention_stats=np.array(ATTENTION_STATS),
        output_norm_ratio=(tap.output_ratio / queries.view(-1, 1)).cpu().numpy(),
        norm_sums=tap.norms.cpu().numpy(), norm_stats=np.array(NORM_STATS),
        perp_channel_variance=(tap.perp_channel / tap.perp_count.unsqueeze(1)).float().cpu().numpy(),
        mean_error=(tap.mean_error / tap.perp_count.unsqueeze(1)).float().cpu().numpy(),
        queries=tap.queries.cpu().numpy(), centers=np.array(CENTERS))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True, choices=list(rq.MODELS))
    parser.add_argument("--backend", required=True, choices=["flatquant", "prismquant", "bf16"])
    parser.add_argument("--checkpoint", required=True, help="flatquant: matrix dir; prismquant: calibration tag")
    parser.add_argument("--variant", help="flatquant: kv16 | k16v4 | k4v16 | a16 | fp32; prismquant: runtime config")
    parser.add_argument("--inputs", required=True, nargs="+", help="JSONL files from scripts/analysis/r2_inputs.py")
    parser.add_argument("--mode", required=True, nargs="+", choices=["logits", "attention"])
    parser.add_argument("--tau", nargs="*", default=[], help="logits: input files (by stem) that also get the temperature grid")
    parser.add_argument("--attention-inputs", nargs="*", default=[], help="input files (by stem) for the attention pass")
    parser.add_argument("--chunk", type=int, default=512)
    parser.add_argument("--limit", type=int, help="smoke test: first N sequences")
    parser.add_argument("--out", required=True)
    cli = parser.parse_args()
    exp_root = Path(__file__).resolve().parent.parent
    resolve = lambda path: Path(path) if Path(path).is_absolute() else (exp_root / path).resolve()   # noqa: E731
    out_root = resolve(cli.out)
    sets = {}
    for path in cli.inputs:
        sets[Path(path).stem] = [json.loads(line) for line in open(resolve(path)) if line.strip()][:cli.limit]
    out_root.mkdir(parents=True, exist_ok=True)
    attention = "attention" in cli.mode
    tokenizer, quantized, info, unrotate = load_quantized(cli)
    meta = {"command": " ".join(sys.argv), "args": vars(cli), "quantized": info, "taus": TAUS,
            "reference": {"logits": "BF16, default attention", "attention": "BF16 weights in float32, eager attention"},
            "hesitation_token_ids": hesitation_ids(tokenizer),
            "hesitation_tokens": [tokenizer.decode([token]) for token in hesitation_ids(tokenizer)],
            "sequences": {name: [{key: value for key, value in row.items() if key != "ids"} for row in rows]
                          for name, rows in sets.items()},
            "started": time.strftime("%F %T"), **rq.environment_record()}
    (out_root / "meta.json").write_text(json.dumps(meta, indent=1, default=str))
    todo = [name for name in sets if attention and name in cli.attention_inputs
            and not (out_root / name / "attention.npz").exists()]
    if todo:
        reference = load_reference(cli, "fp32-eager")
        for name in todo:
            (out_root / name).mkdir(exist_ok=True)
            attention_pass(cli, reference, quantized, unrotate, sets[name], out_root / name)
        del reference
        torch.cuda.empty_cache()
    if "logits" in cli.mode:
        reference = load_reference(cli, "default")
        for name, rows in sets.items():
            (out_root / name).mkdir(exist_ok=True)
            cli.tau_on = name in cli.tau
            logits_pass(cli, tokenizer, reference, quantized, rows, out_root / name)
    (out_root / "DONE").write_text(time.strftime("%F %T"))


if __name__ == "__main__":
    main()
