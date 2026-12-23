#!/usr/bin/env python3
"""DAR-RL on MX-WA only: verifiable-reward RLOO on low-rank increments of gate_proj / up_proj
(task of 2026-12-22, sections 5.2-5.4; configs/dar/amendment_4.json).

Why float64. A W4A4 network turns any floating-point difference between two code paths into another realisation of
the quantization noise within a few tokens (scripts/test_fast_runtime.py: reference against incremental decoding in
float32, mean KL 0.045). A policy gradient needs the log-probabilities of the policy that sampled, so sampler and
differentiable replay are two explicit float64 implementations of the same MX-WA model (scripts/dar_fwd.py); they agree
to rounding (about 1e-12), which the replay check before every update measures. The quantizers are those of the
runtime: MXFP4 of every linear input and weight (scripts/dar_mx.py), K per channel over completed 32-token chunks, V
per token and KV head, the most recent 32 tokens in full precision (fp16 scale and offset as in the pipeline). The
exported checkpoint is evaluated by the float32 generation runtime of Phase 1 (scripts/gen_eval.py, mxwa_<name>).

Policy:  W_eff = W_rot_fp + (alpha / r) B A   (gate_proj, up_proj of every layer; r = 8, alpha = 8, A ~ N(0, 0.01^2), B = 0)
         W_q = QDQ_MX(W_eff), x_q = QDQ_MX(x), y = linear(x_q, W_q, bias); straight-through gradient; nothing is added
         to the output of a quantized linear. Everything else is frozen.

Steps:  selftest  whitelist refusals, float64 pieces against the runtime, sampler against replay, causality, B = 0
        train     at most 16 updates x (4 questions x 4 rollouts), resumable; state in <out>/state.pt
        export    mx_live -> merged once, codes recomputed -> mx_export; comparisons
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
EXP = HERE.parent
sys.path.insert(0, str(HERE))
import dar_fwd as fwd  # noqa: E402
import dar_mx as mx  # noqa: E402

MANIFEST = {"weight": "MXFP4", "activation": "MXFP4", "kv": "C0", "rotation": "C0"}
RANK, ALPHA, INIT_STD = 8, 8.0, 0.01
QUESTIONS, SAMPLES, MAX_NEW, TEMPERATURE = 4, 4, 8192, 0.8
CAPS = {"rollouts": 256, "generated_tokens": 2097152, "updates": 16}
RATE, CLIP_NORM = 1e-4, 1.0
REPLAY_MEAN, REPLAY_P99 = 1e-3, 1e-2
QUERY_BLOCK, HEAD_BLOCK = 1024, 512
GRADER_PYTHON = "/projects/river/envs/fq-reason/bin/python"
CHUNK = 32
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
POOL_PATH = EXP / "data/dar/rl_pool64.jsonl"      # the self-test takes its prompts from here; scripts/dar_mx_scale.py sets its own pool


class Refused(RuntimeError):
    pass


def check_manifest(manifest: dict) -> None:
    """Training and sampling start only for MX-WA on C0's rotations and K/V."""
    wrong = {key: manifest.get(key) for key, value in MANIFEST.items() if manifest.get(key) != value}
    if wrong:
        raise Refused(f"not the whitelisted MX-WA configuration: {wrong}; required {MANIFEST}")


class _MXSTE(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x):
        return mx.qdq(x)

    @staticmethod
    def backward(ctx, grad):
        return grad


def int4_asym(x: torch.Tensor, group: int) -> torch.Tensor:
    """The pipeline's dynamic asymmetric INT4 (experiment.dynamic_asym_int4) in the dtype of x: one fp16 scale and one
    fp16 offset per group of the last dimension."""
    xg = x.reshape(*x.shape[:-1], x.shape[-1] // group, group)
    lo, hi = xg.amin(dim=-1, keepdim=True), xg.amax(dim=-1, keepdim=True)
    raw = (hi - lo) / 15
    scale = torch.where(raw > 0, raw, torch.ones_like(raw)).to(torch.float16)
    scale = torch.where(scale > 0, scale, torch.ones_like(scale)).to(x.dtype)
    zero = lo.to(torch.float16).to(x.dtype)
    return (torch.round((xg - zero) / scale).clamp_(0, 15) * scale + zero).reshape(x.shape)


class _KSTE(torch.autograd.Function):
    """Keys [..., T, hd]: every complete 32-token chunk quantized per channel over the chunk; the rest unchanged."""
    @staticmethod
    def forward(ctx, key):
        complete = key.shape[-2] // CHUNK * CHUNK
        if complete == 0:
            return key.clone()
        out = key.clone()
        out[..., :complete, :] = int4_asym(key[..., :complete, :].transpose(-1, -2).contiguous(), CHUNK).transpose(-1, -2)
        return out

    @staticmethod
    def backward(ctx, grad):
        return grad


class _VSTE(torch.autograd.Function):
    @staticmethod
    def forward(ctx, value):
        return int4_asym(value, value.shape[-1])

    @staticmethod
    def backward(ctx, grad):
        return grad


def fwht(x: torch.Tensor) -> torch.Tensor:
    n = x.shape[-1]
    shape = x.shape
    y, width = x.reshape(-1, n), 1
    while width < n:
        blocks = y.reshape(-1, n // (2 * width), 2, width)
        y = torch.cat((blocks[:, :, 0, :] + blocks[:, :, 1, :], blocks[:, :, 0, :] - blocks[:, :, 1, :]), dim=-1).reshape(-1, n)
        width *= 2
    return (y / n ** 0.5).reshape(shape)


class Factor64:
    """A pipeline rotation factor (reflectors in compact WY form, permutation, signs, block Hadamard) in float64."""
    def __init__(self, factor, signs: torch.Tensor):
        from nar.e12_wy import compact_wy
        w, y = compact_wy(factor.reflectors, factor.active)
        self.w, self.y, self.n, self.b = w.double(), y.double(), factor.n, factor.b
        order = torch.empty(factor.n, dtype=torch.long, device=factor.source_order.device)
        order[factor.target_order] = factor.source_order
        self.order, self.signs = order, signs.double()

    def apply(self, x: torch.Tensor) -> torch.Tensor:
        rows = x.reshape(-1, self.n)
        if self.w.shape[1]:
            rows = rows - (rows @ self.w) @ self.y.T
        signed = (rows[:, self.order] * self.signs).reshape(-1, self.n // self.b, self.b)
        return fwht(signed).reshape(x.shape)


class Policy(fwd.Taps):
    def __init__(self, model_key: str, name: str = "mx0", lora: bool = True, keep_runtime: bool = False):
        import pq_pipeline
        from nar import e14_w4a4kv4 as e14
        os.environ["RQ_FAST_RUNTIME"] = "0"
        runtime, hooks, info = pq_pipeline.load_runtime(model_key, "c0", f"mxwa_{name}")
        self.manifest = {key: (info.get("mx") or {}).get(key) for key in MANIFEST}
        check_manifest(self.manifest)
        self.key, self.name, self.info = model_key, name, info
        self.rotations = hooks.rotations
        self.runtime, self.hooks = (runtime, hooks) if keep_runtime else (None, None)
        if not keep_runtime:
            hooks.close()
        self.net = fwd.Net(runtime, torch.float64)
        self.net.head = self.net.head.double()
        self.layers = len(self.net.layers)
        self.r2 = [Factor64(self.rotations.r2[layer], self.rotations.signs("r2", layer, self.rotations.head_dim)) for layer in range(self.layers)]
        self.r4 = [Factor64(self.rotations.r4[layer], self.rotations.signs("r4", layer, self.rotations.intermediate)) for layer in range(self.layers)]
        self.stop = None
        self.current: dict = {}
        self.act_mode = "mx"
        self.carrier, self.a, self.b, self.codes0 = [], [], [], []
        self.b_zero_equal = True
        if lora:
            key, _id, workdir, e22 = pq_pipeline.setup(model_key, "c0")
            variant = pq_pipeline.variant_of(workdir)
            args = pq_pipeline.namespace(e22, key, workdir, ["evaluate", "--row", pq_pipeline.ROWS[variant["rotation"]], "--benchmark", "wikitext"])
            original, _rotations, _fold = e14._prepare_rotated_model(workdir, key, variant["rotation"], args.seed, args.weight_row_batch)
            generator = torch.Generator(device="cpu").manual_seed(20261222)
            for index, layer in enumerate(original.model.layers):
                state = e14._layer_state(layer)
                carrier = {short: state[f"mlp.{short}_proj"].to(DEVICE, dtype=torch.float64) for short in ("gate", "up")}
                self.carrier.append(carrier)
                self.a.append({short: torch.nn.Parameter((torch.randn((RANK, value.shape[1]), generator=generator, dtype=torch.float64) * INIT_STD).cuda())
                               for short, value in carrier.items()})
                self.b.append({short: torch.nn.Parameter(torch.zeros((value.shape[0], RANK), dtype=torch.float64, device=DEVICE))
                               for short, value in carrier.items()})
                self.codes0.append({short: mx.encode(value)[:2] for short, value in carrier.items()})
                for short, value in carrier.items():      # B = 0: QDQ_MX of the carrier must be the frozen checkpoint's weight
                    frozen, bias = self.net.layers[index][short]
                    self.b_zero_equal &= bool(torch.equal(mx.qdq(value), frozen))
                    self.net.layers[index][short] = (None, bias)          # from here on the weight tap supplies gate / up
            del original
            torch.cuda.empty_cache()
        self.refresh()

    # ---- weights --------------------------------------------------------------------------------------------
    def parameters(self) -> list:
        return [p for group in (self.a, self.b) for layer in group for p in layer.values()]

    def effective(self, layer: int, short: str) -> torch.Tensor:
        return self.carrier[layer][short] + (ALPHA / RANK) * (self.b[layer][short] @ self.a[layer][short])

    def refresh(self) -> None:
        """The quantized gate / up weights of the current parameters, without a graph (sampling)."""
        self.live = []
        with torch.no_grad():
            for layer in range(self.layers):
                if self.carrier:
                    self.live.append({short: mx.qdq(self.effective(layer, short)) for short in ("gate", "up")})
                else:
                    self.live.append({short: self.net.layers[layer][short][0] for short in ("gate", "up")})

    def assert_whitelist(self) -> None:
        """Module-level part of the whitelist: every weight on the MXFP4 grid, MXFP4 inputs, no other trainable tensor."""
        check_manifest(self.manifest)
        if self.act_mode != "mx":
            raise Refused(f"activation quantizer {self.act_mode}")
        with torch.no_grad():
            for layer in range(self.layers):
                for name in ("q", "k", "v", "o", "gate", "up", "down"):
                    weight = self.live[layer][name] if name in ("gate", "up") else self.net.layers[layer][name][0]
                    if not torch.equal(mx.qdq(weight), weight):
                        raise Refused(f"layer {layer} {name}: weight is not on the MXFP4 grid")

    # ---- taps -----------------------------------------------------------------------------------------------
    def act(self, layer, kind, x):
        if self.act_mode == "mx":
            return _MXSTE.apply(x)
        if self.act_mode == "float":
            return x
        raise Refused(self.act_mode)

    def vrot(self, layer, v):
        return self.r2[layer].apply(v.reshape(-1, self.net.head_dim)).reshape(v.shape)

    def drot(self, layer, x):
        return self.r4[layer].apply(x)

    def weight(self, layer, name, weight):
        return self.current.get(name, weight)

    # ---- replay: the whole sequence at once, differentiable ---------------------------------------------------
    def _attention_block(self, qb, k, kq, v, vq, first: int):
        net = self.net
        queries = qb.shape[2]
        seen = first + queries
        kr, kqr = net.repeat(k[:, :, :seen]), net.repeat(kq[:, :, :seen])
        vr, vqr = net.repeat(v[:, :, :seen]), net.repeat(vq[:, :, :seen])
        scores = torch.matmul(qb, kqr.transpose(-1, -2))
        # keys of the query's own 32-token chunk are in full precision (first is a multiple of 32)
        padded = -queries % CHUNK
        qp = torch.nn.functional.pad(qb, (0, 0, 0, padded))
        dp = torch.nn.functional.pad(kr[:, :, first:seen] - kqr[:, :, first:seen], (0, 0, 0, padded))
        chunks = (queries + padded) // CHUNK
        band = torch.matmul(qp.unflatten(2, (chunks, CHUNK)), dp.unflatten(2, (chunks, CHUNK)).transpose(-1, -2))   # [1, H, c, 32, 32]
        correction = torch.zeros((*qb.shape[:2], chunks * CHUNK, chunks * CHUNK), dtype=qb.dtype, device=qb.device)
        correction.unflatten(3, (chunks, CHUNK)).unflatten(2, (chunks, CHUNK)).diagonal(dim1=2, dim2=4).copy_(band.permute(0, 1, 3, 4, 2))
        scores[..., first:seen] += correction[..., :queries, :queries]
        scores.mul_(net.scaling)
        position = torch.arange(first, seen, device=qb.device)
        scores.masked_fill_(torch.arange(seen, device=qb.device).unsqueeze(0) > position.unsqueeze(1), float("-inf"))
        weights = torch.softmax(scores, dim=-1)
        out = torch.matmul(weights, vqr)
        # the most recent 32 tokens (the query's own included) keep their full-precision V
        index = position.unsqueeze(1) - torch.arange(CHUNK, device=qb.device).unsqueeze(0)             # [queries, 32]
        valid = (index >= 0).to(qb.dtype)
        index = index.clamp_min(0)
        recent = weights.gather(-1, index.expand(*weights.shape[:2], -1, -1)) * valid
        difference = (vr - vqr)[:, :, index]                                                              # [1, H, queries, 32, hd]
        return out + torch.einsum("bhqm,bhqmd->bhqd", recent, difference)

    def hidden(self, ids: torch.Tensor, grad: bool = False, upto: int | None = None, capture=None):
        """Last hidden states [1, T, d] of one sequence (teacher forcing, every query with the cache state it has in
        decoding). grad: straight-through graph to the low-rank parameters, per-segment checkpointing."""
        from torch.utils.checkpoint import checkpoint
        net = self.net
        length = ids.shape[0]
        cos, sin = net.rope(torch.arange(length, device=DEVICE))
        h = net.embed(ids.to(DEVICE)).unsqueeze(0)

        def call(function, *args):
            return checkpoint(function, *args, use_reentrant=False) if grad else function(*args)

        for layer in range(self.layers if upto is None else upto):
            if grad and self.carrier:
                wg, wu = (_MXSTE.apply(self.effective(layer, short)) for short in ("gate", "up"))
            else:
                wg, wu = self.live[layer]["gate"], self.live[layer]["up"]

            def before(h, layer=layer):
                self.current = {}
                q, k, v = net.pre_attention(layer, h, cos, sin, self)
                return q, k, _KSTE.apply(k), v, _VSTE.apply(v)

            def after(h, attended, wg, wu, layer=layer):
                self.current = {"gate": wg, "up": wu}
                out = net.post_attention(layer, h, attended, self)
                self.current = {}
                return out

            q, k, kq, v, vq = call(before, h)
            parts = []
            for first in range(0, length, QUERY_BLOCK):
                def block(qb, k, kq, v, vq, first=first):
                    return self._attention_block(qb, k, kq, v, vq, first)
                parts.append(call(block, q[:, :, first:first + QUERY_BLOCK], k, kq, v, vq))
            attended = torch.cat(parts, dim=2).transpose(1, 2).reshape(1, length, -1)
            if capture is not None:
                capture(layer, h, attended)
            h = call(after, h, attended, wg, wu)
        return h

    def replay(self, ids: torch.Tensor, prompt: int, grad: bool = False, temperature: float = TEMPERATURE) -> torch.Tensor:
        """log p(token | prefix) at the sampling temperature for the generated tokens ids[prompt:]: [T - prompt]."""
        from torch.utils.checkpoint import checkpoint
        h = self.hidden(ids, grad)[0]
        targets = ids[prompt:].to(DEVICE)
        out = []
        for first in range(prompt - 1, ids.shape[0] - 1, HEAD_BLOCK):
            last = min(first + HEAD_BLOCK, ids.shape[0] - 1)

            def head(piece, first=first, last=last):
                logp = torch.log_softmax(self.net.logits(piece) / temperature, dim=-1)
                return logp.gather(1, targets[first - (prompt - 1):last - (prompt - 1)].unsqueeze(1)).squeeze(1)

            out.append(checkpoint(head, h[first:last], use_reentrant=False) if grad else head(h[first:last]))
        return torch.cat(out)

    # ---- sampler: batched incremental decoding, every row at its own position ---------------------------------------
    @torch.no_grad()
    def sample(self, prompts: list[list[int]], streams: list[tuple], max_new: int = MAX_NEW, temperature: float = TEMPERATURE,
               forced: list[list[int]] | None = None, log=None) -> list[dict]:
        """One rollout per prompt. streams: the key of a row's random numbers. forced: tokens to feed instead of the
        sampled ones (tests). Returns tokens, their log-probabilities at the sampling temperature, ended."""
        import rq_common as rq
        net = self.net
        rows = len(prompts)
        if len(set(streams)) != rows:
            raise ValueError("two rollouts share a random stream")
        capacity = max(len(p) for p in prompts) + max_new
        shape = (rows, net.kv_heads, capacity, net.head_dim)
        keys = [torch.zeros(shape, dtype=torch.float64, device=DEVICE) for _ in range(self.layers)]
        values = [torch.zeros(shape, dtype=torch.float64, device=DEVICE) for _ in range(self.layers)]
        logits = torch.empty((rows, self.net.head.shape[0]), dtype=torch.float64, device=DEVICE)
        cache: dict = {}
        for row, prompt in enumerate(prompts):                         # the prompt pass, once per distinct prompt
            key = tuple(prompt)
            if key not in cache:
                state = []

                def capture(layer, _h, _attended):
                    pass

                ids = torch.tensor(prompt, device=DEVICE)
                length = len(prompt)
                cos, sin = net.rope(torch.arange(length, device=DEVICE))
                h = net.embed(ids).unsqueeze(0)
                for layer in range(self.layers):
                    self.current = {}
                    q, k, v = net.pre_attention(layer, h, cos, sin, self)
                    kq, vq = _KSTE.apply(k), _VSTE.apply(v)
                    parts = [self._attention_block(q[:, :, first:first + QUERY_BLOCK], k, kq, v, vq, first) for first in range(0, length, QUERY_BLOCK)]
                    attended = torch.cat(parts, dim=2).transpose(1, 2).reshape(1, length, -1)
                    self.current = self.live[layer]
                    h = net.post_attention(layer, h, attended, self)
                    self.current = {}
                    k_done, v_done = (length - 1) // CHUNK * CHUNK, max(length - CHUNK, 0)      # state seen by the next query
                    state.append((torch.cat([kq[0, :, :k_done], k[0, :, k_done:]], dim=1), torch.cat([vq[0, :, :v_done], v[0, :, v_done:]], dim=1)))
                cache[key] = (state, net.logits(h[0, -1:])[0])
            state, first_logits = cache[key]
            for layer in range(self.layers):
                keys[layer][row, :, :len(prompt)] = state[layer][0]
                values[layer][row, :, :len(prompt)] = state[layer][1]
            logits[row] = first_logits
        del cache
        position = torch.tensor([len(p) for p in prompts], device=DEVICE)          # where the next token goes
        generators = [np.random.default_rng(list(stream)) for stream in streams]
        stop = self.stop
        alive = list(range(rows))
        out = [{"tokens": [], "logp": [], "ended": False} for _ in range(rows)]
        group = net.heads // net.kv_heads
        started = time.time()
        for step in range(max_new):
            uniforms = torch.tensor([generators[row].random() for row in alive], dtype=torch.float64, device=DEVICE)
            sampled = rq._sample(logits, uniforms, temperature, 1.0, 0)
            if forced is not None:
                sampled = torch.tensor([forced[row][step] for row in alive], device=DEVICE)
            logp = torch.log_softmax(logits / temperature, dim=-1).gather(1, sampled.unsqueeze(1)).squeeze(1)
            keep = []
            for slot, (row, token, value) in enumerate(zip(alive, sampled.tolist(), logp.tolist())):
                out[row]["tokens"].append(token)
                out[row]["logp"].append(value)
                done = token in stop if forced is None else step + 1 >= len(forced[row])
                if done:
                    out[row]["ended"] = token in stop
                elif len(out[row]["tokens"]) < max_new:
                    keep.append(slot)
            if not keep:
                break
            if len(keep) != len(alive):
                index = torch.tensor(keep, device=DEVICE)
                for buffers in (keys, values):                          # one buffer at a time: no second copy of the cache
                    for number in range(len(buffers)):
                        buffers[number] = buffers[number][index]
                position, sampled = position[index], sampled[index]
                alive = [alive[slot] for slot in keep]
            count = len(alive)
            line = torch.arange(count, device=DEVICE)
            cos, sin = net.rope(position.unsqueeze(1))
            h = net.embed(sampled).unsqueeze(1)
            host_pos = [len(prompts[row]) + step for row in alive]
            longest = max(host_pos) + 1
            hidden_mask = torch.arange(longest, device=DEVICE).unsqueeze(0) > position.unsqueeze(1)          # keys a row does not have yet
            old = position - CHUNK
            if min(host_pos) >= CHUNK:
                leaving = line
            else:
                leaving = torch.tensor([i for i,p in enumerate(host_pos) if p >= CHUNK], dtype=torch.long, device=DEVICE)
            closing = [i for i,p in enumerate(host_pos) if p >= CHUNK and p % CHUNK == 0]
            for layer in range(self.layers):
                self.current = {}
                q, k, v = net.pre_attention(layer, h, cos, sin, self)                # [n, H, 1, hd], [n, KV, 1, hd]
                kb, vb = keys[layer], values[layer]
                kb[line, :, position] = k[:, :, 0]
                vb[line, :, position] = v[:, :, 0]
                for slot in closing:                                                # the chunk before this token is complete
                    at = host_pos[slot]
                    kb[slot, :, at - CHUNK:at] = int4_asym(kb[slot, :, at - CHUNK:at].transpose(-1, -2).contiguous(), CHUNK).transpose(-1, -2)
                if leaving.numel():                                                 # the token that leaves the 32-token window
                    vb[leaving, :, old[leaving]] = int4_asym(vb[leaving, :, old[leaving]], net.head_dim)
                grouped = q.reshape(count, net.kv_heads, group, net.head_dim)
                scores = torch.matmul(grouped, kb[:, :, :longest].transpose(-1, -2)) * net.scaling          # [n, KV, G, longest]
                scores.masked_fill_(hidden_mask[:, None, None, :], float("-inf"))
                attended = torch.matmul(torch.softmax(scores, dim=-1), vb[:, :, :longest]).reshape(count, 1, -1)
                self.current = self.live[layer]
                h = net.post_attention(layer, h, attended, self)
                self.current = {}
            logits = net.logits(h[:, 0])
            position = position + 1
            if log is not None and (step + 1) % 1000 == 0:
                log(f"  step {step + 1}: {count} rows, {(time.time() - started) / (step + 1) * 1000:.0f} ms a step")
        return out


# ---------------------------------------------------------------------------------------------- helpers ----------
def tokenizer_of(model_key: str):
    from transformers import AutoTokenizer
    import rq_common as rq
    return AutoTokenizer.from_pretrained(rq.snapshot_path(rq.MODELS[model_key]["id"]))


def prompt_ids(tokenizer, problem: str) -> list[int]:
    import rq_common as rq
    return tokenizer(rq.build_prompt(tokenizer, problem), add_special_tokens=False)["input_ids"]


def grade(rows: list[dict], scratch: Path) -> list[dict]:
    """rows: {output, answer}. The project's grader in its own environment."""
    source, target = scratch / "grade_in.jsonl", scratch / "grade_out.jsonl"
    source.write_text("".join(json.dumps(row) + "\n" for row in rows))
    code = ("import json, sys; sys.path.insert(0, 'scripts'); import grade\n"
            "rows = [json.loads(line) for line in open(sys.argv[1])]\n"
            "out = [dict(zip(('pred', 'correct'), grade.grade_one(row['output'], row['answer']))) for row in rows]\n"
            "open(sys.argv[2], 'w').write(''.join(json.dumps(row) + chr(10) for row in out))\n")
    subprocess.run([GRADER_PYTHON, "-c", code, str(source), str(target)], check=True, cwd=EXP)
    return [json.loads(line) for line in open(target)]


def reward_of(length: int, correct: bool, ended: bool) -> float:
    valid = ended and correct and 0 < length <= 8192
    if not valid:
        return 0.0
    return 1.0 if length <= 2048 else 0.95 if length <= 4096 else 0.85


def code_change(policy: Policy) -> dict:
    """Share of E2M1 codes, E8M0 exponents and decoded gate / up weights that differ from mx0."""
    codes = exponents = decoded = total = blocks = 0
    with torch.no_grad():
        for layer in range(policy.layers):
            for short in ("gate", "up"):
                effective = policy.effective(layer, short)
                new_codes, new_scale, _ = mx.encode(effective)
                old_codes, old_scale = policy.codes0[layer][short]
                codes += int((new_codes != old_codes).sum())
                exponents += int((new_scale != old_scale).sum())
                decoded += int((mx.decode(new_codes, new_scale, torch.float64) != mx.decode(old_codes, old_scale, torch.float64)).sum())
                total += new_codes.numel()
                blocks += new_scale.numel()
    return {"e2m1_codes_changed": codes / total, "e8m0_exponents_changed": exponents / blocks, "decoded_weights_changed": decoded / total,
            "codes_changed_count": codes, "gate_up_weights": total}


def increment_norm(policy: Policy) -> float:
    with torch.no_grad():
        return float(sum(((ALPHA / RANK) * (policy.b[layer][short] @ policy.a[layer][short])).square().sum()
                         for layer in range(policy.layers) for short in ("gate", "up")).sqrt())


# ---------------------------------------------------------------------------------------------- self-test --------
LINEARS = {"self_attn.q_proj": "q", "self_attn.k_proj": "k", "self_attn.v_proj": "v", "self_attn.o_proj": "o",
           "mlp.gate_proj": "gate", "mlp.up_proj": "up", "mlp.down_proj": "down"}
BUCKETS = ((0, 32), (32, 64), (64, 128), (128, 10 ** 9))


def _token_summary(relative: torch.Tensor) -> dict:
    """relative [T]: per-token relative difference of one piece."""
    above = relative > 1e-3
    positions = torch.nonzero(above).flatten().tolist()
    return {"median": float(relative.median()), "max": float(relative.max()), "tokens_above_1e-3": len(positions),
            "first_positions_above_1e-3": positions[:12],
            "share_above_1e-3_by_position": {f"{lo}-{min(hi, relative.shape[0])}": float(above[lo:hi].double().mean())
                                              for lo, hi in BUCKETS if lo < relative.shape[0]}}


def _layer_diagnosis(policy: "Policy", layer: int, h: torch.Tensor, cos, sin, mine: torch.Tensor, relative: torch.Tensor,
                     linear_io: dict, length: int) -> dict:
    net, entry = policy.net, policy.net.layers[layer]

    def per_token(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
        return ((a - b).norm(dim=-1) / b.norm(dim=-1).clamp_min(1e-12)).reshape(-1)

    def seen(name: str, which: int) -> torch.Tensor:
        return linear_io[(layer, name)][which].double()

    pieces = {"layer update": _token_summary(relative)}
    # 1. q/k/v: norm, activation quantizer and weight on the runtime's layer input
    policy.current = {}
    x = policy.act(layer, "qkv", policy.site(layer, "qkv", net.rms(h)) * entry["g1"])
    pieces["qkv input after its quantizer"] = _token_summary(per_token(x, seen("self_attn.q_proj", 0)))
    for name in ("self_attn.q_proj", "self_attn.k_proj"):
        pieces[f"{name} output"] = _token_summary(per_token(net.linear(layer, LINEARS[name], x, policy), seen(name, 1)))
    # a hook of the runtime may already have rotated the recorded v_proj output (R2): compare both and say which it is
    v_mine = net.linear(layer, "v", x, policy)
    as_is, rotated = per_token(v_mine, seen("self_attn.v_proj", 1)), per_token(policy.vrot(layer, v_mine), seen("self_attn.v_proj", 1))
    recorded_is_rotated = bool(rotated.median() < as_is.median())
    pieces["self_attn.v_proj output"] = {**_token_summary(rotated if recorded_is_rotated else as_is), "recorded_after_R2": recorded_is_rotated}
    # 2. attention with the K/V cache quantizers, from the runtime's own q/k/v outputs
    q = seen("self_attn.q_proj", 1).view(1, length, net.heads, net.head_dim)
    k = seen("self_attn.k_proj", 1).view(1, length, net.kv_heads, net.head_dim)
    v = (seen("self_attn.v_proj", 1) if recorded_is_rotated else policy.vrot(layer, seen("self_attn.v_proj", 1))).view(
        1, length, net.kv_heads, net.head_dim)
    if entry["qn"] is not None:
        q, k = net.rms(q) * entry["qn"], net.rms(k) * entry["kn"]
    q, k, v = q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2)
    q, k = net._rotate(q, cos.unsqueeze(-3), sin.unsqueeze(-3)), net._rotate(k, cos.unsqueeze(-3), sin.unsqueeze(-3))
    attended = policy._attention_block(q, k, _KSTE.apply(k), v, _VSTE.apply(v), 0).transpose(1, 2).reshape(1, length, -1)
    pieces["attention from the runtime's q/k/v: o_proj input after its quantizer"] = _token_summary(
        per_token(policy.act(layer, "o", attended), seen("self_attn.o_proj", 0)))
    # the same with the cache quantizers off on this side: how much of o_proj's input the cache quantization moves at all
    plain = policy._attention_block(q, k, k, v, v, 0).transpose(1, 2).reshape(1, length, -1)
    pieces["(scale) attention without cache quantizers against the runtime's o_proj input"] = _token_summary(
        per_token(policy.act(layer, "o", plain), seen("self_attn.o_proj", 0)))
    # 3. o_proj and the MLP on the runtime's own inputs
    pieces["self_attn.o_proj output from the runtime's input"] = _token_summary(
        per_token(net.linear(layer, "o", seen("self_attn.o_proj", 0), policy), seen("self_attn.o_proj", 1)))
    h1 = h + seen("self_attn.o_proj", 1)
    policy.current = policy.live[layer]
    x2 = policy.act(layer, "gateup", policy.site(layer, "gateup", net.rms(h1)) * entry["g2"])
    pieces["gate/up input after its quantizer"] = _token_summary(per_token(x2, seen("mlp.gate_proj", 0)))
    gate, up = net.linear(layer, "gate", x2, policy), net.linear(layer, "up", x2, policy)
    pieces["mlp.gate_proj output"] = _token_summary(per_token(gate, seen("mlp.gate_proj", 1)))
    pieces["mlp.up_proj output"] = _token_summary(per_token(up, seen("mlp.up_proj", 1)))
    inner = policy.act(layer, "down", policy.drot(layer, torch.nn.functional.silu(seen("mlp.gate_proj", 1)) * seen("mlp.up_proj", 1)))
    pieces["down input after rotation and quantizer, from the runtime's gate/up"] = _token_summary(per_token(inner, seen("mlp.down_proj", 0)))
    pieces["mlp.down_proj output from the runtime's input"] = _token_summary(
        per_token(net.linear(layer, "down", seen("mlp.down_proj", 0), policy), seen("mlp.down_proj", 1)))
    policy.current = {}
    # 4. this implementation against itself: the layer input multiplied by 1 + 1e-7 N(0, 1)
    generator = torch.Generator(device=h.device).manual_seed(1000 + layer)
    moved = h * (1 + 1e-7 * torch.randn(h.shape, generator=generator, device=h.device, dtype=h.dtype))
    q2, k2, v2 = net.pre_attention(layer, moved, cos, sin, policy)
    attended2 = policy._attention_block(q2, k2, _KSTE.apply(k2), v2, _VSTE.apply(v2), 0).transpose(1, 2).reshape(1, length, -1)
    policy.current = policy.live[layer]
    again = net.post_attention(layer, moved, attended2, policy)
    policy.current = {}
    self_relative = (((again - moved) - (mine - h)).norm(dim=-1) / (mine - h).norm(dim=-1).clamp_min(1e-12))[0]
    pieces["this implementation, input moved by 1e-7 (yardstick)"] = _token_summary(self_relative)
    return {"pieces": pieces}


def selftest(cli, out: Path) -> bool:
    report: dict = {}
    # 1. refusals: no training job exists for these configurations; the entry check must stop each of them
    refused = {}
    for name, manifest in {"BF16": {"weight": "BF16", "activation": "BF16", "kv": "BF16", "rotation": "none"},
                           "INT4 C0": {"weight": "INT4-GPTQ", "activation": "INT4", "kv": "C0", "rotation": "C0"},
                           "Lite": {"weight": "INT4-GPTQ", "activation": "INT4", "kv": "C0", "rotation": "Lite"},
                           "MX-W-only": {"weight": "MXFP4", "activation": "INT4", "kv": "C0", "rotation": "C0"},
                           "MX-A-only": {"weight": "INT4-GPTQ", "activation": "MXFP4", "kv": "C0", "rotation": "C0"},
                           "MX-WA on another rotation": {"weight": "MXFP4", "activation": "MXFP4", "kv": "C0", "rotation": "g1r1haar"}}.items():
        try:
            check_manifest(manifest)
            refused[name] = False
        except Refused:
            refused[name] = True
    check_manifest(dict(MANIFEST))
    report["refused"] = refused
    policy = Policy(cli.model, cli.name, lora=True, keep_runtime=True)
    policy.assert_whitelist()
    module_refusals = {}
    saved = policy.net.layers[3]["q"]
    policy.net.layers[3]["q"] = (saved[0] * 1.0001, saved[1])                 # a weight that is not on the MXFP4 grid
    try:
        policy.assert_whitelist()
        module_refusals["weight_off_the_grid"] = False
    except Refused:
        module_refusals["weight_off_the_grid"] = True
    policy.net.layers[3]["q"] = saved
    kept = policy.live[5]["gate"]
    policy.live[5]["gate"] = policy.carrier[5]["gate"]                         # a floating-point gate weight (a bypass of the quantizer)
    try:
        policy.assert_whitelist()
        module_refusals["float_gate_weight"] = False
    except Refused:
        module_refusals["float_gate_weight"] = True
    policy.live[5]["gate"] = kept
    policy.act_mode = "float"
    try:
        policy.assert_whitelist()
        module_refusals["activation_not_mx"] = False
    except Refused:
        module_refusals["activation_not_mx"] = True
    policy.act_mode = "mx"
    policy.assert_whitelist()
    report["module_refusals"] = module_refusals
    ok = all(refused.values()) and all(module_refusals.values())
    # 2. B = 0 reproduces mx0, layer by layer
    b_zero = policy.b_zero_equal                 # QDQ_MX(carrier) against the weights decoded from the frozen checkpoint
    with torch.no_grad():
        for layer in range(policy.layers):
            for short in ("gate", "up"):
                b_zero &= bool(torch.equal(policy.live[layer][short], mx.decode(*policy.codes0[layer][short], torch.float64)))
    change = code_change(policy)
    report["b_zero"] = {"gate_up_weights_equal_to_mx0": b_zero, **change}
    ok &= b_zero and change["codes_changed_count"] == 0
    # 3. float64 pieces against the float32 runtime: rotations, then every layer on the runtime's own layer input
    tokenizer = tokenizer_of(cli.model)
    rows = [json.loads(line) for line in open(POOL_PATH)]
    construction = [json.loads(line) for line in open(EXP / f"data/dar/{cli.model}_construction.jsonl")]
    ids = torch.tensor(construction[0]["ids"][:300], device=DEVICE)
    with torch.no_grad():
        generator = torch.Generator(device=DEVICE).manual_seed(5)
        rotation = {}
        for label, factors, size in (("r2", policy.r2, policy.net.head_dim), ("r4", policy.r4, policy.rotations.intermediate)):
            x = torch.randn((7, size), device=DEVICE, generator=generator)
            worst = max(float((factors[layer].apply(x.double()) - policy.rotations.apply(label, layer, x).double()).abs().max())
                        for layer in (0, policy.layers // 2, policy.layers - 1))
            rotation[label] = worst
        report["rotation_float64_vs_runtime_max_abs_diff"] = rotation
        inputs, outputs = {}, {}
        handles = []
        def record(index: int):
            def hook(_module, args, output) -> None:      # a forward hook that returns a value replaces the output
                inputs[index] = args[0].detach()
                outputs[index] = (output[0] if isinstance(output, tuple) else output).detach()
            return hook

        linear_io = {}          # (layer, module name) -> (input as the linear sees it, i.e. after its quantizer; output)

        def record_linear(index: int, name: str):
            def hook(_module, args, output) -> None:
                linear_io[(index, name)] = (args[0].detach(), output.detach())
            return hook

        import rq_common as rq
        for index, block in enumerate(policy.runtime.model.layers):
            handles.append(block.register_forward_hook(record(index)))
            for name in LINEARS:
                handles.append(block.get_submodule(name).register_forward_hook(record_linear(index, name)))
        policy.runtime.model(input_ids=ids.unsqueeze(0), position_ids=torch.arange(ids.shape[0], device=DEVICE).unsqueeze(0),
                             past_key_values=rq._new_cache(), use_cache=True)       # the call of the runtime check in dar_mx.py
        for handle in handles:
            handle.remove()
        policy.hooks.close()
        layerwise = []
        cos, sin = policy.net.rope(torch.arange(ids.shape[0], device=DEVICE))
        for layer in range(policy.layers):
            h = inputs[layer].double()
            policy.current = {}
            q, k, v = policy.net.pre_attention(layer, h, cos, sin, policy)
            attended = policy._attention_block(q, k, _KSTE.apply(k), v, _VSTE.apply(v), 0).transpose(1, 2).reshape(1, ids.shape[0], -1)
            policy.current = policy.live[layer]
            mine = policy.net.post_attention(layer, h, attended, policy)
            policy.current = {}
            reference = outputs[layer].double()
            relative = ((mine - reference).norm(dim=-1) / (reference - h).norm(dim=-1).clamp_min(1e-12))[0]
            layerwise.append({"layer": layer, "median_relative_difference_of_the_layer_update": float(relative.median()),
                              "share_of_tokens_below_1e-3": float((relative < 1e-3).double().mean()),
                              "max": float(relative.max())})
            # where a difference enters: every piece on the runtime's own inputs, and the same layer of this
            # implementation against itself with its input changed by 1e-7 (relative, the size of float32 rounding)
            try:
                layerwise[-1].update(_layer_diagnosis(policy, layer, h, cos, sin, mine, relative, linear_io, ids.shape[0]))
            except Exception as error:      # a diagnosis: it must not end the self-test
                policy.current = {}
                layerwise[-1]["diagnosis_error"] = repr(error)[:500]
        report["layer_against_runtime"] = layerwise
        report["layer_against_runtime_min_share_below_1e-3"] = min(item["share_of_tokens_below_1e-3"] for item in layerwise)
        worst_median = max(item["median_relative_difference_of_the_layer_update"] for item in layerwise)
        report["layer_against_runtime_worst_median"] = worst_median
        # Criterion of configs/dar/amendment_5.json (the whole-layer median of amendment 4's first implementation is
        # reported, not judged: one flipped 4-bit code of a token is spread by the attention to every later token).
        # (a) every piece on the runtime's own inputs: median relative difference below 1e-3 at every layer;
        # (b) a layer whose whole update has a median of 1e-3 or more must start to differ at the position where one
        #     of those pieces starts to differ (the flipped code), else the difference is unexplained and the test fails.
        judged, unexplained, pieces_ok = [], [], True
        for item in layerwise:
            if "pieces" not in item:
                pieces_ok = False
                continue
            names = [name for name in item["pieces"] if name != "layer update" and not name.startswith("(scale)") and "yardstick" not in name]
            pieces_ok &= all(item["pieces"][name]["median"] < 1e-3 for name in names)
            update = item["pieces"]["layer update"]
            if update["median"] >= 1e-3:
                first = update["first_positions_above_1e-3"][:1]
                item["explained_by"] = [name for name in names if item["pieces"][name]["first_positions_above_1e-3"][:1] == first]
                judged.append(item["layer"])
                if not item["explained_by"]:
                    unexplained.append(item["layer"])
        yardstick = [item["layer"] for item in layerwise if "pieces" in item
                     and item["pieces"]["this implementation, input moved by 1e-7 (yardstick)"]["tokens_above_1e-3"] > 0]
        report["layer_check"] = {"criterion": "configs/dar/amendment_5.json", "pieces_median_below_1e-3_everywhere": bool(pieces_ok),
                                 "layers_with_update_median_at_or_above_1e-3": judged, "of_these_unexplained": unexplained,
                                 "layers_where_a_1e-7_change_of_the_input_moves_tokens_by_more_than_1e-3": yardstick}
        ok &= pieces_ok and not unexplained and max(rotation.values()) < 1e-3
    policy.runtime = policy.hooks = None
    torch.cuda.empty_cache()
    # 4. sampler against replay; causality of the replay at chunk boundaries
    policy.stop = stop_ids(cli.model, tokenizer)
    prompts = [prompt_ids(tokenizer, rows[index]["problem"]) for index in (0, 0, 1, 2)]
    started = time.time()
    rollouts = policy.sample(prompts, [(1, 0, 0, 999), (1, 0, 1, 999), (1, 1, 0, 999), (1, 2, 0, 999)], max_new=cli.selftest_tokens)
    speed = (time.time() - started) / max(len(r["tokens"]) for r in rollouts)
    pairs = []
    with torch.no_grad():
        for prompt, rollout in zip(prompts, rollouts):
            sequence = torch.tensor(prompt + rollout["tokens"])
            again = policy.replay(sequence, len(prompt))
            difference = (again - torch.tensor(rollout["logp"], dtype=torch.float64, device=DEVICE)).abs()
            pairs.append({"prompt_tokens": len(prompt), "tokens": len(rollout["tokens"]), "mean_abs_diff": float(difference.mean()),
                          "p99_abs_diff": float(difference.quantile(0.99)), "max_abs_diff": float(difference.max()),
                          "sum_logp": float(again.sum())})
        report["sampler_against_replay"] = {"seconds_per_step": speed, "rows": pairs,
                                            "streams_distinct": rollouts[0]["tokens"] != rollouts[1]["tokens"]}
        ok &= all(item["mean_abs_diff"] <= REPLAY_MEAN and item["p99_abs_diff"] <= REPLAY_P99 for item in pairs)
        # the replay of a prefix equals the prefix of the replay; lengths around the 32-token window
        sequence = torch.tensor(prompts[0] + rollouts[0]["tokens"])
        full = policy.replay(sequence, len(prompts[0]))
        causal = []
        base = (len(prompts[0]) // CHUNK + 2) * CHUNK
        for length in (base - 1, base, base + 1, base + 31, base + 32, base + 33):
            part = policy.replay(sequence[:length], len(prompts[0]))
            causal.append({"length": length, "max_abs_diff": float((part - full[:part.shape[0]]).abs().max())})
        report["replay_prefix_invariance"] = causal
        ok &= all(item["max_abs_diff"] < 1e-6 for item in causal)
        # decoding from a prompt cut inside / at / after a chunk boundary: the same tokens forced, the same log-probabilities
        windows = []
        tokens = sequence.tolist()
        for cut in (CHUNK - 1, CHUNK, CHUNK + 1, 2 * CHUNK - 1, 2 * CHUNK, 2 * CHUNK + 1):
            forced = tokens[cut:cut + 70]
            decoded = policy.sample([tokens[:cut]], [(1, 0, 0, 998)], max_new=len(forced), forced=[forced])[0]
            teacher = policy.replay(torch.tensor(tokens[:cut + len(forced)]), cut)
            windows.append({"prefill": cut, "max_abs_diff": float((teacher - torch.tensor(decoded["logp"], dtype=torch.float64, device=DEVICE)).abs().max())})
        report["decoding_against_replay_by_prefill"] = windows
        ok &= all(item["max_abs_diff"] < 1e-6 for item in windows)
    # 5. gradient: B = 0, so the gradient of A is zero and that of B is not
    sequence = torch.tensor(prompts[2] + rollouts[2]["tokens"])
    logp = policy.replay(sequence, len(prompts[2]), grad=True)
    difference = (logp.detach() - torch.tensor(rollouts[2]["logp"], dtype=torch.float64, device=DEVICE)).abs()
    logp.sum().backward()
    grad_a = float(sum(p.grad.square().sum() for layer in policy.a for p in layer.values()).sqrt())
    grad_b = float(sum(p.grad.square().sum() for layer in policy.b for p in layer.values()).sqrt())
    report["gradient"] = {"grad_replay_against_sampler_max_abs_diff": float(difference.max()), "norm_of_grad_A_at_B_zero": grad_a,
                          "norm_of_grad_B": grad_b, "finite": bool(np.isfinite(grad_b))}
    ok &= grad_a == 0.0 and grad_b > 0 and np.isfinite(grad_b) and float(difference.max()) < 1e-6
    report["peak_memory_gb"] = torch.cuda.max_memory_allocated() / 2 ** 30
    report["passed"] = bool(ok)
    (out / "selftest.json").write_text(json.dumps(report, indent=1))
    compact = {key: value for key, value in report.items() if key != "layer_against_runtime"}
    print("[dar_mx_rl] selftest", "PASSED" if ok else "FAILED", json.dumps(compact)[:6000], flush=True)
    del policy
    torch.cuda.empty_cache()
    return bool(ok)


def stop_ids(model_key: str, tokenizer) -> set[int]:
    """The stop tokens of the generation runs (rq_common.eos_ids on the model's generation config)."""
    import rq_common as rq
    from transformers import GenerationConfig
    config = GenerationConfig.from_pretrained(rq.snapshot_path(rq.MODELS[model_key]["id"]))
    return rq.eos_ids(type("Model", (), {"generation_config": config})(), tokenizer)


# ---------------------------------------------------------------------------------------------- training ---------
def train(cli, out: Path) -> None:
    deadline = time.time() + cli.hours * 3600
    policy = Policy(cli.model, cli.name, lora=True)
    policy.assert_whitelist()
    tokenizer = tokenizer_of(cli.model)
    policy.stop = stop_ids(cli.model, tokenizer)
    pool = [json.loads(line) for line in open(EXP / "data/dar/rl_pool64.jsonl")]
    record = json.loads((EXP / "configs/dar/rl_pool.json").read_text())
    if hashlib.sha256((EXP / "data/dar/rl_pool64.jsonl").read_bytes()).hexdigest() != record["sha256"]:
        raise SystemExit("the training pool is not the frozen one")
    optimizer = torch.optim.AdamW(policy.parameters(), lr=RATE, weight_decay=0.0)
    state_path = out / "state.pt"
    state = {"next_step": 0, "rollouts": 0, "generated_tokens": 0, "updates": 0, "log": []}
    if state_path.exists():
        saved = torch.load(state_path, map_location=DEVICE, weights_only=False)
        for layer in range(policy.layers):
            for short in ("gate", "up"):
                policy.a[layer][short].data.copy_(saved["a"][layer][short])
                policy.b[layer][short].data.copy_(saved["b"][layer][short])
        optimizer.load_state_dict(saved["optimizer"])
        state = saved["state"]
        policy.refresh()
    steps = len(pool) // QUESTIONS

    def log(text: str) -> None:
        print(f"[dar_mx_rl] {time.strftime('%T')} {text}", flush=True)

    while state["next_step"] < steps:
        step = state["next_step"]
        if state["updates"] >= CAPS["updates"] or state["rollouts"] + QUESTIONS * SAMPLES > CAPS["rollouts"] \
                or state["generated_tokens"] >= CAPS["generated_tokens"]:
            break
        if time.time() > deadline:
            log(f"time budget of this job used before step {step}; the next job resumes")
            return
        policy.assert_whitelist()
        questions = pool[step * QUESTIONS:(step + 1) * QUESTIONS]
        rollout_path = out / f"rollouts_step{step:02d}.json"
        if rollout_path.exists():
            saved_rollouts = json.loads(rollout_path.read_text())
            if abs(saved_rollouts["increment_norm"] - increment_norm(policy)) > 1e-9 * max(increment_norm(policy), 1e-30):
                raise SystemExit("saved rollouts belong to another policy state")
            rollouts, prompts, streams = saved_rollouts["rollouts"], saved_rollouts["prompts"], [tuple(s) for s in saved_rollouts["streams"]]
        else:
            prompts, streams = [], []
            for question in questions:
                for sample in range(SAMPLES):
                    prompts.append(prompt_ids(tokenizer, question["problem"]))
                    streams.append((0, int(question["idx"]), sample, step))
            if len(set(streams)) != QUESTIONS * SAMPLES:
                raise SystemExit("random streams are not distinct")
            started = time.time()
            rollouts = policy.sample(prompts, streams, log=log)
            texts = [tokenizer.decode(r["tokens"], skip_special_tokens=True) for r in rollouts]
            grades = grade([{"output": text, "answer": questions[i // SAMPLES]["answer"]} for i, text in enumerate(texts)], out)
            for rollout, result, text in zip(rollouts, grades, texts):
                rollout.update({"length": len(rollout["tokens"]), "pred": result["pred"], "correct": bool(result["correct"]),
                                "valid_answer": result["pred"] is not None, "text_tail": text[-300:]})
                rollout["reward"] = reward_of(rollout["length"], rollout["correct"], rollout["ended"])
            rollout_path.write_text(json.dumps({"step": step, "increment_norm": increment_norm(policy), "prompts": prompts,
                                                "streams": [list(s) for s in streams], "questions": [q["unique_id"] for q in questions],
                                                "seconds": time.time() - started, "rollouts": rollouts}))
            log(f"step {step}: sampled {sum(r['length'] for r in rollouts)} tokens in {(time.time() - started) / 60:.1f} min")
        rewards = np.array([r["reward"] for r in rollouts]).reshape(QUESTIONS, SAMPLES)
        advantages = (rewards - rewards.mean(axis=1, keepdims=True)) * (SAMPLES / (SAMPLES - 1))
        signal = [bool(np.ptp(row) > 0) for row in rewards]
        entry = {"step": step, "questions": [q["unique_id"] for q in questions], "rewards": rewards.tolist(),
                 "correct": [[bool(r["correct"]) for r in rollouts[i * SAMPLES:(i + 1) * SAMPLES]] for i in range(QUESTIONS)],
                 "ended": [[bool(r["ended"]) for r in rollouts[i * SAMPLES:(i + 1) * SAMPLES]] for i in range(QUESTIONS)],
                 "lengths": [[r["length"] for r in rollouts[i * SAMPLES:(i + 1) * SAMPLES]] for i in range(QUESTIONS)],
                 "questions_with_reward_differences": int(sum(signal)), "accuracy": float(np.mean([r["correct"] and r["ended"] for r in rollouts])),
                 "mean_reward": float(rewards.mean()), "generated_tokens": int(sum(r["length"] for r in rollouts))}
        state["rollouts"] += len(rollouts)
        state["generated_tokens"] += entry["generated_tokens"]
        if any(signal):
            optimizer.zero_grad(set_to_none=True)
            differences, loss_value = [], 0.0
            started = time.time()
            for index, rollout in enumerate(rollouts):
                advantage = float(advantages[index // SAMPLES, index % SAMPLES])
                if advantage == 0.0:
                    continue
                sequence = torch.tensor(prompts[index] + rollout["tokens"])
                logp = policy.replay(sequence, len(prompts[index]), grad=True)
                differences.append((logp.detach() - torch.tensor(rollout["logp"], dtype=torch.float64, device=DEVICE)).abs())
                loss = -(advantage / len(rollouts)) * logp.sum()
                loss.backward()
                loss_value += float(loss)
                del logp, loss
            differences = torch.cat(differences)
            check = {"tokens": int(differences.numel()), "mean_abs_diff": float(differences.mean()),
                     "p99_abs_diff": float(torch.quantile(differences, 0.99)),
                     "max_abs_diff": float(differences.max())}
            entry["replay_check"] = check
            entry["replay_minutes"] = (time.time() - started) / 60
            if check["mean_abs_diff"] > REPLAY_MEAN or check["p99_abs_diff"] > REPLAY_P99:
                entry["stopped"] = "replay and sampling log-probabilities differ beyond the preset bounds; no update"
                state["log"].append(entry)
                (out / "train_log.json").write_text(json.dumps(state["log"], indent=1))
                raise SystemExit(f"[dar_mx_rl] step {step}: {entry['stopped']}: {check}")
            norm = float(torch.nn.utils.clip_grad_norm_(policy.parameters(), CLIP_NORM))
            optimizer.step()
            policy.refresh()
            state["updates"] += 1
            entry.update({"effective_update": True, "loss": loss_value, "gradient_norm_before_clipping": norm})
        else:
            entry.update({"effective_update": False, "skipped": "every question has four equal rewards"})
        entry.update({"effective_updates_so_far": state["updates"], "increment_norm": increment_norm(policy), **code_change(policy),
                      "rollouts_so_far": state["rollouts"], "generated_tokens_so_far": state["generated_tokens"]})
        state["log"].append(entry)
        state["next_step"] = step + 1
        torch.save({"a": [{k: v.detach() for k, v in layer.items()} for layer in policy.a],
                    "b": [{k: v.detach() for k, v in layer.items()} for layer in policy.b],
                    "optimizer": optimizer.state_dict(), "state": state}, state_path)
        (out / "train_log.json").write_text(json.dumps(state["log"], indent=1))
        log("step " + json.dumps({k: v for k, v in entry.items() if k not in ("questions", "correct", "ended")}))
    (out / "TRAINED").write_text(json.dumps({"finished": time.strftime("%F %T"), "steps_done": state["next_step"], "updates": state["updates"],
                                             "rollouts": state["rollouts"], "generated_tokens": state["generated_tokens"]}))
    export(cli, out, policy)


def export(cli, out: Path, policy: Policy | None = None) -> None:
    """mx_live -> mx_export: the increment merged once into the floating-point carrier, codes recomputed, the low-rank
    tensors dropped; the export is read back and compared with the training state."""
    from nar import e14_w4a4kv4 as e14  # noqa: F401
    if policy is None:
        policy = Policy(cli.model, cli.name, lora=True)
        saved = torch.load(out / "state.pt", map_location=DEVICE, weights_only=False)
        for layer in range(policy.layers):
            for short in ("gate", "up"):
                policy.a[layer][short].data.copy_(saved["a"][layer][short])
                policy.b[layer][short].data.copy_(saved["b"][layer][short])
        policy.refresh()
    state = torch.load(out / "state.pt", map_location="cpu", weights_only=False)["state"]
    change = code_change(policy)
    names = {"q": "self_attn.q_proj", "k": "self_attn.k_proj", "v": "self_attn.v_proj", "o": "self_attn.o_proj",
             "gate": "mlp.gate_proj", "up": "mlp.up_proj", "down": "mlp.down_proj"}
    with torch.no_grad():
        merged = []
        for layer in range(policy.layers):
            weights = {}
            for short, long in names.items():
                weights[long] = policy.effective(layer, short) if short in ("gate", "up") else policy.net.layers[layer][short][0]
            merged.append(weights)
        record = mx.save_checkpoint(cli.model, cli.export_name, "c0", merged, {
            "source": f"scripts/dar_mx_rl.py: {cli.name} carriers + merged low-rank increments of gate_proj / up_proj, codes recomputed",
            "command": " ".join(sys.argv), "training": {k: state[k] for k in ("next_step", "updates", "rollouts", "generated_tokens")},
            "change_against_mx0": change})
        del merged
        # read back: every linear of the export against the training state
        payload = torch.load(mx.checkpoint_paths(cli.model, cli.export_name)[0], map_location=DEVICE, weights_only=True)
        equal, differ_from_mx0 = True, 0
        for layer, entry in enumerate(payload["layers"]):
            for short, long in names.items():
                value = mx.decode(mx.unpack(entry[long]["p"]), entry[long]["s"], torch.float64)
                live = policy.live[layer][short] if short in ("gate", "up") else policy.net.layers[layer][short][0]
                equal &= bool(torch.equal(value, live))
                before = mx.decode(*policy.codes0[layer][short], torch.float64) if short in ("gate", "up") else policy.net.layers[layer][short][0]
                differ_from_mx0 += int((value != before).sum())
        tokenizer = tokenizer_of(cli.model)
        policy.stop = stop_ids(cli.model, tokenizer)
        row = json.loads(open(EXP / f"data/dar/{cli.model}_construction.jsonl").readline())
        ids, first = torch.tensor(row["ids"][:1024]), row["measure_start"]
        live_logp = policy.replay(ids, first, temperature=1.0)
        live_decode = policy.sample([row["ids"][:first]], [(1, 0, 0, 997)], max_new=64, forced=[row["ids"][first:first + 64]])[0]
        # the same sequence through a policy that holds the exported codes only (no carrier, no low-rank tensors)
        for layer, entry in enumerate(payload["layers"]):
            for short in ("gate", "up"):
                policy.live[layer][short] = mx.decode(mx.unpack(entry[names[short]]["p"]), entry[names[short]]["s"], torch.float64)
        carrier, policy.carrier, policy.a, policy.b = policy.carrier, [], [], []
        export_logp = policy.replay(ids, first, temperature=1.0)
        export_decode = policy.sample([row["ids"][:first]], [(1, 0, 0, 997)], max_new=64, forced=[row["ids"][first:first + 64]])[0]
    report = {"export": record["name"], "sha256": record["sha256"], "all_linears_equal_to_the_training_state": equal,
              "weights_that_differ_from_mx0": differ_from_mx0, "identical_to_mx0": differ_from_mx0 == 0, "change_against_mx0": change,
              "fixed_prefix_logp_max_abs_diff_live_vs_export": float((live_logp - export_logp).abs().max()),
              "token_by_token_logp_max_abs_diff_live_vs_export": float(np.abs(np.array(live_decode["logp"]) - np.array(export_decode["logp"])).max()),
              "training": {k: state[k] for k in ("next_step", "updates", "rollouts", "generated_tokens")}}
    report["valid"] = bool(equal and report["fixed_prefix_logp_max_abs_diff_live_vs_export"] < 1e-9
                           and report["token_by_token_logp_max_abs_diff_live_vs_export"] < 1e-9)
    (out / "export.json").write_text(json.dumps(report, indent=1))
    print("[dar_mx_rl] export", json.dumps(report), flush=True)
    if not report["valid"]:
        raise SystemExit("[dar_mx_rl] the export does not reproduce the training state")
    (out / "DONE").write_text(time.strftime("%F %T"))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="m1")
    parser.add_argument("--name", default="mx0")
    parser.add_argument("--export-name", default="mx_export")
    parser.add_argument("--steps", nargs="+", default=["selftest", "train"], choices=["selftest", "train", "export"])
    parser.add_argument("--selftest-tokens", type=int, default=400)
    parser.add_argument("--hours", type=float, default=2.5, help="wall-clock budget of this job; training resumes in the next one")
    parser.add_argument("--out", required=True)
    cli = parser.parse_args()
    out = EXP / cli.out
    out.mkdir(parents=True, exist_ok=True)
    import rq_common as rq
    (out / "meta.json").write_text(json.dumps({"command": " ".join(sys.argv), "args": vars(cli), "manifest": MANIFEST, "rank": RANK, "alpha": ALPHA,
                                               "caps": CAPS, "rate": RATE, "clip": CLIP_NORM, "temperature": TEMPERATURE,
                                               **rq.environment_record()}, indent=1, default=str))
    if "selftest" in cli.steps and not (out / "selftest.PASSED").exists():
        if not selftest(cli, out):
            raise SystemExit("[dar_mx_rl] self-test failed; no training")
        (out / "selftest.PASSED").write_text(time.strftime("%F %T"))
    if "train" in cli.steps:
        if not (out / "selftest.PASSED").exists():
            raise SystemExit("[dar_mx_rl] no passed self-test")
        if not (out / "DONE").exists():
            train(cli, out)
    if "export" in cli.steps and not (out / "DONE").exists():
        export(cli, out)


if __name__ == "__main__":
    main()
