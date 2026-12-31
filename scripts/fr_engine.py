"""Packed PrismQuant engine for M2 C0 (Qwen3-4B-Thinking-2507): W4 weights, A4 inputs, KV4 history, one CUDA graph per pass.

  python scripts/fr_engine.py export      models/packed/m2_c0.pt from the C0 checkpoint; stops unless every weight is
                                          reproduced bit for bit by scale * (code - zero)

Decoding modes of Engine.generate, all on the same kernels:
  step    one new position per pass
  draft   the self-copy rule of configs/fast_reasoning/prereg.json: a pass verifies four positions when a suffix matches

The uniform number of output position i is the i-th draw of the generator (seed, question), as in scripts/rq_common.py, so
a rejected draft never shifts the random stream.
"""
from __future__ import annotations

import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import fr_kernels as K  # noqa: E402
import rq_common as rq  # noqa: E402

EXP = Path(__file__).resolve().parents[1]
PACKED = EXP.parent / "models" / "packed" / "m2_c0.pt"
PC, CH = 16, 128                     # pages per attention chunk, chunk slots


# ---------------------------------------------------------------- export ----

def recover(w: torch.Tensor):
    """w [R, 128] on a grid s * (q - z): scale, code, zero with s * (q - z) == w bit for bit, and a success mask."""
    v = w.sort(-1).values
    gap, big = v[:, 1:] - v[:, :-1], w.abs().amax(-1, keepdim=True)
    gap = torch.where(gap > big * 1e-4, gap, torch.full_like(gap, float("inf")))
    s0 = gap.amin(-1, keepdim=True)
    s, k, done = torch.ones_like(s0), torch.zeros_like(w), (w == 0).all(-1)
    for m in range(1, 16):
        if done.all():
            break
        c = s0 / m
        q = torch.round(w / c)
        c = ((w.double() * q).sum(-1, keepdim=True) / (q.double() ** 2).sum(-1, keepdim=True).clamp_min(1)).float()
        q = torch.round(w / c)
        near = ((q * c - w).abs().amax(-1) < big[:, 0] * 3e-6) & ((q.amax(-1) - q.amin(-1)) <= 15) & ~done
        s[near], k[near] = c[near], q[near]
        done |= near
    exact = (k * s == w).all(-1)
    base = s.clone()
    for u in (1, -1, 2, -2, 3, -3, 4, -4, 5, -5, 6, -6, 7, -7, 8, -8):
        if exact.all():
            break
        c = (base.view(torch.int32) + u).view(torch.float32)
        e = (k * c == w).all(-1) & ~exact
        s[e] = c[e]
        exact |= e
    z = -k.amin(-1).clamp(max=0)
    q = k + z[:, None]
    return s[:, 0], q, z, exact & (q.amax(-1) <= 15)


def pack(w: torch.Tensor):
    """[O, I] weights to (codes [O, I/128, 64], scale [O, I/128], zero [O, I/128])."""
    o, i = w.shape
    s, q, z, ok = recover(w.reshape(-1, 128))
    if not bool(ok.all()):
        raise SystemExit(f"{int((~ok).sum())} of {len(ok)} weight groups are not reproduced bit for bit")
    q = q.to(torch.uint8)
    codes = q[:, :64] | (q[:, 64:] << 4)
    return codes.reshape(o, i // 128, 64), s.reshape(o, i // 128), z.to(torch.uint8).reshape(o, i // 128)


def hf_tensors(model: str):
    from safetensors import safe_open
    out = {}
    for path in sorted(Path(rq.snapshot_path(rq.MODELS[model]["id"])).glob("*.safetensors")):
        with safe_open(path, "pt") as f:
            for name in f.keys():
                out[name] = (path, name)
    return lambda name: safe_open(out[name][0], "pt").get_tensor(name)


@torch.inference_mode()
def export():
    import pq_pipeline
    from nar import activation_experiments as act
    from nar import e14_w4a4kv4 as e14
    from transformers import AutoConfig
    key, model_id, workdir, e22 = pq_pipeline.setup("m2", "c0")
    config = AutoConfig.from_pretrained(rq.snapshot_path(model_id))
    dev = torch.device("cuda")
    rot = e14.ROTATION_SET(workdir, key, "nar_kmax", 0, config, dev)
    get = hf_tensors("m2")
    source = e14.checkpoint_dir(e22.artifact_root(), key, "nar_kmax", 0, e22.PROTOCOL)
    had = act.ext._fast_walsh_hadamard(torch.eye(128, device=dev))
    out = {"layers": [], "had": had.cpu(), "r1": rot.apply("r1", 0, torch.eye(config.hidden_size, device=dev)).cpu(),
           "embed": get("model.embed_tokens.weight"), "final_scale": get("model.norm.weight").float()}
    for layer in range(config.num_hidden_layers):
        path = Path(source) / f"layer_{layer:02d}.pt"
        d = {k: v.to(dev) for k, v in torch.load(path, map_location="cpu", weights_only=True).items()}
        wy = rot.r4_wy[layer]
        f, n = wy.factor, wy.factor.n
        src = torch.empty(n, dtype=torch.long, device=dev)
        src[f.target_order] = f.source_order
        sign = rot.signs("r4", layer, n)
        y = (wy.y[src] * sign[:, None]).reshape(n // 128, 128, -1)                     # [blocks, 128, rank]
        yh = torch.einsum("glr,lk->grk", y, had)                                       # rank rows after the block transform
        rank = yh.shape[1]
        assert 64 < rank <= 80
        pad = lambda t, dim, size: torch.cat([t, t.new_zeros(*[size - t.shape[dim] if i == dim else a for i, a in enumerate(t.shape)])], dim)
        out["layers"].append({
            "qkv": [t.cpu() for t in pack(torch.cat([d["self_attn.q_proj"], d["self_attn.k_proj"], d["self_attn.v_proj"]]))],
            "o": [t.cpu() for t in pack(d["self_attn.o_proj"])],
            "gu": [t.cpu() for t in pack(torch.cat([d["mlp.gate_proj"], d["mlp.up_proj"]]))],
            "down": [t.cpu() for t in pack(d["mlp.down_proj"])],
            "qk_norm": torch.stack([get(f"model.layers.{layer}.self_attn.{x}_norm.weight").float() for x in "qk"]),
            "r2": rot.apply("r2", layer, torch.eye(128, device=dev)).cpu(),
            "w1": wy.w[:, :64].contiguous().cpu(), "w2": pad(wy.w[:, 64:], 1, 16).cpu(), "src": src.int().cpu(), "sign": sign.cpu(),
            "y1": yh[:, :64].contiguous().cpu(), "y2": pad(yh[:, 64:], 1, 16).contiguous().cpu()})
        print(f"[export] layer {layer}: every weight reproduced bit for bit", flush=True)
    out["info"] = {"model": model_id, "snapshot": Path(rq.snapshot_path(model_id)).name, "checkpoint": "m2 c0 " + Path(source).name,
                   "config": {"hidden": config.hidden_size, "inner": config.intermediate_size, "layers": config.num_hidden_layers,
                              "heads": config.num_attention_heads, "kv_heads": config.num_key_value_heads, "vocab": config.vocab_size,
                              "theta": config.rope_parameters["rope_theta"]}, "r4_rank": rank}
    PACKED.parent.mkdir(parents=True, exist_ok=True)
    torch.save(out, PACKED)
    print("[export]", PACKED.name, round(PACKED.stat().st_size / 2 ** 30, 2), "GB")


# ---------------------------------------------------------------- engine ----

def uniforms(seed: int, idx, count: int) -> list[float]:
    return np.random.default_rng([seed, idx]).random(count).tolist()


class Engine:
    """kind 'c0': the packed model. kind 'bf16': the unquantized model on the same loop (fr_bf16.py)."""

    def __init__(self, path=PACKED, batch: int = 1, tokens: int = 33792, sampling=None, graph: bool = True, device="cuda"):
        assert tokens % 512 == 0 and tokens // 512 <= CH
        self.device, self.B, self.T, self.use_graph = torch.device(device), batch, tokens, graph
        self.sampling = sampling or rq.MODELS["m2"]["sampling"]
        data = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
        self.info, c = data["info"], data["info"]["config"]
        self.D, self.DI, self.QH, self.KH, self.V, self.LN = c["hidden"], c["inner"], c["heads"], c["kv_heads"], c["vocab"], c["layers"]
        self.F, self.YD = self.QH // self.KH, (self.QH + 2 * self.KH) * 128
        move = lambda t: [move(x) for x in t] if isinstance(t, list) else t.to(self.device)
        self.layers = [{k: move(v) for k, v in layer.items()} for layer in data["layers"]]
        self.had, self.embed, self.final_scale = move(data["had"]), move(data["embed"]), move(data["final_scale"])
        self.r1_in = move(data["r1"].T.contiguous())                            # y = x @ R1 as rows of R1^T
        self.r1_out = move(data["r1"])                                          # y = x @ R1^T
        self.inv_freq = 1.0 / (c["theta"] ** (torch.arange(0, 128, 2, device=self.device).float() / 128))
        self._cache()
        self.passes, self.pool = {}, None

    def _cache(self):
        z = lambda *shape, dtype: torch.zeros(shape, dtype=dtype, device=self.device)
        B, KH, T = self.B, self.KH, self.T
        self.kv = [{"kc": z(B, KH, T, 64, dtype=torch.uint8), "ks": z(B, KH, T // 32, 256, dtype=torch.float16),
                    "vc": z(B, KH, T, 64, dtype=torch.uint8), "vs": z(B, KH, T, 2, dtype=torch.float16),
                    "kr": z(B, KH, 128, 128, dtype=torch.float32), "vr": z(B, KH, 128, 128, dtype=torch.float32)} for _ in range(self.LN)]

    def bytes(self) -> dict:
        count = lambda t: sum(map(count, t.values() if isinstance(t, dict) else t)) if isinstance(t, (dict, list)) else t.numel() * t.element_size()
        packed = ("qkv", "o", "gu", "down")
        return {"w4_codes": sum(count(l[k][0]) for l in self.layers for k in packed),
                "w4_scales_zeros": sum(count(l[k][1:]) for l in self.layers for k in packed),
                "rotation_factors_fp32": sum(count(v) for l in self.layers for k, v in l.items() if k not in packed) + count([self.had, self.r1_in, self.r1_out]),
                "embedding_and_head_bf16": count(self.embed), "kv_store_allocated": count(self.kv),
                "kv4_bytes_per_token": 36 * self.KH * (64 + 256 * 2 / 32 + 64 + 4)}

    # one decoder pass over ROWS = B * N positions -----------------------------------
    def _buffers(self, N: int) -> dict:
        R, z = self.B * N, lambda *s, dtype=torch.float32: torch.zeros(s, dtype=dtype, device=self.device)
        G = self.DI // 128
        assert G % 19 == 0 and G // 19 == 4
        b = {"inp": z(2 * R + self.B, dtype=torch.int64), "h": z(R, self.D), "h2": z(R, self.D), "y": z(R, self.YD), "gu": z(R, 2 * self.DI),
             "x": z(R, self.DI), "u": z(R, 19, 80), "q": z(R, self.QH, 128), "fin": z(R, self.D), "unrot": z(R, self.D), "logits": z(R, self.V),
             "m": z(self.B, self.KH, N * self.F, CH), "sw": z(self.B, self.KH, N * self.F, CH), "acc": z(self.B, self.KH, N * self.F, CH, 128),
             "out": z(R, dtype=torch.int64)}
        for name, groups in (("in", self.D // 128), ("att", self.QH), ("down", G)):
            b[name] = [z(R, groups, 128), z(R, groups), z(R, groups), z(R, groups)]
        return b

    def _project(self, w, a, residual, out, O, G, R):
        BO = 32
        K.project_kernel[(O // BO,)](w[0], w[1], w[2], a[0], a[1], a[2], a[3], out if residual is None else residual, out,
                                     O=O, G=G, ROWS=R, BO=BO, RESIDUAL=residual is not None, num_warps=4)

    def _dense(self, m, x, out, O, I, R):
        BO = 64 if O % 64 == 0 else 32
        K.dense_kernel[(O // BO,)](m, x, out, out, O=O, I=I, ROWS=R, BO=BO, BI=128, RESIDUAL=False, num_warps=4)

    def _attention(self, kv, b, c, N):
        """Shared read of the packed history for the N rows of a sequence."""
        K.attention_kernel[((self.T + 511) // 512, self.KH, self.B)](
            b["q"], kv["kc"], kv["ks"], kv["vc"], kv["vs"], kv["kr"], kv["vr"], c, b["m"], b["sw"], b["acc"], N=N, F=self.F,
            QH=self.QH, KH=self.KH, T=self.T, PC=PC, CH=CH, SCALE=128 ** -0.5, num_warps=8 if N > 4 else 4, num_stages=1 if N > 4 else 2)

    def _pass(self, b: dict, N: int):
        R, B, KH, QH, D = self.B * N, self.B, self.KH, self.QH, self.D
        tok, u, c64 = b["inp"][:R], b["inp"][R:2 * R].view(torch.float64), b["inp"][2 * R:]
        c = c64.to(torch.int32)
        pos = (c64[:, None] + torch.arange(N, device=self.device)).reshape(-1, 1).float() * self.inv_freq
        cos, sin = pos.cos(), pos.sin()
        self._dense(self.r1_in, self.embed[tok].float(), b["h"], D, D, R)
        G, GI = D // 128, self.DI // 128
        for layer, kv in zip(self.layers, self.kv):
            K.norm_quant_kernel[(R,)](b["h"], *b["in"], G=G, NORM=True, num_warps=4)
            self._project(layer["qkv"], b["in"], None, b["y"], self.YD, G, R)
            K.qk_kernel[(R, QH + KH)](b["y"], layer["qk_norm"], cos, sin, c, b["q"], kv["kr"], N=N, QH=QH, KH=KH, YD=self.YD, num_warps=1)
            K.v_kernel[(R, KH)](b["y"], layer["r2"], c, kv["vr"], kv["vc"], kv["vs"], N=N, KH=KH, YD=self.YD, YO=(QH + KH) * 128, T=self.T, num_warps=4)
            K.k_page_kernel[(B, KH)](c, kv["kr"], kv["kc"], kv["ks"], N=N, KH=KH, T=self.T, num_warps=4)
            self._attention(kv, b, c, N)
            K.merge_kernel[(R, QH)](b["m"], b["sw"], b["acc"], c, *b["att"], N=N, F=self.F, QH=QH, KH=KH, PC=PC, CH=CH, num_warps=4)
            self._project(layer["o"], b["att"], b["h"], b["h2"], D, QH, R)
            K.norm_quant_kernel[(R,)](b["h2"], *b["in"], G=G, NORM=True, num_warps=4)
            self._project(layer["gu"], b["in"], None, b["gu"], 2 * self.DI, G, R)
            K.gate_kernel[(R, 19)](b["gu"], layer["w1"], layer["w2"], b["x"], b["u"], G=GI, SPLIT=4, num_warps=4)
            K.r4_quant_kernel[(R, GI)](b["x"], b["u"], layer["src"], layer["sign"], self.had, layer["y1"], layer["y2"], *b["down"], G=GI, P=19, num_warps=4)
            self._project(layer["down"], b["down"], b["h2"], b["h"], D, GI, R)
        K.norm_kernel[(R,)](b["h"], b["fin"], D=D, num_warps=4)
        self._dense(self.r1_out, b["fin"], b["unrot"], D, D, R)
        self._dense(self.embed, b["unrot"].mul_(self.final_scale), b["logits"], self.V, D, R)
        b["out"].copy_(self._sample(b["logits"], u))

    def _sample(self, logits, u):
        """rq_common._sample for a top-k rule: the same nucleus and inverse CDF on the k largest logits."""
        s = self.sampling
        value, index = torch.topk(logits / s["temperature"], s["top_k"], dim=-1)
        p = torch.softmax(value.double(), -1)
        p = p.masked_fill(p.cumsum(-1) - p >= s["top_p"], 0.0)
        cdf = p.cumsum(-1)
        cdf = cdf / cdf[:, -1:]
        pick = (cdf < u[:, None]).sum(-1, keepdim=True).clamp_(max=s["top_k"] - 1)
        return index.gather(1, pick).squeeze(1)

    @torch.inference_mode()
    def prepare(self, N: int):
        if N in self.passes:
            return self.passes[N]
        b, g = self._buffers(N), None
        b["host"] = torch.zeros(2 * self.B * N + self.B, dtype=torch.int64).pin_memory()
        for _ in range(2):
            self._pass(b, N)                                                    # compiles the kernels
        if self.use_graph:
            torch.cuda.synchronize()
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g, pool=self.pool):
                self._pass(b, N)
            self.pool = self.pool or g.pool()
        self.passes[N] = (b, g)
        return self.passes[N]

    @torch.inference_mode()
    def run(self, N: int, tokens: list[int], u: list[float], committed: list[int]) -> torch.Tensor:
        """One pass. tokens and u: B * N entries, sequence by sequence. Returns the device tensor of sampled tokens."""
        b, g = self.prepare(N)
        R, host = self.B * N, b["host"]
        host[:R] = torch.tensor(tokens)
        host[R:2 * R].view(torch.float64)[:] = torch.tensor(u, dtype=torch.float64)
        host[2 * R:] = torch.tensor(committed)
        b["inp"].copy_(host)                                                    # waits: the host buffer is reused
        g.replay() if g is not None else self._pass(b, N)
        return b["out"]

    def prefill(self, prompt: list[int], u0: float) -> int:
        """Prompt of a single sequence, in passes of 16, 4 and 1 rows (every row sees its own history form, as in the reference)."""
        assert self.B == 1
        c = 0
        while c < len(prompt):
            N = next(n for n in (16, 4, 1) if n <= len(prompt) - c)
            out = self.run(N, prompt[c:c + N], [u0] * N, [c])
            c += N
        return int(out[-1])

    def generate(self, prompt: list[int], seed_key, *, draft: bool, stop: set[int], max_new_tokens: int = 32768, longest: int = 12):
        """Batch 1. Returns (tokens, statistics). The first token comes from the prompt pass."""
        limit = min(max_new_tokens, self.T - len(prompt) - 4)
        rng = np.random.default_rng(list(seed_key))
        u = rng.random(max_new_tokens + 4).tolist()
        self.prepare(1), self.prepare(4), self.prepare(16)
        torch.cuda.synchronize()
        start = time.perf_counter()
        x = [self.prefill(prompt, u[0])]
        first = time.perf_counter() - start
        last, singles, checks, extra, P = {}, 0, 0, 0, len(prompt)
        while x[-1] not in stop and len(x) < limit:
            i, j = len(x), None
            if draft:
                z = i - 7                                                      # start positions up to i - 7 are eligible
                for t in range(max(z - (3 if i > 1 else 0), 0), z + 1):
                    for h in range(4, min(t, longest) + 1):
                        last[tuple(x[t - h:t])] = t
                for h in range(min(i, longest), 3, -1):
                    j = last.get(tuple(x[i - h:i]))
                    if j is not None:
                        break
            if j is None:
                x.append(int(self.run(1, x[-1:], [u[i]], [P + i - 1])[0]))
                singles += 1
                continue
            d = x[j:j + 3]
            got = self.run(4, [x[-1], *d], u[i:i + 4], [P + i - 1]).tolist()
            take = 0
            while take < 3 and got[take] == d[take] and got[take] not in stop and i + take + 1 < limit:
                take += 1
            x.extend(got[:take + 1])
            checks += 1
            extra += take
        torch.cuda.synchronize()
        return x, {"seconds": time.perf_counter() - start, "first_token_seconds": first, "single": singles, "verified": checks, "extra": extra,
                   "hit_max_new_tokens": x[-1] not in stop}


if __name__ == "__main__":
    if sys.argv[1:] == ["export"]:
        export()
        h = hashlib.sha256()
        with open(PACKED, "rb") as f:
            for block in iter(lambda: f.read(1 << 24), b""):
                h.update(block)
        (EXP / "runs/fast_reasoning").mkdir(parents=True, exist_ok=True)
        (EXP / "runs/fast_reasoning/packed.json").write_text(json.dumps(
            {"file": "models/packed/m2_c0.pt", "bytes": PACKED.stat().st_size, "sha256": h.hexdigest(),
             "weights": "every C0 weight equals scale * (code - zero) bit for bit", **torch.load(PACKED, map_location="cpu", weights_only=True, mmap=True)["info"]}, indent=1) + "\n")
