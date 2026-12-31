"""Unquantized Qwen3-4B-Thinking-2507 on the loop, sampler, draft rule and graph mode of fr_engine.Engine.

BF16 weights and history, fp32 arithmetic between them, and the same shared history read for several rows. This is the
baseline an advantage of the packed model has to beat."""
import torch

import fr_engine as E
import fr_kernels as K
import rq_common as rq


class BF16(E.Engine):
    def __init__(self, batch: int = 1, tokens: int = 33792, sampling=None, graph: bool = True, device="cuda"):
        from transformers import AutoConfig
        assert tokens % 512 == 0 and tokens // 512 <= E.CH
        self.device, self.B, self.T, self.use_graph = torch.device(device), batch, tokens, graph
        self.sampling = sampling or rq.MODELS["m2"]["sampling"]
        c, get = AutoConfig.from_pretrained(rq.snapshot_path(rq.MODELS["m2"]["id"])), E.hf_tensors("m2")
        self.D, self.DI, self.QH, self.KH, self.V, self.LN = (c.hidden_size, c.intermediate_size, c.num_attention_heads,
                                                             c.num_key_value_heads, c.vocab_size, c.num_hidden_layers)
        self.F, self.YD = self.QH // self.KH, (self.QH + 2 * self.KH) * 128
        put = lambda *names: torch.cat([get(n).to(self.device) for n in names])
        self.layers = []
        for i in range(self.LN):
            a, m = f"model.layers.{i}.self_attn.", f"model.layers.{i}.mlp."
            self.layers.append({"qkv": put(a + "q_proj.weight", a + "k_proj.weight", a + "v_proj.weight"), "o": put(a + "o_proj.weight"),
                                "gu": put(m + "gate_proj.weight", m + "up_proj.weight"), "down": put(m + "down_proj.weight"),
                                "qk_norm": torch.stack([put(a + f"{x}_norm.weight").float() for x in "qk"]),
                                "n1": put(f"model.layers.{i}.input_layernorm.weight").float(), "n2": put(f"model.layers.{i}.post_attention_layernorm.weight").float()})
        self.embed, self.final = put("model.embed_tokens.weight"), put("model.norm.weight").float()
        self.inv_freq = 1.0 / (c.rope_parameters["rope_theta"] ** (torch.arange(0, 128, 2, device=self.device).float() / 128))
        self._cache()
        self.passes, self.pool = {}, None

    def _cache(self):
        self.kv = [{k: torch.zeros(self.B, self.KH, self.T, 128, dtype=torch.bfloat16, device=self.device) for k in ("k", "v")} for _ in range(self.LN)]

    def bytes(self) -> dict:
        count = lambda t: sum(map(count, t.values() if isinstance(t, dict) else t)) if isinstance(t, (dict, list)) else t.numel() * t.element_size()
        return {"layers_bf16": count(self.layers), "embedding_and_head_bf16": count(self.embed), "kv_store_allocated": count(self.kv),
                "kv16_bytes_per_token": 36 * self.KH * 512}

    def _buffers(self, N: int) -> dict:
        R, z = self.B * N, lambda *s, dtype=torch.float32: torch.zeros(s, dtype=dtype, device=self.device)
        return {"inp": z(2 * R + self.B, dtype=torch.int64), "h": z(R, self.D), "h2": z(R, self.D), "n": z(R, self.D), "y": z(R, self.YD),
                "gu": z(R, 2 * self.DI), "x": z(R, self.DI), "q": z(R, self.QH, 128), "att": z(R, self.QH, 128), "logits": z(R, self.V),
                "m": z(self.B, self.KH, N * self.F, E.CH), "sw": z(self.B, self.KH, N * self.F, E.CH), "acc": z(self.B, self.KH, N * self.F, E.CH, 128),
                "out": z(R, dtype=torch.int64)}

    def _dense(self, m, x, out, O, I, R, residual=None):
        BO = 64 if O % 64 == 0 else 32
        K.dense_kernel[(O // BO,)](m, x, out if residual is None else residual, out, O=O, I=I, ROWS=R, BO=BO, BI=128,
                                   RESIDUAL=residual is not None, num_warps=4)

    def _pass(self, b: dict, N: int):
        R, B, KH, QH, D, DI = self.B * N, self.B, self.KH, self.QH, self.D, self.DI
        tok, u, c64 = b["inp"][:R], b["inp"][R:2 * R].view(torch.float64), b["inp"][2 * R:]
        c = c64.to(torch.int32)
        pos = (c64[:, None] + torch.arange(N, device=self.device)).reshape(-1, 1).float() * self.inv_freq
        cos, sin = pos.cos(), pos.sin()
        b["h"].copy_(self.embed[tok])
        for layer, kv in zip(self.layers, self.kv):
            K.norm_weight_kernel[(R,)](b["h"], layer["n1"], b["n"], D=D, num_warps=4)
            self._dense(layer["qkv"], b["n"], b["y"], self.YD, D, R)
            K.qkv16_kernel[(R, QH + 2 * KH)](b["y"], layer["qk_norm"], cos, sin, c, b["q"], kv["k"], kv["v"], N=N, QH=QH, KH=KH, YD=self.YD, T=self.T, num_warps=1)
            K.attention16_kernel[((self.T + 511) // 512, KH, B)](b["q"], kv["k"], kv["v"], c, b["m"], b["sw"], b["acc"], N=N, F=self.F, QH=QH, KH=KH,
                                                                T=self.T, PC=E.PC, CH=E.CH, SCALE=128 ** -0.5, num_warps=8 if N > 4 else 4, num_stages=1 if N > 4 else 2)
            K.merge16_kernel[(R, QH)](b["m"], b["sw"], b["acc"], c, b["att"], N=N, F=self.F, QH=QH, KH=KH, PC=E.PC, CH=E.CH, num_warps=4)
            self._dense(layer["o"], b["att"], b["h2"], D, QH * 128, R, b["h"])
            K.norm_weight_kernel[(R,)](b["h2"], layer["n2"], b["n"], D=D, num_warps=4)
            self._dense(layer["gu"], b["n"], b["gu"], 2 * DI, D, R)
            K.act_kernel[(R, DI // 256)](b["gu"], b["x"], D=DI, num_warps=4)
            self._dense(layer["down"], b["x"], b["h"], D, DI, R, b["h2"])
        K.norm_weight_kernel[(R,)](b["h"], self.final, b["n"], D=D, num_warps=4)
        self._dense(self.embed, b["n"], b["logits"], self.V, D, R)
        b["out"].copy_(self._sample(b["logits"], u))
