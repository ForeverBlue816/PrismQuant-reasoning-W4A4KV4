"""One-bit study (docs/2026-12-30): statistics of the native INT4 codes during ordinary sampling, and the coded step.

A recorder sits on rq_common's own generation loop. It reads (a) the integer codes that the A4 quantizer returns at the
shared gate/up input of one layer, by keeping the fourth output of the call the runtime makes anyway, and (b) the
distribution the sampler builds anyway. No forward call is added. `t` = generated tokens so far; before token t + 1 is
drawn the codes of input position t are known (t = 0: last prompt token, only the first "previous" codes).

Coded step: at the first t in [64, 1023] whose largest probability is <= 0.75 the uniform number of the sampler is moved
into the four eighths of [0, 1) that the code word gives to this branch: u -> (j + frac(4u)) / 8, j = the floor(4u)-th
of them. One uniform number per step as before; every other step is untouched."""
from __future__ import annotations
import numpy as np
import torch

LAYER, FIRST, LAST, PMAX, SPAN, BINS = 14, 64, 1023, .75, 32, 8


def median32(x):      # [B, 32], the mean of the two middle values (numpy's median)
    s = x.sort(-1).values
    return .5 * (s[:, SPAN // 2 - 1] + s[:, SPAN // 2])


def nucleus(logits, temperature, top_p, top_k):
    """rq_common._sample up to the draw: sorted probabilities (zero outside the nucleus), token ids, normalized CDF."""
    logits = logits / temperature
    if top_k and top_k > 0:
        kth = torch.topk(logits, top_k, dim=-1).values[:, -1:]
        logits = logits.masked_fill(logits < kth, float("-inf"))
    probs = torch.softmax(logits.double(), dim=-1)
    sorted_probs, sorted_index = probs.sort(dim=-1, descending=True)
    before = sorted_probs.cumsum(-1) - sorted_probs
    sorted_probs = sorted_probs.masked_fill(before >= top_p, 0.0)
    cdf = sorted_probs.cumsum(-1)
    return sorted_probs, sorted_index, cdf / cdf[:, -1:]


def draw(cdf, sorted_index, uniforms):
    pick = torch.searchsorted(cdf, uniforms.unsqueeze(1).to(cdf)).clamp_(max=cdf.shape[1] - 1)
    return sorted_index.gather(1, pick).squeeze(1), pick


def coded_uniform(u, word, branch):
    """u [n] in [0, 1); word [n, 8] of +-1 with four of each; branch +-1. Uniform on the branch's four eighths."""
    cells = (word == branch).nonzero()[:, 1].reshape(-1, 4)      # increasing j
    k = (4 * u).floor().clamp(max=3)
    return (cells.gather(1, k.long().unsqueeze(1)).squeeze(1) + (4 * u - k)) / BINS


class Recorder:
    """install(): patches nar.experiment.dynamic_asym_int4 (the call is forwarded unchanged), rq._sample, the compaction hook.
    arm: None (record only) or {"context": "int4" | "entropy" | "entropy_level" (with "threshold") | "none" | "random", "code": 16 signs, "branch": +-1}."""

    def __init__(self, rq, model, quantizer_module, arm=None, contexts=None, keep_codes=False, layer=LAYER):
        self.rq, self.model, self.base, self.arm, self.keep, self.layer = rq, model, quantizer_module, arm, keep_codes, layer
        self.contexts = contexts      # "random": function row -> 0 / 1 of the current batch
        self.armed, self.calls, self.records, self.log, self.native_ok = False, 0, {}, [], True
        self.t = None

    def install(self):
        rq, self.old_sample, self.old_quantizer, self.old_select = self.rq, self.rq._sample, self.base.dynamic_asym_int4, self.rq._select_side
        mlp = self.model.model.layers[self.layer].mlp
        self.handles = [mlp.register_forward_pre_hook(self._arm), self.model.model.embed_tokens.register_forward_pre_hook(self._count)]
        self.base.dynamic_asym_int4, rq._sample, rq._select_side = self._quantizer, self.sample, self._select
        self.model.rq_row_record = self.row_record
        return self

    def close(self):
        for h in self.handles: h.remove()
        self.base.dynamic_asym_int4, self.rq._sample, self.rq._select_side = self.old_quantizer, self.old_sample, self.old_select
        del self.model.rq_row_record

    # -- the native codes -------------------------------------------------------------------
    def _count(self, _m, _a): self.calls += 1

    def _arm(self, _m, args):
        positions = args[0].shape[1]
        self.armed = positions > 1 or (self.t is not None and self.t <= LAST and bool(self.active.any()))

    def _quantizer(self, x, group_size):
        out = self.old_quantizer(x, group_size)
        if self.armed:
            self.armed = False
            codes = out[3]
            if self.keep:      # the kept codes are the ones the layer received
                self.native_ok &= bool(torch.equal((codes.float() * out[1].float().unsqueeze(-1) + out[2].float().unsqueeze(-1)).reshape(out[0].shape).to(out[0].dtype), out[0]))
            self._codes(codes.reshape(x.shape[0], x.shape[1], -1)[:, -1].clone(), new=x.shape[1] > 1)
        return out

    def _codes(self, k, new):
        n, d = k.shape
        if new:      # the prompt pass of a new batch
            dev = k.device
            self.t, self.rows, self.records = 0, torch.arange(n, device=dev), {}
            self.active = torch.ones(n, dtype=torch.bool, device=dev)
            self.N = torch.zeros(n, 256, dtype=torch.float64, device=dev)
            self.Lb, self.Hb = (torch.zeros(n, LAST + 1, dtype=torch.float64, device=dev) for _ in range(2))
        else:
            pair = (16 * self.prev.long() + k.long())
            count = torch.zeros_like(self.N).scatter_add_(1, pair, torch.ones_like(pair, dtype=torch.float64))
            table = self.N.view(n, 16, 16)
            logp = torch.log2((table + .5) / (table.sum(-1, keepdim=True) + 8))
            self.Lb[:, self.t] = -(count.view(n, 16, 16) * logp).sum((1, 2)) / d
            self.N += count
        self.prev = k
        if self.keep: self.log.append((self.t, self.rows.cpu().numpy().copy(), k.cpu().numpy().copy()))

    def _select(self, model, index):
        self.old_select(model, index)
        if self.t is not None:
            for name in ("rows", "active", "N", "Lb", "Hb", "prev"):
                x = getattr(self, name); setattr(self, name, x[index.to(x.device)])

    # -- the sampler ------------------------------------------------------------------------
    def sample(self, logits, uniforms, temperature, top_p, top_k):
        t = self.t
        self.t = t + 1
        if t > LAST or not bool(self.active.any()):
            return self.old_sample(logits, uniforms, temperature, top_p, top_k)
        sp, si, cdf = nucleus(logits, temperature, top_p, top_k)
        q = sp / sp.sum(-1, keepdim=True)
        H = -(q * torch.log2(q.clamp_min(1e-300))).sum(-1)
        self.Hb[:, t] = H
        fire = self.active & (q[:, 0] <= PMAX) if t >= FIRST else torch.zeros_like(self.active)
        if not bool(fire.any()):
            return draw(cdf, si, uniforms)[0]
        w = fire.nonzero().squeeze(1)
        past = slice(t - SPAN, t)
        L, Lm, Hm = self.Lb[w, t], median32(self.Lb[w][:, past]), median32(self.Hb[w][:, past])
        c = {"int4": (L > Lm).long(), "entropy": (H[w] > Hm).long(), "none": torch.zeros_like(w)}
        if self.arm is not None and self.arm["context"] == "entropy_level": c["entropy_level"] = (H[w] > self.arm["threshold"]).long()
        if self.arm is not None:
            a = self.arm
            ctx = c[a["context"]] if a["context"] != "random" else torch.tensor([self.contexts(int(r)) for r in self.rows[w]], device=w.device)
            word = torch.as_tensor(a["code"], device=w.device).view(2, BINS)[ctx]
            uniforms = uniforms.clone(); uniforms[w] = coded_uniform(uniforms[w], word, a["branch"])
        tokens, pick = draw(cdf, si, uniforms)
        hi = cdf[w].gather(1, pick[w]); lo = torch.where(pick[w] > 0, cdf[w].gather(1, (pick[w] - 1).clamp_min(0)), torch.zeros_like(hi))
        edge = torch.arange(BINS + 1, device=w.device, dtype=torch.float64) / BINS
        A = (torch.minimum(hi, edge[1:]) - torch.maximum(lo, edge[:-1])).clamp_min(0)
        z = A / A.sum(-1, keepdim=True) - 1 / BINS
        ties = ((q[w, 1:] == q[w, :-1]) & (q[w, 1:] > 0) & (si[w, 1:] < si[w, :-1])).any(-1)      # equal probabilities not in id order
        for i, slot in enumerate(w.tolist()):
            self.records[int(self.rows[slot])] = {"t": t, "c_int4": int(c["int4"][i]), "c_entropy": int(c["entropy"][i]), "L": float(L[i]), "L_median": float(Lm[i]), "H": float(H[slot]),
                "H_median": float(Hm[i]), "pmax": float(q[slot, 0]), "token": int(tokens[slot]), "rank": int(pick[slot]), "p": float(hi[i] - lo[i]), "u": float(uniforms[slot]),
                "z": [float(v) for v in z[i]], "ties_out_of_order": bool(ties[i]), "support": int((q[slot] > 0).sum())}
            if self.keep: self.records[int(self.rows[slot])]["probabilities"] = q[slot][q[slot] > 0].tolist()
        self.active = self.active & ~fire
        return tokens

    def row_record(self, row):
        return {"ob": self.records.get(row)}


def random_context(seed, idx):
    """The frozen random binary context of a trajectory (control)."""
    return int(np.random.default_rng([20261230, seed, idx]).integers(2))
