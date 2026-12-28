"""Closed-form INT4 study (docs/2026-12-28): decoder family, whole-trajectory score gradient, per-site statistics.

Column convention of the note: R maps the model's vector to the quantizer. dar_zero.Setup.matrix gives F with
rotated = x @ F, so F = R^T and U = R^T D = F D.

Decoder family of a group y (128 values) with code k and decoded q (any grid): r = y - mean y, z = q - mean q,
a = <r, z> / <z, z>;  q_t = mean q + (a + t (1 - a)) z.  t = 1 the original decoder, 0 least squares, -1 the mirror."""
from __future__ import annotations
import torch
import torch.nn.functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel
import dar_fwd as fwd

G = 128
CLASSES = ("position0", "prompt", "generated")
SCALARS = ("dc", "z", "az", "r", "runtime", "g2", "gu2", "x2", "r2", "e2_t1", "e2_t0", "e2_tm1", "c2", "ev_t1", "ev_t0", "ev_tm1", "gain", "groups")
# dc: sum c.(U^T g); z, az, r: sums over groups of <Rg, z>, a <Rg, z>, <Rg, r>. First-order change of log P by
#   t = 1: dc + z - r    t = 0: dc + az - r    t = -1: dc + 2 az - z - r    constant gain h: dc + h z - r
# runtime: <g, error of the deployed fp16 quantizer>. gain: sum of 2a - 1 over groups.


def grid(y: torch.Tensor, meta16: bool = False):
    """Codes, scale, offset, centred decoded values, group means and least-squares gain. y [..., m, G]."""
    lo, hi = y.amin(-1, keepdim=True), y.amax(-1, keepdim=True)
    s = (hi - lo) / 15
    s = torch.where(s > 0, s, torch.ones_like(s))
    if meta16:      # the deployed quantizer (nar.experiment.dynamic_asym_int4)
        s = s.to(torch.float16); s = torch.where(s > 0, s, torch.ones_like(s)).to(y.dtype); lo = lo.to(torch.float16).to(y.dtype)
    k = torch.round((y - lo) / s).clamp_(0, 15)
    kbar = k.mean(-1, keepdim=True)
    z = s * (k - kbar)
    ybar = y.mean(-1, keepdim=True)
    z2 = z.square().sum(-1, keepdim=True)
    a = torch.where(z2 > 0, ((y - ybar) * z).sum(-1, keepdim=True) / torch.where(z2 > 0, z2, torch.ones_like(z2)), torch.ones_like(z2))
    return {"k": k, "s": s, "lo": lo, "kbar": kbar, "z": z, "qbar": lo + s * kbar, "ybar": ybar, "a": a}


def decode(g: dict, t: float | None = None, gain: float | None = None, meta16: bool = False) -> torch.Tensor:
    """q_t from the same codes with the updated scale and offset; `gain`: one constant instead of a + t (1 - a)."""
    gamma = torch.full_like(g["a"], gain) if gain is not None else (g["a"] + t * (1 - g["a"]) if t != 1 else torch.ones_like(g["a"]))
    s, lo = gamma * g["s"], g["lo"] + (1 - gamma) * g["s"] * g["kbar"]
    if meta16:
        s, lo = s.to(torch.float16).to(g["s"].dtype), lo.to(torch.float16).to(g["s"].dtype)
    return lo + s * g["k"]


def group(x):
    return x.reshape(*x.shape[:-1], -1, G)


def statistics(u, g, matrix, bounds):
    """u, g [T, d]: site input and d log P / d (additive perturbation). Per position class: SCALARS and K = sum c (U^T g)^T."""
    y, gr = group(u @ matrix), group(g @ matrix)
    q = grid(y)
    z, a, r = q["z"], q["a"], y - q["ybar"]
    c = (q["qbar"] - q["ybar"]).squeeze(-1) * G ** .5            # D^T (q - y), the same for every t
    gu = gr.sum(-1) / G ** .5                                   # U^T g
    gz, zz, rz, rr = (gr * z).sum(-1), z.square().sum(-1), (r * z).sum(-1), r.square().sum(-1)
    a = a.squeeze(-1)
    runtime = grid(y, meta16=True)
    e16 = decode(runtime, 1, meta16=True) - y
    def sse(h):
        return c.square() + h * h * zz - 2 * h * rz + rr
    def along(h):      # <q_h - y, r>
        return h * rz - rr
    per = {"dc": c * gu, "z": gz, "az": a * gz, "r": (gr * r).sum(-1), "runtime": (gr * e16).sum(-1), "g2": gr.square().sum(-1), "gu2": gu.square(), "x2": y.square().sum(-1),
           "r2": rr, "e2_t1": sse(1.), "e2_t0": sse(a), "e2_tm1": sse(2 * a - 1), "c2": c.square(), "ev_t1": along(1.), "ev_t0": along(a), "ev_tm1": along(2 * a - 1),
           "gain": 2 * a - 1, "groups": torch.ones_like(a)}
    per = torch.stack([per[k].double().sum(-1) for k in SCALARS], -1)      # [T, S]
    parts = [slice(lo, hi) for lo, hi in bounds]
    return torch.stack([per[p].sum(0) for p in parts]), torch.stack([c[p].double().T @ gu[p].double() for p in parts])


def attend_causal(net, q, k, v, *_):
    with sdpa_kernel([SDPBackend.EFFICIENT_ATTENTION if q.is_cuda else SDPBackend.MATH]):
        out = F.scaled_dot_product_attention(q, net.repeat(k), net.repeat(v), is_causal=True)
    return out.transpose(1, 2).reshape(q.shape[0], q.shape[2], -1)


def support(logits, token, temperature, top_k, top_p):
    """The decoding support of the sampler (rq_common._sample) at the reference model; the sampled token is always kept."""
    x = logits / temperature
    if top_k:
        x = x.masked_fill(x < torch.topk(x, top_k, dim=-1).values[:, -1:], float("-inf"))
    p = torch.softmax(x.double(), -1)
    sp, order = p.sort(-1, descending=True)
    keep_sorted = ((sp.cumsum(-1) - sp) < top_p) & (sp > 0)
    keep = torch.zeros_like(keep_sorted).scatter(-1, order, keep_sorted)
    inside = keep.gather(1, token)
    return keep.scatter(1, token, True), int((~inside).sum())


class Score:
    """log P(generated tokens | prompt) under the actual decoding distribution with the support fixed at the reference
    model, over one whole trajectory (nothing detached: K and V keep their gradient)."""
    def __init__(self, net, sampling, chunk=512):
        self.net, self.sampling, self.chunk = net, sampling, chunk

    def head(self, h, ids, prompt, keeps=None, backward=False):
        temperature, total, outside, made = self.sampling["temperature"], 0., 0, []
        grad = torch.zeros_like(h) if backward else None
        for index, start in enumerate(range(prompt - 1, ids.shape[0] - 1, self.chunk)):
            stop = min(start + self.chunk, ids.shape[0] - 1)
            token = ids[start + 1:stop + 1].unsqueeze(1)
            piece = h[0, start:stop].detach().requires_grad_(backward)
            with torch.set_grad_enabled(backward):
                logits = self.net.logits(piece).float()
                if keeps is None:
                    keep, out = support(logits.detach(), token, temperature, self.sampling["top_k"], self.sampling["top_p"])
                    outside += out
                    made.append(keep.nonzero())
                else:
                    keep = torch.zeros(logits.shape, dtype=torch.bool, device=logits.device); keep[keeps[index][:, 0], keeps[index][:, 1]] = True
                x = (logits / temperature).double().masked_fill(~keep, float("-inf"))
                value = (x.gather(1, token).squeeze(1) - torch.logsumexp(x, -1)).sum()
                if backward:
                    value.backward(); grad[0, start:stop] = piece.grad
            total += float(value.detach())
        return total, grad, (keeps if keeps is not None else made), outside

    @torch.no_grad()
    def forward(self, ids, taps=None, store=False):
        net = self.net
        cos, sin = net.rope(torch.arange(ids.shape[0], device=net.device))
        h, kept = net.embed(ids).unsqueeze(0), []
        for layer in range(len(net.layers)):
            if store: kept.append(h)
            h = self.block(layer, h, cos, sin, taps or fwd.Taps())
        return h, kept, cos, sin

    def block(self, layer, h, cos, sin, taps):
        q, k, v = self.net.pre_attention(layer, h, cos, sin, taps)
        return self.net.post_attention(layer, h, attend_causal(self.net, q, k, v), taps)

    def value(self, ids, prompt, taps=None, keeps=None):
        h, *_ = self.forward(ids, taps)
        return self.head(h, ids, prompt, keeps)[0]

    def gradients(self, ids, prompt, visit):
        """visit(layer, entry, u [T, d], g [T, d]) for every site, from the last layer to the first."""
        h, kept, cos, sin = self.forward(ids, store=True)
        total, grad, keeps, outside = self.head(h, ids, prompt, backward=True)
        del h
        for layer in reversed(range(len(self.net.layers))):
            sites = {}
            class Tap(fwd.Taps):
                def site(self, _layer, entry, u):
                    u.retain_grad(); sites[entry] = u
                    return u
            x = kept.pop().requires_grad_(True)
            with torch.enable_grad():
                out = self.block(layer, x, cos, sin, Tap())
            out.backward(grad)
            grad = x.grad
            with torch.no_grad():
                for entry, u in sites.items():
                    visit(layer, entry, u.detach()[0], u.grad[0])
            del sites, out, x
        return total, keeps, outside


class Replace(fwd.Taps):
    """u -> u + eps * (R'^T Q'(R' u) - u) at both entries of every layer (eps = 1: the quantized entry itself)."""
    def __init__(self, function, eps=1., entries=fwd.ENTRIES):
        self.function, self.eps, self.entries = function, eps, entries

    def site(self, layer, entry, u):
        if entry not in self.entries: return u
        return u + self.eps * (self.function(entry, u) - u)
