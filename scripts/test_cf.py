"""CPU: cf_core against the kit's float64 reference (statistics, section-3 rotation realized by offsets, the orbit), and the
whole-trajectory gradient by segment against finite differences on a tiny Qwen3."""
import sys
from pathlib import Path
import numpy as np, torch
H = Path(__file__).resolve().parent; sys.path[:0] = [str(H), str(H.parent / "docs/2026-12-28/kit")]
import reflected_int4 as kit, cf_core as cf, dar_fwd as fwd
rng = np.random.default_rng(5); d, m = 1280, 10
U0 = np.linalg.qr(rng.normal(size=(d, m)))[0]; R = kit.completion(U0); F = torch.tensor(R.T)
X, Gr = rng.normal(size=(24, d)) * np.exp(rng.normal(size=(24, 1))), rng.normal(size=(24, d))
u, g = torch.tensor(X), torch.tensor(Gr)
gridk = kit.group_grid(X @ R.T); mine = cf.grid(cf.group(u @ F))
assert np.array_equal(gridk[0], mine["k"].numpy().astype(np.uint8))
S, K = cf.statistics(u, g, F, [(0, 1), (1, 7), (7, 24)]); s = dict(zip(cf.SCALARS, S.sum(0).tolist())); K2 = K.sum(0).numpy()
for t, v in ((1, s["dc"] + s["z"] - s["r"]), (0, s["dc"] + s["az"] - s["r"]), (-1, s["dc"] + 2 * s["az"] - s["z"] - s["r"])):
    e = kit.reconstruct(gridk, t)[0] @ R - X
    assert np.allclose(cf.decode(mine, t).reshape(u.shape).numpy(), kit.reconstruct(gridk, t)[0]) and np.isclose((e * Gr).sum(), v) and np.isclose((e * e).sum(), s[{1: "e2_t1", 0: "e2_t0", -1: "e2_tm1"}[t]])
assert np.isclose(np.trace(K2[:m, :m]), s["dc"]) and np.isclose(np.trace(K2[m:, m:]), s["z"] - s["az"])
error = lambda M: cf.orbit(mine, torch.tensor(M))[0].reshape(u.shape).numpy() @ R - X      # noqa: E731
I2 = np.eye(2 * m); base = error(I2)
assert np.allclose(base, kit.reconstruct(gridk, 1)[0] @ R - X) and np.allclose(error(np.diag(np.r_[np.ones(m), -np.ones(m)])), kit.reconstruct(gridk, -1)[0] @ R - X)
# section 3: the kit turns R1; the same error with R1 unchanged and M = diag(O^T, I)
Uc = (F @ torch.tensor(np.repeat(np.eye(m), 128, 0) / 128 ** .5)).numpy()
Rn = kit.refine_mean_basis(R, Uc, X, Gr)
L, _, Vt = np.linalg.svd(K2[:m, :m]); M = I2.copy(); M[:m, :m] = L @ Vt
assert np.allclose(error(M), kit.reconstruct(kit.group_grid(X @ Rn.T), 1)[0] @ Rn - X)
print("statistics, mirror and the section-3 rotation (realized by offsets, R1 unchanged) equal the kit's float64 reference")
for seed in range(3):      # any orthogonal M: the same squared error on every token; first-order change = <M - I, K2>
    M = np.linalg.qr(np.random.default_rng(seed).normal(size=(2 * m, 2 * m)))[0]
    q, bad = cf.orbit(mine, torch.tensor(M)); e = error(M)
    assert bad == 0 and np.allclose((e * e).sum(1), (base * base).sum(1), rtol=1e-10) and np.isclose(((e - base) * Gr).sum(), ((M - I2) * K2).sum())
whole = cf.statistics_chunked(u, g, F, [(0, 1), (1, 7), (7, 24)], 5); assert torch.allclose(whole[0], S) and torch.allclose(whole[1], K)
print("orbit: equal squared error per token, first-order change <M - I, K2>")
from transformers import Qwen3Config, Qwen3ForCausalLM
torch.manual_seed(0)
c = Qwen3Config(vocab_size=101, hidden_size=256, intermediate_size=96, num_hidden_layers=3, num_attention_heads=4, num_key_value_heads=2, head_dim=16)
model = Qwen3ForCausalLM(c).double().eval(); model.requires_grad_(False)
net = fwd.Net(model, torch.float64); ids = torch.randint(0, 101, (70,)); score = cf.Score(net, {"temperature": .6, "top_k": 20, "top_p": .95}, chunk=13)
net.inv_freq = net.inv_freq.double()
h, *_ = score.forward(ids); assert torch.allclose(net.logits(h)[0], model(ids[None]).logits[0], atol=1e-5)
got = {}; total, keeps, outside = score.gradients(ids, 20, lambda j, l, e, u, g: got.__setitem__((l, e), (u.clone(), g.clone())))
import rq_common as rq
step = 3; logits = net.logits(h)[0, 19 + step].float(); draws = rq._sample(logits.repeat(20000, 1), torch.linspace(0, .99999, 20000).double(), .6, .95, 20)
keep = cf.support(logits[None], logits.argmax()[None, None], .6, 20, .95)[0][0]
assert set(draws.tolist()) == set(keep.nonzero()[:, 0].tolist()); p = torch.softmax((logits / .6).masked_fill(~keep, -torch.inf), 0)
assert float((torch.bincount(draws, minlength=101) / 20000 - p).abs().max()) < 1e-3
gen = torch.Generator().manual_seed(1); D = {k: torch.cat([torch.randn(v[0].shape, generator=gen, dtype=torch.float64), torch.zeros(1, 256, dtype=torch.float64)]) for k, v in got.items()}      # the last position predicts nothing
class Move(fwd.Taps):
    def __init__(self, e): self.e = e
    def site(self, l, n, u): return u + self.e * D[l, n]
fd = (score.value(ids, 20, Move(1e-3), keeps) - score.value(ids, 20, Move(-1e-3), keeps)) / 2e-3
an = sum(float((g * D[k][:-1]).sum()) for k, (_, g) in got.items()); print("directional derivative", an, "central difference", fd)
assert abs(fd - an) < 1e-2 * abs(an) + 1e-2
# segments: tokens 1..7, 8..20, 21..50 of the 50 generated ones; each is the gradient of its own tokens' score, and they add up
parts = {}
def visit(j, l, e, u, g): parts[j, l, e] = g.clone()
score.gradients(ids, 20, visit, budgets=[7, 20, 1000])
assert {j for j, *_ in parts} == {0, 1, 2}
for k, (_, gw) in got.items():
    total_g = torch.zeros_like(gw)
    for j in range(3):
        gj = parts[(j, *k)]; total_g[:gj.shape[0]] += gj
    assert torch.allclose(total_g, gw, atol=1e-10)
assert parts[0, 0, "qkv"].shape[0] == 20 + 7 - 1 and float(parts[0, 2, "gateup"][26:].abs().sum() if parts[0, 2, "gateup"].shape[0] > 26 else 0) == 0
x = score.net.logits(h)[0].double() / .6
def seg_value(taps, lo, hi):      # score of the generated tokens lo + 1 .. hi
    hh, *_ = score.forward(ids, taps); val = 0.
    for r_ in range(19 + lo, 19 + hi):
        lg = (net.logits(hh[0, r_:r_ + 1]).double() / .6); kp = torch.zeros(101, dtype=torch.bool); kk = keeps[(r_ - 19) // 13]; kp[kk[kk[:, 0] == (r_ - 19) % 13][:, 1]] = True
        lg = lg[0].masked_fill(~kp, -torch.inf); val += float(lg[ids[r_ + 1]] - torch.logsumexp(lg, 0))
    return val
fd1 = (seg_value(Move(1e-3), 7, 20) - seg_value(Move(-1e-3), 7, 20)) / 2e-3
an1 = sum(float((parts[(1, *k)] * D[k][:parts[(1, *k)].shape[0]]).sum()) for k in got)
print("segment 2: derivative", an1, "central difference", fd1); assert abs(fd1 - an1) < 1e-2 * abs(an1) + 1e-2
print("passed")
