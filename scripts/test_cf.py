"""CPU: cf_core against the kit's float64 reference; whole-trajectory gradient against autograd and finite differences on a tiny Qwen3."""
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
S, K = cf.statistics(u, g, F, [(0, 1), (1, 7), (7, 24)]); s = dict(zip(cf.SCALARS, S.sum(0).tolist()))
for t, v in ((1, s["dc"] + s["z"] - s["r"]), (0, s["dc"] + s["az"] - s["r"]), (-1, s["dc"] + 2 * s["az"] - s["z"] - s["r"])):
    e = kit.reconstruct(gridk, t)[0] @ R - X
    assert np.allclose(cf.decode(mine, t).reshape(u.shape).numpy(), kit.reconstruct(gridk, t)[0]) and np.isclose((e * Gr).sum(), v) and np.isclose((e * e).sum(), s[{1: "e2_t1", 0: "e2_t0", -1: "e2_tm1"}[t]])
L, _, Vt = np.linalg.svd(K.sum(0).numpy()); O = L @ Vt
Uc = (F @ torch.tensor(np.repeat(np.eye(m), 128, 0) / 128 ** .5)).numpy(); D = np.repeat(np.eye(m), 128, 0) / 128 ** .5
Rn = R + D @ (O - np.eye(m)) @ Uc.T
ref = kit.refine_mean_basis(R, Uc, X, Gr); assert np.allclose(Rn, ref) and np.allclose(Rn @ Rn.T, np.eye(d))
e = kit.reconstruct(kit.group_grid(X @ Rn.T), 1)[0] @ Rn - X
assert np.isclose((e * Gr).sum(), np.trace(O.T @ K.sum(0).numpy()) + s["z"] - s["r"])
print("statistics, solution and first-order change equal the kit's float64 reference")
from transformers import Qwen3Config, Qwen3ForCausalLM
torch.manual_seed(0)
c = Qwen3Config(vocab_size=101, hidden_size=256, intermediate_size=96, num_hidden_layers=3, num_attention_heads=4, num_key_value_heads=2, head_dim=16)
model = Qwen3ForCausalLM(c).double().eval(); model.requires_grad_(False)
net = fwd.Net(model, torch.float64); ids = torch.randint(0, 101, (70,)); score = cf.Score(net, {"temperature": .6, "top_k": 20, "top_p": .95}, chunk=13)
net.inv_freq = net.inv_freq.double()
h, *_ = score.forward(ids); assert torch.allclose(net.logits(h)[0], model(ids[None]).logits[0], atol=1e-5)
got = {}; total, keeps, outside = score.gradients(ids, 20, lambda l, e, u, g: got.__setitem__((l, e), (u.clone(), g.clone())))
# the target through the project's sampler: its distribution at one step
import rq_common as rq
step = 3; logits = net.logits(h)[0, 19 + step].float(); draws = rq._sample(logits.repeat(20000, 1), torch.linspace(0, .99999, 20000).double(), .6, .95, 20)
keep = cf.support(logits[None], logits.argmax()[None, None], .6, 20, .95)[0][0]      # the most likely token is always inside
assert set(draws.tolist()) == set(keep.nonzero()[:, 0].tolist()); p = torch.softmax((logits / .6).masked_fill(~keep, -torch.inf), 0)
assert float((torch.bincount(draws, minlength=101) / 20000 - p).abs().max()) < 1e-3
gen = torch.Generator().manual_seed(1); D = {k: torch.randn(v[0].shape, generator=gen, dtype=torch.float64) for k, v in got.items()}
class Move(fwd.Taps):
    def __init__(self, e): self.e = e
    def site(self, l, n, u): return u + self.e * D[l, n]
fd = (score.value(ids, 20, Move(1e-3), keeps) - score.value(ids, 20, Move(-1e-3), keeps)) / 2e-3
an = sum(float((g * D[k]).sum()) for k, (_, g) in got.items()); print("directional derivative", an, "central difference", fd)
assert abs(fd - an) < 1e-2 * abs(an) + 1e-2
print("passed")
