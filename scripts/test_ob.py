"""CPU checks of ob_core on rq_common's own loop with a small random network (docs/2026-12-30, section 5, step 1)."""
import sys, types
from pathlib import Path
import numpy as np, torch, torch.nn as nn
HERE = Path(__file__).resolve().parent; sys.path[:0] = [str(HERE), str(HERE.parent / "docs/2026-12-30/kit")]
import rq_common as rq, ob_core as ob, bitcode as kit
torch.manual_seed(3); torch.set_num_threads(2)
V, D = 200, 256


def quantizer(x, g):
    y = x.float().reshape(*x.shape[:-1], -1, g); lo, hi = y.amin(-1, keepdim=True), y.amax(-1, keepdim=True); s = (hi - lo) / 15
    k = torch.round((y - lo) / s).clamp(0, 15)
    return (k * s + lo).reshape_as(x), s.squeeze(-1), lo.squeeze(-1), k.to(torch.uint8)


base = types.SimpleNamespace(dynamic_asym_int4=quantizer)


class MLP(nn.Module):
    def __init__(self):
        super().__init__()
        self.gate_proj, self.up_proj, self.down_proj = nn.Linear(D, D), nn.Linear(D, D), nn.Linear(D, D)
        for m in (self.gate_proj, self.up_proj, self.down_proj): m.register_forward_pre_hook(lambda _m, a: (base.dynamic_asym_int4(a[0], 128)[0],))
    def forward(self, x): return self.down_proj(torch.tanh(self.gate_proj(x)) * self.up_proj(x))


class Net(nn.Module):
    def __init__(self):
        super().__init__()
        self.embed_tokens = nn.Embedding(V, D); self.pos = nn.Embedding(3000, D)
        self.layers = nn.ModuleList([nn.Module() for _ in range(2)])
        for l in self.layers: l.mlp = MLP()
    def forward(self, input_ids, attention_mask, position_ids, past_key_values, use_cache):
        h = self.embed_tokens(input_ids) + self.pos(position_ids)
        for l in self.layers: h = h + l.mlp(h)
        return types.SimpleNamespace(last_hidden_state=h, past_key_values=past_key_values)


rq._new_cache = lambda: types.SimpleNamespace(batch_select_indices=lambda i: None)
model = types.SimpleNamespace(model=Net(), lm_head=nn.Linear(D, V)); tok = types.SimpleNamespace(pad_token_id=0)
with torch.no_grad(): model.lm_head.weight.mul_(.25)
prompts = [[1 + i, 2, 5 + i][: 2 + i % 2] for i in range(16)]


def run(rec=None):
    out, recs = {}, {}
    def done(row, seq, hit):
        out[row] = (list(seq), hit)
        if rec: recs[row] = model.rq_row_record(row)["ob"]
    rq.generate_batch(model, tok, prompts, [(5, i) for i in range(len(prompts))], max_new_tokens=900, temperature=.6, top_p=.95, top_k=0, stop={0}, on_done=done)
    return out, recs


calls = [0]; h = model.model.embed_tokens.register_forward_pre_hook(lambda *_: calls.__setitem__(0, calls[0] + 1))
plain, _ = run(); n_plain = calls[0]
ob.PMAX = .0105      # the toy network is nearly flat over 200 tokens: this spreads the stopping times
rec = ob.Recorder(rq, model, base, keep_codes=True, layer=1).install()
calls[0] = 0; seen, recs = run(rec); n_rec = calls[0]
assert seen == plain and n_rec == n_plain == rec.calls, "recording changes the tokens or the number of forward calls"
lengths = sorted(len(v[0]) for v in plain.values()); assert len(set(lengths)) > 2 and lengths[0] < 900, lengths
# the stream against the kit, from the logged codes of each row
fired = 0
for row, r in recs.items():
    if r is None: continue
    fired += 1
    codes = {t: k[list(rows).index(row)] for t, rows, k in rec.log if row in rows}
    hist, L = np.zeros((16, 16), np.int64), {}
    for t in range(1, r["t"] + 1): L[t] = kit.kt_length(hist, codes[t - 1], codes[t])
    assert abs(L[r["t"]] - r["L"]) < 1e-12 and abs(np.median([L[t] for t in range(r["t"] - 32, r["t"])]) - r["L_median"]) < 1e-12
    assert r["c_int4"] == int(r["L"] > r["L_median"]) and plain[row][0][r["t"]] == r["token"]
assert fired >= 4 and len({r["t"] for r in recs.values() if r}) > 3, fired
rec.close()
assert run()[0] == plain
# the coded step: exact law of both branches through the sampler's own draw, and of the kit
rng = np.random.default_rng(1); C = kit.book(); worst = 0
for trial in range(200):
    lg = torch.tensor(rng.normal(size=(1, 30)) * rng.uniform(.3, 2), dtype=torch.float32)
    sp, si, cdf = ob.nucleus(lg, .6, .95, 0); p = (sp / sp.sum())[0]
    code = C[rng.integers(len(C))]; ctx = int(rng.integers(2)); word = torch.tensor(code).view(2, 8)[[ctx]]
    A = kit.atoms(p.numpy()); laws = []
    for s in (-1, 1):
        cuts = np.unique(np.r_[0, 1, np.arange(9) / 8, cdf[0].numpy()].clip(0, 1)); law = np.zeros(30)
        u4 = np.unique(np.concatenate([[(k + 8 * (c - j / 8)) / 4 for c in cuts if j / 8 <= c <= (j + 1) / 8] for k, j in enumerate(np.flatnonzero(word[0].numpy() == s))]))
        mid, width = (u4[1:] + u4[:-1]) / 2, np.diff(u4)
        v = ob.coded_uniform(torch.tensor(mid), word.expand(len(mid), 8), s)
        _tok, pick = ob.draw(cdf.expand(len(mid), -1), si.expand(len(mid), -1), v)
        np.add.at(law, pick[:, 0].numpy(), width); laws.append(law)
        worst = max(worst, abs(law - kit.sample_law(A, ctx, code, s)).max(), abs(law.sum() - 1))
    worst = max(worst, abs((laws[0] + laws[1]) / 2 - p.numpy()).max())
assert worst < 1e-12, worst
# arms on the loop: identical until the coded step, one changed number
rec = ob.Recorder(rq, model, base, arm={"context": "int4", "code": C[7].tolist(), "branch": 1}, layer=1).install(); arm, r2 = run(rec); rec.close()
for row, r in recs.items():
    n = r["t"] if r else None
    assert arm[row][0][:n] == plain[row][0][:n]
    if r: assert r2[row]["t"] == r["t"] and C[7][8 * r["c_int4"] + int(r2[row]["u"] * 8)] == 1
print(f"passed: {fired}/{len(prompts)} rows coded, lengths {lengths}, calls {n_rec}, largest law error {worst:.1e}")
