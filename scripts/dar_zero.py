#!/usr/bin/env python3
"""DAR-Zero: a shared R1 from the joint (current + future) sensitivity of its two entries, in closed form
(task of 2026-12-22, section 3; configs/dar/amendment_4.json).

Model: the original floating-point model (float32) on the BF16 forced trajectories. Sites: per layer the RMSNorm
output before its weight at the q/k/v entry and at the gate/up entry (x, the vector the A4 quantizer sees after R1).
Windows: consecutive 4096 tokens of a sequence; earlier windows are a detached floating-point K/V prefix. Targets:
positions of the window that predict a generated token. Sources: the window without its last 256 positions.

Stages (one job, resumable per window):
  selftest    explicit forward against transformers; finite differences; the 'now' gradient against per-target
              derivatives of the full graph at sparse positions
  con         construction set: per window 4 probes (y ~ the model at every target, s = sum log p(y), g = ds/dx at all
              sites by one backward pass) with the full graph and 4 with the 'now' graph; w = mean_p ||g||^2 per source
  moments     M = mean_questions (1/N) sum_i a_i x_i x_i^T for the weightings of the candidates; R1 factors by the
              pipeline's construction (scripts/dar_candidates.build_factor) with C0's rank, block size and signs
  sel         selection set, per window: x and the per-source scalars of every candidate subspace; the real INT4 error
              injected at the sources (q/k/v entry, gate/up entry, both) for 6 rotations and the KL to the clean pass;
              the same probes with z = g^T e for those rotations
  report      scripts/analysis/dar_zero_report.py (CPU): J_iso, J_diag, J_joint, J_cross, measured KL, the preset rules
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
EXP = HERE.parent
sys.path.insert(0, str(HERE))
import dar_fwd as fwd  # noqa: E402

WINDOW, TAIL, PROBES, GROUP = 4096, 256, 4, 128
C_PRESET = {"m1": 6.53e-6, "m2": 3.91e-6}
SHARED = ["all", "all_orig", "joint", "layer", "shuffle1", "shuffle2", "shuffle3", "now", "dar"]     # built here
REAL = ["c0", "haar", "f:zero_all", "f:zero_joint", "f:zero_layer", "f:zero_dar"]                     # real-error test
CONFIGS = {"qkv": ("qkv",), "gateup": ("gateup",), "both": ("qkv", "gateup")}


def seed_of(*parts) -> int:
    return int(hashlib.sha256(("dar-zero-" + "-".join(map(str, parts))).encode()).hexdigest()[:15], 16)


def windows_of(row: dict, limit: int | None = None) -> list[dict]:
    ids = row["ids"][:limit] if limit else row["ids"]
    total, first = len(ids), row["measure_start"]
    out = []
    for index, start in enumerate(range(0, total, WINDOW)):
        stop = min(start + WINDOW, total)
        lo, hi = max(start, first - 1), min(stop, total - 1)                 # targets: lo <= position < hi
        out.append({"index": index, "start": start, "stop": stop, "lo": lo, "hi": max(hi, lo),
                    "sources": max(stop - start - TAIL, 0), "short": stop - start < 2 * TAIL})
    return out


class Record(fwd.Taps):
    def __init__(self, store: torch.Tensor):
        self.store = store

    def site(self, layer, entry, u):
        self.store[layer, fwd.ENTRIES.index(entry)] = u[0]
        return u


class Inject(fwd.Taps):
    """x -> R1^T Q(R1 x) at the first `sources` positions of the window, at the listed entries. transform / inverse act
    on the rotated vector before / after the quantizer (DAR-Lite); the identity by default."""
    def __init__(self, matrix: torch.Tensor, entries, sources: int, quantizer, transform=None, inverse=None):
        self.matrix, self.entries, self.sources, self.quantizer = matrix, entries, sources, quantizer
        self.transform, self.inverse = transform, inverse

    def qdq(self, x: torch.Tensor) -> torch.Tensor:
        rotated = x.float() @ self.matrix
        if self.transform is not None:
            rotated = self.transform(rotated)
        quantized = self.quantizer(rotated).float()
        if self.inverse is not None:
            quantized = self.inverse(quantized)
        return (quantized @ self.matrix.T).to(x.dtype)

    def site(self, layer, entry, u):
        if entry not in self.entries or self.sources == 0:
            return u
        return torch.cat([self.qdq(u[:, :self.sources]), u[:, self.sources:]], dim=1)


class Setup:
    def __init__(self, model_key: str):
        from transformers import AutoModelForCausalLM
        import dar_perturb
        import pq_pipeline  # noqa: F401  (path setup for the research code)
        import rq_common as rq
        from nar import activation_experiments as act
        from nar import e14_w4a4kv4 as e14
        from nar import experiment as base
        self.key, self.act, self.base, self.e14, self.rq = model_key, act, base, e14, rq
        self.model = AutoModelForCausalLM.from_pretrained(rq.snapshot_path(rq.MODELS[model_key]["id"]), torch_dtype=torch.float32).cuda().eval()
        for parameter in self.model.parameters():
            parameter.requires_grad_(False)
        self.net = fwd.Net(self.model, torch.float32)
        self.rot = dar_perturb.Rotations(model_key, "c0", self.model.config, EXP)
        self.d, self.layers = self.net.hidden, len(self.net.layers)
        self.rank = self.d // GROUP
        self.matrices: dict[str, torch.Tensor] = {}

    def quantizer(self, rotated: torch.Tensor) -> torch.Tensor:
        return self.base.dynamic_asym_int4(rotated, GROUP)[0]

    def matrix(self, name: str) -> torch.Tensor:
        """F [d, d] with rotated = x @ F (rows of F are the images of the unit vectors)."""
        if name not in self.matrices:
            forward, _inverse = self.rot.pair(name, 0, "r1")
            self.matrices[name] = forward(torch.eye(self.d, device="cuda")).float()
        return self.matrices[name]

    def basis(self, name: str) -> torch.Tensor:
        """U [d, r], orthonormal: the directions R1 sends to the group-constant vectors (the quantizer's offsets)."""
        f = self.matrix(name)
        return f.reshape(self.d, self.rank, GROUP).sum(-1) / GROUP ** 0.5

    def rows(self, which: str, count: int | None = None) -> list[dict]:
        rows = [json.loads(line) for line in open(EXP / f"data/dar/{self.key}_{which}.jsonl") if line.strip()]
        return rows[:count] if count else rows


def clean_pass(setup: Setup, ids: torch.Tensor, window: dict, prefix, record: bool = True):
    net = setup.net
    store = torch.empty((setup.layers, 2, ids.shape[0], setup.d), device="cuda", dtype=torch.float32) if record else None
    hidden, cache = fwd.run(net, ids, window["start"], prefix, taps=Record(store) if record else None)
    lo, hi = window["lo"] - window["start"], window["hi"] - window["start"]
    logp = torch.log_softmax(net.logits(hidden[0, lo:hi]).float(), dim=-1) if hi > lo else None
    return store, logp, cache


def sample_targets(logp: torch.Tensor, key: tuple) -> list[torch.Tensor]:
    probabilities = logp.exp()
    out = []
    for probe in range(PROBES):
        generator = torch.Generator(device="cuda").manual_seed(seed_of(20261222, *key, probe))
        out.append(torch.multinomial(probabilities, 1, generator=generator))
    return out


def grad_pass(setup: Setup, ids: torch.Tensor, window: dict, prefix, y: torch.Tensor, attention, rows=None):
    """g = d sum_u log p_u(y_u) / d x at every site: [layers, 2, T, d]. rows: target rows kept in the sum (tests)."""
    net = setup.net
    z = torch.zeros((setup.layers, 2, ids.shape[0], setup.d), device="cuda", dtype=torch.float32, requires_grad=True)
    hidden, _cache = fwd.run(net, ids, window["start"], prefix, z=z, attention=attention, checkpointed=True)
    lo, hi = window["lo"] - window["start"], window["hi"] - window["start"]
    picked = torch.log_softmax(net.logits(hidden[0, lo:hi]).float(), dim=-1).gather(1, y).squeeze(1)
    score = picked.sum() if rows is None else picked[rows].sum()
    score.backward()
    return z.grad, float(score)


# ---------------------------------------------------------------------------------------------- stages -----------
def selftest(setup: Setup, out: Path) -> bool:
    net = setup.net
    row = setup.rows("construction", 1)[0]
    ids = torch.tensor(row["ids"][:1536], device="cuda")
    report = {"forward": fwd.check_against(setup.model, net, ids[:1024])}
    with torch.no_grad():
        _h, prefix = fwd.run(net, ids[:512], 0)
    window = {"index": 0, "start": 512, "stop": 1536, "lo": max(512, row["measure_start"] - 1), "hi": 1535, "sources": 1024 - TAIL}
    piece = ids[512:]
    with torch.no_grad():
        x, logp, _cache = clean_pass(setup, piece, window, prefix)
    y = sample_targets(logp, ("selftest",))[0]
    full, score = grad_pass(setup, piece, window, prefix, y, fwd.attend)
    now, score_now = grad_pass(setup, piece, window, prefix, y, fwd.attend_now)
    report["score_full_vs_now_graph"] = [score, score_now]
    # finite differences along a random direction and along the gradient
    generator = torch.Generator(device="cuda").manual_seed(1)
    checks = []
    for name, direction in (("random", torch.randn(full.shape, device="cuda", generator=generator)), ("gradient", full.clone())):
        direction = direction / direction.norm()
        for step in (1e-2, 1e-1):
            with torch.no_grad():
                values = []
                for sign in (1.0, -1.0):
                    hidden, _ = fwd.run(net, piece, 512, prefix, z=sign * step * direction)
                    lo, hi = window["lo"] - 512, window["hi"] - 512
                    values.append(float(torch.log_softmax(net.logits(hidden[0, lo:hi]).float(), dim=-1).gather(1, y).double().sum()))
            checks.append({"direction": name, "step": step, "central_difference": (values[0] - values[1]) / (2 * step),
                           "gradient_dot_direction": float((full.double() * direction.double()).sum())})
    report["finite_difference"] = checks
    # the 'now' gradient of a source = the derivative of its own target, from the full graph, at sparse positions
    lo = window["lo"] - 512
    positions = [int(p) for p in torch.linspace(lo + 5, window["hi"] - 512 - 5, 8)]
    exact = []
    for position in positions:
        single, _ = grad_pass(setup, piece, window, prefix, y, fwd.attend, rows=torch.tensor([position - lo], device="cuda"))
        a, b = single[:, :, position].double(), now[:, :, position].double()
        later = single[:, :, position + 1:].abs().max()
        exact.append({"position": 512 + position, "relative_error": float((a - b).norm() / a.norm()),
                      "norm": float(a.norm()), "gradient_at_later_positions": float(later),
                      "full_graph_all_targets_over_own_target_sq": float(full[:, :, position].double().square().sum() / a.square().sum())})
    report["now_against_per_target_derivative"] = exact
    fd_ok = all(abs(item["central_difference"] - item["gradient_dot_direction"]) <= 0.05 * abs(item["gradient_dot_direction"]) + 1e-3
                for item in checks if item["step"] == 1e-2 and item["direction"] == "gradient")
    report["passed"] = bool(report["forward"]["max_abs_logp_diff"] < 2e-2 and report["forward"]["mean_kl"] < 1e-5
                            and report["forward"]["prefix_split_max_abs_logp_diff"] < 2e-2
                            and report["forward"]["now_attention_max_abs_logp_diff"] < 2e-2 and fd_ok
                            and all(item["relative_error"] < 1e-2 and item["gradient_at_later_positions"] == 0 for item in exact))
    # the implementation's constant: E||e||^2 / E||x - group mean||^2 for Gaussian groups
    with torch.no_grad():
        generator = torch.Generator(device="cuda").manual_seed(2)
        sample = torch.randn((200000, GROUP), device="cuda", generator=generator)
        error = (setup.quantizer(sample).float() - sample).double().square().sum()
        ratio = float(error / (sample - sample.mean(-1, keepdim=True)).double().square().sum())
    report["constant"] = {"gaussian_groups_error_over_centered_energy": ratio, "implementation_c": ratio / setup.d,
                          "preset_c": C_PRESET[setup.key], "relative_difference": ratio / setup.d / C_PRESET[setup.key] - 1,
                          "rank": setup.rank, "hidden": setup.d}
    (out / "selftest.json").write_text(json.dumps(report, indent=1))
    print("[dar_zero] selftest", json.dumps(report)[:2500], flush=True)
    return report["passed"]


def probe_window(setup: Setup, ids, window, prefix, key, real: list[str] | None, x, logp):
    """The 2 x 4 gradient passes of one window. Returns w [P, L, 2, T], w_now, and z [C, P, L, 2, T] for `real`."""
    ys = sample_targets(logp, key)
    w, w_now, zs = [], [], []
    for y in ys:
        g, _score = grad_pass(setup, ids, window, prefix, y, fwd.attend)
        w.append(g.square().sum(-1))
        if real:
            with torch.no_grad():
                per_rotation = []
                for name in real:
                    inject = Inject(setup.matrix(name), (), 0, setup.quantizer)
                    z = torch.empty(g.shape[:3], device="cuda")
                    for layer in range(setup.layers):
                        z[layer] = (g[layer] * (inject.qdq(x[layer]) - x[layer])).sum(-1)
                    per_rotation.append(z)
                zs.append(torch.stack(per_rotation))
        del g
        g, _score = grad_pass(setup, ids, window, prefix, y, fwd.attend_now)
        w_now.append(g.square().sum(-1))
        del g
    return torch.stack(w), torch.stack(w_now), (torch.stack(zs, dim=1) if real else None)


def construction(setup: Setup, cli, out: Path) -> None:
    rows = setup.rows("construction", cli.rows)
    target = out / "con"
    target.mkdir(exist_ok=True)
    started = time.time()
    for index, row in enumerate(rows):
        ids = torch.tensor(row["ids"], device="cuda")
        prefix = None
        for window in windows_of(row):
            piece = ids[window["start"]:window["stop"]]
            path = target / f"{row['id']}_w{window['index']}.npz"
            with torch.no_grad():
                x, logp, cache = clean_pass(setup, piece, window, prefix, record=not path.exists())
            if not path.exists() and logp is not None:
                w, w_now, _ = probe_window(setup, piece, window, prefix, (index, window["index"]), None, x, logp)
                np.savez_compressed(path, w=w.cpu().numpy(), w_now=w_now.cpu().numpy(), **{k: np.int64(v) for k, v in window.items()})
                print(f"[dar_zero] con {row['id']} window {window['index']} targets {window['hi'] - window['lo']} "
                      f"{(time.time() - started) / 60:.1f} min", flush=True)
            del x, logp
            prefix = fwd.join(prefix, cache)
        del prefix
        torch.cuda.empty_cache()
    (target / "DONE").write_text(time.strftime("%F %T"))


def moments(setup: Setup, cli, out: Path) -> None:
    import dar_candidates
    rows = setup.rows("construction", cli.rows)
    layers, d, rank = setup.layers, setup.d, setup.rank
    loaded = {}
    for row in rows:
        for window in windows_of(row):
            path = out / "con" / f"{row['id']}_w{window['index']}.npz"
            if path.exists():
                data = np.load(path)
                loaded[(row["id"], window["index"])] = {"w": data["w"], "w_now": data["w_now"]}
    # pooled per site over all construction sources: mean weight, and three fixed permutations
    keys = [(row["id"], window["index"], window["sources"]) for row in rows for window in windows_of(row)
            if (row["id"], window["index"]) in loaded and window["sources"] > 0]
    pooled = np.concatenate([loaded[(rid, wi)]["w"].mean(0)[:, :, :s] for rid, wi, s in keys], axis=-1)      # [L, 2, n]
    site_mean = pooled.mean(-1)
    shuffled = []
    for seed in (1, 2, 3):
        mixed = np.empty_like(pooled)
        for layer in range(layers):
            for entry in range(2):
                order = np.random.default_rng([20261222, seed, layer, entry]).permutation(pooled.shape[-1])
                mixed[layer, entry] = pooled[layer, entry, order]
        shuffled.append(mixed)
    offsets, position = {}, 0
    for rid, wi, s in keys:
        offsets[(rid, wi)] = position
        position += s
    flat = np.sort(pooled.reshape(-1))[::-1]
    total = flat.sum()
    half0 = np.concatenate([loaded[(rid, wi)]["w"][:2].mean(0)[:, :, :s] for rid, wi, s in keys], axis=-1)
    half1 = np.concatenate([loaded[(rid, wi)]["w"][2:].mean(0)[:, :, :s] for rid, wi, s in keys], axis=-1)
    pooled_now = np.concatenate([loaded[(rid, wi)]["w_now"].mean(0)[:, :, :s] for rid, wi, s in keys], axis=-1)
    stats = {"sources_per_site": int(pooled.shape[-1]), "site_tokens": int(pooled.size),
             "top_share": {f"{int(q * 100)}%": float(flat[:max(int(q * flat.size), 1)].sum() / total) for q in (0.01, 0.05, 0.15)},
             "effective_sample_size": float(total ** 2 / (flat ** 2).sum()),
             "effective_sample_share": float(total ** 2 / (flat ** 2).sum() / flat.size),
             "half_probe_correlation_log_w": float(np.corrcoef(np.log(half0.reshape(-1) + 1e-30), np.log(half1.reshape(-1) + 1e-30))[0, 1]),
             "half_probe_correlation_w": float(np.corrcoef(half0.reshape(-1), half1.reshape(-1))[0, 1]),
             "now_share_of_joint_weight": float(pooled_now.sum() / total),
             "weight_by_entry": {entry: float(pooled[:, i].sum() / total) for i, entry in enumerate(fwd.ENTRIES)},
             "weight_by_layer": [float(v) for v in pooled.sum((1, 2)) / total],
             "site_mean": site_mean.tolist()}
    # second moments
    zero = lambda *shape: torch.zeros(shape, dtype=torch.float64, device="cuda")  # noqa: E731
    plain, weighted = zero(layers, 2, d, d), zero(layers, 2, d, d)
    extra = {name: zero(d, d) for name in ("now", "shuffle1", "shuffle2", "shuffle3", "half0", "half1")}
    questions = len(rows)
    started = time.time()
    with torch.no_grad():
        for row in rows:
            ids = torch.tensor(row["ids"], device="cuda")
            wins = windows_of(row)
            targets = sum(w["hi"] - w["lo"] for w in wins)
            prefix = None
            for window in wins:
                piece = ids[window["start"]:window["stop"]]
                x, _logp, cache = clean_pass(setup, piece, window, prefix)
                prefix = fwd.join(prefix, cache)
                key, s = (row["id"], window["index"]), window["sources"]
                if key not in offsets:
                    continue
                at = offsets[key]
                data = loaded[key]
                scale = 1.0 / (targets * questions)
                weights = {"dar": data["w"].mean(0)[:, :, :s], "now": data["w_now"].mean(0)[:, :, :s],
                           "half0": data["w"][:2].mean(0)[:, :, :s], "half1": data["w"][2:].mean(0)[:, :, :s],
                           **{f"shuffle{i + 1}": shuffled[i][:, :, at:at + s] for i in range(3)}}
                weights = {name: torch.tensor(value, device="cuda", dtype=torch.float64) for name, value in weights.items()}
                for layer in range(layers):
                    for entry in range(2):
                        xs = x[layer, entry, :s].double()
                        plain[layer, entry].addmm_(xs.T, xs, alpha=scale)
                        for name, value in weights.items():
                            scaled = xs * value[layer, entry].sqrt().unsqueeze(1)
                            (weighted[layer, entry] if name == "dar" else extra[name]).addmm_(scaled.T, scaled, alpha=scale)
                del x
            del prefix
            torch.cuda.empty_cache()
            print(f"[dar_zero] moments {row['id']} {(time.time() - started) / 60:.1f} min", flush=True)
    site = torch.tensor(site_mean, device="cuda", dtype=torch.float64)
    gamma = torch.stack([entry["g1"].double() for entry in setup.net.layers])                           # [L, d]
    sums = {"all": plain[:, 0].sum(0),
            "all_orig": (gamma.unsqueeze(2) * plain[:, 0] * gamma.unsqueeze(1)).sum(0),
            "joint": plain.sum((0, 1)), "layer": (site[:, :, None, None] * plain).sum((0, 1)),
            "dar": weighted.sum((0, 1)), **extra}
    c0 = setup.rot.set.r1
    rank_c0, block = int(c0.active.sum()), c0.b
    record = {"command": " ".join(sys.argv), "rank": rank_c0, "block": block, "probe_statistics": stats, "candidates": {}}
    bases = {"c0": setup.basis("c0"), "haar": setup.basis("haar")}
    tops = {}
    for name in SHARED + ["half0", "half1"]:
        factor, top, info = dar_candidates.build_factor(setup.act, sums[name], rank_c0, block)
        tops[name] = top
        if name in SHARED:
            path = EXP / "runs/dar/candidates" / setup.key / f"zero_{name}" / "r1.pt"
            path.parent.mkdir(parents=True, exist_ok=True)
            factor.save(path, {"source": f"scripts/dar_zero.py: moment '{name}' of the construction set", "signs": "C0"})
            matrix = setup.matrix(f"f:zero_{name}")
            info["round_trip"] = float((matrix @ matrix.T - torch.eye(d, device="cuda")).abs().max())
            bases[name] = setup.basis(f"f:zero_{name}")
            info["basis_vs_top_eigenvectors"] = float((bases[name].T @ top).square().sum() / rank_c0)
            info["sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
            record["candidates"][name] = info
    overlap = lambda a, b: float((a.T @ b).square().sum() / rank_c0)  # noqa: E731
    record["subspace_overlap"] = {a: {b: overlap(bases[a], bases[b]) for b in bases} for a in bases}
    record["half_probe_subspace_overlap"] = overlap(tops["half0"], tops["half1"])
    record["trace"] = {name: float(value.diagonal().sum()) for name, value in sums.items()}
    # construction-set J_iso / (c / 2) of every subspace under the joint weights (in-sample)
    record["construction_residual_dar"] = {name: float(sums["dar"].diagonal().sum() - (basis.double().T @ sums["dar"] @ basis.double()).diagonal().sum())
                                           for name, basis in bases.items()}
    own = torch.empty((layers, 2, d, rank), dtype=torch.float32, device="cuda")
    own_residual = 0.0
    for layer in range(layers):
        for entry in range(2):
            values, vectors = torch.linalg.eigh(weighted[layer, entry])
            own[layer, entry] = vectors[:, -rank:].float()
            own_residual += float(values[:-rank].clamp_min(0).sum())
    record["construction_residual_dar"]["own"] = own_residual
    torch.save({"bases": {name: basis.cpu() for name, basis in bases.items()}, "own": own.cpu(), "sums": {k: v.cpu() for k, v in sums.items()}},
               out / "moments.pt")
    (out / "moments.json").write_text(json.dumps(record, indent=1))
    print("[dar_zero] moments", json.dumps({k: record[k] for k in ("subspace_overlap", "half_probe_subspace_overlap", "construction_residual_dar")})[:3000], flush=True)
    print("[dar_zero] probe statistics", json.dumps({k: v for k, v in stats.items() if k not in ("site_mean", "weight_by_layer")}), flush=True)


def selection(setup: Setup, cli, out: Path) -> None:
    rows = setup.rows("selection", cli.rows)
    saved = torch.load(out / "moments.pt", map_location="cuda", weights_only=True)
    bases, own = {name: basis.float() for name, basis in saved["bases"].items()}, saved["own"].float()
    del saved
    names = list(bases)
    target = out / "sel"
    target.mkdir(exist_ok=True)
    started = time.time()
    for index, row in enumerate(rows):
        ids = torch.tensor(row["ids"], device="cuda")
        prefix = None
        for window in windows_of(row):
            piece = ids[window["start"]:window["stop"]]
            path = target / f"{row['id']}_w{window['index']}.npz"
            done = path.exists()
            with torch.no_grad():
                x, logp, cache = clean_pass(setup, piece, window, prefix, record=not done)
            if not done and logp is not None:
                s = window["sources"]
                with torch.no_grad():
                    # layer by layer: the float64 copy of all layers at once does not fit next to M2's prefix cache
                    x2 = torch.stack([x[layer].double().square().sum(-1).float() for layer in range(setup.layers)])
                    xu2 = torch.stack([torch.stack([(x[layer] @ bases[name]).double().square().sum(-1).float()
                                                    for layer in range(setup.layers)]) for name in names])
                    xu2_own = torch.stack([torch.einsum("etd,edr->etr", x[layer], own[layer]).double().square().sum(-1).float()
                                           for layer in range(setup.layers)])
                    e2 = []
                    kl = torch.zeros((len(REAL), len(CONFIGS)), dtype=torch.float64)
                    lo, hi = window["lo"] - window["start"], window["hi"] - window["start"]
                    for c, name in enumerate(REAL):
                        probe = Inject(setup.matrix(name), (), 0, setup.quantizer)
                        e2.append(torch.stack([(probe.qdq(x[layer]) - x[layer]).double().square().sum(-1).float() for layer in range(setup.layers)]))
                        for k, entries in enumerate(CONFIGS.values()):
                            hidden, _ = fwd.run(setup.net, piece, window["start"], prefix, taps=Inject(setup.matrix(name), entries, s, setup.quantizer))
                            other = torch.log_softmax(setup.net.logits(hidden[0, lo:hi]).float(), dim=-1)
                            kl[c, k] = (logp.exp() * (logp - other)).sum(-1).double().sum()
                            del hidden, other
                    e2 = torch.stack(e2)
                w, w_now, z = probe_window(setup, piece, window, prefix, ("sel", index, window["index"]), REAL, x, logp)
                np.savez_compressed(path, w=w.cpu().numpy(), w_now=w_now.cpu().numpy(), z=z.cpu().numpy(), x2=x2.cpu().numpy(),
                                    xu2=xu2.cpu().numpy(), xu2_own=xu2_own.cpu().numpy(), e2=e2.cpu().numpy(), kl_sum=kl.numpy(),
                                    names=np.array(names), real=np.array(REAL), configs=np.array(list(CONFIGS)),
                                    **{k: np.int64(v) for k, v in window.items()})
                print(f"[dar_zero] sel {row['id']} window {window['index']} KL/target both entries "
                      + " ".join(f"{name} {kl[c, 2] / max(hi - lo, 1):.5f}" for c, name in enumerate(REAL))
                      + f" {(time.time() - started) / 60:.1f} min", flush=True)
            del x, logp
            prefix = fwd.join(prefix, cache)
        del prefix
        torch.cuda.empty_cache()
    (target / "DONE").write_text(time.strftime("%F %T"))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="m1")
    parser.add_argument("--stages", nargs="+", default=["selftest", "con", "moments", "sel"], choices=["selftest", "con", "moments", "sel"])
    parser.add_argument("--rows", type=int, help="first N sequences of a set (tests)")
    parser.add_argument("--out", required=True)
    cli = parser.parse_args()
    out = EXP / cli.out
    out.mkdir(parents=True, exist_ok=True)
    setup = Setup(cli.model)
    (out / "meta.json").write_text(json.dumps({"command": " ".join(sys.argv), "args": vars(cli), "window": WINDOW, "tail": TAIL,
                                               "probes": PROBES, "c_preset": C_PRESET[cli.model], "rank": setup.rank,
                                               **setup.rq.environment_record()}, indent=1, default=str))
    if "selftest" in cli.stages and not (out / "selftest.PASSED").exists():
        if not selftest(setup, out):
            raise SystemExit("[dar_zero] self-test failed")
        (out / "selftest.PASSED").write_text(time.strftime("%F %T"))
    if "con" in cli.stages and not (out / "con" / "DONE").exists():
        construction(setup, cli, out)
    if "moments" in cli.stages and not (out / "moments.json").exists():
        moments(setup, cli, out)
    if "sel" in cli.stages and not (out / "sel" / "DONE").exists():
        selection(setup, cli, out)
    if all((out / name).exists() for name in ("selftest.PASSED", "con/DONE", "moments.json", "sel/DONE")):
        (out / "DONE").write_text(time.strftime("%F %T"))


if __name__ == "__main__":
    main()
