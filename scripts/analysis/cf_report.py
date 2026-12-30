#!/usr/bin/env python3
"""Section 6.B of docs/2026-12-28: solutions on the construction questions, test on the validation questions (CPU).
Everything is linear in the statistics of scripts/cf_collect.py. Unit: predicted first-order change of the budget area in
percentage points against the original decoder, mean over the questions. Rules: configs/closed_form/prereg.json.

Estimator. dJ = E sum_tokens d log pi(token) (U - b) for any baseline b that does not depend on the trajectory's own choices
from that token on. Segment j holds the generated tokens between two budgets; once a trajectory is past budget B_{j-1} it can
reach at most W_j = the weights of the budgets >= B_j, so b_j = mean over the other trajectories of the question of
Y min(f(L), W_j) ('budget'); 'plain' is the same number for all segments, the mean of the others' utilities.

Methods. 'instruction': section 3, M = diag(O*, t* I), O shared by both entries. 'joint': M_f = polar(K2_f + rho |K2_f|_2 I) in
O(2m) for each entry (cf_core.orbit), rho from 8-fold cross-validation over the construction questions (none positive: M = I)."""
import gzip, json, sys
from pathlib import Path
import numpy as np
EXP = Path(__file__).resolve().parents[2]; sys.path.insert(0, str(EXP / "scripts"))
from cf_core import SCALARS, CLASSES, BUDGETS as _BUDGETS
BUDGETS, NSEG = np.array(_BUDGETS), len(_BUDGETS)
SEED, PERMS, B, GRID, FOLDS, LEVEL = 20261228, 2000, 10000, (0., .25, .5, 1., 2., 4., 8., 16., 32.), 8, 97.5
at = {k: i for i, k in enumerate(SCALARS)}


def budget_weights():
    x = np.log2(BUDGETS); w = np.zeros(NSEG); w[:-1] += np.diff(x) / 2; w[1:] += np.diff(x) / 2
    return w / (x[-1] - x[0])


W = budget_weights(); TAIL = np.cumsum(W[::-1])[::-1]


def utility(Y, L):
    return Y * ((L[..., None] <= BUDGETS) @ W)


def advantages(Y, L, mode="budget"):      # [Q, k] -> [Q, k, segments]
    U, k = utility(Y, L), Y.shape[1]
    capped = np.repeat(U[..., None], NSEG, -1) if mode == "plain" else np.minimum(U[..., None], Y[..., None] * TAIL)
    return U[..., None] - (capped.sum(1, keepdims=True) - capped) / (k - 1)


def polar(A):
    L, _, V = np.linalg.svd(A)
    return L @ V


def eye2(n):
    return np.stack([np.eye(n)] * 2)


def solve_instruction(K):      # K [2, n, n], the mean over the questions
    n = K.shape[-1]; m = n // 2
    M, O = eye2(n), polar(K[:, :m, :m].sum(0))
    t = np.where(np.trace(K[:, m:, m:], axis1=1, axis2=2) >= 0, 1., -1.)
    for f in range(2): M[f, :m, :m] = O; M[f, m:, m:] *= t[f]
    return M


def solve_joint(K, rho):
    n = K.shape[-1]
    return np.stack([polar(K[f] + rho * np.linalg.norm(K[f], 2) * np.eye(n)) for f in range(2)])


def gain(M, Kq):      # per question, percentage points of budget area
    return 100 * np.einsum("fab,qfab->q", M - np.eye(M.shape[-1]), Kq)


def lock_joint(Kq):
    fold, score = np.arange(len(Kq)) % FOLDS, np.zeros(len(GRID))
    for v in range(FOLDS):
        fit, held = Kq[fold != v].mean(0), Kq[fold == v]
        for i, rho in enumerate(GRID): score[i] += gain(solve_joint(fit, rho), held).sum()
    score /= len(Kq); best = int(np.argmax(score))
    if score[best] <= 0: return eye2(Kq.shape[-1]), None, score
    return solve_joint(Kq.mean(0), GRID[best]), GRID[best], score


class Set:
    def __init__(self, K2, S, Y, L):      # K2 [Q, k, J, 2, n, n], S [Q, k, J, 2, scalars]
        self.K2, self.S, self.Y, self.L = K2, S, Y, L
    def at(self, Y=None, L=None, mode="budget", K2=None):
        A = advantages(self.Y if Y is None else Y, self.L if L is None else L, mode) / self.Y.shape[1]
        return np.einsum("qkj,qkjfab->qfab", A, self.K2 if K2 is None else K2), np.einsum("qkj,qkjfs->qfs", A, self.S)
    def shuffled(self, rng):
        order = np.argsort(rng.random(self.Y.shape), 1)
        return np.take_along_axis(self.Y, order, 1), np.take_along_axis(self.L, order, 1)


def ci(x, rng):
    m = x[rng.integers(0, len(x), (B, len(x)))].mean(1)
    return [float(x.mean()), *map(float, np.percentile(m, [2.5, 97.5]))]


def load():
    rows = [json.loads(l) for part in ("main", "reserve") for l in open(EXP / f"data/closed_form/m2_{part}_x4.jsonl")]
    graded = {r["idx"]: r for part in ("main", "reserve") for r in map(json.loads, gzip.open(EXP / f"runs/closed_form/traces/m2_{part}_x4/graded_traces.jsonl.gz", "rt"))}
    root, out = EXP / "runs/closed_form/stats", {}
    for name in ("construction", "validation"):
        idx = np.array([r["idx"] for r in rows if r["set"].startswith(name)]).reshape(-1, 4)
        n = None; K2 = S = None; segments, outside = [], 0
        for a, q in enumerate(idx):
            for b, i in enumerate(q):
                d = np.load(root / f"{i}.npz"); k2, s = d["K2"].sum(1, dtype=np.float64), d["S"].sum(1)      # layers summed: [J, 2, 3, n, n], [J, 2, 3, scalars]
                if K2 is None:
                    n = k2.shape[-1]; K2 = np.zeros((*idx.shape, NSEG, 3, 2, n, n)); S = np.zeros((*idx.shape, NSEG, 3, 2, len(SCALARS))); last = np.zeros((*idx.shape, 2, len(SCALARS)))
                K2[a, b, :len(k2)], S[a, b, :len(s)], last[a, b] = k2.swapaxes(1, 2), s.swapaxes(1, 2), s[-1].sum(1)
                segments.append(len(k2)); outside += int(d["outside"])
        out[name] = {"K2": K2, "S": S, "last": last, "Y": np.vectorize(lambda i: bool(graded[i]["correct"]))(idx), "L": np.vectorize(lambda i: graded[i]["n_tokens"])(idx),
                     "outside": outside, "segments": float(np.mean(segments))}      # K2 [Q, k, J, classes, 2, n, n]
    return out


def report(raw, perms=PERMS):
    rng = np.random.default_rng(SEED)
    con, val = (Set(raw[x]["K2"].sum(3), raw[x]["S"].sum(3), raw[x]["Y"], raw[x]["L"]) for x in ("construction", "validation"))
    n = con.K2.shape[-1]; m = n // 2
    r = {"sets": {x: {"questions": len(d["Y"]), "questions_with_different_utilities": int((np.ptp(utility(d["Y"], d["L"]), axis=1) > 0).sum()), "accuracy": float(d["Y"].mean()), "mean_tokens": float(d["L"].mean()),
                      "budget_area": float(100 * utility(d["Y"], d["L"]).mean()), "sampled_tokens_outside_support": d["outside"], "segments_per_trajectory": d["segments"]} for x, d in raw.items()}}
    Kc, Sc = con.at(); Kv, Sv = val.at(); Kv_plain, Sv_plain = val.at(mode="plain")
    methods = {"instruction": solve_instruction(Kc.mean(0))}
    methods["joint"], rho, cv = lock_joint(Kc)
    t = np.sign(np.trace(methods["instruction"][:, m:, m:], axis1=1, axis2=2)); O = methods["instruction"][0, :m, :m]
    total = raw["construction"]["last"].sum((0, 1)); h = total[:, at["gain"]] / total[:, at["groups"]]
    r["lock"] = {"instruction": {"t": dict(zip(("qkv", "gateup"), t.tolist())), "trace_O_over_m": float(np.trace(O) / m)},
                 "joint": {"rho": rho, "cross_validation": dict(zip(map(str, GRID), cv.tolist())), "trace_M_over_2m": [float(np.trace(M) / n) for M in methods["joint"]],
                           "mean_to_gain_block_norm": [float(np.linalg.norm(M[:m, m:])) for M in methods["joint"]]}, "constant_gain": h.tolist()}
    block = lambda a, b: np.block([[a, np.zeros((m, m))], [np.zeros((m, m)), b]])      # noqa: E731
    I = np.eye(m)
    fixed = {"instruction: O* and t*": methods["instruction"], "joint": methods["joint"], "t* only": np.stack([block(I, t[f] * I) for f in range(2)]), "O* only": np.stack([block(O, I)] * 2),
             "mirror, both entries (t = -1)": np.stack([block(I, -I)] * 2), "least squares, both entries (t = 0)": np.stack([block(I, 0 * I)] * 2)}
    def line(cg, vg, vplain=None):
        big = np.argmax(np.abs(vg))
        out = {"construction": float(cg.mean()), "validation": ci(vg, rng), "validation_without_largest_question": float(np.delete(vg, big).mean()), "questions_positive": int((vg > 0).sum()), "questions_negative": int((vg < 0).sum())}
        if vplain is not None: out["validation_plain_baseline"] = ci(vplain, rng)
        return out
    r["gains"] = {name: line(gain(M, Kc), gain(M, Kv), gain(M, Kv_plain)) for name, M in fixed.items()}
    for name, hh in (("constant gain, mean of the mirror", h), ("constant gain where t* = -1", np.where(t < 0, h, 1.))):
        r["gains"][name] = line(*(100 * ((hh - 1) * s[..., at["z"]]).sum(-1) for s in (Sc, Sv, Sv_plain)))
    one = gain(fixed["mirror, both entries (t = -1)"], Kv), gain(fixed["mirror, both entries (t = -1)"], Kv_plain)
    r["baseline_variance"] = {"direction": "mirror, both entries", "std_over_questions_budget_baseline": float(one[0].std()), "std_over_questions_plain_baseline": float(one[1].std())}
    # nulls: utilities (correct, length) permuted within the questions. refit: construction permuted, everything solved again; own: validation permuted, locks fixed
    nulls = {k: {"refit": [], "own": []} for k in ("instruction", "joint")}; haar = []
    for _ in range(perms):
        Kp, _s = con.at(*con.shuffled(rng)); Ko, _s = val.at(*val.shuffled(rng))
        nulls["instruction"]["refit"].append(gain(solve_instruction(Kp.mean(0)), Kv).mean()); nulls["joint"]["refit"].append(gain(lock_joint(Kp)[0], Kv).mean())
        for k in nulls: nulls[k]["own"].append(gain(methods[k], Ko).mean())
        q, u = np.linalg.qr(rng.normal(size=(m, m))); haar.append(gain(np.stack([block(q * np.where(np.diag(u) < 0, -1, 1), I)] * 2), Kv).mean())
    pct = lambda x: [float(np.mean(x)), *map(float, np.percentile(x, [5, 50, 95, LEVEL]))]      # noqa: E731
    r["nulls_validation"] = {k: {a: pct(b) for a, b in v.items()} for k, v in nulls.items()} | {"haar_O": pct(haar)}
    r["gate"] = {}
    for k, name in (("instruction", "instruction: O* and t*"), ("joint", "joint")):
        g = r["gains"][name]; value = g["validation"][0]
        gate = {"gain": value, "p_refit": float((1 + np.sum(np.array(nulls[k]["refit"]) >= value)) / (1 + perms)), "p_own": float((1 + np.sum(np.array(nulls[k]["own"]) >= value)) / (1 + perms)),
                "above_refit_null": value > r["nulls_validation"][k]["refit"][4], "above_own_null": value > r["nulls_validation"][k]["own"][4], "positive_without_largest_question": g["validation_without_largest_question"] > 0,
                "changes_the_decoder": bool(np.abs(methods[k] - np.eye(n)).max() > 1e-9)}
        gate["passed"] = bool(value > 0 and gate["above_refit_null"] and gate["above_own_null"] and gate["positive_without_largest_question"] and gate["changes_the_decoder"])
        r["gate"][k] = gate
    r["gate"]["passed"] = bool(r["gate"]["instruction"]["passed"] or r["gate"]["joint"]["passed"])
    q = len(Kc); loo = [np.delete(np.arange(q), i) for i in range(q)]; halves = [np.arange(q)[a::2] for a in (0, 1)]
    solver = {"instruction": lambda K: solve_instruction(K.mean(0)), "joint": lambda K: solve_joint(K.mean(0), rho) if rho is not None else eye2(n)}
    r["stability"] = {}
    for k, f in solver.items():
        fits = [f(Kc[i]) for i in loo]; hs = [f(Kc[i]) for i in halves]; back = f(Kv)
        r["stability"][k] = {"leave_one_out_overlap_min": float(min((x * methods[k]).sum() / (2 * n) for x in fits)), "leave_one_out_validation_gain_min": float(min(gain(x, Kv).mean() for x in fits)),
                             "halves_overlap": float((hs[0] * hs[1]).sum() / (2 * n)), "halves_transfer": [float(gain(hs[0], Kc[halves[1]]).mean()), float(gain(hs[1], Kc[halves[0]]).mean())],
                             "solved_on_validation_tested_on_construction": float(gain(back, Kc).mean())}
    r["direction_transfer"] = {"skew_inner_product_construction_validation": float(sum(((Kc.mean(0)[f] - Kc.mean(0)[f].T) * (Kv.mean(0)[f] - Kv.mean(0)[f].T)).sum() for f in range(2)) / 2)}
    r["by_position_class"] = {}
    for i, c in enumerate(CLASSES):
        Kclass, _s = val.at(K2=raw["validation"]["K2"][:, :, :, i])
        r["by_position_class"][c] = {k: float(gain(M, Kclass).mean()) for k, M in methods.items()}
    e = raw["validation"]["last"].sum((0, 1, 2))
    r["energy"] = {"mean_part_share_of_error": float(e[at["c2"]] / e[at["e2_t1"]]), "sse_ratio_t0": float(e[at["e2_t0"]] / e[at["e2_t1"]]), "sse_ratio_tm1": float(e[at["e2_tm1"]] / e[at["e2_t1"]]),
                   "steerable_share_of_error": float((e[at["c2"]] + e[at["e2_t1"]] - e[at["e2_t0"]]) / e[at["e2_t1"]]), "mu": {a: float(e[at[b]] / e[at["r2"]]) for a, b in (("1", "ev_t1"), ("0", "ev_t0"), ("-1", "ev_tm1"))}}
    whole = lambda s, key=None: 100 * (s[..., at[key]] if key else s[..., at["dc"]] + s[..., at["z"]] - s[..., at["r"]]).sum(-1)      # noqa: E731
    r["whole_error_first_order"] = {"budget_area_points_ideal_grid": ci(whole(Sv), rng), "budget_area_points_deployed_quantizer": ci(whole(Sv, "runtime"), rng)}
    return r, {"instruction": methods["instruction"], "joint": methods["joint"], "h": h}


if __name__ == "__main__":
    r, lock = report(load())
    out = EXP / "runs/closed_form/report"; out.mkdir(parents=True, exist_ok=True)
    np.savez(out / "lock.npz", **lock); (out / "local.json").write_text(json.dumps(r, indent=1)); print(json.dumps(r, indent=1))
