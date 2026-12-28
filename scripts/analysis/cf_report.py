#!/usr/bin/env python3
"""Section 6.B of docs/2026-12-28: solution on the construction questions, test on the validation questions (CPU).
Everything is linear in the statistics of scripts/cf_collect.py. Unit: predicted first-order change of the budget area in
percentage points against the original decoder and rotation, mean over the questions. Rules: configs/closed_form/prereg.json."""
import gzip, json, sys
from pathlib import Path
import numpy as np
EXP = Path(__file__).resolve().parents[2]; sys.path.insert(0, str(EXP / "scripts"))
from cf_core import SCALARS, CLASSES
BUDGETS = np.array([2, 4, 8, 12, 16, 24, 32]) * 1024
SEED, PERMS, B = 20261228, 1000, 10000
at = {k: i for i, k in enumerate(SCALARS)}


def budget_weights():
    x = np.log2(BUDGETS); w = np.zeros(7); w[:-1] += np.diff(x) / 2; w[1:] += np.diff(x) / 2
    return w / (x[-1] - x[0])


def advantage(U):      # [Q, k] -> utility minus the mean of the other trajectories of the question
    return U - (U.sum(1, keepdims=True) - U) / (U.shape[1] - 1)


def procrustes(K):
    L, s, V = np.linalg.svd(K)
    return L @ V, s


class Set:
    """Z, A [Q, k, 2 entries], K [Q, k, 2, m, m], summed over layers and position classes (or one class)."""
    def __init__(self, S, K, U, classes=slice(None)):
        S, K = S[:, :, :, :, classes].sum((2, 4)), K[:, :, :, :, classes].sum((2, 4))
        self.S, self.Z, self.A, self.K, self.U = S, S[..., at["z"]], S[..., at["az"]], K, U
    def pick(self, q): 
        new = object.__new__(Set); new.__dict__ = {k: v[q] for k, v in self.__dict__.items()}; return new
    def solve(self, U=None):
        h = advantage(self.U if U is None else U) / self.U.shape[1]
        O, s = procrustes(np.einsum("qk,qkfij->ij", h, self.K))
        b = np.einsum("qk,qkf->f", h, self.Z - self.A)
        return {"O": O, "t": np.where(b >= 0, 1, -1), "b": b, "sv": s}
    def gain(self, O=None, t=None, h=None, U=None):
        """Per question, percentage points of budget area. t per entry (1, 0, -1) or constant gains h per entry."""
        d = np.zeros(self.Z.shape[:2])
        if O is not None: d = d + np.einsum("ij,qkfij->qk", O - np.eye(O.shape[0]), self.K)
        if t is not None: d = d + ((1 - np.asarray(t)) * (self.A - self.Z)).sum(-1)
        if h is not None: d = d + ((np.asarray(h) - 1) * self.Z).sum(-1)
        return 100 * (advantage(self.U if U is None else U) * d).mean(1)


def ci(x, rng):
    m = x[rng.integers(0, len(x), (B, len(x)))].mean(1)
    return [float(x.mean()), *map(float, np.percentile(m, [2.5, 97.5]))]


def load(root, traces):
    rows = [json.loads(l) for l in open(EXP / "data/closed_form/m2_main_x4.jsonl")]
    graded = {r["idx"]: r for r in map(json.loads, gzip.open(EXP / traces / "graded_traces.jsonl.gz", "rt"))}
    w, out = budget_weights(), {}
    for name in ("construction", "validation"):
        idx = np.array([r["idx"] for r in rows if r["set"] == name]).reshape(-1, 4)
        Y = np.vectorize(lambda i: bool(graded[i]["correct"]))(idx); L = np.vectorize(lambda i: graded[i]["n_tokens"])(idx)
        data = [[np.load(root / f"{i}.npz") for i in q] for q in idx]
        out[name] = {"S": np.array([[d["S"] for d in q] for q in data]), "K": np.array([[d["K"] for d in q] for q in data]), "U": Y * ((L[..., None] <= BUDGETS) @ w), "Y": Y, "L": L,
                     "outside": sum(int(d["outside"]) for q in data for d in q), "ids": idx[:, 0] // 4}
    return out


def report(raw, perms=PERMS):
    rng = np.random.default_rng(SEED)
    con, val = (Set(raw[n]["S"], raw[n]["K"], raw[n]["U"]) for n in ("construction", "validation"))
    m, k = con.K.shape[-1], con.U.shape[1]
    r = {"sets": {n: {"questions": len(d["U"]), "informative_questions": int((np.ptp(d["U"], axis=1) > 0).sum()), "accuracy": float(d["Y"].mean()), "mean_tokens": float(d["L"].mean()),
                      "budget_area": float(100 * d["U"].mean()), "sampled_tokens_outside_support": d["outside"]} for n, d in raw.items()}}
    lock = con.solve(); O, t = lock["O"], lock["t"]
    total = con.S.sum((0, 1)); h = total[:, at["gain"]] / total[:, at["groups"]]
    r["lock"] = {"t": dict(zip(("qkv", "gateup"), t.tolist())), "b": lock["b"].tolist(), "trace_O_over_m": float(np.trace(O) / m), "singular_values": lock["sv"].tolist(), "constant_gain": h.tolist()}
    minus, zero = np.array([-1, -1]), np.array([0, 0])
    configs = {"O* and t*": dict(O=O, t=t), "t* only": dict(t=t), "O* only": dict(O=O), "t = -1 both": dict(t=minus), "t = 0 both (least squares)": dict(t=zero),
               "constant gain, same mean as t = -1": dict(h=h), "constant gain on the entries with t* = -1": dict(h=np.where(t < 0, h, 1.))}
    r["gains"] = {}
    for name, c in configs.items():
        cg, vg = con.gain(**c), val.gain(**c)
        big = np.argmax(np.abs(vg)); r["gains"][name] = {"construction": float(cg.mean()), "validation": ci(vg, rng), "validation_without_largest_question": float(np.delete(vg, big).mean()),
                                                         "questions_positive": int((vg > 0).sum()), "questions_negative": int((vg < 0).sum())}
    # nulls: (a) utilities permuted within the construction questions, solved again; (b) permuted within the validation questions, lock fixed; (c) Haar O
    def permuted(U): return np.take_along_axis(U, np.argsort(rng.random(U.shape), 1), 1)
    refit, own, haar = {"both": [], "t": [], "O": []}, {"both": [], "t": [], "O": []}, []
    for _ in range(perms):
        s = con.solve(permuted(con.U))
        refit["both"].append(val.gain(s["O"], s["t"]).mean()); refit["t"].append(val.gain(t=s["t"]).mean()); refit["O"].append(val.gain(s["O"]).mean())
        U = permuted(val.U); own["both"].append(val.gain(O, t, U=U).mean()); own["t"].append(val.gain(t=t, U=U).mean()); own["O"].append(val.gain(O, U=U).mean())
        q, u = np.linalg.qr(rng.normal(size=(m, m))); haar.append(val.gain(q * np.where(np.diag(u) < 0, -1, 1)).mean())
    pct = lambda x: [float(np.mean(x)), *map(float, np.percentile(x, [5, 50, 95]))]      # noqa: E731
    r["nulls_validation"] = {"construction_utilities_shuffled_and_refitted": {a: pct(b) for a, b in refit.items()}, "validation_utilities_shuffled": {a: pct(b) for a, b in own.items()}, "haar_O": pct(haar)}
    r["p_values"] = {a: {"refit": float((1 + np.sum(np.array(refit[a]) >= g)) / (1 + perms)), "own": float((1 + np.sum(np.array(own[a]) >= g)) / (1 + perms))}
                     for a, g in (("both", r["gains"]["O* and t*"]["validation"][0]), ("t", r["gains"]["t* only"]["validation"][0]), ("O", r["gains"]["O* only"]["validation"][0]))}
    n = len(con.U); loo = [con.pick(np.delete(np.arange(n), q)).solve() for q in range(n)]
    halves = [con.pick(np.arange(n)[a::2]) for a in (0, 1)]; hs = [x.solve() for x in halves]
    r["stability"] = {"leave_one_out_O_overlap_min_median": [float(f([np.trace(x["O"].T @ O) / m for x in loo])) for f in (np.min, np.median)],
                      "leave_one_out_t_changes": int(sum((x["t"] != t).any() for x in loo)), "leave_one_out_validation_gain_min": float(min(val.gain(x["O"], x["t"]).mean() for x in loo)),
                      "halves_O_overlap": float(np.trace(hs[0]["O"].T @ hs[1]["O"]) / m), "halves_t": [x["t"].tolist() for x in hs],
                      "halves_transfer": [float(halves[1].gain(hs[0]["O"], hs[0]["t"]).mean()), float(halves[0].gain(hs[1]["O"], hs[1]["t"]).mean())]}
    back = val.solve(); r["stability"]["solved_on_validation_tested_on_construction"] = float(con.gain(back["O"], back["t"]).mean()); r["stability"]["solved_on_validation_t"] = back["t"].tolist()
    r["by_position_class"] = {}
    for i, c in enumerate(CLASSES):
        a, b = (Set(raw[x]["S"], raw[x]["K"], raw[x]["U"], slice(i, i + 1)) for x in ("construction", "validation")); own_solution = a.solve(); e = b.S.sum((0, 1, 2))
        r["by_position_class"][c] = {"lock_gain_validation": float(b.gain(O, t).mean()), "t_part": float(b.gain(t=t).mean()), "O_part": float(b.gain(O).mean()), "solved_on_this_class_only": float(b.gain(own_solution["O"], own_solution["t"]).mean()),
                                     "share_of_g2": float(e[at["g2"]] / val.S.sum((0, 1, 2))[at["g2"]]), "share_of_error_energy": float(e[at["e2_t1"]] / val.S.sum((0, 1, 2))[at["e2_t1"]])}
    e = val.S.sum((0, 1, 2)); r["energy"] = {"dc_share_of_error": float(e[at["c2"]] / e[at["e2_t1"]]), "share_of_g2_in_protected_subspace": float(e[at["gu2"]] / e[at["g2"]]), "sse_ratio_t0": float(e[at["e2_t0"]] / e[at["e2_t1"]]),
                                             "sse_ratio_tm1": float(e[at["e2_tm1"]] / e[at["e2_t1"]]), "mu": {a: float(e[at[b]] / e[at["r2"]]) for a, b in (("1", "ev_t1"), ("0", "ev_t0"), ("-1", "ev_tm1"))}}
    whole = lambda s: s.S[..., at["dc"]] + s.S[..., at["z"]] - s.S[..., at["r"]]      # noqa: E731
    r["whole_error_first_order"] = {"budget_area_points_ideal_grid": ci(100 * (advantage(val.U) * whole(val).sum(-1)).mean(1), rng), "budget_area_points_deployed_quantizer": ci(100 * (advantage(val.U) * val.S[..., at["runtime"]].sum(-1)).mean(1), rng),
                                    "log_p_per_trajectory": float(whole(val).sum(-1).mean())}
    g = r["gains"]["O* and t*"]; null = r["nulls_validation"]
    r["gate"] = {"gain": g["validation"][0], "above_refit_null_95": g["validation"][0] > null["construction_utilities_shuffled_and_refitted"]["both"][3], "above_own_null_95": g["validation"][0] > null["validation_utilities_shuffled"]["both"][3],
                 "positive_without_largest_question": g["validation_without_largest_question"] > 0, "new_decoder_selected": bool((t < 0).any())}
    r["gate"]["passed"] = bool(g["validation"][0] > 0 and r["gate"]["above_refit_null_95"] and r["gate"]["above_own_null_95"] and r["gate"]["positive_without_largest_question"])
    return r, {"O": O, "t": t, "h": h}


if __name__ == "__main__":
    raw = load(EXP / "runs/closed_form/stats", "runs/closed_form/traces/m2_main_x4")
    if (np.ptp(raw["construction"]["U"], axis=1) > 0).sum() < 16: raise SystemExit("fewer than 16 informative construction questions: use the reserve (prereg.json)")
    r, lock = report(raw)
    out = EXP / "runs/closed_form/report"; out.mkdir(parents=True, exist_ok=True)
    np.savez(out / "lock.npz", **lock); (out / "local.json").write_text(json.dumps(r, indent=1)); print(json.dumps(r, indent=1))
