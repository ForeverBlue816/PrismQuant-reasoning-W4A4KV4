#!/usr/bin/env python3
"""CPU analysis of the one-bit study (docs/2026-12-30, rules in configs/one_bit/prereg.json).
  tune    -> configs/one_bit/lock_temperature.json (temperature of the study, one cold + one hot pair)
  screen  -> runs/one_bit/report/{screen.json, codes.json}: codes chosen on the construction set, scored on the screening set
Gains are in percentage points of Pass@2 (two runs of at most 16,384 new tokens), averaged over questions."""
import gzip, json, sys, time
from itertools import combinations
from pathlib import Path
import numpy as np
EXP = Path(__file__).resolve().parents[2]; sys.path[:0] = [str(EXP / "docs/2026-12-30/kit"), str(EXP / "scripts")]
import bitcode as kit
from ob_core import random_context
BUDGET, BUDGETS, PERMS, BOOT, SEED = 16384, (4096, 8192, 16384), 2000, 20000, 20261230
CONTEXTS = ("int4", "entropy", "entropy_level", "none", "random")


def load(run, data, sets=None):
    rows = [r for r in map(json.loads, open(EXP / data)) if sets is None or r["set"] in sets]
    graded = {r["idx"]: r for r in map(json.loads, gzip.open(EXP / run / "graded_traces.jsonl.gz", "rt"))}
    return [[graded[r["idx"]] for r in rows[i:i + 4]] for i in range(0, len(rows), 4)]


def outcome(q, budget):      # correct and ended by itself within the budget; time to the end or inf
    ended = np.array([[not r["hit_max_new_tokens"] and r["n_tokens"] <= budget for r in x] for x in q]); n = np.array([[r["n_tokens"] for r in x] for x in q], float)
    return (np.array([[bool(r["correct"]) for r in x] for x in q]) & ended).astype(float), np.where(ended, n, np.inf)


def entropy_threshold(con):      # splits the coded steps of the construction set into halves
    return float(np.median([x["ob"]["H"] for row in con for x in row if x.get("ob")]))


def features(q, context, level=None):
    Z = np.zeros((len(q), 4, 16))
    for a, x in enumerate(q):
        for b, r in enumerate(x):
            e = r.get("ob")
            if e is None: continue
            c = {"int4": e["c_int4"], "entropy": e["c_entropy"], "entropy_level": int(level is not None and e["H"] > level), "none": 0, "random": random_context(r["seed"], r["idx"])}[context]
            Z[a, b, 8 * c:8 * c + 8] = e["z"]
    return Z


BOOK = kit.book(); BOOK_NONE = np.array([np.r_[w, w] for w in BOOK[:, :8][np.sort(np.unique(BOOK[:, :8], axis=0, return_index=True)[1])]])      # 2,450 codes; 35 words without a context


def best(M, context):
    book = BOOK_NONE if context == "none" else BOOK
    s = np.einsum("bi,ij,bj->b", book, M.mean(0), book); k = int(np.argmax(s))
    return book[k], float(s[k])


def pairs(a, b=None):      # mean over pairs of samples; b None: ordered pairs i != j of the same four
    return (a.sum(1) ** 2 - (a ** 2).sum(1)) / 12 if b is None else a.mean(1) * b.mean(1)


def first_finish(Y, L, Y2=None, L2=None):
    same = Y2 is None; Y2, L2 = (Y, L) if same else (Y2, L2)
    x, y = L[:, :, None], L2[:, None, :]; a, b = Y[:, :, None], Y2[:, None, :]
    R = np.where(x < y, a, np.where(x > y, b, .5 * (a + b)))
    return (R * (1 - np.eye(4))).sum((1, 2)) / 12 if same else R.mean((1, 2))


def ci(x, rng, levels=(2.5, 97.5)):
    m = x[rng.integers(0, len(x), (BOOT, len(x)))].mean(1)
    return [float(x.mean()), *map(float, np.percentile(m, levels))]


def tune():
    rng, temps, r = np.random.default_rng(SEED), (.6, .75, .85), {"budget_per_run": BUDGET, "same": {}, "cold_hot": {}}
    data = {t: outcome(load(f"runs/one_bit/tune_t{int(100 * t)}", "data/one_bit/m1_tune_x4.jsonl"), BUDGET) for t in temps}
    for t, (Y, L) in data.items():
        r["same"][str(t)] = {"pass2": ci(100 * (1 - pairs(1 - Y)), rng), "single": float(100 * Y.mean()), "first_finish": float(100 * first_finish(Y, L).mean()), "not_ended": float(100 * np.isinf(L).mean())}
    for a, b in combinations(temps, 2):
        r["cold_hot"][f"{a}+{b}"] = {"pass2": ci(100 * (1 - pairs(1 - data[a][0], 1 - data[b][0])), rng), "first_finish": float(100 * first_finish(*data[a], *data[b]).mean())}
    key = lambda d: max(d, key=lambda k: (round(d[k]["pass2"][0], 9), round(d[k]["first_finish"], 9), -float(k.split("+")[0])))      # noqa: E731
    r["temperature"], r["cold_hot_pair"] = float(key(r["same"])), [float(v) for v in key(r["cold_hot"]).split("+")]
    r["written"] = time.strftime("%F %T")
    path = EXP / "configs/one_bit/lock_temperature.json"
    if path.exists(): raise SystemExit("the temperature is locked")
    path.write_text(json.dumps(r, indent=1) + "\n"); print(json.dumps(r, indent=1))


def screen(con, val, perms=PERMS):
    rng = np.random.default_rng(SEED); r, codes, gains = {"sets": {}, "methods": {}}, {}, {}
    for name, q in (("construction", con), ("screening", val)):
        Y, L = outcome(q, BUDGET); e = [x["ob"] for row in q for x in row if x.get("ob")]; p = Y.mean(1)
        r["sets"][name] = {"questions": len(q), "single": float(100 * Y.mean()), "pass2_same_temperature": float(100 * (1 - pairs(1 - Y)).mean()), "first_finish": float(100 * first_finish(Y, L).mean()), "mean_tokens": float(np.mean([x["n_tokens"] for row in q for x in row])),
                           "questions_with_both_outcomes": int(((p > 0) & (p < 1)).sum()), "coded_share": len(e) / Y.size, "coded_step_median": float(np.median([x["t"] for x in e])), "largest_probability_median": float(np.median([x["pmax"] for x in e])),
                           "context_int4_high": float(np.mean([x["c_int4"] for x in e])), "context_entropy_high": float(np.mean([x["c_entropy"] for x in e])), "contexts_agree": float(np.mean([x["c_int4"] == x["c_entropy"] for x in e])),
                           "limit_of_any_bit_p(1-p)": float(100 * (pairs(Y, None) * -1 + Y.mean(1)).mean())}
    Yc, Lc = outcome(con, BUDGET); Yv, Lv = outcome(val, BUDGET); order = lambda Y, L: (lambda o: (np.take_along_axis(Y, o, 1), np.take_along_axis(L, o, 1)))(np.argsort(rng.random(Y.shape), 1))      # noqa: E731
    level = r["entropy_level_threshold"] = entropy_threshold(con)
    for k in CONTEXTS:
        Zc, Zv = features(con, k, level), features(val, k, level); Mc, _ = kit.moments(Zc, Yc, Lc); Mv, Fv = kit.moments(Zv, Yv, Lv)
        code, top = best(Mc, k); g = 100 * kit.evaluate(code, Mv); gains[k], codes[k] = g, code.astype(int).tolist(); big = int(np.argmax(np.abs(g)))
        refit, own, top_null = [], [], []
        for _ in range(perms):
            Mp, _f = kit.moments(Zc, *order(Yc, Lc)); cp, sp = best(Mp, k); refit.append(100 * kit.evaluate(cp, Mv).mean()); top_null.append(100 * sp)
            own.append(100 * kit.evaluate(code, kit.moments(Zv, *order(Yv, Lv))[0]).mean())
        loo = [100 * kit.evaluate(best(np.delete(Mc, i, 0), k)[0], Mv).mean() for i in range(len(Mc))]
        m = r["methods"][k] = {"code": codes[k], "construction": 100 * top, "construction_null_95": float(np.percentile(top_null, 95)), "p_construction": float((1 + np.sum(np.array(top_null) >= 100 * top)) / (1 + perms)), "screening": ci(g, rng),
             "without_largest_question": float(np.delete(g, big).mean()), "refit_null_mean_95": [float(np.mean(refit)), float(np.percentile(refit, 95))], "own_null_mean_95": [float(np.mean(own)), float(np.percentile(own, 95))],
             "p_refit": float((1 + np.sum(np.array(refit) >= g.mean())) / (1 + perms)), "p_own": float((1 + np.sum(np.array(own) >= g.mean())) / (1 + perms)), "leave_one_out_of_construction_min_max": [float(min(loo)), float(max(loo))],
             "first_finish": ci(100 * kit.evaluate(code, Fv), rng), "ceiling_any_code_even_per_question": ci(100 * 16 * np.trace(Mv, axis1=1, axis2=2), rng),
             "other_budgets": {str(b): ci(100 * kit.evaluate(code, kit.moments(Zv, *outcome(val, b))[0]), rng) for b in BUDGETS if b != BUDGET}}
        print(k, json.dumps({x: m[x] for x in ("construction", "screening", "p_refit", "p_own")}), flush=True)
    d = {f"int4_minus_{k}": ci(gains["int4"] - gains[k], rng, (5, 95)) for k in CONTEXTS[1:]}; r["paired_differences_mean_5_95"] = d
    # does the code length carry information on the outcome beyond the entropy? within-question covariances, both sets together
    f = {n: np.array([[(x["ob"][a] - x["ob"][b]) if x.get("ob") else np.nan for x in row] for row in con + val]) for n, a, b in (("L", "L", "L_median"), ("H", "H", "H_median"))}
    Y = np.r_[Yc, Yv]; ok = ~np.isnan(f["L"]).any(1); c = lambda x: x[ok] - x[ok].mean(1, keepdims=True)      # noqa: E731
    l, h, y = c(f["L"]), c(f["H"]), c(Y); res = lambda a, b: a - (a * b).sum() / (b * b).sum() * b      # noqa: E731
    def corr(a, b):
        num, da, db = (a * b).sum(1), (a * a).sum(1), (b * b).sum(1); i = rng.integers(0, len(a), (BOOT, len(a))); v = num[i].sum(1) / np.sqrt(da[i].sum(1) * db[i].sum(1))
        return [float(num.sum() / np.sqrt(da.sum() * db.sum())), *map(float, np.percentile(v, [2.5, 97.5]))]
    r["within_question_correlation"] = {"questions": int(ok.sum()), "code_length_with_correct": corr(l, y), "entropy_with_correct": corr(h, y), "code_length_with_entropy": corr(l, h), "code_length_with_correct_given_entropy": corr(res(l, h), res(y, h))}
    m = r["methods"]["int4"]; gate = {"gain_positive": m["screening"][0] > 0, "above_refit_null_95": m["screening"][0] > m["refit_null_mean_95"][1], "above_own_null_95": m["screening"][0] > m["own_null_mean_95"][1],
                                     "positive_without_largest_question": m["without_largest_question"] > 0, "better_than_entropy_one_sided_95": d["int4_minus_entropy"][1] > 0, "better_than_entropy_level_one_sided_95": d["int4_minus_entropy_level"][1] > 0}
    r["gate"] = {**{k: bool(v) for k, v in gate.items()}, "passed": bool(all(gate.values()))}
    return r, codes


def pair():
    """Section 5, step 4: two real runs a question on the fresh questions."""
    rng, r, v = np.random.default_rng(SEED), {"budget_per_run": BUDGET, "pairs": {}, "differences": {}}, {}
    def one(name):
        g = {x["idx"]: x for x in map(json.loads, gzip.open(EXP / f"runs/one_bit/pair_{name}/graded_traces.jsonl.gz", "rt"))}; q = [[g[i]] for i in sorted(g)]; Y, L = outcome(q, BUDGET)
        meta = [json.loads(p.read_text()) for p in sorted((EXP / f"runs/one_bit/pair_{name}").glob("meta.u*.json"))]
        return sorted(g), Y[:, 0], L[:, 0], np.array([x[0]["n_tokens"] for x in q], float), float(np.mean([x[0].get("ob") is not None for x in q])), sum(m["seconds"] / m["workers_on_the_card"] for m in meta), max(m["peak_gb"] for m in meta)
    for name, a, b in (("same", "same_a", "same_b"), ("cold_hot", "cold", "hot"), ("entropy", "entropy_plus", "entropy_minus"), ("int4", "int4_plus", "int4_minus")):
        (i, Y, L, n, ca, sa, ga), (j, Y2, L2, n2, cb, sb, gb) = one(a), one(b); assert i == j
        v[name] = {"pass2": 100 * np.maximum(Y, Y2), "first_finish": 100 * np.where(L < L2, Y, np.where(L2 < L, Y2, .5 * (Y + Y2))), "single": 50 * (Y + Y2), "tokens_of_both": n + n2, "rounds_to_first_finish": np.minimum(np.minimum(L, L2), BUDGET)}
        r["pairs"][name] = {**{k: ci(x, rng) for k, x in v[name].items()}, "coded_share": [ca, cb], "gpu_seconds": sa + sb, "peak_gb": max(ga, gb)}
    for a, b in (("int4", "same"), ("int4", "entropy"), ("int4", "cold_hot"), ("entropy", "same"), ("cold_hot", "same")): r["differences"][f"{a}_minus_{b}"] = {k: ci(v[a][k] - v[b][k], rng) for k in v[a]}
    (EXP / "runs/one_bit/report/pair.json").write_text(json.dumps(r, indent=1) + "\n"); print(json.dumps(r["differences"]["int4_minus_same"]))


if __name__ == "__main__":
    if sys.argv[1] == "tune": tune()
    elif sys.argv[1] == "pair": pair()
    else:
        out = EXP / "runs/one_bit/report"; out.mkdir(parents=True, exist_ok=True); T = json.loads((EXP / "configs/one_bit/lock_temperature.json").read_text()); sets = [load(f"runs/one_bit/main_t{round(100 * T['temperature'])}", "data/one_bit/m1_main_x4.jsonl", (s,)) for s in ("construction", "screening")]
        r, codes = screen(*sets); (out / "codes.json").write_text(json.dumps(codes, indent=1) + "\n"); 
        if r["gate"]["passed"]:      # the paired runs on the fresh questions: own seeds, frozen here
            t, (cold, hot) = T["temperature"], T["cold_hot_pair"]
            e = max(("entropy", "entropy_level"), key=lambda k: r["methods"][k]["construction"]); arm = lambda k: {"context": k, "code": codes[k], **({"threshold": r["entropy_level_threshold"]} if k == "entropy_level" else {})}      # noqa: E731
            runs = [{"name": "same_a", "T": t}, {"name": "same_b", "T": t}, {"name": "cold", "T": cold}, {"name": "hot", "T": hot}] + [{"name": f"{label}_{n}", "T": t, "arm": {**arm(k), "branch": b}} for label, k in (("entropy", e), ("int4", "int4")) for n, b in (("plus", 1), ("minus", -1))]
            (EXP / "configs/one_bit/lock_arms.json").write_text(json.dumps({"written": time.strftime("%F %T"), "runs": [{**x, "seed": 3001 + i} for i, x in enumerate(runs)]}, indent=1) + "\n")
        (out / "screen.json").write_text(json.dumps(r, indent=1) + "\n"); print(json.dumps(r["gate"]))
