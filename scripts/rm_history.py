#!/usr/bin/env python3
"""Section 1 of docs/2026-12-31b/START_HERE.md on the stored native token ids (CPU only, nothing is retokenized).

  python scripts/rm_history.py            writes runs/mechanism/history/{main,extended,rotation}.json

main       docs/2026-12-31b/attached/history.py, unchanged, fed with the native ids
extended   the same matches with (a) equal question weights, (b) the class of the previously seen continuation,
           (c) a control in which the suffix is looked up in ANOTHER question of the same system, (d) a control at
           positions whose 4-token suffix is new, where only the last 2 tokens have occurred before
rotation   the seven M1 runs on the questions all of them solve, cut at the shortest of the seven outputs
"""
from __future__ import annotations

import argparse
import gzip
import importlib.util
import json
import re
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

EXP = Path(__file__).resolve().parents[1]
OUT = EXP / "runs/mechanism/history"
spec = importlib.util.spec_from_file_location("attached_history", EXP / "docs/2026-12-31b/attached/history.py")
attached = importlib.util.module_from_spec(spec)
spec.loader.exec_module(attached)

SETS = {
    "m2_math500": (["runs/e1/m2_bf16", "runs/phase1/m2_bf16_math500_rest"], ["runs/e1/m2_prismquant_c0", "runs/phase1/m2_prismquant_c0_math500_rest"]),
    "m2_aime120": (["runs/aime/m2_bf16"], ["runs/aime/m2_prismquant_c0"]),
    "m1_math500": (["runs/e1/m1_bf16"], ["runs/e1/m1_prismquant_c0"]),
    "m1_aime120": (["runs/aime/m1_bf16"], ["runs/aime/m1_prismquant_c0"]),
    "m3_math500": (["runs/phase1/m3_bf16_math500"], ["runs/phase1/m3_prismquant_c0_math500"]),
    "m3_aime120": (["runs/aime/m3_bf16"], ["runs/aime/m3_prismquant_c0"]),
}
ROTATION = {"BF16": "runs/e1/m1_bf16", "C0": "runs/e1/m1_prismquant_c0", "C1": "runs/e3/m1_prismquant_c1",
            "R1-Haar": "runs/dar/math500/m1_g1r1haar", "R2-Haar": "runs/dar/math500/m1_g1r2haar",
            "R4-Haar": "runs/dar/math500/m1_g1r4haar", "all-Haar": "runs/dar/math500/m1_g1haar"}
CLASSES = ("digit", "operator", "format", "word")
DONORS, SEED, RESAMPLES = 24, 999, 5000


def tokenizer_of(model):
    import sys
    sys.path.insert(0, str(EXP / "scripts"))
    import rq_common as rq
    from transformers import AutoTokenizer
    return AutoTokenizer.from_pretrained(rq.snapshot_path(rq.MODELS[model]["id"]))


def classes_of(tok):
    """Class of every token id: digits only; one arithmetic or relation sign (or its LaTeX name); no letter or digit
    at all (white space, punctuation, braces); everything else is a word."""
    n = len(tok)
    out = np.full(n, 3, dtype=np.int8)
    latex = {"times", "cdot", "div", "frac", "sqrt", "equiv", "leq", "geq", "neq", "pm", "sum", "pmod", "mod"}
    for i, s in enumerate(tok.batch_decode([[i] for i in range(n)])):
        t = s.strip()
        if t.isdigit():
            out[i] = 0
        elif (t and re.fullmatch(r"[+\-*/=<>^×÷·≡≤≥≠±]+", t)) or t.lstrip("\\") in latex:
            out[i] = 1
        elif not re.search(r"[^\W_]", t):
            out[i] = 2
    return out


def load(folders, close):
    rows = {}
    for folder in folders:
        graded = {r["idx"]: r for r in map(json.loads, gzip.open(EXP / folder / "graded_traces.jsonl.gz", "rt"))}
        for path in sorted((EXP / folder).glob("traces*.jsonl")):
            for r in map(json.loads, open(path)):
                ids = r["output_ids"]
                if r["idx"] in rows:
                    assert rows[r["idx"]]["ids"] == ids, (folder, r["idx"], "two different outputs")
                    continue
                g = graded[r["idx"]]
                assert g["problem"] == r["problem"] and g["n_tokens"] == len(ids)
                rows[r["idx"]] = {"idx": r["idx"], "ids": ids, "correct": bool(g["correct"]), "problem": r["problem"],
                                  "think_len": ids.index(close) if close in ids else len(ids), "closed": close in ids,
                                  "output": r["output"], "cut": bool(r["hit_max_new_tokens"])}
    return rows


def matches(y, width=4, new4=False):
    """(band, context, continuation, hit, extendable to the left) of every position with an earlier occurrence, j <= i - 7.
    new4: only positions whose 4-token suffix has no earlier occurrence."""
    y, last, last4, out = tuple(y), {}, {}, []
    for i in range(7 + 4, len(y)):
        last[y[i - 7 - width:i - 7]] = i - 7
        if new4:
            last4[y[i - 11:i - 7]] = i - 7
        ctx = y[i - width:i]
        j = last.get(ctx)
        if j is None or (new4 and y[i - 4:i] in last4):
            continue
        lag = i - j
        out.append((0 if lag < 128 else 1 if lag < 1024 else 2, ctx, y[j], int(y[i] == y[j]),
                    bool(j > width and y[i - width - 1] == y[j - width - 1])))
    return out


def donor_matches(y, donor, width=4):
    """The suffix is looked up in the whole reasoning text of another question; bands do not exist, band = 0."""
    y, last = tuple(y), {}
    donor = tuple(donor)
    for j in range(width, len(donor)):
        last[donor[j - width:j]] = j
    out = []
    for i in range(11, len(y)):
        j = last.get(y[i - width:i])
        if j is not None:
            out.append((0, y[i - width:i], donor[j], int(y[i] == donor[j]), bool(j > width and y[i - width - 1] == donor[j - width - 1])))
    return out


def keyed(rows, strict):
    table = {}
    for band, ctx, token, hit, left in rows:
        if strict and left:
            continue
        s = table.setdefault((band, ctx, token), [0, 0])
        s[0] += 1
        s[1] += hit
    return table


def shared(a, b, classes):
    """[strict 2][band 3][class 4][count, mean BF16, mean C0], sums over the shared keys."""
    out = np.zeros((2, 3, 4, 3))
    for strict in (0, 1):
        ka, kb = keyed(a, strict), keyed(b, strict)
        for key in ka.keys() & kb.keys():
            (na, ca), (nb, cb) = ka[key], kb[key]
            out[strict, key[0], classes[key[2]]] += (1, ca / na, cb / nb)
    return out


def question(job):
    x, y, donors, classes = job
    n = min(x["think_len"], y["think_len"])
    a, b = x["ids"][:n], y["ids"][:n]
    history = shared(matches(a), matches(b), classes)
    # the attached function on the same input must give the same sums
    check = attached.pair(x, y)
    assert np.allclose(check[..., 0], history[..., 0].sum(2)) and np.allclose(check[..., 1:], history[..., 1:].sum(2))
    weak = shared(matches(a, 2, True), matches(b, 2, True), classes)
    other = sum(shared(donor_matches(a, da), donor_matches(b, db), classes) for da, db in donors)
    return history, weak, other


def interval(parts, equal_question):
    """parts [questions, 3] = count, sum BF16, sum C0. Difference C0 - BF16 in points with a bootstrap over questions."""
    rng = np.random.default_rng(SEED)
    index = rng.integers(len(parts), size=(RESAMPLES, len(parts)))
    if equal_question:
        ok = parts[:, 0] > 0
        d = np.where(ok, (parts[:, 2] - parts[:, 1]) / np.maximum(parts[:, 0], 1), np.nan)
        value, boot = np.nanmean(d) if ok.any() else np.nan, np.nanmean(d[index], axis=1)
    else:
        t = parts.sum(0)
        s = parts[index].sum(1)
        with np.errstate(divide="ignore", invalid="ignore"):
            value, boot = (t[2] - t[1]) / t[0], (s[:, 2] - s[:, 1]) / s[:, 0]
    low, high = np.nanquantile(boot, [0.025, 0.975]) if np.isfinite(value) else (np.nan, np.nan)
    r = {"keys": int(parts[:, 0].sum()), "delta": round(100 * float(value), 3), "low": round(100 * float(low), 3), "high": round(100 * float(high), 3)}
    if parts[:, 0].sum():
        r["bf16_rate"] = round(100 * float(parts[:, 1].sum() / parts[:, 0].sum()), 2)
    return {k: (None if isinstance(v, float) and not np.isfinite(v) else v) for k, v in r.items()}


def extended(array, both):
    out = {}
    for s, tag in enumerate(("all", "strict")):
        for b, band in enumerate(attached_bands):
            cell = array[:, s, b]
            entry = {"pooled": interval(cell.sum(1), False), "equal_question": interval(cell.sum(1), True),
                     "both_correct": interval(cell[both].sum(1), False)}
            entry.update({name: interval(cell[:, c], False) for c, name in enumerate(CLASSES)})
            out[f"{tag}|{band}"] = entry
    return out


attached_bands = ("7-127", "128-1023", "1024+")


def rotation(pool, close):
    import sys
    sys.path.insert(0, str(EXP / "scripts"))
    from fr_replay import work
    rows = {name: load([folder], close) for name, folder in ROTATION.items()}
    ids = sorted(rows["C0"])
    solved = [i for i in ids if all(r[i]["correct"] for r in rows.values())]
    short = {i: min(len(r[i]["ids"]) for r in rows.values()) for i in solved}
    out = {"questions": len(solved), "runs": {}}
    accepted = {}
    for name, r in rows.items():
        parts = list(pool.map(work, [(r[i]["ids"][:short[i]], 12) for i in solved], chunksize=8))
        accepted[name] = np.array([p[:, 2].sum() for p in parts], float)
    total = np.array([short[i] for i in solved], float)
    index = np.random.default_rng(SEED).integers(len(solved), size=(RESAMPLES, len(solved)))

    def ci(x, den=None):
        b = x[index].mean(1) if den is None else x[index].sum(1) / den[index].sum(1)
        v = x.mean() if den is None else x.sum() / den.sum()
        return [round(float(v), 4), *(round(float(q), 4) for q in np.quantile(b, [0.025, 0.975]))]

    closed = [k for k, i in enumerate(solved) if all(r[i]["closed"] for r in rows.values())]
    index_c = np.random.default_rng(SEED).integers(len(closed), size=(RESAMPLES, len(closed)))
    out["questions_all_closed"] = len(closed)
    for name, r in rows.items():
        e = {"mean_tokens": round(float(np.mean([len(r[i]["ids"]) for i in solved])), 1),
             "mergeable": ci(100 * accepted[name], total), "mergeable_minus_c0": ci(100 * (accepted[name] - accepted["C0"]), total)}
        think = np.array([r[solved[k]]["think_len"] - rows["C0"][solved[k]]["think_len"] for k in closed], float)
        answer = np.array([len(r[solved[k]]["ids"]) - r[solved[k]]["think_len"] - len(rows["C0"][solved[k]]["ids"]) + rows["C0"][solved[k]]["think_len"] for k in closed], float)
        blocks = np.array([len([p for p in r[solved[k]]["output"].split("</think>")[0].split("\n\n") if p.strip()])
                           - len([p for p in rows["C0"][solved[k]]["output"].split("</think>")[0].split("\n\n") if p.strip()]) for k in closed], float)
        for key, v in (("think_tokens_minus_c0", think), ("answer_tokens_minus_c0", answer), ("paragraphs_minus_c0", blocks)):
            b = v[index_c].mean(1)
            e[key] = [round(float(v.mean()), 1), *(round(float(q), 1) for q in np.quantile(b, [0.025, 0.975]))]
        out["runs"][name] = e
    return out


def main():
    cli = argparse.ArgumentParser()
    cli.add_argument("--workers", type=int, default=11)
    cli.add_argument("--sets", nargs="*", default=list(SETS))
    cli = cli.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    main_table, more = {}, {}
    cache = {}
    with ProcessPoolExecutor(cli.workers) as pool:
        for name in cli.sets:
            model = name[:2]
            if model not in cache:
                tok = tokenizer_of(model)
                cache[model] = (tok.convert_tokens_to_ids("</think>"), classes_of(tok))
            close, classes = cache[model]
            bf, c0 = (load(folders, close) for folders in SETS[name])
            ids = sorted(bf)
            assert ids == sorted(c0)
            main_table[name] = attached.run(bf, c0)
            rng = np.random.default_rng(SEED)
            jobs = []
            for i in ids:
                pick = rng.choice([k for k in ids if k != i], size=min(DONORS, len(ids) - 1), replace=False)
                jobs.append((bf[i], c0[i], [(bf[k]["ids"][:bf[k]["think_len"]], c0[k]["ids"][:c0[k]["think_len"]]) for k in pick], classes))
            rows = list(pool.map(question, jobs, chunksize=2))
            both = np.array([bf[i]["correct"] and c0[i]["correct"] for i in ids])
            history, weak, other = (np.stack(v) for v in zip(*rows))
            more[name] = {"questions": len(ids), "both_correct": int(both.sum()), "history": extended(history, both),
                          "new_suffix_two_tokens": extended(weak, both),
                          "other_question": {k: v for k, v in extended(other, both).items() if k.endswith("7-127")}}
            clean = json.loads(json.dumps(main_table), parse_constant=lambda _c: None)
            (OUT / "main.json").write_text(json.dumps(clean, indent=1))
            (OUT / "extended.json").write_text(json.dumps(more, indent=1))
            m = main_table[name]["all"]
            print(name, "all", np.round(m["all"]["delta_pp"], 2), "strict", np.round(m["exclude_left_extension"]["delta_pp"], 2), flush=True)
        (OUT / "rotation.json").write_text(json.dumps(rotation(pool, cache.get("m1", (151649,))[0]), indent=1))
        print((OUT / "rotation.json").read_text()[:2500])


if __name__ == "__main__":
    main()
