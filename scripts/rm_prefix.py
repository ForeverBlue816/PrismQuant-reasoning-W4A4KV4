#!/usr/bin/env python3
"""Probe positions in real reasoning (section 2A of docs/2026-12-31b/START_HERE.md). CPU, under a minute.

  rm_prefix.py --set m2_aime120 --questions 40 --out data/mechanism/prefix_m2_aime120.jsonl      (local file: holds texts as ids)

For every sampled question both stored outputs (BF16's and C0's) are used, each from its first token and up to the
shorter of the two reasoning parts, so that scripts/rm_measure.py lets both models read identical prefixes with their
own complete caches. Probes of one output, at most --cap per kind, drawn with a fixed seed:

  h0 h1 h2   the last 4 tokens occurred before at distance 7-127, 128-1023, >= 1024 (most recent occurrence)
  n          the last 4 tokens have not occurred before (matched control positions)

  e0 e1 e2   the first digit of the result of an arithmetic equation "expression = number" whose value a second
             program confirms, when the last 4 tokens before it occurred earlier and were followed by a digit; kept in
             full (no cap). lure = that digit differs from the right one, otherwise the old digit is right

Candidates: 0 = the token that followed the previous occurrence (kind n: a token drawn from the history), 1 = another
token of the history with the same class and a similar count, not equal to candidate 0 nor to the token that follows
in the text (kinds e: 1 = the right digit); 2-11 = the ten digits. Labels per probe: lag, length of the common suffix (up to 32), class, count of the token in the history,
number of earlier occurrences of the suffix, and whether the text continued with candidate 0.
"""
from __future__ import annotations

import argparse
import json
import re
from collections import Counter, defaultdict
from fractions import Fraction
from pathlib import Path

import numpy as np

from rm_history import CLASSES, SETS, classes_of, load, tokenizer_of

EXP = Path(__file__).resolve().parents[1]
SEED = 20261231


def probes_of(ids, classes, rng, cap):
    last, times, spots, history, count = {}, Counter(), defaultdict(list), defaultdict(list), Counter()
    for i in range(11, len(ids)):
        j = i - 7                                              # start positions up to i - 7 are visible
        ctx_j = tuple(ids[j - 4:j])
        last[ctx_j] = j
        times[ctx_j] += 1
        ctx = tuple(ids[i - 4:i])
        if ctx in last:
            k = last[ctx]
            lag = i - k
            spots["h0" if lag < 128 else "h1" if lag < 1024 else "h2"].append((i, k, times[ctx]))
        elif i >= 256:
            spots["n"].append((i, -1, 0))
    chosen = []
    for kind, options in sorted(spots.items()):
        pick = rng.choice(len(options), size=min(cap, len(options)), replace=False)
        chosen += [(kind, *options[p]) for p in pick]
    chosen.sort(key=lambda x: x[1])
    out, seen = [], 0
    for kind, i, k, n in chosen:
        while seen < i:
            t = ids[seen]
            if count[t] == 0:
                history[classes[t]].append(t)
            count[t] += 1
            seen += 1
        if k >= 0:
            token = ids[k]
        else:
            token = ids[int(rng.integers(0, i - 7))]
        c, level = classes[token], np.log2(count[token])
        pool = [t for t in history[c] if t != token and t != ids[i] and abs(np.log2(count[t]) - level) <= 1]
        if not pool:
            continue
        other = pool[int(rng.integers(len(pool)))]
        length = 0
        if k >= 0:
            while length < 32 and k - 1 - length >= 0 and ids[k - 1 - length] == ids[i - 1 - length]:
                length += 1
        out.append({"pos": i, "cands": [int(token), int(other)], "kind": kind, "lag": int(i - k) if k >= 0 else 0, "common": length,
                    "class": int(c), "count": int(count[token]), "other_count": int(count[other]), "times": int(n), "hit": int(ids[i] == token)})
    return out


EQUATION = re.compile(r"(?<![\w.,^/)}])(\d+(?:\s*(?:\+|-|−|\*|/|×|·|\\times|\\cdot)\s*\d+)+)\s*=\s*(\d+)(?![\d.,]*\d)")


def equations(ids, tok, digits):
    """Verified equations of one output: index of the first digit of the result."""
    pieces = tok.convert_ids_to_tokens(ids)
    raw = [tok.convert_tokens_to_string([p]) if p is not None else "" for p in pieces]
    raw = ["?" * max(len(r), 1) if "\ufffd" in r else r for r in raw]           # split characters: keep the token, never match
    starts = np.cumsum([0] + [len(r) for r in raw])
    text = "".join(raw)
    out = []
    for m in EQUATION.finditer(text):
        expression = m.group(1).replace("\times", "*").replace("\cdot", "*").replace("×", "*").replace("·", "*").replace("−", "-")
        numbers = re.findall(r"\d+", expression)
        if any(len(n) > 1 and n[0] == "0" for n in numbers) or len(m.group(2)) > 1 and m.group(2)[0] == "0":
            continue
        try:
            value = Fraction(0)
            terms = re.findall(r"([+-]?)\s*(\d+(?:\s*[*/]\s*\d+)*)", expression)
            for sign, term in terms:
                parts = re.findall(r"([*/]?)\s*(\d+)", term)
                t = Fraction(int(parts[0][1]))
                for op, n in parts[1:]:
                    t = t * int(n) if op == "*" else t / int(n)
                value += -t if sign == "-" else t
        except ZeroDivisionError:
            continue
        if value != int(m.group(2)):
            continue
        k = int(np.searchsorted(starts, m.start(2)))
        if starts[k] == m.start(2) and ids[k] in digits:
            out.append(k)
    return out


def equation_probes(ids, tok, digits):
    last, out, where = {}, [], set(equations(ids, tok, set(digits)))
    for i in range(11, len(ids)):
        j = i - 7
        last[tuple(ids[j - 4:j])] = j
        if i in where:
            k = last.get(tuple(ids[i - 4:i]))
            if k is not None and ids[k] in digits:
                lag = i - k
                common = 0
                while common < 32 and k - 1 - common >= 0 and ids[k - 1 - common] == ids[i - 1 - common]:
                    common += 1
                out.append({"pos": i, "cands": [int(ids[k]), int(ids[i])], "kind": "e0" if lag < 128 else "e1" if lag < 1024 else "e2", "lag": lag,
                            "common": common, "class": 0, "count": 0, "other_count": 0, "times": 0, "hit": int(ids[k] == ids[i])})
    return out


def main():
    cli = argparse.ArgumentParser()
    cli.add_argument("--set", required=True, choices=list(SETS))
    cli.add_argument("--questions", type=int, default=40)
    cli.add_argument("--cap", type=int, default=48)
    cli.add_argument("--out", required=True)
    cli = cli.parse_args()
    tok = tokenizer_of(cli.set[:2])
    classes = classes_of(tok)
    close = tok.convert_tokens_to_ids("</think>")
    digits = [tok.convert_tokens_to_ids(str(d)) for d in range(10)]
    bf, c0 = (load(folders, close) for folders in SETS[cli.set])
    prompts = {}
    for folder in SETS[cli.set][0]:
        for path in sorted((EXP / folder).glob("traces*.jsonl")):
            for r in map(json.loads, open(path)):
                prompts[r["idx"]] = (r["prompt"], r["n_prompt_tokens"])
    ids = sorted(bf)
    rng = np.random.default_rng(SEED)
    # both reasoning parts at least 2,048 tokens long, otherwise the long distance does not exist
    usable = [i for i in ids if min(bf[i]["think_len"], c0[i]["think_len"]) >= 2048]
    pick = sorted(int(i) for i in rng.choice(usable, size=min(cli.questions, len(usable)), replace=False))
    total, kinds = 0, Counter()
    path = EXP / cli.out
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as handle:
        for i in pick:
            n = min(bf[i]["think_len"], c0[i]["think_len"])
            text, expected = prompts[i]
            head = tok(text, add_special_tokens=False)["input_ids"]
            assert len(head) == expected, (i, len(head), expected)
            for side, rows in (("bf16", bf), ("c0", c0)):
                body = rows[i]["ids"][:n]
                probes = probes_of(body, classes, np.random.default_rng((SEED, i, side == "c0")), cli.cap)
                probes = sorted(probes + equation_probes(body, tok, digits), key=lambda p: p["pos"])
                for p in probes:
                    p["pos"] += len(head)
                    p["cands"] += digits
                    if p["kind"][0] == "e":
                        kinds[p["kind"] + (" right" if p["hit"] else " lure")] += 1
                    kinds[p["kind"]] += p["kind"][0] != "e"
                last = probes[-1]["pos"] + 1
                full = (head + body)[:last]
                total += len(full)
                handle.write(json.dumps({"id": f"{cli.set}_{i:03d}_{side}", "question": i, "side": side, "prompt_tokens": len(head),
                                         "both_correct": bf[i]["correct"] and c0[i]["correct"], "ids": full, "probes": probes}) + "\n")
    print(cli.set, "usable", len(usable), "questions", len(pick), "tokens", total, dict(kinds), "classes", CLASSES)


if __name__ == "__main__":
    main()
