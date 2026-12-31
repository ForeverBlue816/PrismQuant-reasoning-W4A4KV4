#!/usr/bin/env python3
"""Executable state tasks (section 2B of docs/2026-12-31b/START_HERE.md). A program is run by an executor, its legal
steps are written out as reasoning text, and every place where a variable is read again is labelled by the executor.

Matched pair: two variables x and z hold the same value v when one step uses both. The step (or, for the graph task,
two neighbouring steps) sets x to w != v and leaves z at v. Neither is touched until both are read again, in separate
steps, in random order, after a short, medium or long stretch of other steps. Reading x must give w ("update", old
value v), reading z must give v ("hold", alternative w): the two conditions share both candidate values, the number of
tokens and the words around them. The stretch in between consists of steps of the same program; all of them change
the state on which the final question depends.

Families: register (arithmetic modulo 10), algebra (values substituted into linear expressions), graph (edge relaxation,
kept for transfer). wording 0 is used for development and construction, wording 1 only for validation. Difficulty: the
number of steps and variables, the length of the stretches (--gaps), and --implicit, where the sentence that gives the new
value does not repeat the variable's name.

  python scripts/rm_tasks.py --family register --wording 0 --seed 11 --programs 40 --out data/mechanism/<name>.jsonl
"""
from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

EXP = Path(__file__).resolve().parents[1]
BANDS = ("short", "medium", "long")
# number of other steps between the pair step and the first of the two later reads
GAPS = {"short": (0, 1), "medium": (8, 16), "long": (45, 100)}

READ = {"register": ("{x} is currently {v}", "{x} now contains {v}"),
        "algebra": ("{x} equals {v}", "{x} is worth {v}"),
        "graph": ("{x} sits at {v}", "{x} has label {v}")}


class Text:
    """Reasoning text with the character offset of every read value."""
    def __init__(self):
        self.s, self.reads = "", []

    def add(self, piece):
        self.s += piece

    def read(self, family, wording, x, value, **label):
        phrase = READ[family][wording].format(x=x, v="\0")
        before, after = phrase.split("\0")
        self.s += before
        self.reads.append({"char": len(self.s), "var": x, "value": value, **label})
        self.s += str(value) + after


def names(family, rng, n):
    pool = list("abcdefghjkmnpqrstuvwxyz") if family != "graph" else list("ABCDEFGHJKLMNPQRSTUVWXYZ")
    rng.shuffle(pool)
    return pool[:n]


class Program:
    def __init__(self, family, wording, seed, steps, variables, per_band, gaps=GAPS, implicit=False):
        self.gaps, self.implicit = gaps, implicit
        self.family, self.wording, self.rng = family, wording, random.Random(f"{family}|{wording}|{seed}")
        rng = self.rng
        self.vars = names(family, rng, variables)
        low = 0 if family == "register" else 1
        self.state = {x: rng.randint(low, 9) for x in self.vars}
        if family == "graph":
            self.state = {x: rng.randint(5, 9) for x in self.vars}
            for x in self.vars[:2]:
                self.state[x] = 0
            for x in self.vars[2:5]:
                self.state[x] = rng.randint(1, 3)
        self.start = dict(self.state)
        self.text, self.lines, self.steps, self.step = Text(), [], steps, 0
        self.busy, self.pairs, self.queue = set(), [], []
        self.last = {}                      # variable -> last read value, writes since then, number of reads of that value
        self.run(per_band)

    # ---- one step of each family: `a` is only read, `x` is read and written; value None = any
    def free(self):
        return [v for v in self.vars if v not in self.busy]

    def note(self, x, probe=None):
        value = self.state[x]
        previous = self.last.get(x)
        label = {"step": self.step, "previous": None if previous is None else previous["value"],
                 "writes": None if previous is None else previous["writes"], "seen": 0 if previous is None else previous["seen"],
                 "probe": probe}
        self.text.read(self.family, self.wording, x, value, **label)
        same = previous is not None and previous["value"] == value
        self.last[x] = {"value": value, "writes": 0, "seen": previous["seen"] + 1 if same else 1}

    def write(self, x, value):
        self.state[x] = value
        if x in self.last:
            self.last[x]["writes"] += 1

    def register(self, x, a, target=None, probe=None, flip=False):
        rng, s = self.rng, self.state
        while True:
            p, q, r = rng.randint(2, 4), rng.randint(2, 4), rng.randint(1, 9)
            total = p * s[x] + q * s[a] + r
            if target is None or total % 10 == target:
                break
        self.lines.append(f"{x} <- ({p}{x} + {q}{a} + {r}) mod 10")
        w = self.wording
        self.text.add(f"Step {self.step}: {x} <- ({p}{x} + {q}{a} + {r}) mod 10. " if w == 0 else f"({self.step}) To update {x} with {p}{x} + {q}{a} + {r}: ")
        order = [(x, None if probe is None or probe[0] != x else probe[1]), (a, None if probe is None or probe[0] != a else probe[1])]
        if flip:
            order.reverse()
        self.note(*order[0])
        self.text.add(". " if w == 0 else ", ")
        self.note(*order[1])
        value = total % 10
        tail = ("so the result is" if self.implicit else f"so {x} becomes") if w == 0 else ("and the last digit is" if self.implicit else f"and the last digit gives {x} =")
        self.text.add(f". {p * s[x]} + {q * s[a]} + {r} = {total}, {tail} {value}.\n" if w == 0
                      else f"; the sum is {p * s[x]} + {q * s[a]} + {r} = {total} {tail} {value}.\n")
        self.write(x, value)

    def algebra(self, x, a, target=None, probe=None, flip=False):
        rng, s = self.rng, self.state
        options = [(m, r) for m in (1, 2, 3) for r in range(-9, 10) if r and 1 <= s[x] + m * s[a] + r <= 9
                   and (target is None or s[x] + m * s[a] + r == target)]
        if not options:
            return False
        m, r = rng.choice(options)
        expression = f"{x} + {'' if m == 1 else m}{a} {'+' if r > 0 else '-'} {abs(r)}"
        self.lines.append(f"{x} := {expression}")
        w = self.wording
        self.text.add(f"Line {self.step}: {x} := {expression}. Here " if w == 0 else f"[{self.step}] We need {expression} for the new {x}, where ")
        order = [(x, None if probe is None or probe[0] != x else probe[1]), (a, None if probe is None or probe[0] != a else probe[1])]
        if flip:
            order.reverse()
        self.note(*order[0])
        self.text.add(" and ")
        self.note(*order[1])
        value = s[x] + m * s[a] + r
        sums = f"{s[x]} + {m * s[a]} {'+' if r > 0 else '-'} {abs(r)} = {value}"
        name = "" if self.implicit else (f", the new {x} is {value}" if w == 0 else f", so {x} changes to {value}")
        self.text.add(f". Substituting, {sums}{name}.\n" if w == 0 else f"; that makes {sums}{name}.\n")
        self.write(x, value)
        return True

    def graph(self, x, a, target=None, probe=None, flip=False, stay=False):
        """Edge a -> x with a weight. stay: the weight must not improve x."""
        rng, s = self.rng, self.state
        if stay:
            low = max(1, s[x] - s[a])
            if low > 9:
                return False
            weight = rng.randint(low, min(9, low + 5))
        elif target is not None:
            weight = target - s[a]
            if not 1 <= weight <= 9 or target >= s[x]:
                return False
        else:
            weight = rng.randint(1, 9)
        total = s[a] + weight
        self.lines.append(f"{a} -> {x}, length {weight}")
        w = self.wording
        self.text.add(f"Edge {self.step}: {a} -> {x} of length {weight}. " if w == 0 else f"#{self.step} going from {a} to {x} costs {weight}: ")
        order = [(a, None if probe is None or probe[0] != a else probe[1]), (x, None if probe is None or probe[0] != x else probe[1])]
        if flip:
            order.reverse()
        self.text.add("Node " if w == 0 else "vertex ")
        self.note(*order[0])
        self.text.add(" and node " if w == 0 else ", vertex ")
        self.note(*order[1])
        better = total < s[x]
        if w == 0:
            self.text.add(f". {s[a]} + {weight} = {total}, " + ((f"smaller than {s[x]}, so the label is replaced.\n" if self.implicit else f"smaller than {s[x]}, so {x} drops to {total}.\n") if better else f"not smaller than {s[x]}, no change.\n"))
        else:
            self.text.add(f"; the route gives {s[a]} + {weight} = {total}, " + ((f"which beats {s[x]}.\n" if self.implicit else f"which beats {s[x]}, so {x} gets {total}.\n") if better else f"which does not beat {s[x]}.\n"))
        if better:
            self.write(x, total)
        return True

    # ---- schedule
    def filler(self, probe=None):
        """One step on free variables; with a probe, the probed variable is read (never written) in it."""
        rng = self.rng
        for _ in range(200):
            free = self.free()
            if probe is None:
                x, a = rng.sample(free, 2)
            else:
                x, a = rng.choice(free), probe[0]
            flip = rng.random() < 0.5
            if self.family == "register":
                self.register(x, a, probe=probe, flip=flip)
                return
            if self.family == "algebra" and self.algebra(x, a, probe=probe, flip=flip):
                return
            if self.family == "graph":
                if probe is not None and rng.random() < 0.5 and self.state[a] <= 9:      # the probed node as end of the edge, unchanged
                    if self.graph(a, x, probe=probe, flip=flip, stay=True):
                        return
                elif self.graph(x, a, probe=probe, flip=flip):
                    return
        raise RuntimeError("no legal step")

    def open_pair(self, band):
        """The step that updates x and leaves z. Returns False when no two free variables share a value now."""
        rng, s = self.rng, self.state
        free = self.free()
        if len(free) < 7:
            return False
        same = [(x, z) for x in free for z in free if x != z and s[x] == s[z]]
        rng.shuffle(same)
        for x, z in same[:20]:
            v = s[x]
            if self.family == "register":
                w = rng.choice([k for k in range(10) if k != v])
                self.register(x, z, target=w, flip=rng.random() < 0.5)
            elif self.family == "algebra":
                values = [k for k in range(1, 10) if k != v]
                rng.shuffle(values)
                if not any(self.algebra(x, z, target=w, flip=rng.random() < 0.5) for w in values):
                    continue
                w = s[x]
            else:
                others = [k for k in free if k not in (x, z)]
                choices = [(a, w) for a in others for w in range(1, v) if 1 <= w - s[a] <= 9]
                if not choices:
                    continue
                a, w = rng.choice(choices)
                stays = [k for k in others if k != a and max(1, v - s[k]) <= 9]
                if not stays:
                    continue
                b = rng.choice(stays)
                first = rng.random() < 0.5
                if first:
                    self.graph(z, b, stay=True)
                    self.step += 1
                self.graph(x, a, target=w)
                if not first:
                    self.step += 1
                    self.graph(z, b, stay=True)
            self.busy |= {x, z}
            low, high = self.gaps[band]
            due = self.step + 1 + rng.randint(low, high)
            number = len(self.pairs)
            self.pairs.append({"band": band, "x": x, "z": z, "v": v, "w": w, "step": self.step, "x_first": rng.random() < 0.5})
            order = [(x, "update"), (z, "hold")]
            if not self.pairs[-1]["x_first"]:
                order.reverse()
            between = rng.randint(1, 2)
            self.queue += [(due, number, *order[0]), (due + between, number, *order[1])]
            return True
        return False

    def run(self, per_band):
        rng = self.rng
        plan = [b for b in BANDS for _ in range(per_band)]
        rng.shuffle(plan)
        plan.sort(key=lambda b: b != "long" and rng.random() < 0.6)       # long pairs have to start early enough
        warm = 6
        while self.step < self.steps or self.queue:
            self.step += 1
            self.queue.sort()
            if self.queue and self.queue[0][0] <= self.step:
                _due, number, name, kind = self.queue.pop(0)
                self.filler(probe=(name, {"pair": number, "kind": kind}))
                self.busy.discard(name)
                continue
            if self.step > warm and plan and rng.random() < 0.6:
                room = [b for b in plan if self.step + self.gaps[b][1] < self.steps + 5]
                if not room:
                    plan = []
                elif self.open_pair(room[0]):
                    plan.remove(room[0])
                    continue
            self.filler()

    # ---- the question
    def question(self):
        s, listing = self.start, "\n".join(f"{i}. {line}" for i, line in enumerate(self.lines, 1))
        if self.family == "register":
            head = "Registers hold single digits. Start values: " + ", ".join(f"{x} = {s[x]}" for x in self.vars) + ".\n\nRun these steps in order:\n"
            tail = "\n\nWhat is the sum of all registers after the last step? Carry out every step; before each update state the current values of the registers it uses."
        elif self.family == "algebra":
            head = "The unknowns have these values: " + ", ".join(f"{x} = {s[x]}" for x in self.vars) + ".\n\nRedefine them one after the other (the right side uses the values at that moment):\n"
            tail = "\n\nWhat is the sum of all unknowns at the end? Carry out every line; each time state the values that are substituted."
        else:
            head = "The current distance labels of the nodes are: " + ", ".join(f"{x} = {s[x]}" for x in self.vars) + ".\n\nRelax these directed edges in order (a label is replaced only by a smaller value):\n"
            tail = "\n\nWhat is the sum of all labels after the last edge? Go through every edge and state the current labels of both ends each time."
        return head + listing + tail, sum(self.state.values())

    def record(self, number):
        question, answer = self.question()
        intro = {0: "I will go through the program one step at a time.\n\n", 1: "Let me work through this in order.\n\n"}[self.wording]
        shift = len(intro)
        reads = [{**r, "char": r["char"] + shift} for r in self.text.reads]
        return {"id": number, "family": self.family, "wording": self.wording, "question": question, "answer": answer,
                "text": intro + self.text.s, "reads": reads, "pairs": self.pairs, "steps": len(self.lines), "implicit": self.implicit, "gaps": self.gaps}


def check(record):
    """Independent executor: parses the question alone and compares every read value and the answer."""
    import re
    head, listing = record["question"].split("\n\n")[0], [line.split(". ", 1)[1] for line in record["question"].split("\n") if re.match(r"\d+\. ", line)]
    state = {x: int(v) for x, v in re.findall(r"\b([A-Za-z]) = (\d)", head)}
    seen = {}
    for step, line in enumerate(listing, 1):
        if record["family"] == "register":
            x, p, _x, q, a, r = re.fullmatch(r"(\w) <- \((\d)(\w) \+ (\d)(\w) \+ (\d)\) mod 10", line).groups()
            seen[step] = {x: state[x], a: state[a]}
            state[x] = (int(p) * state[x] + int(q) * state[a] + int(r)) % 10
        elif record["family"] == "algebra":
            x, _x, m, a, sign, r = re.fullmatch(r"(\w) := (\w) \+ (\d?)(\w) ([+-]) (\d)", line).groups()
            seen[step] = {x: state[x], a: state[a]}
            state[x] += int(m or 1) * state[a] + int(sign + r)
        else:
            a, x, length = re.fullmatch(r"(\w) -> (\w), length (\d)", line).groups()
            seen[step] = {x: state[x], a: state[a]}
            state[x] = min(state[x], state[a] + int(length))
    assert sum(state.values()) == record["answer"]
    previous = {}
    for r in record["reads"]:
        assert seen[r["step"]][r["var"]] == r["value"] == int(record["text"][r["char"]]), r
        assert r["previous"] == previous.get(r["var"]), r
        previous[r["var"]] = r["value"]
    for number, pair in enumerate(record["pairs"]):
        hits = {r["probe"]["kind"]: r for r in record["reads"] if r["probe"] and r["probe"]["pair"] == number}
        assert set(hits) == {"update", "hold"} and pair["v"] != pair["w"]
        assert hits["update"]["value"] == pair["w"] and hits["update"]["previous"] == pair["v"] and hits["update"]["writes"] == 1
        assert hits["hold"]["value"] == pair["v"] == hits["hold"]["previous"]


def main():
    cli = argparse.ArgumentParser()
    cli.add_argument("--family", required=True, choices=list(READ))
    cli.add_argument("--wording", type=int, default=0)
    cli.add_argument("--seed", type=int, required=True)
    cli.add_argument("--programs", type=int, default=40)
    cli.add_argument("--steps", type=int, default=150)
    cli.add_argument("--variables", type=int, default=20)
    cli.add_argument("--per-band", type=int, default=4)
    cli.add_argument("--gaps", type=int, nargs=6, help="low and high number of steps for short, medium, long")
    cli.add_argument("--implicit", action="store_true")
    cli.add_argument("--out", required=True)
    cli = cli.parse_args()
    path = EXP / cli.out
    path.parent.mkdir(parents=True, exist_ok=True)
    gaps = {b: tuple(cli.gaps[2 * k:2 * k + 2]) for k, b in enumerate(BANDS)} if cli.gaps else GAPS
    count = {}
    with open(path, "w") as handle:
        for k in range(cli.programs):
            record = Program(cli.family, cli.wording, cli.seed * 100000 + k, cli.steps, cli.variables, cli.per_band, gaps, cli.implicit).record(k)
            record["name"] = f"{path.stem}_{k:04d}"
            check(record)
            for pair in record["pairs"]:
                count[pair["band"]] = count.get(pair["band"], 0) + 1
            handle.write(json.dumps(record) + "\n")
    print(cli.out, cli.programs, "programs, pairs", count)


if __name__ == "__main__":
    main()
