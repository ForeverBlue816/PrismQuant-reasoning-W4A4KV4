#!/usr/bin/env python3
"""Where does the noise of A4 do its damage, and do a few precise tokens repair it? Teacher forced on held-out BF16 text:
bf16_run.py scripts/gq_second_look.py --model m2 --tag gqC --rows data/gq/m2_kl16.jsonl --out runs/gq/second_look/m2_gqC

A `second look` at a token runs every linear of its forward pass on A4(x) and again on A4(x - A4(x)): two passes of the
4-bit multiplier, nothing else changes (W4, KV4, codes of all other tokens). Positions are input positions: position t
produces the distribution of token t + 1 and the keys and values of token t.

  none        A4 for every token
  all         second look at every token
  float       A4 off (weights and KV stay 4-bit)
  rand10/90   a random 10% / 90% of the tokens looked at twice (the same tokens: the two sets are complementary)
              -> precise now, noisy memory: the chosen tokens of rand10; noisy now, precise memory: the others of rand90
  selfXX      the XX% of positions with the highest entropy under `none`
  prevXX      the XX% whose previous position has the highest entropy (known before the token is computed)
  typeXX      token types with the highest mean KL under `none` in the other sequences, up to XX% of the positions
  randXX      as many random tokens
  wbN         clean memory (configs/gq/clean_memory.json): blocks of N tokens run with A4 and are measured, then run again
              with a second look at every token, which writes their keys and values; wbN+selfXX: both;
              wbN+layers:a-b: the first run of a block looks twice in these layers
  site:x      second look at every token in the linears x = q, kv, o, gateup or down; layers:a-b in these layers
              lists and sites: layers:3,12-15:gateup; `each`: one pass per layer, named layers:0, layers:1, ...
  topK        the K best layers of configs/gq/depth_choice.json (topK:gateup: only there), lowK the K worst
  g32:<list>  no second look: A4 with a range for every 32 numbers, not 128, in the layers of the list, topK or all
  noise       as `none`; noise.<id>.json gets the relative A4 error of every layer and input
  sign        every A4 error multiplied by a random sign: same size, no structure
Per position and pass: kl to BF16, entropy, own (probability of the written token), copy8 (sampler probability of
continuing after 8 repeated tokens), agree; chosen_<pass>: the tokens looked at twice."""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch

BORN = time.time()
HERE = Path(__file__).resolve().parent
EXP = HERE.parent
sys.path.insert(0, str(HERE))
import dar_runtime  # noqa: E402
import gq_core  # noqa: E402
import r2_measure as r2  # noqa: E402
import rm_measure as rm  # noqa: E402
import rq_common as rq  # noqa: E402

CHUNK = 1024


def layer_set(text):
    """{3, 12, 13} of 3,12-13; topK and lowK from configs/gq/depth_choice.json; all: None"""
    if text == "all":
        return None
    if text[:3] in ("top", "low"):
        order = json.loads((EXP / "configs/gq/depth_choice.json").read_text())["order"]
        return set(order[:int(text[3:])] if text[:3] == "top" else order[-int(text[3:]):])
    return {k for part in text.split(",") for k in range(int(part.split("-")[0]), int(part.split("-")[-1]) + 1)}


def wrap(parent_of):
    def build(parent):
        class Look(gq_core.wrap(parent_of)(parent)):
            twice, sign = None, None                  # mask of the positions of this call; generator of the signs
            only_sites = only_layers = part_of = None   # second look in these linears and layers only
            fine, tally = (), None                      # layers with groups of 32; errors by (layer, input)

            def quantize_input(self, module, inputs):
                layer, kind = self.kind_of[id(module)]
                if self.tally is not None:
                    x, y = inputs[0], super().quantize_input(module, inputs)[0]
                    a, b = ((y.float() - x.float()) ** 2).sum(), (x.float() ** 2).sum()
                    old = self.tally.get((layer, self.part_of[id(module)]), (0.0, 0.0))
                    self.tally[layer, self.part_of[id(module)]] = (old[0] + float(a), old[1] + float(b))
                    return (y,) + inputs[1:]
                group = 32 if self.fine is None or layer in self.fine else 128
                if kind in self.a_float or (self.twice is None and self.sign is None and group == 128):
                    return super().quantize_input(module, inputs)
                x, precise = inputs[0], True
                if self.only_sites is not None:
                    precise = self.part_of[id(module)] in self.only_sites
                if self.only_layers is not None:
                    precise = precise and layer in self.only_layers
                key = (id(x), x.shape, layer, kind, precise, group)
                if getattr(self, "_seen", (None,))[0] == key:          # q, k and v (gate and up) read one tensor
                    return (self._seen[1],) + inputs[1:]
                y = gq_core.a4(x, group=group, mode="min")
                if self.sign is not None:
                    flip = torch.randint(0, 2, x.shape, device=x.device, generator=self.sign).to(torch.float32) * 2 - 1
                    y = (x.float() + (y.float() - x.float()) * flip).to(x.dtype)
                elif precise and self.twice is not None and bool(self.twice.any()):
                    part = x[:, self.twice].float()
                    first = y[:, self.twice].float()
                    y = y.clone()
                    y[:, self.twice] = (first + gq_core.a4(part - first, mode="min")).to(x.dtype)
                self._seen = (key, y)
                return (y,) + inputs[1:]
        return Look
    return build


def last_copy(ids, size=8):
    last, target = {}, np.full(len(ids) + 1, -1)
    for t in range(size, len(ids)):
        g = tuple(ids[t - size:t])
        if g in last:
            target[t] = ids[last[g]]
        last[g] = t
    return target[:-1]


@torch.inference_mode()
def main():
    cli = argparse.ArgumentParser()
    cli.add_argument("--model", default="m2")
    cli.add_argument("--tag", required=True)
    cli.add_argument("--rows", required=True)
    cli.add_argument("--passes", nargs="+", default=["all", "float", "rand10", "rand90", "self10", "self20", "self40", "prev20", "prev40", "type20", "type40", "rand20", "rand40", "sign"])
    cli.add_argument("--limit", type=int)
    cli.add_argument("--skip", type=int, default=0, help="leave out the first rows")
    cli.add_argument("--minutes", type=float, default=1e9)
    cli.add_argument("--base", help="folder with the base_*.npz of an earlier run of the same tag")
    cli.add_argument("--out", required=True)
    cli = cli.parse_args()
    out = EXP / cli.out
    out.mkdir(parents=True, exist_ok=True)
    rows = [json.loads(line) for line in open(EXP / cli.rows)][:cli.limit][cli.skip:]
    settings = rq.MODELS[cli.model]["sampling"]
    reference = r2.load_reference(argparse.Namespace(model=cli.model), "default")
    net, hooks, info = dar_runtime.load(cli.model, cli.tag, float_weights=False, wrap=wrap(rm.tail_attention))
    (out / "meta.json").write_text(json.dumps({"command": " ".join(sys.argv), "quantized": info, **rq.environment_record()}, indent=1, default=str))

    cli.passes = [n for p in cli.passes for n in ([f"layers:{i}" for i in range(len(net.model.layers))] if p == "each" else [p])]
    hooks.part_of = {id(m): n for block in net.model.layers for n, m in (("q", block.self_attn.q_proj), ("k", block.self_attn.k_proj), ("v", block.self_attn.v_proj), ("o", block.self_attn.o_proj),
                                                                          ("gate", block.mlp.gate_proj), ("up", block.mlp.up_proj), ("down", block.mlp.down_proj))}

    def run(model, ids, twice=None, sign=None):
        """Hidden states of all positions but the last; chunked, one pass."""
        step, got = r2.Stepper(model), []
        for a in range(0, len(ids) - 1, CHUNK):
            b = min(a + CHUNK, len(ids) - 1)
            if model is net:
                hooks.twice, hooks.sign, hooks._seen = None if twice is None else torch.tensor(twice[a:b], device="cuda"), sign, (None,)
            got.append(step(ids[a:b].unsqueeze(0), a))
        return torch.cat(got)

    def clean_memory(ids, size, twice=None, layers=None):
        """Every block twice: noisy for the measurement, then precise for the cache."""
        step, got = r2.Stepper(net), []
        for a in range(0, len(ids) - 1, size):
            b = min(a + size, len(ids) - 1)
            for precise in (False, True):
                if precise:
                    step.cache.crop(a)
                    hooks.mx_cache = {}
                mask = np.ones(b - a, bool) if precise or layers else np.zeros(b - a, bool) if twice is None else twice[a:b]
                hooks.only_layers = None if precise else layers
                hooks.twice, hooks.sign, hooks._seen = torch.tensor(mask, device="cuda"), None, (None,)
                hidden = step(ids[a:b].unsqueeze(0), a)
                if not precise:
                    got.append(hidden)
        return torch.cat(got)

    def measures(hidden, truth, ids, copy, first):
        """Arrays over the positions first-1 ... end, which predict the tokens first ... end."""
        parts = []
        for a in range(first - 1, len(ids) - 1, 256):
            b = min(a + 256, len(ids) - 1)
            p = torch.log_softmax(reference.lm_head(truth[a:b]).float(), -1)
            q = torch.log_softmax(net.lm_head(hidden[a:b]).float(), -1) if hidden is not None else p
            want, again = ids[a + 1:b + 1].cuda().unsqueeze(1), torch.tensor(copy[a + 1:b + 1], device="cuda")
            s = rm.sampled(q, settings)
            part = {"kl": (p.exp() * (p - q)).sum(-1), "entropy": -(q.exp() * q).sum(-1), "own": q.exp().gather(1, want).squeeze(1),
                    "agree": (p.argmax(-1) == q.argmax(-1)).float(), "copy8": torch.where(again >= 0, s.gather(1, again.clamp_min(0).unsqueeze(1)).squeeze(1), -1.0)}
            parts.append({k: v.float().cpu().numpy() for k, v in part.items()})
        return {k: np.concatenate([x[k] for x in parts]) for k in parts[0]}

    def switch(name):
        hooks.set_policy(float_layers=())
        hooks.a_float = set(rm.ALL) if name == "float" else set()
        dar_runtime._STATE["k_float"] = False
        where, _, site = (name[5 if name.startswith("site:") else 7:] if name.startswith(("site:", "layers:")) else name if name[:3] in ("top", "low") else "").partition(":")
        where, site = ("", where) if name.startswith("site:") else (where, site)
        hooks.only_sites = {"q": {"q"}, "kv": {"k", "v"}, "o": {"o"}, "gateup": {"gate", "up"}, "down": {"down"}}[site] if site else None
        hooks.only_layers = layer_set(where) if where else None
        hooks.fine = layer_set(name[4:]) if name.startswith("g32:") else ()
        hooks.tally = {} if name == "noise" else None
        hooks.mx_cache, hooks.slow, hooks.verify = {}, False, False

    base = {}                                                                          # stage 1: BF16 and `none`
    for row in rows:
        file = (EXP / cli.base if cli.base else out) / f"base_{row['id']}.npz"
        if not file.exists():
            begin, ids, copy = time.time(), torch.tensor(row["ids"]), last_copy(row["ids"])
            truth = run(reference, ids)
            switch("none")
            store = {f"{k}_none": v for k, v in measures(run(net, ids), truth, ids, copy, row["first"]).items()}
            store.update({f"{k}_bf16": v for k, v in measures(None, truth, ids, copy, row["first"]).items() if k != "kl"})
            store.update(copy_target=copy[row["first"]:], wrote=np.array(row["ids"][row["first"]:]))
            tmp = out / f".{row['id']}.tmp.npz"
            np.savez_compressed(tmp, **store)
            os.replace(tmp, file)
            print(f"[look] base {row['id']} {time.time() - begin:.0f}s kl {store['kl_none'].mean():.4f}", flush=True)
        base[row["id"]] = dict(np.load(file))

    def choose(name, row, rng):
        """Mask over all positions of the sequence."""
        b, first, n = base[row["id"]], row["first"], len(row["ids"])
        kind, share = name[:4], int(name[4:]) / 100
        mask = np.zeros(n, bool)
        m = n - first                                                                  # positions first-1 ... n-2
        if kind == "rand":
            mask[first - 1:n - 1] = rng.random(m) < share
            return mask
        if kind in ("self", "prev"):
            e = b["entropy_none"] if kind == "self" else np.concatenate([[np.inf], b["entropy_none"][:-1]])
        else:
            total, count = {}, {}
            for other in rows:
                if other["id"] != row["id"]:
                    for token, kl in zip(other["ids"][other["first"] - 1:-1], base[other["id"]]["kl_none"]):
                        total[token], count[token] = total.get(token, 0) + float(kl), count.get(token, 0) + 1
            e = np.array([(total.get(t, 0) + 0.1 * 5) / (count.get(t, 0) + 5) for t in row["ids"][first - 1:-1]]) + 1e-9 * rng.random(m)
        mask[first - 1:n - 1] = e >= np.partition(e, m - max(1, int(round(share * m))))[m - max(1, int(round(share * m)))]
        return mask

    longest = 0
    for number, row in enumerate(rows):                                                 # stage 2
        file = out / f"{row['id']}.npz"
        if file.exists():
            continue
        begin = time.time()
        if begin - BORN + 1.15 * longest > 60 * cli.minutes:
            print("[look] time budget used", flush=True)
            return
        ids, copy = torch.tensor(row["ids"]), last_copy(row["ids"])
        truth, store, draw = run(reference, ids), {}, np.random.default_rng([7, number]).random(len(ids))
        for name in cli.passes:
            switch(name)
            twice = sign = None
            if name == "noop":                                                       # the new code path without a chosen token: has to equal `none`
                twice = np.zeros(len(ids), bool)
            elif name == "all" or name.startswith(("site:", "layers:", "top", "low")):
                twice = np.ones(len(ids), bool)
            elif name in ("rand10", "rand90"):
                twice = draw < 0.1 if name == "rand10" else draw >= 0.1
            elif name == "sign":
                sign = torch.Generator("cuda").manual_seed(number)
            elif name.startswith("wb"):
                twice = choose(name.split("+")[1], row, None) if "+self" in name else None
            elif name not in ("float", "noise") and not name.startswith("g32:"):
                twice = choose(name, row, np.random.default_rng([11, number, cli.passes.index(name)]))
            hidden = clean_memory(ids, int(name[2:].split("+")[0]), twice, layer_set(name.split("+layers:")[1]) if "+layers:" in name else None) if name.startswith("wb") else run(net, ids, twice, sign)
            if name == "noise":
                (out / f"noise.{row['id']}.json").write_text(json.dumps({f"{i}.{part}": (a / b) for (i, part), (a, b) in sorted(hooks.tally.items())}))
            store.update({f"{k}_{name}": v for k, v in measures(hidden, truth, ids, copy, row["first"]).items()})
            if twice is not None:
                store[f"chosen_{name}"] = twice[row["first"] - 1:-1]
        tmp = out / f".{row['id']}.tmp.npz"
        np.savez_compressed(tmp, **store)
        os.replace(tmp, file)
        longest = max(longest, time.time() - begin)
        print(f"[look] {row['id']} {time.time() - begin:.0f}s " + " ".join(f"{n} {store[f'kl_{n}'].mean():.4f}" for n in cli.passes), flush=True)
    (out / "DONE").write_text(time.strftime("%F %T"))


if __name__ == "__main__":
    main()
