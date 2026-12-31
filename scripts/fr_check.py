#!/usr/bin/env python3
"""Tests and timings of the packed engine (configs/fast_reasoning/prereg.json: tests before timing counts).

  bits        four- and sixteen-row passes against single steps on the same engine: logits and cache bit for bit, around the page
              and window boundaries and behind long prefixes; rejected drafts leave no trace
  reference   engine against the C0 reference runtime on stored C0 outputs (batch 1, no padding), next to the reference
              runtime against its own step-by-step form
  generate    step by step against drafted decoding: the same token ids
  time        rho: single and four-row passes, interleaved, by context and batch
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import fr_engine as E  # noqa: E402
import rq_common as rq  # noqa: E402

EXP = Path(__file__).resolve().parents[1]
OUT = EXP / "runs/fast_reasoning"


def traces(count: int, minimum: int):
    """Stored C0 outputs of AIME-120 (exploratory questions) with their prompt ids, longest first."""
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(rq.snapshot_path(rq.MODELS["m2"]["id"]))
    rows = []
    for p in sorted((EXP / "runs/aime/m2_prismquant_c0").glob("traces*.jsonl")):
        for line in open(p):
            r = json.loads(line)
            if len(r["output_ids"]) >= minimum:
                ids = tok(r["prompt"], add_special_tokens=False)["input_ids"]
                assert len(ids) == r["n_prompt_tokens"]
                rows.append((r["idx"], ids, r["output_ids"]))
    rows.sort(key=lambda r: (-len(r[2]), r[0]))
    return tok, rows[:count]


def feed(eng, ids, start, stop, N):
    """Teacher-forced passes of N rows over positions [start, stop); returns the logits on the CPU."""
    out = []
    for c in range(start, stop, N):
        assert c + N <= stop
        eng.run(N, ids[c:c + N], [0.5] * N, [c])
        out.append(eng.passes[N][0]["logits"].clone())
    return torch.cat(out)


def cache_state(eng, length):
    """Packed codes that a row of visible length `length` + 1 can read, and the ring entries of the last 64 positions."""
    pages, state = length // 32, []
    ring = torch.arange(max(length - 64, 0), length, device=eng.device) % 128
    for kv in eng.kv:
        state += [kv["kc"][:, :, :pages * 32], kv["ks"][:, :, :pages], kv["vc"][:, :, :length], kv["vs"][:, :, :length], kv["kr"][:, :, ring], kv["vr"][:, :, ring]]
    return [s.clone() for s in state]


def bits(cli):
    eng = E.Engine(graph=not cli.eager)
    _, rows = traces(1, 20000)
    ids = rows[0][1] + rows[0][2]
    res = {"trace": rows[0][0], "gpu": torch.cuda.get_device_name(0), "cases": []}

    def compare(name, a, b):
        same = bool(torch.equal(a, b))
        res["cases"].append({"case": name, "rows": len(a), "bit_equal": same, "rows_different": int((a != b).any(-1).sum()),
                             "max_abs_logit_difference": float((a - b).abs().max())})
        print("[bits]", res["cases"][-1], flush=True)

    def state_equal(name, a, b):
        res["cases"].append({"case": name, "bit_equal": all(torch.equal(x, y) for x, y in zip(a, b))})
        print("[bits]", res["cases"][-1], flush=True)
    end = 144
    single = feed(eng, ids, 0, end, 1)
    clean = cache_state(eng, end)
    for offset in range(4):                                                    # every boundary position in every row
        stop = offset + (end - offset) // 4 * 4
        head = feed(eng, ids, 0, offset, 1) if offset else single[:0]
        compare(f"positions 0-{stop}, four-row passes from {offset}", torch.cat([head, feed(eng, ids, offset, stop, 4)]), single[:stop])
    compare("positions 0-144, sixteen-row passes", feed(eng, ids, 0, end, 16), single)
    state_equal("cache after 144 positions, sixteen-row passes against single steps", cache_state(eng, end), clean)
    wrong = [ids[(7 * i + 1000) % 5000 + 300] for i in range(end + 8)]
    for a in range(4):                                                         # accept a drafts, then go on step by step
        got, c = [], 0
        while c + 4 <= end:
            row = [ids[c]] + [ids[c + r] if r <= a else wrong[c + r] for r in range(1, 4)]
            eng.run(4, row, [0.5] * 4, [c])
            got.append(eng.passes[4][0]["logits"][:a + 1].clone())
            c += a + 1
        n = sum(map(len, got))
        compare(f"drafts wrong after {a} accepted, every pass", torch.cat(got), single[:n])
        if c < end:
            feed(eng, ids, c, end, 1)
        state_equal(f"cache after rejections with {a} accepted", cache_state(eng, end), clean)
    for start in cli.contexts:
        feed(eng, ids, 0, start, 16)
        one = feed(eng, ids, start, start + 48, 1)
        four = feed(eng, ids, start, start + 48, 4)
        compare(f"48 positions behind {start}", four, one)
    res["passed"] = all(c["bit_equal"] for c in res["cases"])
    return res


def distances(a, b, u, sampling):
    """KL(a || b), top-1 agreement and agreement of the sampled token with the same uniforms; rows in slices."""
    kl, top, pick, err = [], [], [], []
    for s in range(0, len(a), 256):
        x, y = a[s:s + 256].double(), b[s:s + 256].double()
        p, q = x.log_softmax(-1), y.log_softmax(-1)
        kl.append((p.exp() * (p - q)).sum(-1))
        top.append(x.argmax(-1) == y.argmax(-1))
        pick.append(rq._sample(x.float(), u[s:s + 256], **sampling) == rq._sample(y.float(), u[s:s + 256], **sampling))
        err.append((x - y).square().mean(-1).sqrt())
    kl, top, pick, err = map(torch.cat, (kl, top, pick, err))
    return {"positions": len(kl), "mean_kl": float(kl.mean()), "median_kl": float(kl.median()), "p99_kl": float(kl.quantile(.99)),
            "top1_agreement": float(top.double().mean()), "same_sampled_token": float(pick.double().mean()), "median_rms_logit_error": float(err.median())}


@torch.inference_mode()
def reference(cli):
    import pq_pipeline
    os.environ["RQ_FAST_RUNTIME"] = "1"
    net, hooks, info = pq_pipeline.load_runtime("m2", "c0")
    _, rows = traces(cli.questions, 6000)
    dev, sampling = torch.device("cuda"), rq.MODELS["m2"]["sampling"]
    ref, own, u = [], [], []
    length, steps = cli.length, cli.steps
    for idx, prompt, out in rows:
        ids = (prompt + out)[:length]
        t = torch.tensor([ids], device=dev)
        hooks.reset()
        h = net.model(input_ids=t, use_cache=False).last_hidden_state[0]
        ref.append(torch.cat([net.lm_head(x) for x in h.split(256)]).float().cpu())
        hooks.reset()                                                          # the same runtime, one position per call at the end
        logits, cache = rq._backbone_step(net, t[:, :length - steps], torch.ones_like(t[:, :length - steps]),
                                          torch.arange(length - steps, device=dev)[None], rq._new_cache())
        keep = []
        for c in range(length - steps, length):
            logits, cache = rq._backbone_step(net, t[:, c:c + 1], torch.ones(1, c + 1, dtype=torch.long, device=dev), torch.tensor([[c]], device=dev), cache)
            keep.append(logits.cpu())
        own.append(torch.cat(keep))
        u.append(torch.tensor(np.random.default_rng([0, idx]).random(length), dtype=torch.float64))
        print(f"[reference] question {idx} done", flush=True)
    del net, hooks, cache
    torch.cuda.empty_cache()
    eng = E.Engine(graph=not cli.eager)
    a, b, c, uu = [], [], [], []
    res = {"gpu": torch.cuda.get_device_name(0), "questions": [r[0] for r in rows], "positions_per_question": length, "research_commit": info["research_commit"], "per_question": []}
    got = []
    for (idx, prompt, out), r in zip(rows, ref):
        got.append(feed(eng, (prompt + out)[:length], 0, length, 16).cpu())
        res["per_question"].append({"idx": idx, **distances(r.to(dev), got[-1].to(dev), u[len(got) - 1].to(dev), sampling)})
        print("[reference]", res["per_question"][-1], flush=True)
    cat = lambda xs: torch.cat(xs).to(dev)
    tail = slice(length - steps, length)
    res["engine_against_reference"] = distances(cat(ref), cat(got), cat(u), sampling)
    res["engine_against_reference_last_steps"] = distances(cat([r[tail] for r in ref]), cat([g[tail] for g in got]), cat([x[tail] for x in u]), sampling)
    res["reference_steps_against_reference"] = distances(cat([r[tail] for r in ref]), cat(own), cat([x[tail] for x in u]), sampling)
    for k in ("engine_against_reference", "engine_against_reference_last_steps", "reference_steps_against_reference"):
        print("[reference]", k, res[k], flush=True)
    return res


def generate(cli):
    import fr_replay
    eng = E.Engine(graph=not cli.eager)
    tok, rows = traces(cli.questions, 3000)
    rows = rows[-cli.questions:]
    stop, res = {151643, 151645}, {"gpu": torch.cuda.get_device_name(0), "rows": []}
    for idx, prompt, _ in rows:
        a, sa = eng.generate(prompt, (0, idx), draft=False, stop=stop, max_new_tokens=cli.length)
        b, sb = eng.generate(prompt, (0, idx), draft=True, stop=stop, max_new_tokens=cli.length)
        r = np.array(fr_replay.rounds(a))
        res["rows"].append({"idx": idx, "tokens": len(a), "same_ids": a == b, "step": sa, "draft": sb, "speedup": sa["seconds"] / sb["seconds"],
                            "replay": [int((r[:, 1] == 0).sum()), int((r[:, 1] > 0).sum()), int(r[:, 2].sum())], "tail": tok.decode(a[-60:])})
        print("[generate]", json.dumps({k: v for k, v in res["rows"][-1].items()}), flush=True)
    res["passed"] = all(r["same_ids"] for r in res["rows"])
    return res


def timing(cli):
    res = {"gpu": torch.cuda.get_device_name(0), "torch": torch.__version__, "graph": not cli.eager, "cells": []}
    _, rows = traces(4, 32000 if max(cli.contexts) > 20000 else 20000)
    for batch in cli.batches:
        eng = E.Engine(batch=batch, graph=not cli.eager)
        res["bytes"] = eng.bytes()
        ids = [(p + o) for _, p, o in rows[:batch]] if batch <= len(rows) else None
        done = 0
        for ctx in sorted(cli.contexts):
            for c in range(done, ctx, 16):                                     # real history of stored outputs
                eng.run(16, sum((x[c:c + 16] for x in ids), []), [0.5] * 16 * batch, [c] * batch)
            done = ctx
            times = {1: [], 4: []}
            for i in range(cli.repeats + 10):
                for N in ((1, 4) if i % 2 else (4, 1)):
                    toks = sum((x[ctx:ctx + N] for x in ids), [])
                    torch.cuda.synchronize()
                    t = time.perf_counter()
                    eng.run(N, toks, [0.5] * N * batch, [ctx] * batch).tolist()
                    if i >= 10:
                        times[N].append(1000 * (time.perf_counter() - t))
            q = lambda v, p: round(float(np.quantile(v, p)), 3)
            res["cells"].append({"batch": batch, "context": ctx, **{f"{n}_ms": {"median": q(times[N], .5), "p95": q(times[N], .95)} for n, N in (("single", 1), ("four", 4))},
                                 "rho": round(float(np.median(times[4]) / np.median(times[1])), 3), "peak_gb": round(torch.cuda.max_memory_allocated() / 2 ** 30, 2)})
            print("[time]", res["cells"][-1], flush=True)
        del eng
        torch.cuda.empty_cache()
    return res


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("what", choices=["bits", "reference", "generate", "time"])
    cli.add_argument("--contexts", type=int, nargs="*", default=[])
    cli.add_argument("--batches", type=int, nargs="*", default=[1])
    cli.add_argument("--repeats", type=int, default=100)
    cli.add_argument("--questions", type=int, default=2)
    cli.add_argument("--length", type=int, default=2048)
    cli.add_argument("--steps", type=int, default=256)
    cli.add_argument("--eager", action="store_true")
    cli.add_argument("--name")
    cli = cli.parse_args()
    clock = time.time()
    result = {"bits": bits, "reference": reference, "generate": generate, "time": timing}[cli.what](cli)
    result.update(arguments=vars(cli), minutes=round((time.time() - clock) / 60, 2), written=time.strftime("%Y-%m-%d %H:%M:%S"), environment=rq.environment_record())
    (OUT / "checks").mkdir(parents=True, exist_ok=True)
    path = OUT / "checks" / f"{cli.name or cli.what}.json"
    path.write_text(json.dumps(result, indent=1) + "\n")
    print("[done]", path.name, result.get("passed"))
