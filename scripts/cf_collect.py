#!/usr/bin/env python3
"""Sections 6.A and 6.B of docs/2026-12-28 on M2: statistics of every trajectory (construction and validation alike).

For a trajectory: s = d log P(generated tokens | prompt) / d (decoded activation) at the 72 R1 entries of the BF16 model's
weights in float32, whole trajectory, K/V gradient kept, decoding distribution of the sampler with its support fixed.
Stored per layer, entry and position class (position 0, rest of the prompt, generated): cf_core.SCALARS and the 20 x 20
matrix K = sum c (U^T s)^T, without the advantage. The solution and every control (t, constant gain, any O, shuffled
utilities) are linear in these numbers, so scripts/analysis/cf_report.py needs no further pass.

--check: grid checks on four long construction trajectories (layers 0, 12, 24, 35) and derivative checks on the shortest
one; must pass before --collect starts (runs/closed_form/check/PASSED)."""
import argparse, json, sys, time
from pathlib import Path
import numpy as np
import torch
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import dar_fwd as fwd
import dar_zero
import cf_core as cf
import rq_common as rq
EXP = HERE.parent


PARTS = ("main", "reserve")


def trajectories(parts=PARTS):
    rows = {r["idx"]: r for part in parts for p in sorted((EXP / f"runs/closed_form/traces/m2_{part}_x4").glob("traces*.jsonl")) for r in map(json.loads, open(p))}
    source = {r["idx"]: r for part in parts for r in map(json.loads, open(EXP / f"data/closed_form/m2_{part}_x4.jsonl"))}
    if set(rows) != set(source): raise SystemExit("trajectories incomplete")
    return {i: {**source[i], "prompt": rows[i]["prompt"], "output_ids": rows[i]["output_ids"], "hit": rows[i]["hit_max_new_tokens"]} for i in sorted(rows)}


def ids_of(tokenizer, row, limit=None):
    prompt = tokenizer(row["prompt"], add_special_tokens=False)["input_ids"]
    return torch.tensor(prompt + row["output_ids"][:limit], device="cuda"), len(prompt)


def rel(a, b):
    return ((a - b).abs() / torch.maximum(a, b).clamp_min(1e-30))


@torch.no_grad()
def grid_check(setup, score, tokenizer, rows, out):
    """Section 6.A: the deployed quantizer reproduced; same codes, new scale and offset; SSE identity in FP64, FP32, FP16 metadata."""
    f32 = setup.matrix("c0"); f64 = f32.double()
    eye = torch.eye(setup.d, device="cuda", dtype=torch.float64)
    report = {"rotation": {"max_abs_FtF_minus_I": float((f64.T @ f64 - eye).abs().max())}, "sites": []}
    for row in rows:
        ids, _ = ids_of(tokenizer, row, 8192)
        seen = {}
        class Tap(fwd.Taps):
            def site(self, layer, entry, u):
                if layer in (0, 12, 24, 35): seen[layer, entry] = u[0]
                return u
        score.forward(ids, Tap())
        for (layer, entry), u in seen.items():
            forward, inverse = setup.rot.pair("c0", 0, "r1")
            y32 = u @ f32
            item = {"idx": row["idx"], "layer": layer, "entry": entry, "tokens": int(u.shape[0]),
                    "structured_against_matrix_max_abs": float((forward(u).float() - y32).abs().max())}
            deployed, s16, z16, codes = setup.base.dynamic_asym_int4(y32, cf.G)
            y = cf.group(y32)
            g = cf.grid(y, meta16=True)
            item["deployed_quantizer_reproduced"] = bool(torch.equal(cf.decode(g, 1, meta16=True).reshape(y32.shape), deployed) and torch.equal(g["k"].to(torch.uint8), codes))
            item["constant_groups"] = int((y.amax(-1) == y.amin(-1)).sum())
            item["groups"] = int(y.shape[0] * y.shape[1])
            item["clipped_or_shifted_by_fp16_grid"] = float(((y < g["lo"] - g["s"] / 2) | (y > g["lo"] + 15.5 * g["s"])).any(-1).float().mean())
            item["scale_min_max"] = [float(g["s"].min()), float(g["s"].max())]
            for name, yy, meta in (("fp64_ideal", y.double(), False), ("fp32_ideal", y, False), ("fp16_metadata", y, True)):
                g = cf.grid(yy, meta16=meta)
                e = {t: (cf.decode(g, t, meta16=meta) - yy).double() for t in (1, 0, -1)}
                sse = {t: v.square().sum(-1) for t, v in e.items()}
                r = (yy - g["ybar"]).double()
                r2 = r.square().sum(-1)
                ok = r2 > 0
                gap = rel(sse[1], sse[-1])[ok]
                over = (sse[1] / r2)[ok]
                item[name] = {"sse_rel_gap_t1_tm1": [float(gap.quantile(q)) for q in (.5, .99)] + [float(gap.max())] if gap.numel() < 16_000_000 else None,
                              "ls_never_worse": float((sse[0] <= sse[1] * (1 + 1e-9) + 1e-30)[ok].double().mean()),
                              "group_mean_gap_max_abs": float((e[1].mean(-1) - e[-1].mean(-1)).abs().max()),
                              "min_gain": float((2 * g["a"] - 1).min()), "gain_quantiles": [float((2 * g["a"] - 1).double().quantile(q)) for q in (.01, .5, .99)],
                              "sse_over_residual_energy": [float(over.quantile(q)) for q in (.5, .99)],
                              "sse_ratio_ls_over_original": float((sse[0].sum() / sse[1].sum())),
                              "mu": {str(t): float((e[t] * r).sum() / r2.sum()) for t in e}, "nu": {str(t): float(sse[t].sum() / r2.sum()) for t in e}}
            # the orbit of scripts/cf_core.orbit: special cases, equal error a token, gains, fp16 metadata
            yy = y.double(); g = cf.grid(yy); m = yy.shape[-2]
            eye, flip = torch.eye(2 * m, device="cuda", dtype=torch.float64), torch.cat([torch.ones(m), -torch.ones(m)]).cuda().double().diag()
            haar = torch.linalg.qr(torch.randn(2 * m, 2 * m, generator=torch.Generator().manual_seed(layer)).double())[0].cuda()
            turn = torch.linalg.matrix_exp(.3 * (haar - haar.T) / (haar - haar.T).norm() * 2 ** .5)
            base = (cf.decode(g, 1) - yy).square().sum((-1, -2))
            orbit = {"identity_is_original": float((cf.orbit(g, eye)[0] - cf.decode(g, 1)).abs().max()), "flip_is_mirror": float((cf.orbit(g, flip)[0] - cf.decode(g, -1)).abs().max())}
            for name, M in (("haar", haar), ("turn_0.3_rad", turn)):
                q, bad = cf.orbit(g, M)
                gap = ((q - yy).square().sum((-1, -2)) - base).abs() / base
                q16, _ = cf.orbit(cf.grid(y), M.float(), meta16=True)
                gap16 = ((q16 - y).double().square().sum((-1, -2)) - base).abs() / base
                orbit[name] = {"groups_kept_at_original_gain": bad, "token_sse_rel_gap": [float(gap.quantile(v)) for v in (.5, .99, 1.)], "token_sse_rel_gap_fp16_metadata": [float(gap16.quantile(v)) for v in (.5, .99)]}
            item["orbit"] = orbit
            report["sites"].append(item)
        del seen
    s = report["sites"]
    report["passed"] = bool(report["rotation"]["max_abs_FtF_minus_I"] < 1e-4 and all(i["deployed_quantizer_reproduced"] for i in s) and all(i["fp64_ideal"]["sse_rel_gap_t1_tm1"][2] < 1e-9 for i in s)
                            and all(i["fp64_ideal"]["min_gain"] > 0 and i["fp16_metadata"]["min_gain"] > 0 for i in s)
                            and all(max(i["orbit"]["identity_is_original"], i["orbit"]["flip_is_mirror"]) < 1e-9 for i in s)
                            and all(i["orbit"]["turn_0.3_rad"]["groups_kept_at_original_gain"] > 0 or i["orbit"]["turn_0.3_rad"]["token_sse_rel_gap"][2] < 1e-9 for i in s))
    (out / "grid.json").write_text(json.dumps(report, indent=1))
    print("[cf] grid check", report["passed"], json.dumps(s[0]), flush=True)
    return report["passed"]


def derivative_check(setup, score, tokenizer, row, out):
    """Section 6.B.2: s . d against central differences, full graph and with the K/V path of the future cut off for comparison."""
    ids, prompt = ids_of(tokenizer, row, 1024)
    f = setup.matrix("c0")
    def error(u, t):
        y = cf.group(u @ f); return cf.decode(cf.grid(y), t).reshape(u.shape) @ f.T - u
    directions = {"error_t1": lambda u: error(u, 1), "error_tm1_minus_t1": lambda u: error(u, -1) - error(u, 1), "minus_u": lambda u: -u}
    # the directions are evaluated once on the clean inputs, then held fixed
    fixed = {}
    class Rec(fwd.Taps):
        def site(self, layer, entry, u):
            fixed[layer, entry] = u[0].clone(); return u
    with torch.no_grad(): score.forward(ids, Rec())
    dots = {k: 0. for k in directions}
    surrogate = torch.zeros(len(cf.SCALARS), dtype=torch.float64, device="cuda")
    def visit(_segment, layer, entry, u, g):
        assert torch.allclose(u, fixed[layer, entry][:u.shape[0]], atol=1e-4)
        for k, d in directions.items(): dots[k] += float((g.double() * d(u).double()).sum())
        surrogate.add_(cf.statistics(u, g, f, [(0, u.shape[0])])[0][0])
    total, keeps, outside = score.gradients(ids, prompt, visit)
    whole, dots_whole = surrogate.clone(), dict(dots)
    # Three segments must add up to the whole gradient up to float32 rounding. The rounding itself is measured by the same
    # whole gradient computed behind another sequence length (31 tokens appended; causal, so the exact gradient is the same).
    def tensors(ids, budgets):
        out = {}
        def add(_segment, layer, entry, u, g):
            key = (layer, entry)
            if key not in out: out[key] = torch.zeros(last, g.shape[1], device="cuda")
            out[key][:g.shape[0]] += g
        score.gradients(ids, prompt, add, budgets)
        return out
    last = ids.shape[0] - 1
    base = tensors(ids, [32768])
    norm = sum(float(v.double().square().sum()) for v in base.values()) ** .5
    compare = {}
    for name, (tokens, budgets) in {"segments": (ids, [200, 500, 32768]), "rounding": (torch.cat([ids, ids[:31]]), [ids.shape[0] - prompt])}.items():
        other = tensors(tokens, budgets)
        compare[name] = {"relative_error_of_the_gradient": sum(float((other[k] - v).double().square().sum()) for k, v in base.items()) ** .5 / norm,
                         "directions": {k: sum(float(((other[key] - v).double() * d(fixed[key][:last]).double()).sum()) for key, v in base.items()) for k, d in directions.items()}}
        del other
    del base
    dots, surrogate = dots_whole, whole
    S = dict(zip(cf.SCALARS, surrogate.tolist()))
    result = {"tokens": int(ids.shape[0]), "log_p": total, "sampled_tokens_outside_support": outside, "segments_and_rounding": compare,
              "surrogate_from_statistics": {"error_t1": S["dc"] + S["z"] - S["r"], "error_tm1_minus_t1": 2 * (S["az"] - S["z"])}, "directions": {}}
    ok = True
    limits = {"error_t1": 3e-2, "error_tm1_minus_t1": 1., "minus_u": 1e-2}      # the second direction is itself about 2% of the vector
    for k, d in directions.items():
        line = {"gradient": dots[k], "central": {}, "one_sided": {}}
        for eps in (1e-3, 3e-3, 1e-2, 3e-2, .1, .3, 1.):
            values = []
            for sign in (1, -1):
                class Move(fwd.Taps):
                    def site(self, layer, entry, u, sign=sign, eps=eps): return u + sign * eps * d(fixed[layer, entry])
                values.append(score.value(ids, prompt, Move(), keeps))
            line["central"][eps] = (values[0] - values[1]) / (2 * eps); line["one_sided"][eps] = (values[0] - total) / eps
        best = min(abs(v - dots[k]) for e, v in line["central"].items() if e <= limits[k])
        line["best_relative_error"] = best / max(abs(dots[k]), 1e-9)
        result["directions"][k] = line
        ok &= line["best_relative_error"] < .05
    for k, v in result["surrogate_from_statistics"].items(): ok &= abs(v - dots[k]) <= 1e-3 * abs(dots[k]) + 1e-3
    seg, noise = (compare[k]["relative_error_of_the_gradient"] for k in ("segments", "rounding"))
    result["passed"] = bool(ok and seg < .02 and seg <= 3 * noise)
    (out / "derivative.json").write_text(json.dumps(result, indent=1))
    print("[cf] derivative check", json.dumps(result), flush=True)
    return result["passed"]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--check", action="store_true"); p.add_argument("--collect", action="store_true")
    p.add_argument("--part", choices=PARTS, default="main")
    p.add_argument("--shard", default="0/1"); p.add_argument("--out", required=True)
    cli = p.parse_args()
    out = EXP / cli.out; out.mkdir(parents=True, exist_ok=True)
    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(rq.snapshot_path(rq.MODELS["m2"]["id"]))
    rows = trajectories((cli.part,))
    setup = dar_zero.Setup("m2")
    score = cf.Score(setup.net, rq.MODELS["m2"]["sampling"])
    if cli.check:
        ok = True
        if cli.shard.startswith("0/"):
            build = [r for r in rows.values() if r["set"] == "construction"]
            long, seen = [], set()
            for r in build:      # four questions, in file order
                if len(r["output_ids"]) >= 6000 and r["question"] not in seen and len(long) < 4: long.append(r); seen.add(r["question"])
            ok = grid_check(setup, score, tokenizer, long, out) and derivative_check(setup, score, tokenizer, min(build, key=lambda r: len(r["output_ids"])), out)
        if not ok: raise SystemExit("checks failed")
        (out / "PASSED").write_text(time.strftime("%F %T"))
    if cli.collect:
        shard, shards = map(int, cli.shard.split("/"))
        matrix, started = setup.matrix("c0"), time.time()
        for number, (idx, row) in enumerate(rows.items()):
            path = out / f"{idx}.npz"
            if number % shards != shard or path.exists(): continue
            ids, prompt = ids_of(tokenizer, row)
            n = len(cf.BUDGETS)
            S = np.zeros((n, setup.layers, 2, 3, len(cf.SCALARS))); K = np.zeros((n, setup.layers, 2, 3, 2 * setup.rank, 2 * setup.rank), np.float32)
            used = [0]
            def visit(segment, layer, entry, u, g):
                size = u.shape[0]
                s, k = cf.statistics_chunked(u, g, matrix, [(0, 1), (1, min(prompt, size)), (min(prompt, size), size)])
                S[segment, layer, fwd.ENTRIES.index(entry)], K[segment, layer, fwd.ENTRIES.index(entry)] = s.cpu().numpy(), k.cpu().numpy()
                used[0] = max(used[0], segment + 1)
            total, _keeps, outside = score.gradients(ids, prompt, visit, budgets=list(cf.BUDGETS))
            assert np.isfinite(S).all() and np.isfinite(K).all()
            part = out / f"{idx}.part.npz"
            np.savez_compressed(part, S=S[:used[0]], K2=K[:used[0]], log_p=total, outside=outside, prompt=prompt, tokens=ids.shape[0]); part.rename(path)
            print(f"[cf] {idx} {ids.shape[0]} tokens, log p {total:.1f}, outside {outside}, {(time.time() - started) / 60:.1f} min, peak {torch.cuda.max_memory_allocated() / 2**30:.0f} GB", flush=True)
            torch.cuda.empty_cache()
        (out / f"DONE.{cli.part}.{shard}of{shards}").write_text(json.dumps({"command": " ".join(sys.argv), **rq.environment_record()}, default=str))
        if all((out / f"DONE.{part}.{i}of{shards}").exists() for part in PARTS for i in range(shards)):      # the last shard solves and tests (CPU)
            import subprocess
            subprocess.run([sys.executable, "scripts/analysis/cf_report.py"], check=True, cwd=EXP)


if __name__ == "__main__":
    main()
