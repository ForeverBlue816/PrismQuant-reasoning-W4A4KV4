#!/usr/bin/env python3
"""Ordinary PrismQuant C0 generation on M1 with the recorder of ob_core, or one coded branch (docs/2026-12-30).
  --temperature T | --lock configs/one_bit/lock_temperature.json     --arm JSON (context, code, branch): coded step on
  --check: section 5, step 1, on the first four tuning questions (writes <out>/check.json, PASSED)"""
from __future__ import annotations
import argparse, json, os, sys, time
from pathlib import Path
import numpy as np, torch
HERE = Path(__file__).resolve().parent; EXP = HERE.parent; sys.path[:0] = [str(HERE), str(EXP / "docs/2026-12-30/kit")]
import rq_common as rq, ob_core as ob


def check(net, tokenizer, quantizer, sampling, stop, out):
    import bitcode as kit
    items = [json.loads(l) for l in open(EXP / "data/one_bit/m1_tune_x4.jsonl")][:16]; items = [r for r in items if r["sample"] < 2]
    prompts = [tokenizer(rq.build_prompt(tokenizer, r["problem"]), add_special_tokens=False)["input_ids"] for r in items]
    def run(extra=(), arm=None, record=True, steps=600):
        rec = ob.Recorder(rq, net, quantizer, arm=arm, keep_codes=arm is None).install() if record else None
        calls = [0]; h = net.model.embed_tokens.register_forward_pre_hook(lambda *_: calls.__setitem__(0, calls[0] + 1)); got, recs = {}, {}
        def done(row, seq, hit):
            got[row] = list(seq)
            if rec: recs[row] = net.rq_row_record(row)["ob"]
        t0 = time.time()
        rq.generate_batch(net, tokenizer, prompts, [(7, r["idx"]) for r in items], max_new_tokens=steps, stop=set(stop) | set(extra), on_done=done, **sampling)
        h.remove()
        if rec: rec.close()
        return got, recs, calls[0], rec, time.time() - t0
    free = run(record=False)[0]
    first = {}      # a token that ends the rows at different times, so that the batch shrinks while the statistics run
    for row, seq in free.items():
        for t, tok in enumerate(seq): first.setdefault(tok, {}).setdefault(row, t)
    late = lambda v: [v.get(r, 600) for r in range(len(items))]      # noqa: E731
    extra = max(first, key=lambda tok: (min(sum(t > 250 for t in late(first[tok])), 4), len({t for t in late(first[tok]) if 40 < t < 600})))
    plain, _, n_plain, _, s_plain = run((extra,), record=False)
    seen, recs, n_rec, rec, s_rec = run((extra,))
    r = {"rows": len(items), "ended_at": sorted(map(len, plain.values())), "same_tokens": seen == plain, "forward_calls": [n_plain, n_rec], "seconds": [s_plain, s_rec], "triggered": 0, "max_length_difference": 0., "max_z_difference": 0.,
         "max_mass_error": 0., "ties_out_of_order": 0, "channels": int(rec.log[0][2].shape[1]), "events": []}
    C = kit.book(); rng = np.random.default_rng(0)
    for row, e in recs.items():
        if e is None: continue
        r["triggered"] += 1; r["ties_out_of_order"] += e["ties_out_of_order"]
        codes = {t: k[list(rows).index(row)] for t, rows, k in rec.log if row in rows}
        hist, L = np.zeros((16, 16), np.int64), {}
        for t in range(1, e["t"] + 1): L[t] = kit.kt_length(hist, codes[t - 1], codes[t])
        r["max_length_difference"] = max(r["max_length_difference"], abs(L[e["t"]] - e["L"]), abs(np.median([L[t] for t in range(e["t"] - 32, e["t"])]) - e["L_median"]))
        p = np.array(e.pop("probabilities")); A = kit.atoms(p / p.sum()); code = C[rng.integers(len(C))]
        r["max_z_difference"] = max(r["max_z_difference"], abs(kit.feature(A, 0, e["rank"])[:8] - np.array(e["z"])).max())
        laws = [kit.sample_law(A, e["c_int4"], code, s) for s in (-1, 1)]
        r["max_mass_error"] = max(r["max_mass_error"], abs(laws[0] + laws[1] - 2 * p / p.sum()).max(), *(abs(l.sum() - 1) for l in laws))
        r["events"].append({k: e[k] for k in ("t", "L", "L_median", "H", "H_median", "pmax", "rank", "c_int4", "c_entropy", "support")})
    code = C[11].tolist(); arm, armed, _, _, _ = run((extra,), arm={"context": "int4", "code": code, "branch": 1})
    ok_arm = all(arm[row][:e["t"]] == plain[row][:e["t"]] and code[8 * e["c_int4"] + int(armed[row]["u"] * 8)] == 1 for row, e in recs.items() if e)
    r["coded_branch_changes_only_the_coded_step_before_it"] = ok_arm
    r["passed"] = bool(r["same_tokens"] and n_plain == n_rec and r["triggered"] >= 4 and len(set(r["ended_at"])) > 2 and r["max_length_difference"] < 1e-9 and r["max_z_difference"] < 1e-9 and r["max_mass_error"] < 1e-9 and ok_arm and rec.native_ok)
    r["codes_reproduce_the_quantized_input"] = rec.native_ok
    (out / "check.json").write_text(json.dumps(r, indent=1) + "\n"); print(json.dumps(r, indent=1), flush=True)
    if not r["passed"]: raise SystemExit("check failed")
    (out / "PASSED").write_text(time.strftime("%F %T"))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data"); p.add_argument("--out", required=True); p.add_argument("--seed", type=int, default=0); p.add_argument("--temperature", type=float); p.add_argument("--lock")
    p.add_argument("--arm"); p.add_argument("--batch-size", type=int, default=64); p.add_argument("--max-new-tokens", type=int, default=16384); p.add_argument("--shard", default="0/1"); p.add_argument("--check", action="store_true")
    a = p.parse_args()
    if a.check: os.execv(sys.executable, [sys.executable, str(HERE / "ob_farm.py")])      # the check is the first unit of the workers
    os.environ["RQ_FAST_RUNTIME"] = "1"
    import pq_pipeline
    from nar import experiment as quantizer
    from transformers import AutoTokenizer
    out = Path(a.out).resolve(); out.mkdir(parents=True, exist_ok=True)
    tokenizer = AutoTokenizer.from_pretrained(rq.snapshot_path(rq.MODELS["m1"]["id"]))
    net, hooks, info = pq_pipeline.load_runtime("m1", "c0"); net._rq_hooks = hooks
    sampling = dict(rq.MODELS["m1"]["sampling"])
    if a.lock: sampling["temperature"] = json.loads((EXP / a.lock).read_text())["temperature"]
    if a.temperature: sampling["temperature"] = a.temperature
    i, n = map(int, a.shard.split("/"))
    items = [json.loads(l) for l in open(EXP / a.data) if l.strip()][i::n]
    arm = json.loads((EXP / a.arm).read_text()) if a.arm else None
    rec = ob.Recorder(rq, net, quantizer, arm=arm).install()
    tag = f".shard{i}-{n}" if n > 1 else ""
    meta = {"command": " ".join(sys.argv), "args": vars(a), "sampling": sampling, "arm": arm, "backend_info": info, "n_items": len(items), "started": time.strftime("%F %T"), **rq.environment_record()}
    (out / f"meta{tag}.json").write_text(json.dumps(meta, indent=2, default=str))
    rq.run_generation(net, tokenizer, items, out / f"traces{tag}.jsonl", seed=a.seed, batch_size=a.batch_size, max_new_tokens=a.max_new_tokens, extra={"temperature": sampling["temperature"]}, **sampling)
    rec.close()
    meta["finished"] = time.strftime("%F %T"); (out / f"meta{tag}.json").write_text(json.dumps(meta, indent=2, default=str)); (out / f"DONE{tag}").write_text(meta["finished"])


if __name__ == "__main__":
    main()
