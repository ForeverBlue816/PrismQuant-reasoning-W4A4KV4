#!/usr/bin/env python3
"""C0 computed in bfloat16 against C0 computed in float32, paired on the same text: configs/gq/bf16_runtime.json. CPU, seconds."""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import rm_state  # noqa: E402

EXP = rm_state.EXP
NEW = EXP / "runs/gq/bf16_runtime"
rng = np.random.default_rng(20270102)
report = {}


def paired(new, old, scale=1.0):
    d = np.array(new) - np.array(old)
    draws = d[rng.integers(0, len(d), (10000, len(d)))].mean(1)
    return {"n": len(d), "fp32": round(float(np.mean(old)), 4), "bf16": round(float(np.mean(new)), 4), "difference": round(float(d.mean()), 4),
            "ci95": [round(float(x), 4) for x in np.quantile(draws, [.025, .975])]}


files = sorted((NEW / "kl_m2_c0").glob("*.npz"))
if files:
    new, old = ([np.load(p / f.name)["kl_min"].mean() for f in files] for p in (NEW / "kl_m2_c0", EXP / "runs/gq/kl/m2_c0"))
    r = report["kl"] = paired(new, old)
    r["passed"] = bool(max(map(abs, r["ci95"])) <= 0.1 * r["fp32"]) and len(files) == 16
files = sorted((NEW / "probe_m2_c0").glob("*.npz"))
if files:
    def measure(f):
        d = np.load(f)
        left = (d["copy8"] >= 0) & (d["copy8"] != d["wrote"])
        return [100 * (d["sampler_copy8_c0"] - d["sampler_copy8_bf16"])[left].mean(), 100 * (d["entropy_c0"] - d["entropy_bf16"]).mean(), 100 * (d["sampler_own_c0"] - d["sampler_own_bf16"]).mean()]
    new, old = (np.array([measure(p / f.name) for f in files]) for p in (NEW / "probe_m2_c0", EXP / "runs/gq/probe/m2_c0_w4"))
    for k, name in enumerate(("copy", "entropy", "own_token")):
        report[name] = paired(new[:, k], old[:, k])
    report["copy"]["passed"] = bool(max(map(abs, report["copy"]["ci95"])) <= 0.5) and len(files) == 16
programs = [json.loads(line) for f in ("m2_register", "m2_algebra") for line in open(EXP / f"data/mechanism/construct/{f}.jsonl")]
have = [p for p in programs if (NEW / "state_m2_c0" / f"{p['name']}.npz").exists() and (EXP / f"runs/mechanism/construct_m2_w4/{p['name']}.npz").exists()]
if have:
    base, _ = rm_state.collect(have, [EXP / "runs/mechanism/construct_m2_w4"])
    got, _ = rm_state.collect(have, [NEW / "state_m2_c0"])
    rows = [{**b, "method": n["c0"]} for b, n in zip(base, got) if b["band"] == 2]
    rm_state.CONTRASTS = (("method", "c0"), ("c0", "bf16"))
    cell = rm_state.summarize(rows, ["bf16", "c0", "method"])
    keys = ("margin_update", "margin_hold", "top1_update", "top1_hold")
    report["state"] = {"programs": cell["programs"], "fp32": {k: cell["passes"]["c0"][k]["value"] for k in keys}, "bf16": {k: cell["passes"]["method"][k]["value"] for k in keys},
                       "contrasts": {c: {k: v[k] for k in keys} for c, v in cell["contrasts"].items()}}
    m = cell["contrasts"]["method - c0"]["margin_update"]
    report["state"]["passed"] = bool(cell["programs"] == 48 and (m["low"] <= 0 <= m["high"] or max(abs(m["low"]), abs(m["high"])) <= 0.25))
file = NEW / "resume_m2_gqC.json"
if file.exists():
    report["resume"] = json.loads(file.read_text())
(EXP / "runs/gq/report/bf16_runtime.json").write_text(json.dumps(report, indent=1))
complete = (len(list((NEW / "kl_m2_c0").glob("*.npz"))) == 16, len(list((NEW / "probe_m2_c0").glob("*.npz"))) == 16, report.get("state", {}).get("programs") == 48, "resume" in report)
if "--gate" in sys.argv:                                         # for slurm/rm_feed.py: 75 not complete, 0 all passed, 2 not
    passed = {k: report[k]["passed"] for k in ("kl", "copy", "state", "resume")} if all(complete) else {}
    print("bf16 runtime", passed or f"complete: {complete}")
    sys.exit(75 if not all(complete) else 0 if all(passed.values()) else 2)
for k, v in report.items():
    print(k, json.dumps(v)[:700])
