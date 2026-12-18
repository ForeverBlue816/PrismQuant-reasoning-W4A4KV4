#!/usr/bin/env python3
"""V rounding: checks of the development outputs before the held-out and answer-set jobs are released.

The checks are about the measurement, not about the hypothesis: files present, every number finite, counts positive,
the encoding does what it is defined to do (B lowers the error along the constant vector and C along its sign vector,
codes changed in a plausible share of the elements), R2 sends its preimage of the constant vector to it, the two
nearest passes agree. Writes configs/v_rounding/dev_checked (the driver's release file) only if all pass; otherwise
runs/v_rounding/report/dev_check_failed.json, and nothing is released.
"""
from __future__ import annotations

import json
import math
import time
from pathlib import Path

import numpy as np

EXP = Path(__file__).resolve().parents[2]
ROOT = EXP / "runs/v_rounding"


def finite(value) -> bool:
    if isinstance(value, dict):
        return all(finite(item) for item in value.values())
    if isinstance(value, (list, tuple)):
        return all(finite(item) for item in value)
    if isinstance(value, (int, float)):
        return math.isfinite(value)
    return True


def main() -> None:
    freeze = json.loads((EXP / "configs/v_rounding/freeze.json").read_text())
    development = freeze["sets"]["development"]
    ids = [f"dev{development['pool_idx'][row]}" for row in development["small_sample_rows"]]
    layers = [str(layer) for layer in freeze["layers"]]
    g = freeze["local_replay"]["rho"]["group"]
    checks, notes = {}, {}
    local, tf = ROOT / "local/development", ROOT / "tf/development"
    checks["local files"] = all((local / f"{name}.json").exists() and (local / f"{name}.npz").exists() for name in ids) and (local / "meta.json").exists()
    checks["fixed-prefix files"] = all((tf / f"{name}.npz").exists() for name in ids)
    if checks["local files"]:
        rows = [json.loads((local / f"{name}.json").read_text()) for name in ids]
        meta = json.loads((local / "meta.json").read_text())
        checks["local numbers finite"] = all(finite(row) for row in rows)
        checks["R2 maps its preimage of the constant vector to it"] = all(
            meta["r2_alignment"][layer]["cos2_R2(R2^T u)_with_u"] > 0.9999 for layer in layers)
        ok_counts = ok_encoding = ok_share = ok_l2 = True
        shares = {}
        for layer in layers:
            total = {name: {key: sum(sum(row["layers"][layer]["L1"][name][key]) for row in rows) for key in ("u", "c0", "total", "codes_changed")}
                     for name in ("A", "B", "C")}
            tokens = sum(row["layers"][layer]["L1"]["tokens"] for row in rows)
            kv_heads = len(rows[0]["layers"][layer]["L1"]["A"]["total"])
            ok_counts &= tokens > 0 and total["A"]["total"] > 0 and all(row["layers"][layer]["pairs"]["pairs"] > 0 for row in rows)
            ok_encoding &= total["B"]["u"] < total["A"]["u"] and total["C"]["c0"] < total["A"]["c0"] and total["A"]["codes_changed"] == 0
            share = total["B"]["codes_changed"] / (tokens * kv_heads * g)
            shares[layer] = share
            ok_share &= 0.002 < share < 0.08
            ok_l2 &= all(row["layers"][layer]["L2"]["variants"][name][key] > 0 for row in rows for name in ("A", "B", "C") for key in ("attention", "linear", "a4"))
            ok_l2 &= all(row["layers"][layer]["L2"]["reference"]["queries"] == row["tokens"] - row["measure_start"] for row in rows)
        checks["local counts positive"] = ok_counts
        checks["encoding: B lowers the error along u, C along c0, A changes no code"] = ok_encoding
        checks["share of codes changed by B between 0.2% and 8%"] = ok_share
        checks["L2 sums positive, one per measured query"] = ok_l2
        notes["share of codes changed by B per layer"] = shares
        arrays_ok = True
        for name in ids:
            data = np.load(local / f"{name}.npz")
            arrays_ok &= all(np.isfinite(data[key]).all() for key in data.files)
            arrays_ok &= all(((data[f"L{layer}_rho_u"] >= -1e-6) & (data[f"L{layer}_rho_u"] <= 1 + 1e-6)).all() for layer in layers)
        checks["local arrays finite, rho inside [0, 1]"] = bool(arrays_ok)
    if checks["fixed-prefix files"]:
        ok = True
        repeat = 0.0
        for name in ids:
            data = np.load(tf / f"{name}.npz")
            ok &= all(np.isfinite(data[key]).all() for key in data.files)
            ok &= len({len(data[key]) for key in data.files}) == 1 and len(data["kl_A"]) > 0
            ok &= float(min(data[f"kl_{v}"].min() for v in ("A", "A_repeat", "B", "C"))) > -1e-4
            repeat = max(repeat, float(np.abs(data["kl_A"] - data["kl_A_repeat"]).max()))
        checks["fixed-prefix arrays finite, one value per measured position, KL not negative"] = bool(ok)
        checks["the two nearest passes agree to 1e-3 at every position"] = repeat < 1e-3
        notes["largest |KL(A) - KL(A again)| at one position"] = repeat
    passed = all(checks.values())
    record = {"time": time.strftime("%F %T"), "passed": passed, "prompts": ids, "checks": checks, "notes": notes}
    if passed:
        (EXP / "configs/v_rounding/dev_checked").write_text(json.dumps(record, indent=1) + "\n")
    else:
        out = ROOT / "report"
        out.mkdir(parents=True, exist_ok=True)
        (out / "dev_check_failed.json").write_text(json.dumps(record, indent=1) + "\n")
    print(json.dumps(record, indent=1))
    raise SystemExit(0 if passed else 1)


if __name__ == "__main__":
    main()
