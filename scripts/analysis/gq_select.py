#!/usr/bin/env python3
"""Selection rule of configs/gq/plan.json: gq_select.py [--expect TAG:MODE]

Lowest mean KL among the candidates whose long-distance update margin on the 48 construction programs is not below C0's.
A candidate with a missing table is out only when what is there decides it: KL above the winner's, or an update margin
whose 95% interval lies below C0 on at least 20 programs. Exit 0: decided (and equal to --expect), 75: tables missing,
2: decided for another candidate. Writes configs/gq/selected.json once; a later call only compares with it."""
import argparse
import contextlib
import io
import json
import sys
import time

import gq_report

cli = argparse.ArgumentParser()
cli.add_argument("--expect")
cli = cli.parse_args()
path = gq_report.EXP / "configs/gq/selected.json"
if not path.exists():
    with contextlib.redirect_stdout(io.StringIO()):
        state, kl = gq_report.state("construct"), gq_report.kl()
    names = json.loads((gq_report.EXP / "configs/gq/plan.json").read_text())["candidates"]
    table = {}
    for n in names:
        long = state.get(n, {}).get("long")
        m = long["contrasts"]["method - c0"]["margin_update"] if long else None
        table[n] = {"kl": kl[n]["kl"] if n in kl and kl[n]["sequences"] == 16 else None, "programs": long["programs"] if long else 0,
                    "margin_update_minus_c0": [round(m[k], 3) for k in ("value", "low", "high")] if m else None}
    table["C0"].update(programs=48, margin_update_minus_c0=[0.0, 0.0, 0.0])
    full = {n: t for n, t in table.items() if t["kl"] is not None and t["programs"] == 48 and t["margin_update_minus_c0"][0] >= 0}
    best = min(full, key=lambda n: full[n]["kl"])
    open_ = [n for n, t in table.items() if n not in full and not (t["kl"] is not None and (t["kl"] >= full[best]["kl"] or t["programs"] == 48))
             and not (t["programs"] >= 20 and t["margin_update_minus_c0"][2] < 0)]
    if open_:
        print("undecided:", open_, "best so far", best)
        sys.exit(75)
    path.write_text(json.dumps({"selected": best, "tag_and_mode": gq_report.METHODS.get(best, ("c0", None, "min"))[::2], "written": time.strftime("%F %T"),
                                "table": table, "decided_without_full_tables": [n for n, t in table.items() if t["kl"] is None or t["programs"] < 48]}, indent=1))
d = json.loads(path.read_text())
print("selected", d["selected"], d["tag_and_mode"])
sys.exit(0 if cli.expect in (None, ":".join(map(str, d["tag_and_mode"]))) else 2)
