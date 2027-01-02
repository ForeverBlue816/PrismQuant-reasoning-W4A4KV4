#!/usr/bin/env python3
"""Gate of configs/gq/clean_generation.json for slurm/rm_feed.py: 75 not complete, 0 go, 2 stop. CPU, seconds."""
import json
import subprocess
import sys
from pathlib import Path

EXP = Path(__file__).resolve().parents[2]
test, wb, site = (EXP / x for x in ("runs/gq/checks/clean_generation_m2_gqC.json", "runs/gq/clean_memory/m2_gqC_wb", "runs/gq/clean_memory/m2_gqC_site"))
if not (test.exists() and (wb / "DONE").exists()):
    sys.exit(75)
report = EXP / "runs/gq/report/clean_memory_m2_gqC.json"
if not report.exists():
    subprocess.run([sys.executable, str(EXP / "scripts/analysis/gq_second_look.py"), "m2_gqC", *(str(x.relative_to(EXP)) for x in (wb, site) if (x / "DONE").exists())], check=True, capture_output=True)
r = json.loads(report.read_text())["clean_memory"]
go = json.loads(test.read_text())["passed"] and r["recovered_percent"]["wb32"][0] >= 50 and r["share_of_removable_copying_percent"]["wb32"][0] >= 50
print("go" if go else "stop", r["recovered_percent"]["wb32"], r["share_of_removable_copying_percent"]["wb32"])
sys.exit(0 if go else 2)
