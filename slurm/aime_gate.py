#!/usr/bin/env python3
"""aime_gate.py <tag> <mode>: 0 when the runtime check passed and the rule of the plan chose this candidate; 75 later; 2 never."""
import json
import subprocess
import sys
from pathlib import Path

tag, mode = sys.argv[1:]
check = Path(f"runs/gq/checks/runtime_m2_{tag}.json")
if not check.exists():
    sys.exit(75)
if not json.loads(check.read_text())["passed"]:
    print("runtime check failed")
    sys.exit(2)
sys.exit(subprocess.run([sys.executable, "scripts/analysis/gq_select.py", "--expect", f"{tag}:{mode}"]).returncode)
