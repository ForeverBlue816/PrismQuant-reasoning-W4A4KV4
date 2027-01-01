#!/usr/bin/env python3
"""aime_gate.py <tag>: 0 when the runtime check of this refit passed (scripts/test_gq_runtime.py), 75 before it ran, 2 when it
failed; aime_gate.py lean_first: the tail-only KV runtime gave the same tokens. Which refits generate AIME-120 is fixed in configs/gq/amendment_1.json; AIME-120 chooses nothing."""
import json
import sys
from pathlib import Path

name = sys.argv[1]
check = Path(f"runs/gq/checks/{name}.json" if name.startswith(("lean", "runtime", "resume")) else f"runs/gq/checks/runtime_m2_{name}.json")
if not check.exists():
    sys.exit(75)
passed = json.loads(check.read_text())["passed"]
print("runtime check", "passed" if passed else "failed")
sys.exit(0 if passed else 2)
