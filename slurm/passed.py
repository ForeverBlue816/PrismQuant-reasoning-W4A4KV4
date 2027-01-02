#!/usr/bin/env python3
"""Check of slurm/rm_feed.py: 75 while the JSON file is missing, 0 when its `passed` is true, 2 otherwise."""
import json
import sys
from pathlib import Path
p = Path(sys.argv[1])
sys.exit(75 if not p.exists() else 0 if json.loads(p.read_text()).get("passed") else 2)
