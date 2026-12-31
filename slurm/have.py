#!/usr/bin/env python3
"""Check of slurm/rm_feed.py: 0 when every path exists, 75 (ask again later) otherwise."""
import sys
from pathlib import Path
sys.exit(0 if all(Path(p).exists() for p in sys.argv[1:]) else 75)
