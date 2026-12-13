#!/usr/bin/env python3
"""Round 4 follow-up: C0 and the all-site Haar control, teacher-forced one after the other in the same job, on the
same GPU and with the same execution settings (r3_top200.py, 512-token chunks, BF16 reference, P1(a) sequences).
The existing checkpoints are reused; nothing is quantized again. Outputs: <out>/m1_c0, <out>/m1_g1haar."""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

TAGS = ("c0", "g1haar")
INPUTS = "data/round2/m1_p1a.jsonl"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", required=True)
    cli = parser.parse_args()
    exp_root = Path(__file__).resolve().parent.parent
    out_root = exp_root / cli.out
    out_root.mkdir(parents=True, exist_ok=True)
    import torch
    record = {"command": " ".join(sys.argv), "gpu": torch.cuda.get_device_name(0), "torch": torch.__version__,
              "started": time.strftime("%F %T"), "passes": []}
    for tag in TAGS:
        command = [sys.executable, str(exp_root / "scripts/r3_top200.py"), "--model", "m1", "--checkpoint", tag,
                   "--inputs", INPUTS, "--out", f"{cli.out}/m1_{tag}"]
        clock = time.time()
        subprocess.run(command, check=True, cwd=exp_root)
        record["passes"].append({"tag": tag, "command": " ".join(command[1:]), "seconds": time.time() - clock})
    record["finished"] = time.strftime("%F %T")
    (out_root / "pair.json").write_text(json.dumps(record, indent=1))
    (out_root / "DONE").write_text(time.strftime("%F %T"))


if __name__ == "__main__":
    main()
