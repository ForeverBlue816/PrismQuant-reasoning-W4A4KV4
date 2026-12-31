#!/usr/bin/env python3
"""scripts/rm_measure.py (frozen by configs/mechanism/validation.json, not edited) with the A4 modes of scripts/gq_core.py:
passes c0, c0fit, c0mean (w4) and a4only, a4fit, a4mean (wf). All other arguments as in rm_measure.py."""
import gq_core
import rm_measure as rm

for mode in ("fit", "mean"):
    rm.W4[f"c0{mode}"] = {"a": {f"mode:{mode}"}}
    rm.WF[f"a4{mode}"] = {"a": {f"mode:{mode}"}, "k": False, "v": False}
_load = rm.dar_runtime.load
rm.dar_runtime.load = lambda *a, wrap=None, **k: _load(*a, wrap=gq_core.wrap(rm.tail_attention), **k)

if __name__ == "__main__":
    rm.main()
