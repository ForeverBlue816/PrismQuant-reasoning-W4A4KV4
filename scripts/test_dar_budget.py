#!/usr/bin/env python3
"""Test of the budget-area metric of scripts/analysis/dar_budget.py (CPU, a few seconds).

  1. the M2 AIME-120 within-budget counts of Phase 1 give 21.95 (BF16) and 18.24 (PrismQuant C0), difference 3.71
  2. the graded traces give those counts, and through the per-question path the same areas
  3. the trapezoid weights: a flat curve keeps its level, a single step is integrated on the log2 axis
Run: python scripts/test_dar_budget.py   (exit code 0 when everything passes; also collectable by pytest)
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent / "analysis"))
import dar_budget as d  # noqa: E402

N = 120
COUNTS = {"bf16": [0, 0, 10, 29, 54, 77, 84], "prismquant_c0": [0, 1, 6, 22, 38, 70, 81]}
AREA = {"bf16": 21.95, "prismquant_c0": 18.24}
DIFFERENCE = 3.71


def test_weights() -> None:
    w = d.area_weights()
    assert d.BUDGETS == [2048, 4096, 8192, 12288, 16384, 24576, 32768]
    assert abs(w.sum() - 1) < 1e-12 and (w > 0).all()
    assert abs(d.budget_area([37.5] * 7) - 37.5) < 1e-12
    # 100% from 16,384 on: half of the 12,288-16,384 interval plus the last octave, over four octaves
    expected = 100 * ((14 - np.log2(12288)) / 2 + 1) / 4
    assert abs(d.budget_area([0, 0, 0, 0, 100, 100, 100]) - expected) < 1e-9


def test_counts() -> None:
    area = {method: d.area_from_counts(counts, N) for method, counts in COUNTS.items()}
    for method, value in AREA.items():
        assert round(area[method], 2) == value, (method, area[method])
    assert round(area["bf16"] - area["prismquant_c0"], 2) == DIFFERENCE, area


def test_traces() -> None:
    group = d.load_sets()["m2/AIME-120"]
    ids = group["ids"]
    assert len(ids) == N
    area = {}
    for method, counts in COUNTS.items():
        a = d.arrays(group["runs"][method], ids)
        within = d.within_matrix(a["good"], a["tokens"], d.BUDGETS)
        assert within.sum(0).tolist() == counts, (method, within.sum(0).tolist())
        area[method] = float((100 * within.astype(float) @ d.area_weights()).mean())      # the path the bootstrap uses
        assert abs(area[method] - d.area_from_counts(counts, N)) < 1e-9
        assert round(area[method], 2) == AREA[method], (method, area[method])
    assert round(area["bf16"] - area["prismquant_c0"], 2) == DIFFERENCE, area


if __name__ == "__main__":
    for test in (test_weights, test_counts, test_traces):
        test()
        print(f"ok  {test.__name__}")
    print("all passed")
