#!/usr/bin/env python3
"""DAR-Lite: 8 shared angles after C0's R1, fitted without labels (task of 2026-12-22, section 4; amendment 4).

R' = U(theta) R1. In every 128-wide group of the rotated coordinates, rows 1..8 and 9..16 of the order-128
Sylvester-Walsh matrix (row 0, the constant, is skipped) span 8 planes; plane j is turned by theta_j, the same in every
group and layer. U keeps every group's constant vector, so the subspace the quantizer's offsets absorb is C0's.

Objective: KL(float || A4-only), the real INT4 error x -> R'^T Q(R' x) injected at both entries of every layer at the
source positions of a window (floating-point model, clean prefix; scripts/dar_zero.py), targets fixed.

  selftest   theta = 0, inverse, group means, the oracle's lite(), function unchanged without the quantizer
  spsa       16 two-sided steps on the construction sequences (step s: sequence s, first window; Rademacher Delta from
             (20261222, s); theta +- 0.02 Delta; Adam 0.01 rad; clip +-0.15; start at zero)
  eval       selection set, all windows: theta = 0, the final theta, three random directions of the same norm
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
EXP = HERE.parent
sys.path.insert(0, str(HERE))
import dar_fwd as fwd  # noqa: E402
import dar_zero  # noqa: E402

ANGLES, STEPS, DELTA, RATE, CLIP = 8, 16, 0.02, 0.01, 0.15


def planes(device, dtype=torch.float32):
    walsh = torch.ones((1, 1), dtype=torch.float64)
    for _ in range(7):
        walsh = torch.cat([torch.cat([walsh, walsh], 1), torch.cat([walsh, -walsh], 1)], 0)
    rows = (walsh[1:1 + 2 * ANGLES] / 128 ** 0.5).to(device=device, dtype=dtype)
    return rows[:ANGLES], rows[ANGLES:]


def lite(x: torch.Tensor, theta: torch.Tensor, a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """The oracle's lite() (docs/2026-12-22/dar_mx_checks.py): post-rotation of an R1 output; the inverse uses -theta."""
    z = x.reshape(-1, 128)
    u, v = z @ a.T, z @ b.T
    cs, sn = (torch.cos(theta) - 1.0).to(z.dtype), torch.sin(theta).to(z.dtype)
    return (z + (u * cs - v * sn) @ a + (u * sn + v * cs) @ b).reshape(x.shape)


class Lite:
    def __init__(self, setup: dar_zero.Setup):
        self.setup = setup
        self.matrix = setup.matrix("c0")
        self.a, self.b = planes("cuda")

    def taps(self, theta: torch.Tensor, sources: int, quantizer=None):
        theta = theta.double().to("cuda")
        return dar_zero.Inject(self.matrix, fwd.ENTRIES, sources, quantizer or self.setup.quantizer,
                               transform=lambda r: lite(r, theta, self.a, self.b), inverse=lambda q: lite(q, -theta, self.a, self.b))

    @torch.no_grad()
    def kl_sum(self, piece, window, prefix, logp, theta) -> float:
        hidden, _ = fwd.run(self.setup.net, piece, window["start"], prefix, taps=self.taps(theta, window["sources"]))
        lo, hi = window["lo"] - window["start"], window["hi"] - window["start"]
        other = torch.log_softmax(self.setup.net.logits(hidden[0, lo:hi]).float(), dim=-1)
        return float((logp.exp() * (logp - other)).sum(-1).double().sum())


@torch.no_grad()
def selftest(lt: Lite, out: Path) -> bool:
    setup = lt.setup
    oracle = __import__("dar_mx").oracle()
    generator = torch.Generator(device="cuda").manual_seed(3)
    x = torch.randn((64, setup.d), device="cuda", dtype=torch.float64, generator=generator)
    theta = (torch.rand(ANGLES, device="cuda", dtype=torch.float64, generator=generator) - 0.5) * 0.3
    a, b = planes("cuda", torch.float64)
    turned = lite(x, theta, a, b)
    report = {"theta_zero_is_identity": bool(torch.equal(lite(x, torch.zeros_like(theta), a, b), x)),
              "inverse_max_error": float((lite(turned, -theta, a, b) - x).abs().max()),
              "group_mean_max_change": float((turned.reshape(-1, 128).mean(1) - x.reshape(-1, 128).mean(1)).abs().max()),
              "norm_max_change": float((turned.norm(dim=-1) - x.norm(dim=-1)).abs().max()),
              "oracle_max_difference": float(np.abs(oracle.lite(x.cpu().numpy(), theta.cpu().numpy()) - turned.cpu().numpy()).max()),
              "moved": float((turned - x).norm() / x.norm())}
    row = setup.rows("construction", 1)[0]
    ids = torch.tensor(row["ids"][:1024], device="cuda")
    window = {"index": 0, "start": 0, "stop": 1024, "lo": row["measure_start"] - 1, "hi": 1023, "sources": 1024 - dar_zero.TAIL}
    _x, logp, _cache = dar_zero.clean_pass(setup, ids, window, None, record=False)
    hidden, _ = fwd.run(setup.net, ids, 0, None, taps=lt.taps(theta.float(), window["sources"], quantizer=lambda r: r))
    other = torch.log_softmax(setup.net.logits(hidden[0, window["lo"]:window["hi"]]).float(), dim=-1)
    report["float_function_max_abs_logp_diff"] = float((logp - other).abs().max())
    report["float_function_mean_kl"] = float((logp.exp() * (logp - other)).sum(-1).mean())
    zero = lt.kl_sum(ids, window, None, logp, torch.zeros(ANGLES))
    plain_hidden, _ = fwd.run(setup.net, ids, 0, None, taps=dar_zero.Inject(lt.matrix, fwd.ENTRIES, window["sources"], setup.quantizer))
    plain = torch.log_softmax(setup.net.logits(plain_hidden[0, window["lo"]:window["hi"]]).float(), dim=-1)
    report["theta_zero_kl_equals_c0_injection"] = [zero, float((logp.exp() * (logp - plain)).sum(-1).double().sum())]
    report["passed"] = bool(report["theta_zero_is_identity"] and report["inverse_max_error"] < 1e-10 and report["group_mean_max_change"] < 1e-12
                            and report["oracle_max_difference"] < 1e-10 and report["float_function_mean_kl"] < 1e-6
                            and abs(report["theta_zero_kl_equals_c0_injection"][0] - report["theta_zero_kl_equals_c0_injection"][1]) < 1e-9)
    (out / "selftest.json").write_text(json.dumps(report, indent=1))
    print("[dar_lite] selftest", json.dumps(report), flush=True)
    return report["passed"]


@torch.no_grad()
def spsa(lt: Lite, out: Path) -> torch.Tensor:
    setup = lt.setup
    rows = setup.rows("construction")
    theta = torch.zeros(ANGLES, dtype=torch.float64)
    m, v = torch.zeros_like(theta), torch.zeros_like(theta)
    history = []
    for step in range(STEPS):
        row = rows[step % len(rows)]
        window = dar_zero.windows_of(row)[0]
        piece = torch.tensor(row["ids"][window["start"]:window["stop"]], device="cuda")
        _x, logp, _cache = dar_zero.clean_pass(setup, piece, window, None, record=False)
        targets = window["hi"] - window["lo"]
        sign = torch.tensor(np.random.default_rng([20261222, step]).integers(0, 2, ANGLES) * 2.0 - 1.0, dtype=torch.float64)
        plus = lt.kl_sum(piece, window, None, logp, (theta + DELTA * sign).float()) / targets
        minus = lt.kl_sum(piece, window, None, logp, (theta - DELTA * sign).float()) / targets
        here = lt.kl_sum(piece, window, None, logp, theta.float()) / targets          # logged only; not used by the update
        gradient = (plus - minus) / (2 * DELTA) * sign
        m = 0.9 * m + 0.1 * gradient
        v = 0.999 * v + 0.001 * gradient.square()
        update = RATE * (m / (1 - 0.9 ** (step + 1))) / ((v / (1 - 0.999 ** (step + 1))).sqrt() + 1e-8)
        theta = (theta - update).clamp(-CLIP, CLIP)
        history.append({"step": step, "sequence": row["id"], "targets": targets, "delta_signs": sign.tolist(), "kl_plus": plus, "kl_minus": minus,
                        "kl_at_theta_before_the_step": here, "theta_after": theta.tolist()})
        print(f"[dar_lite] step {step} {row['id']} KL {here:.6f} + {plus:.6f} - {minus:.6f} theta {[round(t, 4) for t in theta.tolist()]}", flush=True)
        del logp
    (out / "spsa.json").write_text(json.dumps({"command": " ".join(sys.argv), "steps": STEPS, "delta": DELTA, "rate": RATE, "clip": CLIP,
                                               "theta": theta.tolist(), "history": history}, indent=1))
    return theta


@torch.no_grad()
def evaluate(lt: Lite, theta: torch.Tensor, out: Path) -> None:
    setup = lt.setup
    rows = setup.rows("selection")
    norm = float(theta.norm())
    settings = {"c0": torch.zeros(ANGLES), "lite": theta.float()}
    for seed in (1, 2, 3):
        direction = torch.tensor(np.random.default_rng([20261222, 100 + seed]).normal(size=ANGLES))
        settings[f"random{seed}"] = (direction / direction.norm() * norm).float()
    per_question = {name: [] for name in settings}
    started = time.time()
    for row in rows:
        ids = torch.tensor(row["ids"], device="cuda")
        prefix, totals, targets = None, {name: 0.0 for name in settings}, 0
        for window in dar_zero.windows_of(row):
            piece = ids[window["start"]:window["stop"]]
            _x, logp, cache = dar_zero.clean_pass(setup, piece, window, prefix, record=False)
            if logp is not None:
                for name, value in settings.items():
                    totals[name] += lt.kl_sum(piece, window, prefix, logp, value)
                targets += window["hi"] - window["lo"]
            del logp
            prefix = fwd.join(prefix, cache)
        del prefix
        torch.cuda.empty_cache()
        for name in settings:
            per_question[name].append(totals[name] / targets)
        print(f"[dar_lite] eval {row['id']} " + " ".join(f"{name} {per_question[name][-1]:.6f}" for name in settings)
              + f" {(time.time() - started) / 60:.1f} min", flush=True)
    picks = np.random.default_rng(20261221).integers(0, len(rows), size=(20000, len(rows)))
    base = np.array(per_question["c0"])
    summary = {}
    for name, values in per_question.items():
        values = np.array(values)
        ratio = values[picks].mean(1) / base[picks].mean(1)
        summary[name] = {"mean_kl": float(values.mean()), "ratio_to_c0": float(values.mean() / base.mean()),
                         "ratio_interval": [float(np.quantile(ratio, 0.025)), float(np.quantile(ratio, 0.975))]}
    randoms = sorted(summary[f"random{seed}"]["mean_kl"] for seed in (1, 2, 3))
    verdict = {"lite_ratio_to_c0": summary["lite"]["ratio_to_c0"], "random_median_ratio_to_c0": randoms[1] / base.mean(),
               "at_least_5_percent_lower": bool(summary["lite"]["ratio_to_c0"] <= 0.95),
               "below_random_median": bool(summary["lite"]["mean_kl"] < randoms[1])}
    verdict["gptq_gate"] = bool(verdict["at_least_5_percent_lower"] and verdict["below_random_median"])
    (out / "eval.json").write_text(json.dumps({"command": " ".join(sys.argv), "theta": theta.tolist(), "theta_norm": norm,
                                               "settings": {name: value.tolist() for name, value in settings.items()},
                                               "sequences": [row["id"] for row in rows], "per_question": per_question,
                                               "summary": summary, "verdict": verdict}, indent=1))
    print("[dar_lite] verdict", json.dumps({"summary": summary, "verdict": verdict}), flush=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="m1")
    parser.add_argument("--out", required=True)
    cli = parser.parse_args()
    out = EXP / cli.out
    out.mkdir(parents=True, exist_ok=True)
    setup = dar_zero.Setup(cli.model)
    lt = Lite(setup)
    (out / "meta.json").write_text(json.dumps({"command": " ".join(sys.argv), "angles": ANGLES, **setup.rq.environment_record()}, indent=1, default=str))
    if not selftest(lt, out):
        raise SystemExit("[dar_lite] self-test failed")
    if (out / "spsa.json").exists():
        theta = torch.tensor(json.loads((out / "spsa.json").read_text())["theta"], dtype=torch.float64)
    else:
        theta = spsa(lt, out)
    evaluate(lt, theta, out)
    (out / "DONE").write_text(time.strftime("%F %T"))


if __name__ == "__main__":
    main()
