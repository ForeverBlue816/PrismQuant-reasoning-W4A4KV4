#!/usr/bin/env python3
"""Round 4: controls on the rotation, expressed as a replacement of the pipeline's rotation set.

No file of the research pipeline is edited. The pipeline builds its rotations through the class named by
``e19.Qwen3RotationSet`` (``install_extension_hooks`` points E14 at it on every command); ``install`` replaces
that name with a subclass whose behaviour is fixed by a specification stored in the workdir's RQ_VARIANT.json:

  {"r1": kind, "r2": kind, "r4": kind,             kind: "c0" (the calibrated factor, unchanged), "haar", "identity"
   "haar_seed": 0,
   "r4_masks": {"file": <masks.pt>, "choice": {"<layer>": <mask index>}},
   "factors": {"r1": <factor.pt>, "r4": {"<layer>": <factor.pt>}}}

  "haar"      a dense orthogonal matrix drawn from the Haar measure (QR of a Gaussian matrix in float64, columns
              sign-fixed by the diagonal of R), one per site instance, under the method's sharing constraints:
              one R1 for the residual stream, one R2 per layer applied to every head, one R4 per layer.
  "identity"  no rotation at that site (RMSNorm fusion is untouched).
  "r4_masks"  G2: at the listed layers the +-1 sign vector applied before the block Hadamard is replaced by the
              chosen row of the mask file. Householder maps, permutation and group membership are the C0 factor's.

  "factors"   task of 2026-12-21: at the listed sites the calibrated factor is replaced by a factor file of the same
              structure (act.RotationFactor, written by scripts/dar_candidates.py; paths relative to the experiment
              root). The site's kind stays "c0": signs, block Hadamard and run-time cost are unchanged.

Everything downstream (weight fold, rotation-only control, GPTQ, runtime hooks) is the pipeline's own code and sees
the replaced rotation through ``apply``.
"""
from __future__ import annotations

from typing import Any

import torch

KINDS = ("c0", "haar", "identity")
HAAR_OFFSET = 7_000_000          # keeps the Haar seeds apart from the pipeline's sign seeds


def mask_seed(e14, alternative: int, layer: int) -> int:
    """Alternative j uses the sign seed the pipeline would use for base seed j at this layer."""
    return e14._seed(alternative, "r4", layer)


def build_masks(e14, layers: list[int], n: int, group: int, alternatives: int = 7) -> dict[int, torch.Tensor]:
    """[1 + alternatives, n] sign vectors per layer: row 0 is C0's, row j the seeded alternative j with the signs of
    the DC slots (first slot of every group, where the protected directions sit) frozen to C0's."""
    masks = {}
    slots = torch.arange(0, n, group)
    for layer in layers:
        c0 = e14._signs(n, mask_seed(e14, 0, layer), torch.device("cpu"))
        rows = [c0]
        for alternative in range(1, alternatives + 1):
            signs = e14._signs(n, mask_seed(e14, alternative, layer), torch.device("cpu"))
            signs[slots] = c0[slots]
            rows.append(signs)
        masks[layer] = torch.stack(rows)
    return masks


def haar(n: int, seed: int, device: torch.device) -> torch.Tensor:
    generator = torch.Generator(device="cpu").manual_seed(seed)
    gaussian = torch.randn((n, n), generator=generator, dtype=torch.float64).to(device)
    q, r = torch.linalg.qr(gaussian)
    q = q * torch.sign(torch.diagonal(r)).unsqueeze(0)
    return q.float()


def install(spec: dict[str, Any], e14, e19) -> type:
    """Replace the pipeline's rotation set by the one `spec` describes; returns the new class."""
    for label in ("r1", "r2", "r4"):
        if spec.get(label, "c0") not in KINDS:
            raise ValueError(f"{label}: {spec[label]!r}")
    original = getattr(e19, "_rq_original_rotation_set", e19.Qwen3RotationSet)
    e19._rq_original_rotation_set = original
    mask_spec = spec.get("r4_masks")

    class ControlRotationSet(original):
        rq_spec = spec

        def __init__(self, workdir, model_key, method, seed, config, device):
            super().__init__(workdir, model_key, method, seed, config, device)
            self.rq_dense: dict[tuple[str, int], torch.Tensor] = {}
            self.rq_masks: dict[int, torch.Tensor] = {}
            sizes = {"r1": self.hidden, "r2": self.head_dim, "r4": self.intermediate}
            for label, n in sizes.items():
                if spec.get(label, "c0") != "haar":
                    continue
                for layer in ([0] if label == "r1" else range(self.layers)):
                    seed_value = HAAR_OFFSET + e14._seed(int(spec.get("haar_seed", 0)), label, layer)
                    self.rq_dense[(label, layer)] = haar(n, seed_value, device)
            if spec.get("factors"):
                from pathlib import Path
                from nar import activation_experiments as act
                root = Path(__file__).resolve().parent.parent
                files = spec["factors"]
                if files.get("r1"):
                    if spec.get("r1", "c0") != "c0":
                        raise ValueError("a factor file needs kind c0 at that site")
                    self.r1 = act.RotationFactor.load(root / files["r1"], device)
                for layer, path in (files.get("r4") or {}).items():
                    if spec.get("r4", "c0") != "c0":
                        raise ValueError("a factor file needs kind c0 at that site")
                    self.r4[int(layer)] = act.RotationFactor.load(root / path, device)
                    if hasattr(self, "r4_wy"):      # the compact form the run-time hook uses
                        w, y = e19.compact_wy(self.r4[int(layer)].reflectors, self.r4[int(layer)].active)
                        self.r4_wy[int(layer)] = e19.WYFactor(self.r4[int(layer)], w, y)
            if mask_spec:
                rows = torch.load(mask_spec["file"], map_location="cpu", weights_only=True)
                for layer, index in mask_spec["choice"].items():
                    self.rq_masks[int(layer)] = rows[int(layer)][int(index)].float().to(device)

        def kind(self, label: str) -> str:
            return spec.get(label, "c0")

        def signs(self, label, layer, n):
            if label == "r4" and layer in self.rq_masks:
                return self.rq_masks[layer]
            return super().signs(label, layer, n)

        def apply(self, label, layer, value):
            kind = self.kind(label)
            if kind == "c0":
                return super().apply(label, layer, value)
            if kind == "identity":
                return value.float()
            q = self.rq_dense[(label, 0 if label == "r1" else layer)]
            return (value.float().reshape(-1, q.shape[0]) @ q.T).reshape(value.shape)

        def apply_inverse(self, label, layer, value):
            kind = self.kind(label)
            if kind == "identity":
                return value.float()
            q = self.rq_dense[(label, 0 if label == "r1" else layer)]
            return (value.float().reshape(-1, q.shape[0]) @ q).reshape(value.shape)

    transpose = getattr(e19, "_rq_original_apply_transpose", e19.apply_transpose)
    e19._rq_original_apply_transpose = transpose

    def apply_transpose(rotations, label, layer, value):
        if getattr(rotations, "rq_spec", None) is not None and rotations.kind(label) != "c0":
            return rotations.apply_inverse(label, layer, value)
        return transpose(rotations, label, layer, value)

    e19.apply_transpose = apply_transpose
    e19.Qwen3RotationSet = ControlRotationSet
    e19.install_extension_hooks()
    return ControlRotationSet
