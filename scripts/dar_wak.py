#!/usr/bin/env python3
"""Attribution of the C0 loss to W4, A4 and K4 by teacher forcing (task of 2026-12-21, section 4.1).

The BF16 reference (default attention) and the C0 runtime are teacher-forced over the same tokens, 512-token chunks,
one KV cache per pass. V stays INT4 nearest in every pass but `allfloat`. Passes (scripts/dar_runtime.py):

  W{4,f}A{4,f}K{4,f}   the 8 combinations; W4A4K4 is C0, WfAfKf has only V4 left
  C0_repeat            W4A4K4 again, same path
  C0_chunk256          W4A4K4 with 256-token chunks
  A_qkv, A_o, A_gateup, A_down   W4, K4, the activation quantizer of one entry class off, the other three on
  allfloat             Wf, Af, Kf and V in floating point at every layer: the rotations alone
  fp32_plain           the original model in float32 with default attention: precision and kernel only

Per measured position: full-vocabulary KL(BF16 || pass) at T=1, top-1 agreement with BF16, NLL of the observed next
token. One file per sequence: <out>/<id>.npz. `--passes core` keeps C0, the three single restorations and the repeat.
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
sys.path.insert(0, str(HERE))
import dar_runtime  # noqa: E402
import r2_measure as rm  # noqa: E402
import rq_common as rq  # noqa: E402

COMBOS = [(w, a, k) for w in (True, False) for a in (True, False) for k in (True, False)]


def name_of(w: bool, a: bool, k: bool) -> str:
    return f"W{'4' if w else 'f'}A{'4' if a else 'f'}K{'4' if k else 'f'}"


def plan(kind: str) -> dict:
    """Ordered so that the weights are swapped once."""
    out = {}
    if kind == "wa":        # rotation controls: the checkpoint as it is, and with the activation quantizers off (no float weights needed)
        out["W4A4K4"] = dict(w=True, a=True, k=True)
        out["W4AfK4"] = dict(w=True, a=False, k=True)
        return out
    if kind == "core":
        out["W4A4K4"] = dict(w=True, a=True, k=True)
        out["C0_repeat"] = dict(w=True, a=True, k=True)
        out["W4AfK4"] = dict(w=True, a=False, k=True)
        out["W4A4Kf"] = dict(w=True, a=True, k=False)
        out["WfA4K4"] = dict(w=False, a=True, k=True)
        return out
    for w, a, k in COMBOS:
        if w:
            out[name_of(w, a, k)] = dict(w=w, a=a, k=k)
    out["C0_repeat"] = dict(w=True, a=True, k=True)
    out["C0_chunk256"] = dict(w=True, a=True, k=True, chunk=256)
    for entry in dar_runtime.A_KINDS:
        out[f"A_{entry}"] = dict(w=True, a=[entry], k=True)
    for w, a, k in COMBOS:
        if not w:
            out[name_of(w, a, k)] = dict(w=w, a=a, k=k)
    out["allfloat"] = dict(w=False, a=False, k=False, vfloat=True)
    return out


def load_rows(cli, exp_root: Path) -> list[dict]:
    if cli.sequences:
        rows = [json.loads(line) for line in open(exp_root / cli.sequences) if line.strip()]
    else:
        import vr_local
        freeze = json.loads((exp_root / "configs/v_rounding/freeze.json").read_text())
        count = len(freeze["sets"]["development"]["pool_idx"])
        rows = vr_local.load_sequences(argparse.Namespace(set="development", rows=list(range(count))), exp_root, freeze)
    if cli.rows is not None:
        rows = [rows[i] for i in cli.rows]
    return rows


def forward(model, tensor: torch.Tensor, chunk: int, first: int):
    """Yields (absolute positions j, hidden states at j) for the measured positions: j from first - 1 to len - 2."""
    stepper = rm.Stepper(model)
    for start in range(0, tensor.shape[0], chunk):
        piece = tensor[start:start + chunk].unsqueeze(0)
        hidden = stepper(piece, start)
        low, high = max(first - 1 - start, 0), min(piece.shape[1], tensor.shape[0] - 1 - start)
        if high > low:
            yield start + low, hidden[low:high]
    del stepper


@torch.inference_mode()
def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="m1")
    parser.add_argument("--tag", default="c0")
    parser.add_argument("--sequences", help="jsonl with id, ids, measure_start (default: the 32 M1 development sequences)")
    parser.add_argument("--rows", type=int, nargs="*")
    parser.add_argument("--limit", type=int, help="tokens per sequence (tests)")
    parser.add_argument("--passes", default="full", choices=["full", "core", "wa"])
    parser.add_argument("--plain", action="store_true", help="add the fp32_plain pass (one more model on the GPU)")
    parser.add_argument("--check", action="store_true", help="layer-0 V of the K4 and Kf passes of the first sequence must be equal")
    parser.add_argument("--chunk", type=int, default=512)
    parser.add_argument("--out", required=True)
    cli = parser.parse_args()
    exp_root = HERE.parent
    out = exp_root / cli.out
    out.mkdir(parents=True, exist_ok=True)
    model, hooks, info = dar_runtime.load(cli.model, cli.tag, float_weights=cli.passes != "wa")
    layers = len(model.model.layers)
    reference = rm.load_reference(argparse.Namespace(model=cli.model), "default")
    plain = None
    if cli.plain:
        from transformers import AutoModelForCausalLM
        plain = AutoModelForCausalLM.from_pretrained(rq.snapshot_path(rq.MODELS[cli.model]["id"]), torch_dtype=torch.float32).cuda().eval()
    passes = plan(cli.passes)
    rows = load_rows(cli, exp_root)
    meta = {"command": " ".join(sys.argv), "args": vars(cli), "quantized": info, "passes": passes,
            "reference": "BF16, default attention", "sequences": [row["id"] for row in rows],
            "started": time.strftime("%F %T"), **rq.environment_record()}
    (out / "meta.json").write_text(json.dumps(meta, indent=1, default=str))
    started = time.time()
    checks = {}
    for count, row in enumerate(rows):
        target = out / f"{row['id']}.npz"
        if target.exists():
            continue
        ids = row["ids"][:cli.limit] if cli.limit else row["ids"]
        first = row["measure_start"]
        tensor = torch.tensor(ids, dtype=torch.long)
        nxt = tensor[first:].to("cuda").unsqueeze(1)                    # token j + 1 for j = first - 1 ...
        log_ref = torch.empty((len(ids) - first, reference.lm_head.out_features), dtype=torch.float32, device="cuda")
        for low, hidden in forward(reference, tensor, cli.chunk, first):
            log_ref[low - (first - 1):low - (first - 1) + hidden.shape[0]] = torch.log_softmax(reference.lm_head(hidden).float(), dim=-1)
        store = {"p_max": log_ref.max(-1).values.exp(), "p_next": log_ref.gather(1, nxt).squeeze(1).exp(),
                 "nll_bf16": -log_ref.gather(1, nxt).squeeze(1)}

        def score(name, net, chunk):
            kl, agree, nll = [], [], []
            for low, hidden in forward(net, tensor, chunk, first):
                a = log_ref[low - (first - 1):low - (first - 1) + hidden.shape[0]]
                c = torch.log_softmax(net.lm_head(hidden).float().to("cuda"), dim=-1)
                kl.append((a.exp() * (a - c)).sum(-1))
                agree.append(a.argmax(-1) == c.argmax(-1))
                nll.append(-c.gather(1, nxt[low - (first - 1):low - (first - 1) + hidden.shape[0]]).squeeze(1))
            store[f"kl_{name}"], store[f"agree_{name}"], store[f"nll_{name}"] = torch.cat(kl), torch.cat(agree), torch.cat(nll)

        for name, spec in passes.items():
            hooks.set_policy(float_layers=list(range(layers)) if spec.get("vfloat") else ())
            hooks.set_switches(w=spec["w"], a=spec["a"] if isinstance(spec["a"], bool) else set(spec["a"]), k=spec["k"])
            record = cli.check and count == 0 and name in ("W4A4K4", "W4A4Kf")
            if record:
                hooks.mx_calls = {}
            score(name, model, spec.get("chunk", cli.chunk))
            if record:
                calls = [call for call in hooks.mx_calls.get(0, [])]
                checks[name] = [(kind, value.cpu(), deq.cpu()) for kind, value, deq in calls[:2]]
                hooks.mx_calls = None
        hooks.set_policy()
        hooks.set_switches()
        if plain is not None:
            score("fp32_plain", plain, cli.chunk)
        if cli.check and count == 0 and len(checks) == 2:
            a, b = checks["W4A4K4"], checks["W4A4Kf"]
            result = {"calls_compared": len(a), "kinds": [x[0] for x in a],
                      "layer0_v_input_equal": all(torch.equal(x[1], y[1]) for x, y in zip(a, b)),
                      "layer0_v_quantized_equal": all(torch.equal(x[2], y[2]) for x, y in zip(a, b)),
                      "repeat_bitwise_equal": bool(torch.equal(store["kl_W4A4K4"], store["kl_C0_repeat"])),
                      "k_pass_differs_from_c0": bool(not torch.equal(store["kl_W4A4K4"], store["kl_W4A4Kf"]))}
            (out / "check.json").write_text(json.dumps(result, indent=1))
            print("[dar_wak] check", json.dumps(result), flush=True)
            checks = {}
        arrays = {key: value.double().cpu().numpy().astype(np.float32) for key, value in store.items()}
        np.savez_compressed(target, **arrays)
        line = " ".join(f"{name} {arrays['kl_' + name].mean():.4f}" for name in list(passes) + (["fp32_plain"] if plain is not None else []))
        print(f"[dar_wak] {count + 1}/{len(rows)} {row['id']} {len(ids)} tokens KL {line} {(time.time() - started) / 60:.1f} min", flush=True)
        del log_ref, store
        torch.cuda.empty_cache()
    (out / "DONE").write_text(time.strftime("%F %T"))


if __name__ == "__main__":
    main()
