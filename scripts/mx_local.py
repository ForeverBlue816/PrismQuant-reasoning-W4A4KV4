#!/usr/bin/env python3
"""MXFP4 for the V cache, local replay at layers 0, 9, 18, 27 (task of 2026-12-18, section 3).

One teacher-forced pass of the C0 model (INT4 nearest V everywhere, the pipeline's runtime) over each development
sequence. At each of the four layers the attention call is intercepted as in scripts/vr_local.py: queries, effective
keys, mask and attention weights of that pass are fixed, and only this layer's V outside the 32-token window is
replaced. Against V* (this layer's V not quantized):

  INT4     the pipeline's nearest INT4 (one scale and offset per token and KV head, 128 values)
  MX_RNE   MXFP4, nearest with ties to even
  MX_DC    MXFP4, joint rounding protecting the constant direction of every 32-channel block (table 1)
  MX_W     MXFP4, joint rounding along the fixed random Walsh rows of table 2 of fit_replay.catalog() (control)

MX policies share the scale; joint rounding may raise a block's SSE by at most 1%. Per sequence and layer:
  V     squared error in total, of the block means (32), of the head mean (128), along the Walsh rows of table 2, V energy;
        for MX the share of codes changed against RNE and the largest block SSE ratio against RNE
  out   squared error of the attention output, through o_proj (frozen linear map), and through the real dynamic A4 of
        the o_proj input followed by o_proj (all heads projected together), with the reference energy
Outputs: <out>/<id>.json, <out>/meta.json, <out>/DONE.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE / "mx_ref"))
import pq_mxv  # noqa: E402
import r2_measure as rm  # noqa: E402
import rq_common as rq  # noqa: E402
import vr_local  # noqa: E402

LAYERS = (0, 9, 18, 27)
WINDOW, CHUNK, EPS = 32, 512, 0.01
POLICIES = {"MX_RNE": 0, "MX_DC": 1, "MX_W": 2}                 # index into fit_replay.catalog()
VARIANTS = ("INT4", *POLICIES)


class Sink:
    """policies: name -> None (the pipeline's INT4) or a table [[4 ids] per KV head]; walsh: the table whose rows give
    the control direction of the V metrics."""

    def __init__(self, measure_start: int, base, vr, policies: dict, walsh, layers=LAYERS):
        self.start, self.base, self.vr, self.policies, self.walsh, self.layers = measure_start, base, vr, policies, walsh, set(layers)
        self.cache: dict[tuple, torch.Tensor] = {}
        self.state: dict[int, dict] = {}

    def errors(self, layer: int, value: torch.Tensor) -> dict:
        """Quantization error of every variant on value [1, kv, T, g]; every source token is encoded once."""
        out = {}
        for name, table in self.policies.items():
            known = self.cache.get((layer, name))
            done = 0 if known is None else known.shape[2]
            if done < value.shape[2]:
                fresh = value[:, :, done:]
                if table is None:
                    deq = self.vr.v_qdq(self.base, fresh, fresh.shape[-1], "nearest")
                else:
                    deq = pq_mxv.encode(fresh, torch.tensor(table).view(1, value.shape[1], 1, -1), EPS)
                error = deq - fresh
                known = error if known is None else torch.cat([known, error], dim=2)
                self.cache[(layer, name)] = known
            out[name] = known
        return out

    @torch.inference_mode()
    def chunk(self, layer: int, module, first_query: int, weights: torch.Tensor, value: torch.Tensor) -> None:
        if layer not in self.layers:
            return
        kv_heads, total, group = value.shape[1], value.shape[2], value.shape[3]
        heads = weights.shape[1]
        share = heads // kv_heads
        state = self.state.setdefault(layer, {
            "out": {name: {"attention": 0.0, "linear": 0.0, "a4": 0.0, "linear_by_kv_head": [0.0] * kv_heads} for name in self.policies},
            "reference": {"attention": 0.0, "linear": 0.0, "a4_of_reference": 0.0, "queries": 0}, "value": None})
        state["value"] = value
        errors = self.errors(layer, value)
        positions = first_query + torch.arange(weights.shape[2], device=value.device)
        measured = positions >= self.start
        if not bool(measured.any()):
            return
        source = torch.arange(total, device=value.device)
        outside = source.unsqueeze(0) <= positions[measured].unsqueeze(1) - WINDOW
        w = weights[0][:, measured]
        wq = (w * outside).view(kv_heads, share, -1, total)
        weight = module.o_proj.weight.float()

        def to_rows(per_head: torch.Tensor) -> torch.Tensor:
            return per_head.permute(2, 0, 1, 3).reshape(per_head.shape[2], heads * group)

        star = to_rows(torch.matmul(w.view(kv_heads, share, -1, total), value[0].unsqueeze(1)))
        star_a4 = self.base.dynamic_asym_int4(star, group)[0]
        reference = state["reference"]
        reference["attention"] += float(star.double().square().sum())
        reference["linear"] += float((star @ weight.T).double().square().sum())
        reference["a4_of_reference"] += float(((star_a4 - star) @ weight.T).double().square().sum())
        reference["queries"] += int(measured.sum())
        for name in self.policies:
            delta = to_rows(torch.matmul(wq, errors[name][0].unsqueeze(1)))
            entry = state["out"][name]
            entry["attention"] += float(delta.double().square().sum())
            entry["linear"] += float((delta @ weight.T).double().square().sum())
            entry["a4"] += float(((self.base.dynamic_asym_int4(star + delta, group)[0] - star_a4) @ weight.T).double().square().sum())
            for kv in range(kv_heads):
                columns = slice(kv * share * group, (kv + 1) * share * group)
                entry["linear_by_kv_head"][kv] += float((delta[:, columns] @ weight[:, columns].T).double().square().sum())

    @torch.inference_mode()
    def finalize(self) -> dict:
        summary = {}
        hadamard = pq_mxv.hadamard().double()
        for layer, state in sorted(self.state.items()):
            value = state["value"]
            errors = self.errors(layer, value)
            v = value[0].double()                                             # [kv, T, g]
            walsh = hadamard.to(value.device)[torch.tensor(self.walsh).to(value.device) - 1]          # [kv, 4, 32]
            rne_value, rne_detail = pq_mxv.encode(value, torch.zeros((1, value.shape[1], 1, 4), dtype=torch.long), None, detail=True)
            rne, rne_codes = (rne_value - value)[0].double(), rne_detail["codes"]
            rne_block = rne.view(*rne.shape[:-1], -1, pq_mxv.N).square().sum(-1)
            entry = {"tokens": int(value.shape[2]), "v_energy_by_kv_head": v.square().sum((1, 2)).tolist(), "v": {}}
            for name, table in self.policies.items():
                e = errors[name][0].double()
                block = e.view(*e.shape[:-1], -1, pq_mxv.N)                   # [kv, T, 4, 32]
                row = {"sse_by_kv_head": e.square().sum((1, 2)).tolist(),
                       "block_mean_sse_by_kv_head": (block.sum(-1).square().sum((1, 2)) / pq_mxv.N).tolist(),
                       "head_mean_sse_by_kv_head": (e.sum(-1).square().sum(1) / e.shape[-1]).tolist(),
                       "walsh_table2_sse_by_kv_head": ((block * walsh.unsqueeze(1)).sum(-1).square().sum((1, 2)) / pq_mxv.N).tolist()}
                if table is not None:
                    block_sse = block.square().sum(-1)
                    codes = pq_mxv.encode(value, torch.tensor(table).view(1, value.shape[1], 1, -1), EPS, detail=True)[1]["codes"]
                    row["codes_changed_share"] = float((codes != rne_codes).double().mean())
                    row["blocks_changed_share"] = float((codes != rne_codes).view(*block.shape).any(-1).double().mean())
                    row["largest_block_sse_over_rne"] = float((block_sse / rne_block.clamp_min(1e-300))[rne_block > 0].max())
                    row["blocks_over_cap"] = int((block_sse > (1 + EPS + 1e-10) * rne_block + 1e-30).sum())
                entry["v"][name] = row
            entry["out"], entry["reference"] = state["out"], state["reference"]
            summary[str(layer)] = entry
        return summary


@torch.inference_mode()
def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--rows", type=int, nargs="*", help="development rows (default: all 32)")
    parser.add_argument("--limit", type=int)
    parser.add_argument("--out", required=True)
    cli = parser.parse_args()
    exp_root = HERE.parent
    freeze = json.loads((exp_root / "configs/v_rounding/freeze.json").read_text())
    out = exp_root / cli.out
    out.mkdir(parents=True, exist_ok=True)
    from fit_replay import catalog
    import pq_vround
    import pq_pipeline  # noqa: F401  (puts the research code on the import path)
    from nar import experiment as base
    tables = catalog().tolist()
    model, hooks, info = pq_mxv.load_runtime()
    cls = type(hooks)
    original, target = cls.attention, {"sink": None}

    def attention(self, module, query, key, value, attention_mask, **kwargs):
        layer = self.layer_of[id(module)]
        if target["sink"] is None or layer not in target["sink"].layers:
            return original(self, module, query, key, value, attention_mask, **kwargs)
        self.v_keep_weights = True
        result = original(self, module, query, key, value, attention_mask, **kwargs)
        target["sink"].chunk(layer, module, key.shape[-2] - query.shape[-2], self.last_weights, value)
        self.v_keep_weights, self.last_weights = False, None
        return result
    cls.attention = attention
    rows = cli.rows if cli.rows is not None else list(range(len(freeze["sets"]["development"]["pool_idx"])))
    meta = {"command": " ".join(sys.argv), "args": vars(cli), "checkpoint": info, "layers": LAYERS, "window": WINDOW, "chunk": CHUNK,
            "eps": EPS, "variants": VARIANTS, "policies": {name: tables[index] for name, index in POLICIES.items()},
            "payload": pq_mxv.payload_bytes(hooks.rotations.head_dim), "set": "development", "rows": rows,
            "started": time.strftime("%F %T"), **rq.environment_record()}
    (out / "meta.json").write_text(json.dumps(meta, indent=1, default=str))
    started = time.time()
    import argparse as ap
    for count, row in enumerate(vr_local.load_sequences(ap.Namespace(set="development", rows=rows), exp_root, freeze)):
        path = out / f"{row['id']}.json"
        if path.exists():
            continue
        ids = row["ids"][:cli.limit] if cli.limit else row["ids"]
        sink = target["sink"] = Sink(row["measure_start"], base, pq_vround,
                                     {"INT4": None, **{name: tables[index] for name, index in POLICIES.items()}}, tables[2])
        stepper = rm.Stepper(model)
        tensor = torch.tensor(ids, dtype=torch.long)
        for start in range(0, len(ids), CHUNK):
            stepper(tensor[start:start + CHUNK].unsqueeze(0), start)
        target["sink"] = None
        summary = sink.finalize()
        path.write_text(json.dumps({"id": row["id"], "tokens": len(ids), "measure_start": row["measure_start"], "layers": summary}))
        line = []
        for layer in LAYERS:
            o = summary[str(layer)]["out"]
            line.append(f"L{layer} a4 RNE/INT4 {o['MX_RNE']['a4'] / o['INT4']['a4']:.3f} DC/RNE {o['MX_DC']['a4'] / o['MX_RNE']['a4']:.3f} "
                        f"W/RNE {o['MX_W']['a4'] / o['MX_RNE']['a4']:.3f}")
        print(f"[mx_local] {count + 1} {row['id']} {'; '.join(line)} {(time.time() - started) / 60:.1f} min", flush=True)
        del sink, stepper
        torch.cuda.empty_cache()
    (out / "DONE").write_text(time.strftime("%F %T"))


if __name__ == "__main__":
    main()
