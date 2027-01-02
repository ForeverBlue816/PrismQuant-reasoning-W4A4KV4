#!/usr/bin/env python3
"""Generation that survives preemption, for every backend: rows continue from saved tokens, free places are refilled.

gen_resume.py --backend prismquant --model m2 --checkpoint gqC --quant-config w4a4kv4 --data data/x.jsonl --out runs/x
              --max-new-tokens 16384 --shard 0/4 --rows 16 --minutes 17

The sampling rule, the random numbers (draw i of the generator (seed, question) for output token i) and the records are
those of rq_common.run_generation. A row that continues reads its saved tokens again: the KV cache of the new job is
computed in one pass over the prefix instead of token by token, as in the tables of the study. A quantized model has
other rounding noise after that, not another distribution (scripts/test_gen_resume.py). `segments` counts the parts.
Data rows may carry `prefix_ids` (tokens after the prompt that count as written) for branching."""
from __future__ import annotations

import argparse
import json
import os
import signal
import sys
import time
from pathlib import Path

import numpy as np
import torch

BORN = time.time()
HERE = Path(__file__).resolve().parent
EXP = HERE.parent
sys.path.insert(0, str(HERE))
import rq_common as rq  # noqa: E402


@torch.inference_mode()
def prefill(model, sequences, room, reference_attention, looks=None):
    """Left-padded pass over prompts and written tokens. Returns logits of the last position, cache, mask, positions."""
    device = model.model.embed_tokens.weight.device
    batch, width = len(sequences), max(map(len, sequences))
    ids = torch.zeros((batch, width), dtype=torch.long)
    mask = torch.zeros((batch, width + room), dtype=torch.long)
    for r, s in enumerate(sequences):
        ids[r, width - len(s):] = torch.tensor(s)
        mask[r, width - len(s):] = 1
    ids, mask = ids.to(device), mask.to(device)
    position = (mask[:, :width].cumsum(-1) - 1).clamp_(min=0)
    heads = model.config.num_attention_heads
    piece = max(32, min(1024, int(1.5e9 / (4 * heads * batch * width)) // 32 * 32)) if reference_attention else 1024
    cache = rq._new_cache()
    for a in range(0, width, piece):
        b = min(a + piece, width)
        if looks is not None:                                    # tokens that were looked at twice when they were written
            model._rq_hooks.look_at(looks[:, a:b].to(device))
        out = model.model(input_ids=ids[:, a:b], attention_mask=mask[:, :b], position_ids=position[:, a:b], past_key_values=cache, use_cache=True)
        cache = out.past_key_values
    if looks is not None:
        model._rq_hooks.look_at(None)
    hidden = out.last_hidden_state[:, -1]
    return model.lm_head(hidden).float(), cache, mask, position[:, -1] + 1, width


@torch.inference_mode()
def generate(model, rows, *, limit, stop, sampling, on_done, on_save, stop_now, rows_wanted, waiting, reference_attention, log):
    """rows: dicts with prompt_ids, out (tokens written so far), key. Ends when all are done, when stop_now() is true, or
    when enough places are free and rows are waiting. The rows still open keep their tokens in `out`."""
    device = model.model.embed_tokens.weight.device
    looking = hasattr(getattr(model, "_rq_hooks", None), "look_stats")
    sequences, looks = [r["prompt_ids"] + r["out"] for r in rows], None
    if looking:
        looks = torch.zeros((len(rows), max(map(len, sequences))), dtype=torch.bool)
        for k, r in enumerate(rows):
            r["look"] = (r.get("look") or [])[:len(r["out"])] + [0] * (len(r["out"]) - len(r.get("look") or []))
            if r["out"]:
                looks[k, -len(r["out"]):] = torch.tensor(r["look"], dtype=torch.bool)
        if model._rq_hooks.look_prefill:                         # rules `all`, `clean` and `layers`: everything older is precise
            looks[:] = True
    logits, cache, mask, position, width = prefill(model, sequences, limit, reference_attention, looks)
    rngs = []
    for r in rows:
        g = np.random.default_rng(list(r["key"]))
        g.random(len(r["out"]))
        rngs.append(g)
    alive, begin, step = list(range(len(rows))), time.time(), 0
    while True:
        u = torch.tensor([rngs[k].random() for k in alive], dtype=torch.float64, device=logits.device)
        tokens = rq._sample(logits, u, **sampling)
        keep = []
        for slot, (k, tok) in enumerate(zip(alive, tokens.tolist())):
            rows[k]["out"].append(tok)
            if tok in stop:
                on_done(rows[k], False)
            elif len(rows[k]["out"]) >= limit:
                on_done(rows[k], True)
            else:
                keep.append(slot)
        step += 1
        if not keep:
            return
        if step % 250 == 0:
            on_save()
            if step % 500 == 0:
                log(f"  step {step} alive {len(keep)}/{len(rows)} context {width + step} {(time.time() - begin) / step * 1000:.0f} ms/step "
                    f"{torch.cuda.max_memory_allocated(device) / 2**30 if device.type == 'cuda' else 0:.0f} GiB")
        if stop_now() or (waiting() and len(keep) <= rows_wanted * 0.6 and step >= 400):
            on_save()
            return
        if len(keep) != len(alive):
            index = torch.tensor(keep, device=device)
            cache.batch_select_indices(index)
            rq._select_side(model, index)
            mask, position, tokens, alive = mask[index], position[index], tokens[index.to(tokens.device)], [alive[s] for s in keep]
        logits, cache = rq._backbone_step(model, tokens.to(device).unsqueeze(1), mask[:, :width + step], position.unsqueeze(1), cache)
        position = position + 1
        if looking:
            for k, looked in zip(alive, model._rq_hooks.looked):
                rows[k]["look"] += [0] * (len(rows[k]["out"]) - 1 - len(rows[k]["look"])) + [int(looked)]


def main():
    cli = argparse.ArgumentParser()
    cli.add_argument("--backend", required=True, choices=["bf16", "prismquant"])
    cli.add_argument("--model", required=True)
    cli.add_argument("--checkpoint")
    cli.add_argument("--quant-config", default="w4a4kv4")
    cli.add_argument("--data", required=True)
    cli.add_argument("--out", required=True)
    cli.add_argument("--seed", type=int, default=0)
    cli.add_argument("--max-new-tokens", type=int, required=True)
    cli.add_argument("--shard", default="0/1")
    cli.add_argument("--rows", type=int, default=16)
    cli.add_argument("--minutes", type=float, default=1e9)
    cli.add_argument("--second-look", help="entropy:<nats>, rand:<share>, all, clean, again, now or layers:<list> (scripts/pq_second_look.py)")
    cli = cli.parse_args()
    cli.bf16_attention = None
    from gen_eval import load_backend
    shard, shards = map(int, cli.shard.split("/"))
    out = EXP / cli.out
    out.mkdir(parents=True, exist_ok=True)
    tag = f"shard{shard}-{shards}"
    items = [r for k, r in enumerate(json.loads(line) for line in open(EXP / cli.data) if line.strip()) if k % shards == shard]
    done = {json.loads(line)["idx"] for p in out.glob("traces*.jsonl") for line in open(p) if line.strip()}
    items = [r for r in items if r["idx"] not in done]
    if not items:
        (out / f"DONE.{tag}").write_text(time.strftime("%F %T"))
        return
    quantized = cli.backend == "prismquant"
    if quantized:
        os.environ["RQ_LEAN_KV"] = "1"
        if cli.second_look:
            os.environ["RQ_SECOND_LOOK"] = "1"
    model, tokenizer, info = load_backend(cli)
    if quantized:
        import pq_lean_runtime
        info["lean_kv"] = pq_lean_runtime.attach(rq, model._rq_hooks)
        if cli.second_look:
            import pq_second_look
            info["second_look"] = pq_second_look.attach(model, model._rq_hooks, cli.second_look, cli.seed)
    sampling, stop = dict(rq.MODELS[cli.model]["sampling"]), rq.eos_ids(model, tokenizer)
    saved = out / f"progress.{tag}.json"
    progress = json.loads(saved.read_text()) if saved.exists() else {}
    for r in items:
        old = progress.get(str(r["idx"]), {})
        r["prompt"] = rq.build_prompt(tokenizer, r["problem"])
        r["prompt_ids"] = tokenizer(r["prompt"], add_special_tokens=False)["input_ids"]
        r["out"], r["segments"], r["key"] = old.get("out", list(r.get("prefix_ids", []))), old.get("segments", 0), (cli.seed, r["idx"])
        if "look" in old:
            r["look"] = old["look"]
    (out / f"meta.{tag}.json").write_text(json.dumps({"command": " ".join(sys.argv), "args": vars(cli), "sampling": sampling, "backend_info": info, "prompt_suffix": rq.MATH_SUFFIX,
                                                      **rq.environment_record()}, indent=1, default=str))
    handle, asked = open(out / f"traces.{tag}.jsonl", "a"), []
    signal.signal(signal.SIGTERM, lambda *_: asked.append(1))
    open_rows = {r["idx"]: r for r in items}

    def on_done(r, hit):
        ids = r["out"]
        rec = {k: r.get(k) for k in ("idx", "unique_id", "subject", "level", "problem", "answer", "prompt")}
        rec.update(output=tokenizer.decode(ids, skip_special_tokens=False), n_prompt_tokens=len(r["prompt_ids"]), n_tokens=len(ids), hit_max_new_tokens=bool(hit), seed=cli.seed,
                   output_ids=list(ids), segments=r["segments"], **({"n_prefix": len(r["prefix_ids"])} if "prefix_ids" in r else {}),
                   **({"looked_at": [t for t, x in enumerate(r["look"]) if x]} if "look" in r else {}))      # input positions in output_ids
        handle.write(json.dumps(rec, ensure_ascii=False) + "\n")
        handle.flush()
        del open_rows[r["idx"]]

    def on_save():
        tmp = saved.with_suffix(".tmp")
        tmp.write_text(json.dumps({str(i): {"out": r["out"], "segments": r["segments"], **({"look": r["look"]} if "look" in r else {})} for i, r in open_rows.items() if r["segments"]}))
        os.replace(tmp, saved)

    late = lambda: bool(asked) or time.time() - BORN > 60 * cli.minutes  # noqa: E731
    wanted = cli.rows
    while open_rows and not late():
        # rows already begun first, the longest first: they are the ones the shard waits for
        order = sorted(open_rows.values(), key=lambda r: (-len(r["out"]), len(r["prompt_ids"]), r["idx"]))
        batch = order[:wanted]
        for r in batch:
            r["segments"] += 1
        chosen = {r["idx"] for r in batch}
        torch.cuda.reset_peak_memory_stats()
        try:
            generate(model, batch, limit=cli.max_new_tokens, stop=stop, sampling=sampling, on_done=on_done, on_save=on_save, stop_now=late, rows_wanted=wanted,
                     waiting=lambda: len(open_rows) > sum(i in open_rows for i in chosen), reference_attention=quantized, log=lambda t: print(t, flush=True))
        except torch.cuda.OutOfMemoryError:
            on_save()
            wanted = max(1, int(wanted * 0.75))
            print(f"[gen] out of memory, now {wanted} rows", flush=True)
        torch.cuda.empty_cache()
        print(f"[gen] open {len(open_rows)} of {len(items)}, {(time.time() - BORN) / 60:.1f} min", flush=True)
    on_save()
    if not open_rows:
        (out / f"DONE.{tag}").write_text(time.strftime("%F %T"))
        saved.unlink(missing_ok=True)
    if cli.second_look:
        print("[gen] second look", json.dumps(model._rq_hooks.look_stats), flush=True)


if __name__ == "__main__":
    main()
