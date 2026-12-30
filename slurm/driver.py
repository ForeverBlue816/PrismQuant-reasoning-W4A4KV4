#!/usr/bin/env python3
"""Keeps the queue moving without a person at the keyboard.

Every cycle: for each evaluation run, find the shards with unfinished problems and no job in
the queue, and submit them; when a run is complete, grade it (finalize_run.py); submit the
preparation jobs (quantization, calibration) and the E2 jobs whose inputs exist. State is
read from the trace files and from squeue, so the driver can be stopped and restarted at any
time. Job names are rq-<run>-<shard>of<shards> for evaluation shards and the task name otherwise.

    python3 slurm/driver.py --once      # one cycle (this is what cron runs every 10 minutes)
    python3 slurm/driver.py             # loop, one cycle every 10 minutes
"""
from __future__ import annotations

import glob
import json
import os
import subprocess
import time
from pathlib import Path

EXP = Path(__file__).resolve().parent.parent
ROOT = EXP.parent
GRADER_PYTHON = "/projects/river/envs/fq-reason/bin/python"
PQ_PYTHON = "/projects/nar/nar-validation/venv/bin/python"
FQ_M1 = f"{ROOT}/models/flatquant/m1_w4a4kv4/DeepSeek-R1-Distill-Qwen-1.5B/w4a4/calib"
FQ_M2 = f"{ROOT}/models/flatquant/m2_w4a4kv4/Qwen3-4B-Thinking-2507/w4a4/calib"
KILLABLE, ROSE = "override-limits-but-killable", "rose"
SUBMIT_LIMIT = {KILLABLE: 5, ROSE: 5}        # the cluster refuses a sixth queued job of a user in either QoS
PQ_GPUS = ["pro6000", "a6000", "6000ada", "l40", "a40", "rtx5090"]
FQ_GPUS = ["a40", "l40", "a6000", "6000ada"]          # the FlatQuant envs have no Blackwell build
M2_GPUS = ["pro6000", "a6000", "6000ada", "l40", "a40"]   # one M2 row at the token limit does not fit in 32 GB
M2_SUBSET = "configs/m2_subset_seed0_200.json"
ABLATION_SUBSET = "configs/m1_ablation_subset_seed0_100.json"
SWAP_THRESHOLD = "configs/round2/swap_threshold_m1.json"
AIME = "data/aime120.jsonl"     # AIME-120 = AIME-90 + AIME-2025, as in the papers' tables
M1_CORE = ["m1fq", "m1c0", "m1c1", "m1c2"]
LOW_JOBS = 2                 # low-priority runs never hold more than this many queue slots
MAX_SUBMISSIONS = 20         # per job name; a job that keeps failing is left for a person to look at
RETARGET_AFTER = 180 * 60     # seconds a job may wait for a GPU type while another type has a free card
# Time limits are short on purpose: on a full cluster only short jobs are backfilled quickly. A job that
# runs out of time keeps its finished traces and the driver submits the shard again.


def pq(model: str, checkpoint: str, config: str = "w4a4kv4") -> str:
    return f"scripts/gen_eval.py --backend prismquant --model {model} --checkpoint {checkpoint} --quant-config {config}"


def ablation(checkpoint: str, config: str, needs: str | None = None) -> dict:
    """One-factor ablations of PrismQuant C0 on M1, fixed 100-problem subset."""
    return {"low": True, "env": "pq", "shards": 2, "gpus": PQ_GPUS, "qos": [KILLABLE, ROSE], "time": "1:30:00",
            "batch": {None: 50}, "subset": ABLATION_SUBSET, "after": M1_CORE, "needs": needs,
            "cmd": f"{pq('m1', checkpoint, config)} --subset-file {ABLATION_SUBSET}"}


# Evaluation runs, in priority order.
RUNS = {
    "m1fq": {"dir": "runs/e1/m1_flatquant", "env": "fq", "shards": 4, "gpus": FQ_GPUS, "qos": [ROSE, KILLABLE],
             "time": "8:00:00", "batch": {None: 27},
             "cmd": f"scripts/gen_eval.py --backend flatquant --model m1 --checkpoint {FQ_M1}"},
    "m1c0": {"dir": "runs/e1/m1_prismquant_c0", "env": "pq", "shards": 1, "gpus": PQ_GPUS, "qos": [KILLABLE, ROSE],
             "time": "1:00:00", "batch": {None: 8}, "cmd": pq("m1", "c0")},
    "m1c1": {"dir": "runs/e3/m1_prismquant_c1", "env": "pq", "shards": 4, "gpus": PQ_GPUS, "qos": [KILLABLE, ROSE],
             "time": "1:30:00", "batch": {None: 125, "rtx5090": 64}, "cmd": pq("m1", "c1")},
    "m1c2": {"dir": "runs/e3/m1_prismquant_c2", "env": "pq", "shards": 4, "gpus": PQ_GPUS, "qos": [KILLABLE, ROSE],
             "time": "1:30:00", "batch": {None: 125, "rtx5090": 64}, "cmd": pq("m1", "c2")},
    # M2: the fixed 200-problem subset. Memory per row is several times M1's, hence the small batches.
    "m2bf": {"dir": "runs/e1/m2_bf16", "env": "pq", "shards": 2, "gpus": M2_GPUS, "qos": [KILLABLE, ROSE],
             "time": "1:30:00", "batch": {None: 50, "pro6000": 100}, "subset": M2_SUBSET,
             "cmd": "scripts/gen_eval.py --backend bf16 --model m2"},
    "m2c0": {"dir": "runs/e1/m2_prismquant_c0", "env": "pq", "shards": 4, "gpus": M2_GPUS, "qos": [KILLABLE, ROSE],
             "time": "1:30:00", "batch": {None: 8, "pro6000": 16}, "subset": M2_SUBSET,
             "needs": "runs/quantize/m2_prismquant_c0.json", "cmd": pq("m2", "c0")},
    "m2fq": {"dir": "runs/e1/m2_flatquant", "env": "fq3", "shards": 4, "gpus": FQ_GPUS, "qos": [ROSE, KILLABLE],
             "time": "8:00:00", "batch": {None: 16}, "subset": M2_SUBSET,
             "needs": "../models/flatquant/m2_w4a4kv4/calibration.json",
             "cmd": f"scripts/gen_eval.py --backend flatquant --model m2 --checkpoint {FQ_M2}"},
    # Round 2: BF16 traces on MATH-train pool problems, 16,384-token limit (long traces, targets and fillers for P1).
    "r2poolm1": {"dir": "runs/round2/pool/m1_bf16_long", "env": "pq", "shards": 1, "gpus": PQ_GPUS, "qos": [KILLABLE, ROSE],
                 "time": "1:30:00", "batch": {None: 89, "rtx5090": 45}, "data": "data/round2_m1_pool_capped.jsonl",
                 "max_new": 16384, "cmd": "scripts/gen_eval.py --backend bf16 --model m1 --data data/round2_m1_pool_capped.jsonl"},
    "r2poolm2": {"low": True, "dir": "runs/round2/pool/m2_bf16", "env": "pq", "shards": 4, "gpus": M2_GPUS, "qos": [KILLABLE, ROSE],
                 "time": "1:30:00", "batch": {None: 32, "pro6000": 64}, "data": "data/calib_pool_seed0_512.jsonl",
                 "max_new": 16384, "cmd": "scripts/gen_eval.py --backend bf16 --model m2 --data data/calib_pool_seed0_512.jsonl"},
    # Second benchmark on M1: AIME-120, same three models, same generation settings.
    "m1aimebf": {"dir": "runs/aime/m1_bf16", "env": "pq", "shards": 2, "gpus": PQ_GPUS, "qos": [KILLABLE, ROSE],
                 "time": "1:30:00", "batch": {None: 60}, "data": AIME, "after": M1_CORE,
                 "cmd": f"scripts/gen_eval.py --backend bf16 --model m1 --data {AIME}"},
    "m1aimec0": {"dir": "runs/aime/m1_prismquant_c0", "env": "pq", "shards": 4, "gpus": PQ_GPUS, "qos": [KILLABLE, ROSE],
                 "time": "1:30:00", "batch": {None: 30}, "data": AIME, "after": M1_CORE,
                 "cmd": f"{pq('m1', 'c0')} --data {AIME}"},
    "m1aimefq": {"dir": "runs/aime/m1_flatquant", "env": "fq", "shards": 4, "gpus": FQ_GPUS, "qos": [ROSE, KILLABLE],
                 "time": "8:00:00", "batch": {None: 30}, "data": AIME, "after": M1_CORE,
                 "cmd": f"scripts/gen_eval.py --backend flatquant --model m1 --checkpoint {FQ_M1} --data {AIME}"},
    # Round 2 addendum: decision-point swap test. BF16 and the quantized model run on the same prefix; U samples from
    # the quantized model at the steps where BF16 is uncertain, V at all other steps. 100-problem subset.
    **{f"r2swap-{source}-{mode.lower()}": {
        "dir": f"runs/round2/swap/{source}_{mode.lower()}", "env": "pq", "shards": 2, "gpus": PQ_GPUS, "qos": [KILLABLE, ROSE],
        "time": "2:00:00", "batch": {None: 50}, "subset": ABLATION_SUBSET, "needs": SWAP_THRESHOLD,
        "cmd": f"{pq('m1', checkpoint, config)} --subset-file {ABLATION_SUBSET} --swap {mode} --swap-threshold {SWAP_THRESHOLD}"}
       for source, checkpoint, config in (("rtn", "rtn", "w4a4kv4"), ("sym", "c0", "w4a4kv4_acttoken")) for mode in ("U", "V")},
    # Round 2, parts B (factors injected into BF16) and C (closed-form rescaling of PrismQuant), 100-problem subset.
    **{f"r2b-{source}-b{k}": {
        "dir": f"runs/round2/b/{source}_b{k}", "env": "pq", "shards": 1, "gpus": PQ_GPUS, "qos": [KILLABLE, ROSE],
        "time": "1:30:00", "batch": {None: 100, "rtx5090": 50}, "subset": ABLATION_SUBSET,
        "needs": f"configs/round2/interventions/m1_prismquant_{source}__B{k}.json",
        "cmd": f"scripts/gen_eval.py --backend bf16 --model m1 --subset-file {ABLATION_SUBSET} "
               f"--intervention configs/round2/interventions/m1_prismquant_{source}__B{k}.json"}
       for source in ("c0", "sym") for k in (1, 2, 3, 4)},
    # Round 3 priorities: the B runs with C0 magnitudes and the M2 pool wait behind the round-3 work (low priority).
    **{f"r2b-c0-b{k}": {
        "low": True, "dir": f"runs/round2/b/c0_b{k}", "env": "pq", "shards": 1, "gpus": PQ_GPUS, "qos": [KILLABLE, ROSE],
        "time": "1:30:00", "batch": {None: 100, "rtx5090": 50}, "subset": ABLATION_SUBSET,
        "needs": f"configs/round2/interventions/m1_prismquant_c0__B{k}.json",
        "cmd": f"scripts/gen_eval.py --backend bf16 --model m1 --subset-file {ABLATION_SUBSET} "
               f"--intervention configs/round2/interventions/m1_prismquant_c0__B{k}.json"} for k in (1, 2, 3, 4)},
    **{f"r2c-{source}-c{k}": {
        "dir": f"runs/round2/c/{source}_c{k}", "env": "pq", "shards": 2, "gpus": PQ_GPUS, "qos": [KILLABLE, ROSE],
        "time": "1:30:00", "batch": {None: 50}, "subset": ABLATION_SUBSET,
        "needs": f"configs/round2/interventions/m1_prismquant_{source}__C{k}.json",
        "cmd": f"{pq('m1', checkpoint, config)} --subset-file {ABLATION_SUBSET} "
               f"--intervention configs/round2/interventions/m1_prismquant_{source}__C{k}.json"}
       # Addendum of 2026-12-11: the C runs on C0 and C2-C5 on symmetric activations are cancelled, and so is D.
       for source, checkpoint, config, ks in (("rtn", "rtn", "w4a4kv4", (1, 2, 3, 4, 5)), ("sym", "c0", "w4a4kv4_acttoken", (1,)))
       for k in ks},
    # Round 2 (revised scope): FlatQuant baseline rows computed in float32, existing checkpoints. Lowest priority.
    "fq32m1": {"low": True, "dir": "runs/round2/flatquant_fp32/m1_math500", "env": "fq", "shards": 4, "gpus": FQ_GPUS,
               "qos": [KILLABLE], "time": "8:00:00", "batch": {None: 27},
               "cmd": f"scripts/gen_eval.py --backend flatquant --model m1 --checkpoint {FQ_M1} --fq-variant fp32"},
    "fq32aime": {"low": True, "dir": "runs/round2/flatquant_fp32/m1_aime120", "env": "fq", "shards": 2, "gpus": FQ_GPUS,
                 "qos": [KILLABLE], "time": "8:00:00", "batch": {None: 30}, "data": AIME,
                 "cmd": f"scripts/gen_eval.py --backend flatquant --model m1 --checkpoint {FQ_M1} --fq-variant fp32 --data {AIME}"},
    "fq32m2": {"low": True, "dir": "runs/round2/flatquant_fp32/m2_math500", "env": "fq3", "shards": 4, "gpus": FQ_GPUS,
               "qos": [KILLABLE], "time": "8:00:00", "batch": {None: 8}, "subset": M2_SUBSET,
               "cmd": f"scripts/gen_eval.py --backend flatquant --model m2 --checkpoint {FQ_M2} --fq-variant fp32"},
    "m1abkv": {"dir": "runs/ablation/m1_kv_per_token", **ablation("c0", "w4a4kv4_kvtoken")},
    "m1abact": {"dir": "runs/ablation/m1_act_per_token", **ablation("c0", "w4a4kv4_acttoken")},
    "m1abrtn": {"dir": "runs/ablation/m1_rtn_weights", **ablation("rtn", "w4a4kv4", "runs/quantize/m1_prismquant_rtn.json")},
    "m1abrtnact": {"dir": "runs/ablation/m1_rtn_act_per_token",
                   **ablation("rtn", "w4a4kv4_acttoken", "runs/quantize/m1_prismquant_rtn.json")},
    # Hadamard rotation: not run. The pipeline has no Hadamard construction for M1's MLP width (8960).
}


def traces_of(key: str) -> str:
    return ",".join(sorted(str(Path(p).relative_to(EXP)) for p in glob.glob(str(EXP / RUNS[key]["dir"] / "traces*.jsonl"))))


# Other jobs: started once the runs in "after" are complete and the files in "needs" exist; finished when "done" exists.
TASKS = {
    "rq-quant-m2c0": {"done": "runs/quantize/m2_prismquant_c0.json", "env": "pq", "time": "2:00:00",
                      "gpus": ["pro6000", "a6000", "6000ada", "l40", "a40"], "qos": [KILLABLE, ROSE],
                      "cmd": "scripts/pq_pipeline.py --model m2 --tag c0 --record runs/quantize/m2_prismquant_c0.json"},
    "rq-fqcal-m2": {"done": "../models/flatquant/m2_w4a4kv4/calibration.json", "env": "fq3", "time": "5:00:00",
                    "gpus": FQ_GPUS, "qos": [ROSE, KILLABLE],
                    "cmd": f"scripts/fq_calibrate.py --model m2 --out {ROOT}/models/flatquant/m2_w4a4kv4"},
    "rq-e2b-m1c0": {"done": "runs/e2/m1_c0_b/summary_b_own_traces.json", "after": ["m1c0"],
                    "cmd": lambda: f"scripts/e2_kl.py --model m1 --checkpoint c0 --traces b_own_traces={traces_of('m1c0')} --out runs/e2/m1_c0_b"},
    "rq-e2b-m1c1": {"done": "runs/e2/m1_c1_b/summary_b_own_traces.json", "after": ["m1c1"],
                    "cmd": lambda: f"scripts/e2_kl.py --model m1 --checkpoint c1 --traces b_own_traces={traces_of('m1c1')} --out runs/e2/m1_c1_b"},
    "rq-e2b-m1c2": {"done": "runs/e2/m1_c2_b/summary_b_own_traces.json", "after": ["m1c2"],
                    "cmd": lambda: f"scripts/e2_kl.py --model m1 --checkpoint c2 --traces b_own_traces={traces_of('m1c2')} --out runs/e2/m1_c2_b"},
    "rq-e2-m2c0": {"done": "runs/e2/m2_c0/summary_b_own_traces.json", "after": ["m2bf", "m2c0"], "gpus": ["pro6000"],   # 48 GB is not enough
                   "cmd": lambda: (f"scripts/e2_kl.py --model m2 --checkpoint c0 --chunk 256 --traces a_bf16_traces={traces_of('m2bf')} "
                                   f"b_own_traces={traces_of('m2c0')} --out runs/e2/m2_c0")},
    "rq-quant-m1rtn": {"done": "runs/quantize/m1_prismquant_rtn.json", "after": M1_CORE,
                       "cmd": "scripts/pq_pipeline.py --model m1 --tag rtn --weights rtn "
                              "--record runs/quantize/m1_prismquant_rtn.json"},
}


def measure(model: str, backend: str, checkpoint: str, name: str, variant: str | None = None,
            attention: bool = False, **spec) -> dict:
    """Round 2, P1-P4: teacher-forcing measurements on the P1(a) and P1(b) sequences."""
    inputs = [f"data/round2/{model}_p1a.jsonl", f"data/round2/{model}_p1b.jsonl"]
    command = (f"scripts/r2_measure.py --model {model} --backend {backend} --checkpoint {checkpoint} "
               f"--inputs {' '.join(inputs)} --mode logits{' attention' if attention else ''} --tau {model}_p1a "
               + (f"--attention-inputs {model}_p1a " if attention else "") + (f"--variant {variant} " if variant else "")
               + f"--out runs/round2/measure/{name}")
    return {"done": f"runs/round2/measure/{name}/DONE", "needs": inputs, "cmd": command, "time": "1:00:00", **spec}


TASKS.update({     # round 2, part A: M1 C0, C1, RTN weights, symmetric activations; M2 C0
    "rq-r2m-m1c0": measure("m1", "prismquant", "c0", "m1_prismquant_c0", attention=True),
    "rq-r2m-m1c1": measure("m1", "prismquant", "c1", "m1_prismquant_c1", attention=True),
    "rq-r2m-m1rtn": measure("m1", "prismquant", "rtn", "m1_prismquant_rtn", attention=True),
    "rq-r2m-m1sym": measure("m1", "prismquant", "c0", "m1_prismquant_sym", variant="w4a4kv4_acttoken", attention=True),
    "rq-r2m-m2c0": measure("m2", "prismquant", "c0 --chunk 256", "m2_prismquant_c0", attention=True, gpus=["pro6000"], time="2:00:00"),
})
# Round 3: decision-weighted calibration on the C1 tokens (W1a-c), then teacher forcing (W2a) and generation (W2b).
W1 = {"w1a": "--weight-lambda 0.5 --weight-scope both", "w1b": "--weight-lambda 0.9 --weight-scope both",
      "w1c": "--weight-lambda 0.9 --weight-scope gptq"}
C1_TOKENS, C1_WEIGHTS = "data/m1_c1_tokens_n32_l8192.pt", "data/round3/m1_c1_w.pt"
for _tag, _flags in W1.items():
    TASKS[f"rq-quant-m1{_tag}"] = {
        "done": f"runs/quantize/m1_prismquant_{_tag}.json", "needs": [C1_WEIGHTS], "time": "1:00:00",
        "cmd": f"scripts/pq_pipeline.py --model m1 --tag {_tag} --calib-tokens {C1_TOKENS} --token-weights {C1_WEIGHTS} "
               f"{_flags} --record runs/quantize/m1_prismquant_{_tag}.json"}
    TASKS[f"rq-r3t200-m1{_tag}"] = {
        "done": f"runs/round3/top200/m1_prismquant_{_tag}/DONE", "needs": [f"runs/quantize/m1_prismquant_{_tag}.json"],
        "time": "1:00:00",
        "cmd": f"scripts/r3_top200.py --model m1 --checkpoint {_tag} --inputs data/round2/m1_p1a.jsonl "
               f"--out runs/round3/top200/m1_prismquant_{_tag}"}
    RUNS[f"r3gen-{_tag}"] = {
        "dir": f"runs/round3/w2/m1_prismquant_{_tag}", "env": "pq", "shards": 2, "gpus": PQ_GPUS, "qos": [KILLABLE, ROSE],
        "time": "1:30:00", "batch": {None: 50}, "subset": ABLATION_SUBSET, "needs": f"runs/quantize/m1_prismquant_{_tag}.json",
        "cmd": f"{pq('m1', _tag)} --subset-file {ABLATION_SUBSET}"}
# W4 (optional): the W1b weighting under symmetric per-token activations, against C1 under the same activations
# (same tokens, unweighted). Both are run-time settings of existing checkpoints: no new quantization.
# Round 4: "Do not launch additional W4 work." The W4 block is defined only while configs/round3/w4_enabled exists.
for _name, _tag in ((("c1sym", "c1"), ("w4", "w1b")) if (EXP / "configs/round3/w4_enabled").exists() else ()):
    TASKS[f"rq-r3t200-m1{_name}"] = {
        "done": f"runs/round3/top200/m1_prismquant_{_name}/DONE", "needs": [f"runs/quantize/m1_prismquant_{_tag}.json"],
        "time": "1:00:00",
        "cmd": f"scripts/r3_top200.py --model m1 --checkpoint {_tag} --variant w4a4kv4_acttoken "
               f"--inputs data/round2/m1_p1a.jsonl --out runs/round3/top200/m1_prismquant_{_name}"}
    RUNS[f"r3gen-{_name}"] = {
        "dir": f"runs/round3/w4/m1_prismquant_{_name}", "env": "pq", "shards": 2, "gpus": PQ_GPUS, "qos": [KILLABLE, ROSE],
        "time": "2:00:00", "batch": {None: 50}, "subset": ABLATION_SUBSET,
        "cmd": f"{pq('m1', _tag, 'w4a4kv4_acttoken')} --subset-file {ABLATION_SUBSET}"}
# W3: the W1 variant with the lowest hesitation rate in W2(b), named in configs/round3/w3_best.json: full MATH-500 and
# AIME-120. C1 has no AIME-120 run from round 1; it is generated here for the paired counts.
W3_BEST = EXP / "configs/round3/w3_best.json"
if W3_BEST.exists():
    _best = json.loads(W3_BEST.read_text())["tag"]
    RUNS[f"r3w3-{_best}-math"] = {
        "dir": f"runs/round3/w3/m1_prismquant_{_best}_math500", "env": "pq", "shards": 4, "gpus": PQ_GPUS,
        "qos": [KILLABLE, ROSE], "time": "1:30:00", "batch": {None: 125, "rtx5090": 64}, "cmd": pq("m1", _best)}
    for _tag in (_best, "c1"):
        RUNS[f"r3w3-{_tag}-aime"] = {
            "dir": f"runs/round3/w3/m1_prismquant_{_tag}_aime120", "env": "pq", "shards": 4, "gpus": PQ_GPUS,
            "qos": [KILLABLE, ROSE], "time": "1:30:00", "batch": {None: 30}, "data": AIME,
            "cmd": f"{pq('m1', _tag)} --data {AIME}"}
# Round 4 (reduced): G2, offline replay of R4 sign masks with GPTQ refit, and G1, controls on the rotation.
# Every variant is scored by teacher forcing on the P1(a) sequences (the 22 held-out ones are reported).
TASKS["rq-r4g2"] = {"done": "runs/round4/g2/DONE", "needs": ["configs/round4/freeze.json"], "time": "2:30:00",
                    "cmd": "scripts/r4_g2.py --out runs/round4/g2"}
G1 = {"g1haar": '{"r1":"haar","r2":"haar","r4":"haar"}', "g1id": '{"r1":"identity","r2":"identity","r4":"identity"}',
      "g1r4haar": '{"r1":"c0","r2":"c0","r4":"haar"}', "g1r4id": '{"r1":"c0","r2":"c0","r4":"identity"}'}
for _tag, _spec in G1.items():
    TASKS[f"rq-quant-m1{_tag}"] = {
        "done": f"runs/quantize/m1_prismquant_{_tag}.json", "needs": ["configs/round4/freeze.json"], "time": "1:30:00",
        "cmd": f"scripts/pq_pipeline.py --model m1 --tag {_tag} --rotation-set {_spec} --factors-from c0 "
               f"--record runs/quantize/m1_prismquant_{_tag}.json"}
for _tag, _need in [("c0", "configs/round4/freeze.json"), *((t, f"runs/quantize/m1_prismquant_{t}.json") for t in G1),
                    *((t, "runs/round4/g2/DONE") for t in ("g2sel", "g2range", "g2worst", "g2rand", "g2c0refit"))]:
    TASKS[f"rq-r4t-{_tag}"] = {
        "done": f"runs/round4/tf/m1_{_tag}/DONE", "needs": [_need], "time": "1:00:00",
        "cmd": f"scripts/r3_top200.py --model m1 --checkpoint {_tag} --inputs data/round2/m1_p1a.jsonl "
               f"--out runs/round4/tf/m1_{_tag}"}
# Generalization phase 1 (priority update of 2026-12-12): BF16, PrismQuant C0 (default WikiText-2 calibration) and
# FlatQuant (round-1 configuration) on M3 = DeepSeek-R1-Distill-Qwen-7B, MATH-500 and AIME-120; M2 on the 300 MATH-500
# problems outside its round-1 subset (those 200 traces are reused, not generated again) and on AIME-120. Seed 0.
FQ_M3 = f"{ROOT}/models/flatquant/m3_w4a4kv4/DeepSeek-R1-Distill-Qwen-7B/w4a4/calib"
M2_REST, M3_READY, M3_MEM = "configs/m2_rest_300.json", "configs/phase1/m3_model_ready", "72G"
M3_C0, M3_FQ = "runs/quantize/m3_prismquant_c0.json", "../models/flatquant/m3_w4a4kv4/calibration.json"
# Written by scripts/pq_verify.py only when every check of the checkpoint passes (4-bit grid, rotation-only equivalence,
# run-time configuration, finite logits, reload consistency). The M3 PrismQuant generation runs wait for it.
M3_VERIFIED = "runs/phase1/verify/m3_prismquant_c0.PASSED"
# The cluster fixes host memory per GPU (33 GB with a pro6000, 22 GB with the 48 GB cards) whatever --mem asks for.
# The float32 7B model (30 GB) therefore loads only on a pro6000 node, and the GPTQ stage must not park it on the CPU.
TASKS["rq-quant-m3c0"] = {"done": M3_C0, "needs": [M3_READY], "time": "4:00:00",
                          "gpus": ["pro6000"], "qos": [KILLABLE, ROSE],
                          "cmd": f"scripts/pq_pipeline.py --model m3 --tag c0 --keep-model-on-gpu --record {M3_C0}"}
TASKS["rq-fqcal-m3"] = {"done": M3_FQ, "needs": [M3_READY], "env": "fq", "time": "12:00:00", "mem": M3_MEM,
                        "gpus": FQ_GPUS, "qos": [ROSE, KILLABLE],
                        "cmd": f"scripts/fq_calibrate.py --model m3 --out {ROOT}/models/flatquant/m3_w4a4kv4"}
# Calibration cost of the finished checkpoints: the same calibrations repeated into scratch directories, only to
# record GPU time and peak memory (the round-1 records have the time but not the memory). Nothing is evaluated from them.
TASKS["rq-calcost-pq-m1"] = {"done": "runs/phase1/calibration_cost/m1_prismquant.json", "time": "1:00:00",
                             "cmd": "scripts/pq_pipeline.py --model m1 --tag costprobe --record runs/phase1/calibration_cost/m1_prismquant.json"}
TASKS["rq-calcost-pq-m2"] = {"done": "runs/phase1/calibration_cost/m2_prismquant.json", "time": "1:30:00", "mem": "48G",
                             "gpus": ["pro6000", "a6000", "6000ada", "l40", "a40"],
                             "cmd": "scripts/pq_pipeline.py --model m2 --tag costprobe --record runs/phase1/calibration_cost/m2_prismquant.json"}
for _model, _env, _time in (("m1", "fq", "2:00:00"), ("m2", "fq3", "5:00:00")):
    TASKS[f"rq-calcost-fq-{_model}"] = {
        "done": f"../models/flatquant/costprobe_{_model}/calibration.json", "env": _env, "time": _time, "mem": "48G",
        "after": ["p1m2fq", "p1m2aimefq", "p1m3fq", "p1m3aimefq"],      # behind the FlatQuant generation runs
        "gpus": FQ_GPUS, "qos": [ROSE, KILLABLE],
        "cmd": f"scripts/fq_calibrate.py --model {_model} --out {ROOT}/models/flatquant/costprobe_{_model}"}
BIG = ["a6000", "6000ada", "l40", "a40", "pro6000"]      # 48 GB cards first: the pro6000 cards are kept for float32 M3
M2_PQ = ["a6000", "6000ada", "l40", "a40", "pro6000"]
RUNS.update({
    # M2, rest of MATH-500 and AIME-120
    "p1m2bf": {"dir": "runs/phase1/m2_bf16_math500_rest", "env": "pq", "shards": 3, "gpus": M2_GPUS, "qos": [KILLABLE, ROSE],
               "time": "2:00:00", "batch": {None: 50, "pro6000": 100}, "subset": M2_REST,
               "cmd": f"scripts/gen_eval.py --backend bf16 --model m2 --all-problems --subset-file {M2_REST}"},
    "p1m2c0": {"dir": "runs/phase1/m2_prismquant_c0_math500_rest", "env": "pq", "shards": 6, "gpus": M2_PQ,
               "qos": [KILLABLE, ROSE], "time": "2:00:00", "batch": {None: 8, "pro6000": 16}, "subset": M2_REST,
               "cmd": f"{pq('m2', 'c0')} --all-problems --subset-file {M2_REST}"},
    "p1m2fq": {"dir": "runs/phase1/m2_flatquant_math500_rest", "env": "fq3", "shards": 6, "gpus": FQ_GPUS,
               "qos": [ROSE, KILLABLE], "time": "8:00:00", "batch": {None: 16}, "subset": M2_REST,
               "cmd": f"scripts/gen_eval.py --backend flatquant --model m2 --checkpoint {FQ_M2} --all-problems --subset-file {M2_REST}"},
    "p1m2aimebf": {"dir": "runs/aime/m2_bf16", "env": "pq", "shards": 2, "gpus": M2_GPUS, "qos": [KILLABLE, ROSE],
                   "time": "2:00:00", "batch": {None: 30, "pro6000": 60}, "data": AIME,
                   "cmd": f"scripts/gen_eval.py --backend bf16 --model m2 --data {AIME}"},
    "p1m2aimec0": {"dir": "runs/aime/m2_prismquant_c0", "env": "pq", "shards": 4, "gpus": M2_PQ, "qos": [KILLABLE, ROSE],
                   "time": "3:00:00", "batch": {None: 8, "pro6000": 16}, "data": AIME, "cmd": f"{pq('m2', 'c0')} --data {AIME}"},
    "p1m2aimefq": {"dir": "runs/aime/m2_flatquant", "env": "fq3", "shards": 4, "gpus": FQ_GPUS, "qos": [ROSE, KILLABLE],
                   "time": "8:00:00", "batch": {None: 16}, "data": AIME,
                   "cmd": f"scripts/gen_eval.py --backend flatquant --model m2 --checkpoint {FQ_M2} --data {AIME}"},
    # M3 (7B): MATH-500 and AIME-120
    "p1m3bf": {"dir": "runs/phase1/m3_bf16_math500", "env": "pq", "shards": 4, "gpus": BIG, "qos": [KILLABLE, ROSE],
               "time": "2:00:00", "batch": {None: 24, "pro6000": 80}, "needs": M3_READY,
               "cmd": "scripts/gen_eval.py --backend bf16 --model m3"},
    "p1m3c0": {"dir": "runs/phase1/m3_prismquant_c0_math500", "env": "pq", "shards": 8, "gpus": ["pro6000"], "qos": [KILLABLE, ROSE],
               "time": "3:00:00", "batch": {None: 16}, "needs": M3_VERIFIED, "cmd": pq("m3", "c0")},
    "p1m3fq": {"dir": "runs/phase1/m3_flatquant_math500", "env": "fq", "shards": 8, "gpus": FQ_GPUS, "qos": [ROSE, KILLABLE],
               "time": "8:00:00", "batch": {None: 12}, "mem": "48G", "needs": M3_FQ,
               "cmd": f"scripts/gen_eval.py --backend flatquant --model m3 --checkpoint {FQ_M3}"},
    "p1m3aimebf": {"dir": "runs/aime/m3_bf16", "env": "pq", "shards": 2, "gpus": BIG, "qos": [KILLABLE, ROSE],
                   "time": "3:00:00", "batch": {None: 16, "pro6000": 60}, "data": AIME, "needs": M3_READY,
                   "cmd": f"scripts/gen_eval.py --backend bf16 --model m3 --data {AIME}"},
    "p1m3aimec0": {"dir": "runs/aime/m3_prismquant_c0", "env": "pq", "shards": 4, "gpus": ["pro6000"], "qos": [KILLABLE, ROSE],
                   "time": "4:00:00", "batch": {None: 16}, "data": AIME, "needs": M3_VERIFIED,
                   "cmd": f"{pq('m3', 'c0')} --data {AIME}"},
    "p1m3aimefq": {"dir": "runs/aime/m3_flatquant", "env": "fq", "shards": 4, "gpus": FQ_GPUS, "qos": [ROSE, KILLABLE],
                   "time": "8:00:00", "batch": {None: 12}, "mem": "48G", "data": AIME, "needs": M3_FQ,
                   "cmd": f"scripts/gen_eval.py --backend flatquant --model m3 --checkpoint {FQ_M3} --data {AIME}"},
})
# Priority update of 2026-12-13: FlatQuant is frozen at its existing results. No further FlatQuant generation, float32
# re-evaluation, calibration or cost probe is scheduled; finished outputs stay where they are.
for _key in [key for key in RUNS if key.startswith("fq32") or key in ("p1m2fq", "p1m2aimefq", "p1m3fq", "p1m3aimefq")]:
    del RUNS[_key]
for _key in [key for key in TASKS if key.startswith("rq-calcost-fq") or key.startswith("rq-fqcal")]:
    del TASKS[_key]
# Phase 1 order: M3 BF16 first (it does not wait for the quantization), then PrismQuant on M2 MATH-500 and on M3, then
# AIME-120. While an M3 run is unfinished, M2 runs hold at most M2_SLOTS queue slots, so M3 always finds room.
P1_ORDER = ["p1m3bf", "p1m3aimebf", "p1m2c0", "p1m3c0", "p1m3aimec0", "p1m2aimebf", "p1m2aimec0", "p1m2bf"]
RUNS = {**{key: RUNS[key] for key in P1_ORDER}, **{key: run for key, run in RUNS.items() if key not in P1_ORDER}}
M2_SLOTS = 4
# 2026-12-14: the last M2 rows are the long ones. A row that runs to 32,768 tokens does not finish inside the 2 h limit
# (two jobs ended TIMEOUT with nothing written), and the preemptible queue stopped them 26 times. Longer limits, and
# the queue that is not preempted first. Rows already written are kept; only missing questions are generated.
RUNS["p1m2c0"].update({"time": "6:00:00", "qos": [ROSE, KILLABLE]})
RUNS["p1m2aimebf"].update({"time": "4:00:00", "qos": [ROSE, KILLABLE]})
RUNS["p1m2aimec0"].update({"time": "8:00:00", "qos": [ROSE, KILLABLE]})
RUNS["p1m3aimec0"].update({"time": "6:00:00", "qos": [ROSE, KILLABLE]})
# 2026-12-14: the float32 M2 model with its KV cache holds one row at the token limit in 48 GB (a job on such a card
# ends up generating one row at a time and sends the others back to the queue) and four in 96 GB.
RUNS["p1m2aimec0"]["gpus"] = ["pro6000"]
# Round 4 follow-up, when capacity allows: C0 and all-site Haar teacher forcing in one job (same GPU, same settings).
TASKS["rq-r4pair"] = {"done": "runs/round4/tf_same_gpu/DONE", "time": "1:00:00", "late": True,
                      "cmd": "scripts/r4_pair.py --out runs/round4/tf_same_gpu"}
TASKS["rq-verify-m3c0"] = {"done": "runs/phase1/verify/m3_prismquant_c0.json", "needs": [M3_C0], "time": "1:30:00",
                           "gpus": ["pro6000"], "cmd": "scripts/pq_verify.py --model m3 --tag c0 --out runs/phase1/verify/m3_prismquant_c0.json"}
# V rounding (lattice rounding of the V cache, task of 2026-12-14). Until Phase 1 is delivered these jobs are "late"
# (submitted after every Phase 1 run, one at a time) and stay on the preemptible queue, so they never hold a slot of
# the queue the long Phase 1 rows run on.
VR_GPUS = ["a6000", "6000ada", "l40", "a40", "pro6000"]
# 2026-12-18: Phase 1 has one shard left and needs one of the two slots of the queue that is not preempted; the other
# is idle. The preemptible queue gave these jobs two starts in four days. One late job at a time, so one slot at most.
VR = {"late": True, "gpus": VR_GPUS, "qos": [ROSE, KILLABLE]}
TASKS["rq-vr-test"] = {**VR, "done": "runs/v_rounding/tests/runtime.json", "time": "1:00:00",
                       "cmd": "scripts/test_vround_runtime.py --out runs/v_rounding/tests/runtime.json"}
TASKS["rq-vr-fasttest"] = {**VR, "done": "runs/v_rounding/tests/fast_runtime_default.json", "time": "1:00:00",
                           "cmd": "scripts/test_fast_runtime.py --traces runs/e1/m1_bf16/traces.shard0-2.jsonl "
                                  "--out runs/v_rounding/tests/fast_runtime_default.json"}
# Fixed-prefix experiments (configs/v_rounding/freeze.json). Development sequences first; the held-out diagnostic set
# and the answer set wait for configs/v_rounding/dev_checked, written by hand after the development output was read.
VR_TESTED, VR_DEV = "runs/v_rounding/tests/runtime.PASSED", "configs/v_rounding/dev_checked"
TASKS["rq-vr-local-dev"] = {**VR, "done": "runs/v_rounding/local/development/DONE", "needs": [VR_TESTED], "time": "1:00:00",
                            "cmd": "scripts/vr_local.py --set development --out runs/v_rounding/local/development"}
TASKS["rq-vr-tf-dev"] = {**VR, "done": "runs/v_rounding/tf/development/DONE", "needs": [VR_TESTED], "time": "1:00:00",
                         "cmd": "scripts/vr_tf.py --set development --out runs/v_rounding/tf"}
TASKS["rq-vr-local-held"] = {**VR, "done": "runs/v_rounding/local/heldout/DONE", "needs": [VR_DEV], "time": "2:00:00",
                             "cmd": "scripts/vr_local.py --set heldout --out runs/v_rounding/local/heldout"}
TASKS["rq-vr-tf-held"] = {**VR, "done": "runs/v_rounding/tf/heldout/DONE", "needs": [VR_DEV], "time": "1:30:00",
                          "cmd": "scripts/vr_tf.py --set heldout --out runs/v_rounding/tf"}
TASKS["rq-vr-tf-answer"] = {**VR, "done": "runs/v_rounding/tf/answer_set/DONE", "needs": [VR_DEV], "time": "1:00:00",
                            "cmd": "scripts/vr_tf.py --set answer_set --out runs/v_rounding/tf"}
# 2026-12-18: why joint rounding loses through the real A4 at layer 0 (development sequences, layer 9 as control)
TASKS["rq-vr-a4diag"] = {**VR, "done": "runs/v_rounding/a4_diag/DONE", "needs": [VR_TESTED], "time": "1:00:00",
                         "cmd": "scripts/vr_a4_diag.py --out runs/v_rounding/a4_diag"}
# 2026-12-18: V-only MXFP4 (configs/mx_v, runs/mx_v). Runtime test first; the replays wait for its PASSED file.
MX_TESTED = "runs/mx_v/tests/mx.PASSED"
TASKS["rq-mx-test"] = {**VR, "done": "runs/mx_v/tests/mx.json", "needs": [VR_TESTED], "time": "1:00:00",
                       "cmd": "scripts/test_mxv.py --out runs/mx_v/tests/mx.json"}
TASKS["rq-mx-local"] = {**VR, "done": "runs/mx_v/local/development/DONE", "needs": [MX_TESTED], "time": "2:00:00",
                        "cmd": "scripts/mx_local.py --out runs/mx_v/local/development"}
# Layer-9 direction experiment (configs/mx_v/freeze.json): wrong-answer candidates (BF16 only), a 4-question check of
# the scoring, the calibration questions with the table fit, then the new questions with the frozen tables.
MX_L9 = "runs/mx_v/layer9"
TASKS["rq-mx-wrong"] = {**VR, "done": f"{MX_L9}/wrong.DONE", "needs": ["configs/mx_v/sets.json"], "time": "1:00:00",
                        "cmd": "scripts/mx_wrong.py"}
TASKS["rq-mx-l9-check"] = {**VR, "done": f"{MX_L9}/check4.json", "needs": [MX_TESTED, "configs/mx_v/candidates.json", "configs/mx_v/freeze.json"],
                           "time": "1:00:00", "cmd": "scripts/mx_score.py --set calibration --selfcheck 4"}
TASKS["rq-mx-l9-cal"] = {**VR, "done": f"{MX_L9}/calibration.DONE", "needs": [f"{MX_L9}/check4.PASSED"], "time": "2:00:00",
                         "cmd": "scripts/mx_score.py --set calibration --fit"}
TASKS["rq-mx-l9-test"] = {**VR, "done": f"{MX_L9}/test.DONE", "needs": [f"{MX_L9}/policy.json", f"{MX_L9}/calibration.DONE"], "time": "2:00:00",
                          "cmd": f"scripts/mx_score.py --set test --frozen {MX_L9}/policy.json"}
TASKS["rq-mx-tf"] = {**VR, "done": "runs/mx_v/tf/development/DONE", "needs": [MX_TESTED], "time": "4:00:00",
                     "cmd": "scripts/mx_tf.py --out runs/mx_v/tf/development"}
# B4 with the noise of symmetric activations: 81 of the last 86 rows were still generating after 15,000 steps at
# 0.25 s per step, so a 1.5 h job never finishes its batch. One long job on the queue that is not preempted.
RUNS["r2b-sym-b4"].update({"time": "4:00:00", "qos": [ROSE, KILLABLE]})
TASKS["rq-r2swap-thr"] = {     # threshold on BF16's top probability: 15% of the steps of the round-1 BF16 traces
    "done": SWAP_THRESHOLD, "time": "0:30:00",
    "cmd": f"scripts/r2_swap.py threshold --model m1 --traces runs/e1/m1_bf16 --exclude {ABLATION_SUBSET} "
           f"--share 0.15 --out {SWAP_THRESHOLD}"}
# Dynamics-aware rotation (task of 2026-12-21, docs/2026-12-21/START_HERE.md, configs/dar/freeze.json). Self-tests of
# the two measurements first, side by side on the queue that is not preempted; everything after them waits for a
# *.PASSED file written after the self-test output was read, and for the frozen design.
# M1 jobs stay off the pro6000 cards (their queue is the long one and only M2 needs them); M2 tasks name pro6000 themselves.
# 2026-12-21: two jobs in a row found no CUDA device on an a40 node, so that type is left out as well.
# (The a5000 cards are not open to the rose QoS.)
DAR = {"gpus": [g for g in VR_GPUS if g not in ("pro6000", "a40")], "qos": [ROSE, KILLABLE]}
DAR_FREEZE = "configs/dar/freeze.json"
DAR_WAK_OK, DAR_PERT_OK = "runs/dar/wak/selftest.PASSED", "runs/dar/perturb/selftest.PASSED"
TASKS["rq-dar-wak-test"] = {**DAR, "done": "runs/dar/wak/selftest/DONE", "time": "1:00:00",
                            "cmd": "scripts/dar_wak.py --rows 0 1 2 3 --check --plain --out runs/dar/wak/selftest"}
TASKS["rq-dar-pert-test"] = {**DAR, "done": "runs/dar/perturb/selftest/DONE", "time": "1:00:00",
                             "cmd": "scripts/dar_perturb.py --rows 0 1 2 3 --layers 0 9 18 27 --candidates c0 haar --positions 4 "
                                    "--controls --replace-check 2 --out runs/dar/perturb/selftest"}
TASKS["rq-dar-pert-test2"] = {**DAR, "done": "runs/dar/perturb/selftest2/DONE", "needs": ["configs/dar/amendment_1.json"], "time": "1:00:00",
                              "cmd": "scripts/dar_perturb.py --rows 0 1 2 3 --layers 0 9 18 27 --candidates c0 haar --positions 4 "
                                     "--controls --replace-check 2 --out runs/dar/perturb/selftest2"}
TASKS["rq-dar-wak-m1"] = {**DAR, "done": "runs/dar/wak/m1_dev32/DONE", "needs": [DAR_WAK_OK, DAR_FREEZE], "time": "3:00:00",
                          "cmd": "scripts/dar_wak.py --plain --out runs/dar/wak/m1_dev32"}
DAR_CAND = "runs/dar/candidates/m1/DONE"
TASKS["rq-dar-cand-m1"] = {**DAR, "done": DAR_CAND, "needs": [DAR_FREEZE], "time": "1:00:00",
                           "cmd": "scripts/dar_candidates.py --model m1 --sequences data/dar/m1_construction.jsonl --layers 0 9 18"}
# amendment 2: the two residual-stream entries (R1). Self-tests, then every (site, set) of the main measurement.
DAR_AM2 = "configs/dar/amendment_2.json"
for _site in ("gateup", "qkv"):
    TASKS[f"rq-dar-pert-test-{_site}"] = {
        **DAR, "done": f"runs/dar/perturb/selftest_{_site}/DONE", "needs": [DAR_AM2, "runs/dar/perturb/selftest2/DONE"], "time": "1:00:00",
        "cmd": f"scripts/dar_perturb.py --site {_site} --rows 0 1 2 3 --layers 0 9 18 27 --candidates c0 haar --positions 4 "
               f"--controls --replace-check 2 --out runs/dar/perturb/selftest_{_site}"}
# R4 candidates exist for the three target layers only, so the down_proj runs leave out layer 27 (its negative control is
# in the self-tests); R1 is global, the two residual-stream sites keep layer 27.
DAR_POOL = "c0 f:all f:early f:late f:qa f:qb haar identity"
DAR_SITES = (("down", " mask1 mask2", DAR_PERT_OK, "0 9 18"), ("gateup", "", "runs/dar/perturb/selftest_gateup.PASSED", "0 9 18 27"),
             ("qkv", "", "runs/dar/perturb/selftest_qkv.PASSED", "0 9 18 27"))
for _site, _extra, _ok, _layers in DAR_SITES:
    for _set in ("construction", "selection"):
        TASKS[f"rq-dar-pert-m1-{_site}-{_set[:3]}"] = {
            **DAR, "done": f"runs/dar/perturb/m1_{_site}_{_set}/DONE", "needs": [_ok, DAR_CAND, DAR_FREEZE], "time": "2:00:00",
            "cmd": f"scripts/dar_perturb.py --site {_site} --sequences data/dar/m1_{_set}.jsonl --layers {_layers} "
                   f"--candidates {DAR_POOL}{_extra} --out runs/dar/perturb/m1_{_site}_{_set}"}
# section 6.1: the Shuffle control (errors of another selection sequence, three fixed shifts) once a site's selection
# run is complete; the blind test of a site only after the choices are frozen (runs/dar/select/m1_policy.FROZEN is
# written by hand after the policy file is committed).
DAR_POLICY = "runs/dar/select/m1_policy_{track}.FROZEN"      # one marker per track: r4 (site down), r1 (gateup, qkv)
TRACK_OF = {"down": "r4", "gateup": "r1", "qkv": "r1"}
for _site, _extra, _ok, _layers in DAR_SITES:
    for _shift in (1, 5, 11):
        TASKS[f"rq-dar-shuf-m1-{_site}-{_shift}"] = {
            **DAR, "done": f"runs/dar/perturb/m1_{_site}_selection_shuf{_shift}/DONE", "needs": [f"runs/dar/perturb/m1_{_site}_selection/DONE"],
            "time": "1:30:00",
            "cmd": f"scripts/dar_perturb.py --site {_site} --sequences data/dar/m1_selection.jsonl --layers {_layers} "
                   f"--candidates {DAR_POOL}{_extra} --no-long --shuffle-from runs/dar/perturb/m1_{_site}_selection --shift {_shift} "
                   f"--out runs/dar/perturb/m1_{_site}_selection_shuf{_shift}"}
    TASKS[f"rq-dar-blind-m1-{_site}"] = {
        **DAR, "done": f"runs/dar/perturb/m1_{_site}_blind_test/DONE", "needs": [DAR_POLICY.format(track=TRACK_OF[_site])], "time": "2:30:00",
        "cmd": f"scripts/dar_perturb.py --site {_site} --sequences data/dar/m1_blind_test.jsonl --layers {_layers} "
               f"--candidates {DAR_POOL}{_extra} --out runs/dar/perturb/m1_{_site}_blind_test"}
# section 6.2 / amendment 3: gradient probe on the construction sequences, same sites, layers and positions.
DAR_AM3 = "configs/dar/amendment_3.json"
for _site, _ok in (("down", DAR_PERT_OK), ("gateup", "runs/dar/perturb/selftest_gateup.PASSED"), ("qkv", "runs/dar/perturb/selftest_qkv.PASSED")):
    TASKS[f"rq-dar-probe-m1-{_site}"] = {
        **DAR, "done": f"runs/dar/probe/m1_{_site}/DONE", "needs": [_ok, DAR_AM3], "time": "1:30:00",
        "cmd": f"scripts/dar_probe.py --site {_site} --sequences data/dar/m1_construction.jsonl --layers 0 9 18 --out runs/dar/probe/m1_{_site}"}
# amendment 3: a track whose probe qualified (runs/dar/probe/m1_<track>.QUALIFIED, written by hand after
# scripts/analysis/dar_select.py probe) gets the two probe candidates and their measurement next to the main runs.
for _track, _sites in (("r4", [DAR_SITES[0]]), ("r1", list(DAR_SITES[1:]))):
    _q, _cand = f"runs/dar/probe/m1_{_track}.QUALIFIED", f"runs/dar/candidates/m1/DONE_probe_{_track}"
    TASKS[f"rq-dar-cand-m1-probe-{_track}"] = {
        **DAR, "done": _cand, "needs": [_q], "time": "1:00:00",
        "cmd": f"scripts/dar_candidates.py --model m1 --sequences data/dar/m1_construction.jsonl --layers 0 9 18 "
               f"--probe-root runs/dar/probe --tracks {_track}"}
    for _site, _extra, _ok, _layers in _sites:
        _base = f"scripts/dar_perturb.py --site {_site} --layers {_layers} --candidates c0 f:gnow f:gfut"
        for _set in ("construction", "selection"):
            TASKS[f"rq-dar-ext-m1-{_site}-{_set[:3]}"] = {
                **DAR, "done": f"runs/dar/perturb/m1_{_site}_{_set}_ext/DONE", "needs": [_cand], "time": "1:00:00",
                "cmd": f"{_base} --sequences data/dar/m1_{_set}.jsonl --no-long --out runs/dar/perturb/m1_{_site}_{_set}_ext"}
        for _shift in (1, 5, 11):
            TASKS[f"rq-dar-extshuf-m1-{_site}-{_shift}"] = {
                **DAR, "done": f"runs/dar/perturb/m1_{_site}_selection_shuf{_shift}_ext/DONE",
                "needs": [f"runs/dar/perturb/m1_{_site}_selection_ext/DONE"], "time": "1:00:00",
                "cmd": f"{_base} --sequences data/dar/m1_selection.jsonl --no-long --shuffle-from runs/dar/perturb/m1_{_site}_selection_ext "
                       f"--shift {_shift} --out runs/dar/perturb/m1_{_site}_selection_shuf{_shift}_ext"}
        TASKS[f"rq-dar-extblind-m1-{_site}"] = {
            **DAR, "done": f"runs/dar/perturb/m1_{_site}_blind_test_ext/DONE", "needs": [DAR_POLICY.format(track=_track), _cand], "time": "1:30:00",
            "cmd": f"{_base} --sequences data/dar/m1_blind_test.jsonl --no-long --out runs/dar/perturb/m1_{_site}_blind_test_ext"}
# section 7.1: M2 on its own, whatever M1 shows. Same chain as M1 (candidates, sites, probe, Shuffle, blind test) with
# M2's layers. One float32 model fits the 48 GB cards; the self-tests hold a second model and go to a pro6000.
# 2026-12-22: the queue holds 5 jobs a QoS; the M2 chain of the old protocol is "late" (two queue slots at most), so that the
# first batch of the follow-up task and the end of the M1 tracks are not kept out by it.
M2_DAR = {**DAR, "gpus": [g for g in VR_GPUS if g != "a40"], "qos": [ROSE, KILLABLE], "late": True}
M2_CAND, M2_POLICY = "runs/dar/candidates/m2/DONE", "runs/dar/select/m2_policy_{track}.FROZEN"
TASKS["rq-dar-cand-m2"] = {**M2_DAR, "done": M2_CAND, "needs": ["runs/dar/perturb/selftest_m2.PASSED"], "time": "1:30:00",
                           "cmd": "scripts/dar_candidates.py --model m2 --sequences data/dar/m2_construction.jsonl --layers 0 12 23"}
M2_SITES = (("down", " mask1 mask2", "runs/dar/perturb/selftest_m2.PASSED", "0 12 23"),
            ("gateup", "", "runs/dar/perturb/selftest_m2_gateup.PASSED", "0 12 23 35"),
            ("qkv", "", "runs/dar/perturb/selftest_m2_qkv.PASSED", "0 12 23 35"))
for _site, _extra, _ok, _layers in M2_SITES:
    _run = f"scripts/dar_perturb.py --model m2 --site {_site} --layers {_layers} --candidates {DAR_POOL}{_extra}"
    if _site != "down":
        TASKS[f"rq-dar-pert-test-m2-{_site}"] = {
            **M2_DAR, "gpus": ["pro6000"], "done": f"runs/dar/perturb/selftest_m2_{_site}/DONE", "needs": ["runs/dar/perturb/selftest_m2.PASSED"],
            "time": "2:00:00",
            "cmd": f"scripts/dar_perturb.py --model m2 --site {_site} --sequences data/dar/m2_construction.jsonl --rows 0 1 2 3 "
                   f"--layers 0 12 23 35 --candidates c0 haar --positions 4 --controls --replace-check 2 --out runs/dar/perturb/selftest_m2_{_site}"}
    for _set in ("construction", "selection"):
        TASKS[f"rq-dar-pert-m2-{_site}-{_set[:3]}"] = {
            **M2_DAR, "done": f"runs/dar/perturb/m2_{_site}_{_set}/DONE", "needs": [_ok, M2_CAND], "time": "3:00:00",
            "cmd": f"{_run} --sequences data/dar/m2_{_set}.jsonl --out runs/dar/perturb/m2_{_site}_{_set}"}
    for _shift in (1, 5, 11):
        TASKS[f"rq-dar-shuf-m2-{_site}-{_shift}"] = {
            **M2_DAR, "done": f"runs/dar/perturb/m2_{_site}_selection_shuf{_shift}/DONE", "needs": [f"runs/dar/perturb/m2_{_site}_selection/DONE"],
            "time": "2:00:00",
            "cmd": f"{_run} --sequences data/dar/m2_selection.jsonl --no-long --shuffle-from runs/dar/perturb/m2_{_site}_selection "
                   f"--shift {_shift} --out runs/dar/perturb/m2_{_site}_selection_shuf{_shift}"}
    TASKS[f"rq-dar-blind-m2-{_site}"] = {
        **M2_DAR, "done": f"runs/dar/perturb/m2_{_site}_blind_test/DONE", "needs": [M2_POLICY.format(track=TRACK_OF[_site])], "time": "3:00:00",
        "cmd": f"{_run} --sequences data/dar/m2_blind_test.jsonl --out runs/dar/perturb/m2_{_site}_blind_test"}
    TASKS[f"rq-dar-probe-m2-{_site}"] = {
        **M2_DAR, "done": f"runs/dar/probe/m2_{_site}/DONE", "needs": [_ok, DAR_AM3], "time": "2:00:00",
        "cmd": f"scripts/dar_probe.py --model m2 --site {_site} --sequences data/dar/m2_construction.jsonl --layers 0 12 23 --probe-batch 1 --out runs/dar/probe/m2_{_site}"}
for _track, _sites in (("r4", [M2_SITES[0]]), ("r1", list(M2_SITES[1:]))):
    _q, _cand = f"runs/dar/probe/m2_{_track}.QUALIFIED", f"runs/dar/candidates/m2/DONE_probe_{_track}"
    TASKS[f"rq-dar-cand-m2-probe-{_track}"] = {
        **M2_DAR, "done": _cand, "needs": [_q], "time": "1:30:00",
        "cmd": f"scripts/dar_candidates.py --model m2 --sequences data/dar/m2_construction.jsonl --layers 0 12 23 "
               f"--probe-root runs/dar/probe --tracks {_track}"}
    for _site, _extra, _ok, _layers in _sites:
        _base = f"scripts/dar_perturb.py --model m2 --site {_site} --layers {_layers} --candidates c0 f:gnow f:gfut --no-long"
        TASKS[f"rq-dar-ext-m2-{_site}-sel"] = {
            **M2_DAR, "done": f"runs/dar/perturb/m2_{_site}_selection_ext/DONE", "needs": [_cand], "time": "2:00:00",
            "cmd": f"{_base} --sequences data/dar/m2_selection.jsonl --out runs/dar/perturb/m2_{_site}_selection_ext"}
        for _shift in (1, 5, 11):
            TASKS[f"rq-dar-extshuf-m2-{_site}-{_shift}"] = {
                **M2_DAR, "done": f"runs/dar/perturb/m2_{_site}_selection_shuf{_shift}_ext/DONE",
                "needs": [f"runs/dar/perturb/m2_{_site}_selection_ext/DONE"], "time": "2:00:00",
                "cmd": f"{_base} --sequences data/dar/m2_selection.jsonl --shuffle-from runs/dar/perturb/m2_{_site}_selection_ext "
                       f"--shift {_shift} --out runs/dar/perturb/m2_{_site}_selection_shuf{_shift}_ext"}
        TASKS[f"rq-dar-extblind-m2-{_site}"] = {
            **M2_DAR, "done": f"runs/dar/perturb/m2_{_site}_blind_test_ext/DONE", "needs": [M2_POLICY.format(track=_track), _cand], "time": "2:00:00",
            "cmd": f"{_base} --sequences data/dar/m2_blind_test.jsonl --out runs/dar/perturb/m2_{_site}_blind_test_ext"}
# section 4.2: rotation swap controls. R1 alone and R2 alone replaced by identity and by Haar (GPTQ redone in the new
# basis, C0 recipe and C0 factors elsewhere), scored like the round-4 controls on the same 32 development sequences.
DAR_SWAP = {"g1r1haar": '{"r1":"haar","r2":"c0","r4":"c0"}', "g1r1id": '{"r1":"identity","r2":"c0","r4":"c0"}',
            "g1r2haar": '{"r1":"c0","r2":"haar","r4":"c0"}', "g1r2id": '{"r1":"c0","r2":"identity","r4":"c0"}'}
for _tag, _spec in DAR_SWAP.items():
    TASKS[f"rq-quant-m1{_tag}"] = {
        **DAR, "done": f"runs/quantize/m1_prismquant_{_tag}.json", "needs": [DAR_FREEZE], "time": "1:30:00",
        "cmd": f"scripts/pq_pipeline.py --model m1 --tag {_tag} --rotation-set {_spec} --factors-from c0 "
               f"--record runs/quantize/m1_prismquant_{_tag}.json"}
# all eight controls (the four new ones and the four of round 4) on the 32 development sequences of this round, with the
# measurement of section 4: the checkpoint as it is and with its activation quantizers off.
for _tag in (*DAR_SWAP, *G1):
    TASKS[f"rq-dar-swap-{_tag}"] = {
        **DAR, "done": f"runs/dar/wak/m1_swap_{_tag}/DONE", "needs": [f"runs/quantize/m1_prismquant_{_tag}.json", DAR_WAK_OK], "time": "1:30:00",
        "cmd": f"scripts/dar_wak.py --tag {_tag} --passes wa --out runs/dar/wak/m1_swap_{_tag}"}
# section 7.1, run whatever the selection gates say: fixed model from the question on the 32 free-generation development
# questions of M1; BF16, C0 and the round-4 all-site Haar checkpoint, same sampler and seed 0, up to 32,768 tokens.
DAR_FG = "data/dar/m1_free_generation_dev.jsonl"
for _key, _cmd in (("bf16", "scripts/gen_eval.py --backend bf16 --model m1"), ("c0", pq("m1", "c0")), ("g1haar", pq("m1", "g1haar"))):
    RUNS[f"darfg-m1{_key}"] = {"dir": f"runs/dar/freegen/m1_{_key}", "env": "pq", "shards": 1, "gpus": PQ_GPUS,
                               "qos": [ROSE, KILLABLE], "time": "3:00:00", "batch": {None: 32}, "data": DAR_FG,
                               "needs": DAR_FREEZE, "cmd": f"{_cmd} --data {DAR_FG}"}
# Task of 2026-12-22 (docs/2026-12-22/START_HERE.md, configs/dar/amendment_4.json), section 2: M1 on the full MATH-500 with
# the Haar controls of each rotation site (checkpoints of round 4 and of section 4.2), Phase 1 decoding, seed 0; and C0
# once more on the fixed 100-problem subset as a measure of run-to-run variation.
DAR4 = "configs/dar/amendment_4.json"
ROT_GPUS = ["a6000", "6000ada", "l40", "rtx5090", "pro6000"]
for _tag in ("g1haar", "g1r1haar", "g1r2haar", "g1r4haar"):
    RUNS[f"rot-{_tag}"] = {"dir": f"runs/dar/math500/m1_{_tag}", "env": "pq", "shards": 4, "gpus": ROT_GPUS, "qos": [ROSE, KILLABLE],
                           "time": "2:00:00", "batch": {None: 125, "rtx5090": 64}, "needs": DAR4, "group": ("rot-", 3), "cmd": pq("m1", _tag)}
RUNS["rot-c0rep"] = {"dir": "runs/dar/math500/m1_c0_repeat100", "env": "pq", "shards": 1, "gpus": ROT_GPUS, "qos": [ROSE, KILLABLE],
                     "time": "2:00:00", "batch": {None: 100, "rtx5090": 64}, "subset": ABLATION_SUBSET, "needs": DAR4, "group": ("rot-", 3),
                     "cmd": f"{pq('m1', 'c0')} --subset-file {ABLATION_SUBSET}"}
# Section 5.1 of the same task: MXFP4 weights and inputs on the C0 runtime. One job: format self-test, freeze of mx0,
# runtime check and the KL table on 8 construction sequences; then the untrained baseline on the 32 development questions
# and on AIME-120 (Phase 1 decoding). The R1-Haar comparison without training is a second, short job.
MX_GPUS = ["a6000", "6000ada", "l40", "pro6000"]
MX0 = "runs/quantize/m1_mxwa_mx0.json"
TASKS["rq-mx-m1"] = {"done": "runs/dar/mx/m1/DONE_c0", "needs": [DAR4], "time": "2:00:00", "gpus": MX_GPUS, "qos": [ROSE, KILLABLE],
                     "cmd": "scripts/dar_mx.py --model m1 --out runs/dar/mx/m1"}
TASKS["rq-mx-m1-r1haar"] = {"done": "runs/dar/mx/m1/DONE_g1r1haar", "needs": ["runs/dar/mx/m1/DONE_c0"], "time": "1:30:00",
                            "gpus": MX_GPUS, "qos": [KILLABLE, ROSE],
                            "cmd": "scripts/dar_mx.py --model m1 --tag g1r1haar --steps kl --passes C0 Wmx_Amx --out runs/dar/mx/m1"}
RUNS["mx0-dev"] = {"dir": "runs/dar/mx/gen/m1_mx0_dev32", "env": "pq", "shards": 1, "gpus": ROT_GPUS, "qos": [ROSE, KILLABLE],
                   "time": "3:00:00", "batch": {None: 32}, "data": DAR_FG, "needs": MX0,
                   "cmd": f"{pq('m1', 'c0', 'mxwa_mx0')} --data {DAR_FG}"}
RUNS["mx0-aime"] = {"dir": "runs/dar/mx/gen/m1_mx0_aime120", "env": "pq", "shards": 4, "gpus": ROT_GPUS, "qos": [KILLABLE, ROSE],
                    "time": "2:00:00", "batch": {None: 30}, "data": AIME, "needs": MX0, "group": ("mx0-aime", 2),
                    "cmd": f"{pq('m1', 'c0', 'mxwa_mx0')} --data {AIME}"}
# Section 5.3-5.6 of the same task: the one RL line (MXFP4 weights and inputs, K/V and rotations as C0; low-rank
# increments of gate_proj / up_proj only). One resumable job: self-test (refusals, float64 sampler against replay),
# training on the 64-problem pool under the frozen caps, export of mx_export. Then the exported checkpoint on the 32
# development questions and on AIME-120 with the Phase 1 decoding.
MXE = "runs/quantize/m1_mxwa_mx_export.json"
MXE_VALID = "runs/dar/mx/rl_m1/DONE"      # written only after the export reproduced the training state (not the quantize file alone)
TASKS["rq-mxrl-m1"] = {"done": "runs/dar/mx/rl_m1/DONE", "needs": [MX0, "data/dar/rl_pool64.jsonl", "configs/dar/rl_pool.json"],
                       "time": "4:00:00", "gpus": ["pro6000"], "qos": [ROSE, KILLABLE],      # the 8,192-token replay does not fit 48 GB (job 1813238)
                       "cmd": "scripts/dar_mx_rl.py --model m1 --hours 3.0 --out runs/dar/mx/rl_m1"}
RUNS["mxe-dev"] = {"dir": "runs/dar/mx/gen/m1_mx_export_dev32", "env": "pq", "shards": 1, "gpus": ROT_GPUS, "qos": [ROSE, KILLABLE],
                   "time": "3:00:00", "batch": {None: 32}, "data": DAR_FG, "needs": MXE_VALID,
                   "cmd": f"{pq('m1', 'c0', 'mxwa_mx_export')} --data {DAR_FG}"}
RUNS["mxe-aime"] = {"dir": "runs/dar/mx/gen/m1_mx_export_aime120", "env": "pq", "shards": 4, "gpus": ROT_GPUS, "qos": [KILLABLE, ROSE],
                    "time": "2:00:00", "batch": {None: 30}, "data": AIME, "needs": MXE_VALID, "group": ("mxe-aime", 2),
                    "cmd": f"{pq('m1', 'c0', 'mxwa_mx_export')} --data {AIME}"}
# Section 3 of the same task: DAR-Zero. One resumable job per model: self-test, probes on the construction set, moments
# and candidates, selection pass with the real-error test. M2 follows M1's job (independent repetition).
ZERO_GPUS = ["a6000", "6000ada", "l40", "pro6000"]
TASKS["rq-zero-m1"] = {"done": "runs/dar/zero/m1/DONE", "needs": [DAR4], "time": "3:00:00", "gpus": ZERO_GPUS, "qos": [ROSE, KILLABLE],
                       "cmd": "scripts/dar_zero.py --model m1 --out runs/dar/zero/m1"}
TASKS["rq-zero-m2"] = {"done": "runs/dar/zero/m2/DONE", "needs": ["runs/dar/zero/m1/DONE"], "time": "6:00:00",
                       "gpus": ["pro6000", "a6000", "6000ada", "l40"], "qos": [ROSE, KILLABLE],
                       "cmd": "scripts/dar_zero.py --model m2 --out runs/dar/zero/m2"}
# Section 3, M2: the GPTQ gate is met (runs/dar/report/zero_m2.md: R_DAR locked, J_iso 30.7% and measured A4-only KL 23.1%
# below R_all). Matched GPTQ for R_DAR and for R_all (C0 recipe, C0's R2 and R4, only the R1 factor replaced), then the
# full W4A4KV4 KL on the 16 selection sequences; C0 on the same sequences as the reference.
ZERO_M2_REPORT = "runs/dar/report/zero_m2.json"
for _tag, _name in (("zdar", "zero_dar"), ("zall", "zero_all")):
    _spec = '{"r1":"c0","r2":"c0","r4":"c0","factors":{"r1":"runs/dar/candidates/m2/%s/r1.pt"}}' % _name
    TASKS[f"rq-quant-m2{_tag}"] = {
        "done": f"runs/quantize/m2_prismquant_{_tag}.json", "needs": [ZERO_M2_REPORT], "time": "2:00:00",
        "gpus": ["pro6000", "a6000", "6000ada", "l40"], "qos": [ROSE, KILLABLE],
        "cmd": f"scripts/pq_pipeline.py --model m2 --tag {_tag} --rotation-set {_spec} --factors-from c0 "
               f"--record runs/quantize/m2_prismquant_{_tag}.json"}
for _tag in ("c0", "zdar", "zall"):
    TASKS[f"rq-zero-kl-m2{_tag}"] = {
        "done": f"runs/dar/wak/m2_zero_{_tag}/DONE", "needs": [ZERO_M2_REPORT, f"runs/quantize/m2_prismquant_{_tag}.json"],
        "time": "4:00:00", "gpus": ["pro6000", "a6000", "6000ada", "l40"], "qos": [ROSE, KILLABLE],      # no float weight set in these passes
        "cmd": f"scripts/dar_wak.py --model m2 --tag {_tag} --passes wa --sequences data/dar/m2_selection.jsonl "
               f"--out runs/dar/wak/m2_zero_{_tag}"}
# Section 4 of the same task: DAR-Lite (8 shared angles after C0's R1, SPSA on the construction set, selection evaluation).
TASKS["rq-lite-m1"] = {"done": "runs/dar/lite/m1/DONE", "needs": [DAR4], "time": "1:00:00", "gpus": ZERO_GPUS, "qos": [ROSE, KILLABLE],
                       "cmd": "scripts/dar_lite.py --model m1 --out runs/dar/lite/m1"}
# section 4.1 on M2: C0 and the three single restorations on its 8 long development sequences; section 7.1: M2's own
# single-perturbation self-test (relative depths 0, 12, 23 and the last layer 35). Float32 M2 with two weight sets: pro6000.
TASKS["rq-dar-wak-m2"] = {**DAR, "gpus": ["pro6000"], "done": "runs/dar/wak/m2_attr8/DONE", "needs": [DAR_WAK_OK, DAR_FREEZE],
                          "time": "4:00:00", "cmd": "scripts/dar_wak.py --model m2 --passes core --sequences data/dar/m2_attribution8.jsonl "
                                                    "--out runs/dar/wak/m2_attr8"}
TASKS["rq-dar-pert-test-m2"] = {
    **DAR, "gpus": ["pro6000"], "done": "runs/dar/perturb/selftest_m2/DONE", "needs": [DAR_PERT_OK, DAR_FREEZE], "time": "2:00:00",
    "cmd": "scripts/dar_perturb.py --model m2 --sequences data/dar/m2_construction.jsonl --rows 0 1 2 3 --layers 0 12 23 35 "
           "--candidates c0 haar --positions 4 --controls --replace-check 2 --out runs/dar/perturb/selftest_m2"}
# Task of 2026-12-23 (docs/2026-12-23/START_HERE.md, configs/dar/amendment_6.json; exploratory, added after the M2 KL
# results): does the closed-form re-estimation of R1 against C0 give a closed-loop gain?
# (a) M2 on its 32 development questions: BF16, C0 and the two matched-GPTQ checkpoints; AIME-120 for a checkpoint that
#     scripts/analysis/dar_freegen_m2.py releases. The float32 M2 runtime holds four rows at the limit in 96 GB.
DAR6 = "configs/dar/amendment_6.json"
M2_FG = "data/dar/m2_free_generation_dev.jsonl"
RUNS["darfg-m2bf16"] = {"dir": "runs/dar/freegen/m2_bf16", "env": "pq", "shards": 1, "gpus": M2_GPUS, "qos": [ROSE, KILLABLE],
                        "time": "4:00:00", "batch": {None: 32}, "data": M2_FG, "needs": DAR6,
                        "cmd": f"scripts/gen_eval.py --backend bf16 --model m2 --data {M2_FG}"}
for _tag in ("zall", "zdar", "c0"):
    RUNS[f"darfg-m2{_tag}"] = {"dir": f"runs/dar/freegen/m2_{_tag}", "env": "pq", "shards": 2, "gpus": ["pro6000"], "qos": [ROSE, KILLABLE],
                               "time": "8:00:00", "batch": {None: 8, "pro6000": 16}, "data": M2_FG, "needs": DAR6,
                               "cmd": f"{pq('m2', _tag)} --data {M2_FG}"}
for _tag in ("zall", "zdar"):
    RUNS[f"daraime-m2{_tag}"] = {"dir": f"runs/dar/aime/m2_{_tag}", "env": "pq", "shards": 4, "gpus": ["pro6000"], "qos": [ROSE, KILLABLE],
                                 "time": "8:00:00", "batch": {None: 8, "pro6000": 16}, "data": AIME,
                                 "needs": f"runs/dar/report/release_aime_m2_{_tag}", "group": ("daraime-m2", 3),
                                 "cmd": f"{pq('m2', _tag)} --data {AIME}"}
# (b) M1: matched GPTQ of R_all (only R1 replaced), full KL on the 16 selection sequences next to C0; the development
#     questions if scripts/analysis/dar_zero_gptq.py --model m1 releases them (full KL at least 10% below C0).
_spec = '{"r1":"c0","r2":"c0","r4":"c0","factors":{"r1":"runs/dar/candidates/m1/zero_all/r1.pt"}}'
TASKS["rq-quant-m1zall"] = {"done": "runs/quantize/m1_prismquant_zall.json", "needs": [DAR6], "time": "1:30:00",
                            "gpus": ["a6000", "6000ada", "l40", "pro6000"], "qos": [ROSE, KILLABLE],
                            "cmd": f"scripts/pq_pipeline.py --model m1 --tag zall --rotation-set {_spec} --factors-from c0 "
                                   "--record runs/quantize/m1_prismquant_zall.json"}
for _tag in ("c0", "zall"):
    TASKS[f"rq-zero-kl-m1{_tag}"] = {
        "done": f"runs/dar/wak/m1_zero_{_tag}/DONE", "needs": [DAR6, f"runs/quantize/m1_prismquant_{_tag}.json"], "time": "1:30:00",
        "gpus": ["a6000", "6000ada", "l40", "pro6000"], "qos": [ROSE, KILLABLE],
        "cmd": f"scripts/dar_wak.py --model m1 --tag {_tag} --passes wa --sequences data/dar/m1_selection.jsonl "
               f"--out runs/dar/wak/m1_zero_{_tag}"}
RUNS["darfg-m1zall"] = {"dir": "runs/dar/freegen/m1_zall", "env": "pq", "shards": 1, "gpus": PQ_GPUS, "qos": [ROSE, KILLABLE],
                        "time": "3:00:00", "batch": {None: 32}, "data": DAR_FG, "needs": "runs/dar/report/release_freegen_m1_zall",
                        "cmd": f"{pq('m1', 'zall')} --data {DAR_FG}"}
# (c) mechanism analysis (descriptive): per-target gradients with separate q / k / v taps by prediction distance, and the
#     attention every position receives; the 16 selection sequences of each model. Resumable per window.
for _model, _time in (("m2", "6:00:00"), ("m1", "4:00:00")):
    TASKS[f"rq-mech-{_model}"] = {"done": f"runs/dar/mech/{_model}/DONE", "needs": [DAR6, f"runs/dar/zero/{_model}/DONE"], "time": _time,
                                  "gpus": ["pro6000", "a6000", "6000ada", "l40"], "qos": [KILLABLE, ROSE], "after_runs": True,
                                  "cmd": f"scripts/dar_mech.py --model {_model} --out runs/dar/mech/{_model}"}
# (d) configs/dar/amendment_6a.json: the A4 error by position of the source (forward passes only, first windows).
for _model in ("m2", "m1"):
    TASKS[f"rq-first-{_model}"] = {"done": f"runs/dar/first/{_model}/DONE", "needs": ["configs/dar/amendment_6a.json", f"runs/dar/zero/{_model}/DONE"],
                                   "time": "0:45:00", "gpus": ["pro6000", "a6000", "6000ada", "l40"], "qos": [ROSE, KILLABLE],
                                   "cmd": f"scripts/dar_first.py --model {_model} --out runs/dar/first/{_model}"}
# docs/2026-12-26, configs/mx_independent/prereg.json: independent MXFP4 study, local stage. Only the preemptible queue: the
# two running slots of the other one belong to the RL line. The confirmation set waits for its release file.
MXI_GPUS = ["a5000", "a6000", "rtx5090", "6000ada", "l40", "pro6000"]
for _set, _need in (("construction", "configs/mx_independent/prereg.json"), ("confirmation", "configs/mx_independent/CONFIRMATION_RELEASED.json")):
    for _shard in range(4):
        TASKS[f"rq-mxi-{_set[:7]}-{_shard}of4"] = {"done": f"runs/mx_ind/local/{_set}/DONE.{_shard}of4", "needs": [_need], "time": "0:25:00", "gpus": MXI_GPUS,
                                                   "qos": [KILLABLE], "cmd": f"scripts/mx_ind_local.py --set {_set} --shard {_shard}/4 --out runs/mx_ind/local/{_set}"}
# docs/2026-12-28, configs/closed_form/prereg.json: closed-form INT4 study on M2. BF16 trajectories, grid and derivative
# checks, statistics of every trajectory; the last shard solves on construction and tests on validation.
CF = "configs/closed_form/prereg.json"
CF_GPUS = ["a6000", "6000ada", "l40", "pro6000"]
for _part, _key in (("main", "cf-m2bf16"), ("reserve", "cf-m2bf16r")):      # the first key is the name of the jobs already queued
    RUNS[_key] = {"dir": f"runs/closed_form/traces/m2_{_part}_x4", "env": "pq", "shards": 8, "gpus": CF_GPUS, "qos": [KILLABLE, ROSE], "time": "3:00:00", "batch": {None: 32},
                             "data": f"data/closed_form/m2_{_part}_x4.jsonl", "needs": CF, "cmd": f"scripts/gen_eval.py --backend bf16 --model m2 --data data/closed_form/m2_{_part}_x4.jsonl"}
TASKS["rq-cf-check"] = {"done": "runs/closed_form/check/PASSED", "needs": [CF, "runs/closed_form/traces/m2_main_x4/summary.json"], "time": "0:20:00", "gpus": CF_GPUS, "qos": [ROSE, KILLABLE],
                        "cmd": "scripts/cf_collect.py --check --out runs/closed_form/check"}
for _part in ("main", "reserve"):
    for _shard in range(4):
        TASKS[f"rq-cf-stats-{_part}-{_shard}of4"] = {"done": f"runs/closed_form/stats/DONE.{_part}.{_shard}of4", "needs": ["runs/closed_form/check/PASSED", f"runs/closed_form/traces/m2_{_part}_x4/summary.json"],
                                                     "time": "2:00:00", "gpus": CF_GPUS, "qos": [ROSE, KILLABLE] if _shard % 2 else [KILLABLE, ROSE], "cmd": f"scripts/cf_collect.py --collect --part {_part} --shard {_shard}/4 --out runs/closed_form/stats"}
# docs/2026-12-23c, configs/dar/amendment_9.json: the M1 MX-WA RL line as one data-parallel run (4 GPUs of one node, 16
# questions x 4 rollouts a batch, 64 batches at most). It replaces the line of amendment 7 (runs/dar/mx_scale/m1_sky_v1),
# which was never started: its jobs are no longer on this list. Every stage is one call of the kit's dp.sh through
# slurm/dp_job.sh (first argument: the marker written on success; a training job that ends before its target is
# submitted again with the identical command). The CPU steps (select, grade, compare) are in dp_steps().
DP_RUN, DP_Q = "dp_m1_g4_q16_01", 16
DP_OUT, DP_A9 = f"runs/dar/mx_scale/{DP_RUN}", "configs/dar/amendment_9.json"
DP_RESUME, DP_PROBE = "runs/dar/mx_scale/dp_test_resume/PASSED", "runs/dar/mx_scale/dp_checks/probe_g4_q16.PASSED"
DP_POOL = ["data/dar/mx_scale/m1_train.jsonl", "configs/dar/mx_scale_pool_m1.json", "data/dar/mx_scale/m1_dev64.jsonl"]
DP_LOCK, DP_VERIFIED = f"{DP_OUT}/LOCKED.json", f"{DP_OUT}/final/VERIFIED.json"
_pin = EXP / DP_OUT / "gpu_model"      # the first training job fixes the GPU model of the run
DP_TRAIN_GPUS = [_pin.read_text().strip()] if _pin.exists() and _pin.read_text().strip() else ["pro6000"]      # amendment 9a: 96 GB cards only
DP = {"script": "slurm/dp_job.sh", "gpus": MX_GPUS, "qos": [KILLABLE, ROSE], "unless": [f"{DP_OUT}/FAULT"]}


def dp_label(questions: int) -> str:
    return f"b{questions // DP_Q:03d}"


TASKS["rq-dp-resume"] = {**DP, "env": "-", "cmd": "resume-test", "done": DP_RESUME, "needs": [DP_A9, MX0, "configs/dar/mx_scale_pool_m1_test8.json"],
                         "time": "5:00:00", "gpus": ["pro6000"], "qos": [ROSE]}
TASKS["rq-dp-probe"] = {**DP, "env": DP_PROBE, "cmd": "probe", "done": DP_PROBE, "needs": [DP_A9, MX0], "time": "1:30:00",
                        "gpus": ["pro6000", "6000ada", "l40", "a6000"], "gpu_count": 4, "qos": [ROSE, KILLABLE]}
TASKS["rq-dp-dev-mx0"] = {**DP, "env": f"{DP_OUT}/dev/qmx0/DP_DONE", "cmd": "dev mx0", "done": f"{DP_OUT}/dev/qmx0/DP_DONE",
                          "needs": [DP_A9, MX0, *DP_POOL], "time": "1:30:00"}
for _target, _need in ((512, DP_PROBE), (1024, f"{DP_OUT}/GO_SECOND_HALF.json")):
    TASKS[f"rq-dp-train-{_target}"] = {**DP, "env": "-", "cmd": f"TRAIN_HOURS=35 train {_target}", "done": f"{DP_OUT}/stage_{dp_label(_target)}.DONE",
                                       "needs": [DP_A9, MX0, *DP_POOL, DP_RESUME, DP_PROBE, _need], "time": "36:00:00", "gpus": DP_TRAIN_GPUS,
                                       "gpu_count": 4, "qos": [ROSE], "unless": [f"{DP_OUT}/FAULT", DP_LOCK]}
for _questions in (64, 256, 512, 768, 1024):
    _label = dp_label(_questions)
    TASKS[f"rq-dp-export-q{_questions}"] = {**DP, "env": "-", "cmd": f"export {_questions}", "done": f"{DP_OUT}/export_{_label}/export.valid",
                                            "needs": [f"{DP_OUT}/snapshots/{_label}.json"], "time": "0:45:00", "unless": [f"{DP_OUT}/FAULT", DP_LOCK]}
    TASKS[f"rq-dp-dev-q{_questions}"] = {**DP, "env": f"{DP_OUT}/dev/q{_questions}/DP_DONE", "cmd": f"dev {_questions}",
                                         "done": f"{DP_OUT}/dev/q{_questions}/DP_DONE", "needs": [f"{DP_OUT}/export_{_label}/export.valid"],
                                         "time": "1:30:00", "unless": [f"{DP_OUT}/FAULT", DP_LOCK]}
TASKS["rq-dp-verify"] = {"done": DP_VERIFIED, "needs": [DP_LOCK], "time": "1:00:00", "gpus": MX_GPUS, "qos": [ROSE, KILLABLE],
                         "cmd": f"scripts/verify_dp_lock.py --run {DP_RUN}"}
DP_SETS = {"dev32": (32, 1, "3:00:00", "", "runs/dar/freegen/m1_bf16", "runs/dar/mx/gen/m1_mx0_dev32"),
           "aime120": (120, 4, "4:00:00", "", "runs/aime/m1_bf16", "runs/dar/mx/gen/m1_mx0_aime120"),
           "math500": (500, 4, "5:00:00", "EVAL_BATCH=125 ", "runs/e1/m1_bf16", "runs/dar/mx/gen/m1_mx0_math500")}
for _set, (_count, _shards, _time, _vars, _bf16, _mx0) in DP_SETS.items():
    for _shard in range(_shards):
        _marker = f"{DP_OUT}/final/{_set}/DP_DONE.{_shard}of{_shards}"
        TASKS[f"rq-dp-eval-{_set}-{_shard}of{_shards}"] = {**DP, "env": _marker, "cmd": f"{_vars}eval {_set} {_shard}/{_shards}", "done": _marker,
                                                           "needs": [DP_VERIFIED], "time": _time, "qos": [ROSE, KILLABLE],
                                                           "gpus": [gpu for gpu in MX_GPUS if _set != "math500" or gpu != "l40"]}      # 125 rows do not fit into the 44 GB of an L40
TASKS = {**{name: task for name, task in TASKS.items() if name.startswith("rq-dp-")},      # the training line first
         **{name: task for name, task in TASKS.items() if not name.startswith("rq-dp-")}}
# The closed-form statistics are short jobs that continue where they stopped; the evaluations are long. Short ones first.
TASKS = {**{name: task for name, task in TASKS.items() if name.startswith("rq-cf-")}, **{name: task for name, task in TASKS.items() if not name.startswith("rq-cf-")}}
# The untrained MX0 baseline on MATH-500 with the Phase 1 protocol (missing so far; AIME-120 is the run mx0-aime above).
RUNS["mx0-math"] = {"dir": "runs/dar/mx/gen/m1_mx0_math500", "env": "pq", "shards": 4, "gpus": MX_GPUS, "qos": [KILLABLE, ROSE],
                    "time": "5:00:00", "batch": {None: 125}, "needs": MX0, "group": ("mx0-math", 2), "cmd": pq('m1', 'c0', 'mxwa_mx0')}
# configs/dar/amendment_8.json: the two-by-two of the first position on M2 (base R_all + matched GPTQ). Short forward
# jobs next to the training: the four groups with the equal-cost control at position 1, and group A of R_DAR + GPTQ. The
# closed loop of B, C, D on the 32 development questions follows the KL job (group A = runs/dar/freegen/m2_zall).
FIRST4 = "runs/dar/first4"
for _tag, _passes in (("zall", ""), ("zdar", " --passes A")):
    TASKS[f"rq-first4-m2{_tag}"] = {"done": f"{FIRST4}/m2_{_tag}/DONE", "needs": ["configs/dar/amendment_8.json", f"runs/quantize/m2_prismquant_{_tag}.json"],
                                    "time": "1:00:00", "gpus": ["pro6000", "a6000", "6000ada", "l40"], "qos": [ROSE, KILLABLE],
                                    "cmd": f"scripts/dar_first_kl.py --model m2 --tag {_tag}{_passes} --out {FIRST4}/m2_{_tag}"}
for _group in ("B", "C", "D"):
    RUNS[f"first-m2{_group}"] = {"dir": f"{FIRST4}/gen/m2_zall_{_group}", "env": "pq", "shards": 2, "gpus": ["pro6000"], "qos": [KILLABLE, ROSE],
                                 "time": "8:00:00", "batch": {None: 8, "pro6000": 16}, "data": M2_FG, "needs": f"{FIRST4}/m2_zall/DONE",
                                 "group": ("first-m2", 2), "cmd": f"{pq('m2', 'zall', f'w4a4kv4_first{_group}')} --data {M2_FG}"}
# docs/2026-12-30, configs/one_bit/prereg.json: one coded sampling step on M1 C0. Check, 3 x 128 tuning runs, temperature
# lock (CPU, ob_steps), 768 runs on the construction and screening questions, report (CPU).
OB, OB_LOCK = "configs/one_bit/prereg.json", "configs/one_bit/lock_temperature.json"
TASKS = {"rq-ob-check": {"done": "runs/one_bit/check/PASSED", "needs": [OB], "time": "0:40:00", "gpus": MX_GPUS, "qos": [KILLABLE, ROSE], "cmd": "scripts/ob_generate.py --check --out runs/one_bit/check"}, **TASKS}
for _t in (60, 75, 85):
    RUNS[f"ob-t{_t}"] = {"dir": f"runs/one_bit/tune_t{_t}", "env": "pq", "shards": 2, "gpus": MX_GPUS, "qos": [KILLABLE, ROSE], "time": "3:00:00", "batch": {None: 64}, "data": "data/one_bit/m1_tune_x4.jsonl", "max_new": 16384,
                         "needs": "runs/one_bit/check/PASSED", "cmd": f"scripts/ob_generate.py --data data/one_bit/m1_tune_x4.jsonl --seed {_t} --temperature {_t / 100}"}
RUNS["ob-main"] = {"dir": "runs/one_bit/main", "env": "pq", "shards": 8, "gpus": MX_GPUS, "qos": [KILLABLE, ROSE], "time": "4:00:00", "batch": {None: 64, "pro6000": 96}, "data": "data/one_bit/m1_main_x4.jsonl", "max_new": 16384,
                   "needs": OB_LOCK, "cmd": f"scripts/ob_generate.py --data data/one_bit/m1_main_x4.jsonl --seed 2000 --lock {OB_LOCK}"}
# Priority of 2026-12-23: the M2 development runs first, then the runs that follow the RL export, then the rest.
DAR6_ORDER = ["darfg-m2zall", "darfg-m2zdar", "darfg-m2c0", "darfg-m2bf16", "darfg-m1zall", "mxe-dev", "mxe-aime", "daraime-m2zall", "daraime-m2zdar"]
RUNS = {**{key: RUNS[key] for key in DAR6_ORDER}, **{key: run for key, run in RUNS.items() if key not in DAR6_ORDER}}
TASK_DEFAULTS = {"env": "pq", "time": "1:30:00", "gpus": ["pro6000", "a6000", "6000ada", "l40", "a40"],
                 "qos": [KILLABLE, ROSE], "after": [], "needs": []}


def indices_of(run: dict) -> list[int]:
    if run.get("data"):      # a JSONL of problems, in file order
        return [json.loads(line)["idx"] for line in open(EXP / run["data"]) if line.strip()]
    if run.get("subset"):
        return sorted(json.loads((EXP / run["subset"]).read_text())["indices"])
    return list(range(500))   # M1: positions in the item list are the MATH-500 indices 0..499


def sh(*args: str) -> str:
    return subprocess.run(args, capture_output=True, text=True, cwd=EXP).stdout


def log(text: str) -> None:
    print(f"{time.strftime('%FT%TZ', time.gmtime())} {text}", flush=True)


def done_indices(run_dir: str) -> set[int]:
    done = set()
    for path in glob.glob(str(EXP / run_dir / "traces*.jsonl")):
        with open(path) as handle:
            for line in handle:
                if line.startswith('{"idx": '):
                    done.add(int(line[8:line.index(",")]))
    return done


def queue() -> list[dict]:
    rows = []
    for line in sh("squeue", "-h", "-u", sh("whoami").strip(), "-o", "%i|%j|%T|%q|%r|%V|%b").splitlines():
        job, name, state, qos, reason, submitted, gres = line.split("|")
        rows.append({"id": job, "name": name, "state": state, "qos": qos, "reason": reason, "submitted": submitted,
                     "gpu": gres.split(":")[1] if gres.count(":") >= 1 else ""})
    return rows


def free_gpus() -> dict[str, int]:
    free: dict[str, int] = {}
    for block in sh("scontrol", "show", "node").split("\n\n"):
        if "Gres=gpu:" not in block or any(flag in block for flag in ("DRAIN", "DOWN", "NOT_RESPONDING", "RESERVED", "MAINT")):
            continue
        model = block.split("Gres=gpu:")[1].split(":")[0]
        total = int(block.split("Gres=gpu:")[1].split(":")[1].split("(")[0].split()[0])
        used = int(block.split("gres/gpu=")[2].split(",")[0].split()[0]) if block.count("gres/gpu=") > 1 else 0
        free[model] = free.get(model, 0) + max(total - used, 0)
    return free


def submissions(name: str) -> int:
    path = EXP / "logs" / "commands.log"
    return sum(f" name={name} " in line for line in open(path)) if path.exists() else 0


def last_state(name: str) -> str:
    """State of the last job with this name; empty if that failure was looked at (logs/CLEARED_<name> holds its id)."""
    rows = [line.split() for line in sh("sacct", "-n", "-X", "--name", name, "-S", "now-7days", "-o", "JobID,State%20").splitlines()]
    rows = [row for row in rows if len(row) >= 2]
    if not rows:
        return ""
    cleared = EXP / "logs" / f"CLEARED_{name}"
    if cleared.exists() and cleared.read_text().strip() == rows[-1][0]:
        return ""
    return rows[-1][1]


def failure_note(name: str) -> str:
    """What is known about the last job of this name: state, elapsed time, peak host memory (sacct), the stage and
    memory its own resource log reached, and the end of its output. Written into the hold file, so a failed
    configuration is looked at once and not submitted again unchanged."""
    rows = [line.split("|") for line in sh("sacct", "-n", "-P", "--name", name, "-S", "now-7days",
                                           "-o", "JobID,State,Elapsed,MaxRSS,ReqMem").splitlines() if line.strip()]
    if not rows:
        return ""
    job = [row for row in rows if "." not in row[0]][-1][0]
    lines = [f"job {row[0]}: state {row[1]}, elapsed {row[2]}, peak host memory (MaxRSS) {row[3] or 'n/a'}, requested {row[4] or 'n/a'}"
             for row in rows if row[0].split(".")[0] == job]
    spec = TASKS.get(name, {})
    resource = (EXP / spec["done"]).with_suffix(".resources.json") if spec.get("done") else None
    if resource is not None and resource.exists():
        lines.append("resource log: " + " ".join(resource.read_text().split()))
    output = EXP / "logs" / f"{name}-{job}.out"
    if output.exists():
        tail = [line[-300:] for line in output.read_text(errors="replace").replace("\r", "\n").splitlines() if line.strip()][-6:]
        lines += ["end of the job output:"] + ["  " + line for line in tail]
    return "\n".join(lines) + "\n"


def may_submit(name: str) -> bool:
    """Not while a hold file exists, not after a hard failure, not past the submission cap."""
    hold = EXP / "logs" / f"HOLD_{name}"
    if hold.exists():
        return False
    reason = None
    if submissions(name) >= MAX_SUBMISSIONS:
        reason = f"submitted {MAX_SUBMISSIONS} times without finishing"
    elif last_state(name) in ("FAILED", "OUT_OF_MEMORY", "NODE_FAIL"):
        reason = f"last job ended {last_state(name)}"
    if reason:
        hold.write_text(f"{time.strftime('%FT%TZ', time.gmtime())} {reason}; to let the driver submit again, write the failed job's id to logs/CLEARED_<name> and delete this file\n"
                        + failure_note(name))
        log(f"{name}: {reason}; on hold (logs/HOLD_{name})")
        return False
    return True


def submit(name: str, gpus: list[str], qos_order: list[str], time_limit: str, env: str, command: str,
           jobs: list[dict], free: dict[str, int], batch: dict | None = None, mem: str | None = None, count: int = 1,
           script: str = "slurm/job.sh") -> bool:
    if not may_submit(name):
        return False
    for qos in qos_order:
        if sum(job["qos"] == qos for job in jobs) >= SUBMIT_LIMIT[qos]:
            continue
        waiting = {model: sum(job["state"] == "PENDING" and job["gpu"] == model for job in jobs) for model in gpus}
        gpu = next((model for model in gpus if free.get(model, 0) >= count), min(gpus, key=waiting.get))      # none free: the type fewest of our jobs wait for
        if batch is not None:
            command = f"{command} --batch-size {batch.get(gpu, batch[None])}"
        out = sh("sbatch", "--parsable", "--requeue", f"--gres=gpu:{gpu}:{count}", "--time", time_limit, "--qos", qos,
                 *(["--mem", mem] if mem else []), "--job-name", name, "--output", f"logs/{name}-%j.out", script, env, *command.split()).strip()
        if not out.isdigit():
            log(f"submit failed for {name}: {out!r}")
            return False
        commit = sh("git", "rev-parse", "--short", "HEAD").strip()
        stamp = time.strftime("%FT%TZ", time.gmtime())
        with open(EXP / "logs" / "commands.log", "a") as handle:
            handle.write(f"{stamp} job={out} name={name} gpu={gpu}{'' if count == 1 else f'x{count}'} qos={qos} commit={commit} cmd: {'' if script == 'slurm/job.sh' else script + ' '}{env} {command}\n")
        log(f"submitted {name} job {out} on {gpu} ({qos})")
        jobs.append({"id": out, "name": name, "state": "PENDING", "qos": qos, "reason": "", "submitted": "", "gpu": gpu})
        free[gpu] = free.get(gpu, 0) - count
        return True
    return False


ROSE_RUNNING = 2      # jobs the queue that is not preempted runs at once for one user


def qos_order(name: str) -> list[str]:
    if name in TASKS:
        return TASKS[name].get("qos", TASK_DEFAULTS.get("qos", []))
    for key, run in RUNS.items():
        if name.startswith(f"rq-{key}-"):
            return run["qos"]
    return []


def candidates(name: str) -> list[str]:
    if name in TASKS:
        return TASKS[name].get("gpus", TASK_DEFAULTS["gpus"])
    for key, run in RUNS.items():
        if name.startswith(f"rq-{key}-"):
            return run["gpus"]
    return []


def retarget(jobs: list[dict], free: dict[str, int]) -> None:
    """A job waiting long for a GPU type with no free card, while another type it can use has one,
    is cancelled; the cycle then submits it again on the free type."""
    now, reserved = time.time(), {}
    for job in list(jobs):
        if job["state"] != "PENDING" or job["reason"] not in ("Priority", "Resources"):
            continue
        try:
            waited = now - time.mktime(time.strptime(job["submitted"], "%Y-%m-%dT%H:%M:%S"))
        except ValueError:
            continue
        # 2026-12-18: a shard waited three days on the preemptible queue while the other queue stood idle, because it
        # had one GPU type to choose from and this function only changes the type. Move it when its run prefers the
        # queue that is not preempted and that queue has a free running slot.
        if (waited > RETARGET_AFTER and job["qos"] == KILLABLE and qos_order(job["name"])[:1] == [ROSE]
                and sum(other["qos"] == ROSE for other in jobs) < ROSE_RUNNING):
            sh("scancel", job["id"])
            jobs.remove(job)
            log(f"{job['name']} job {job['id']} waited {waited / 60:.0f} min on {KILLABLE}; cancelled to move to {ROSE}")
            continue
        others = [gpu for gpu in candidates(job["name"]) if gpu != job["gpu"] and free.get(gpu, 0) > 0]
        if TASKS.get(job["name"], {}).get("gpu_count", 1) > 1:      # a job of several GPUs keeps its place in the queue
            continue
        if waited > RETARGET_AFTER and free.get(job["gpu"], 0) <= 0 and others:
            sh("scancel", job["id"])
            jobs.remove(job)
            free[others[0]] -= 1      # one free card takes one job: the others keep their place in the queue
            reserved[job["name"]] = others[0]
            log(f"{job['name']} job {job['id']} waited {waited / 60:.0f} min for {job['gpu']}; cancelled to move to {others[0]}")
    for gpu in reserved.values():      # the cards are still free when the jobs are submitted again
        free[gpu] += 1


def run_complete(key: str) -> bool:
    run = RUNS[key]
    return set(indices_of(run)) <= done_indices(run["dir"])


def cycle() -> bool:
    jobs, free = queue(), free_gpus()
    retarget(jobs, free)
    names = {job["name"] for job in jobs}
    complete = {key: run_complete(key) for key in RUNS}
    all_done = True
    build_inputs(complete)
    summarize_measurements()
    dar6_reports()
    dp_steps(complete)
    vr_dev_gate()
    ob_steps()
    all_done &= tasks_pass(jobs, free, names, complete)     # measurements first: generation runs wait on them
    all_done &= runs_pass(jobs, free, names, complete, low=False)
    all_done &= tasks_pass(jobs, free, names, complete, after=True)
    all_done &= runs_pass(jobs, free, names, complete, low=True)
    all_done &= tasks_pass(jobs, free, names, complete, late=True)
    return all_done


def ob_steps() -> None:
    """The two CPU steps of the one-bit study, each once (about a minute); a failure is logged and held."""
    graded = lambda name: (EXP / f"runs/one_bit/{name}/graded_traces.jsonl.gz").exists()      # noqa: E731
    for step, done, ready in (("tune", OB_LOCK, all(graded(f"tune_t{t}") for t in (60, 75, 85))), ("screen", "runs/one_bit/report/screen.json", graded("main"))):
        hold = EXP / "logs" / f"HOLD_ob_{step}"
        if (EXP / done).exists() or hold.exists() or not ready:
            continue
        run = subprocess.run([PQ_PYTHON, "scripts/analysis/ob_report.py", step], capture_output=True, text=True, cwd=EXP, env={**os.environ, "OMP_NUM_THREADS": "2", "OPENBLAS_NUM_THREADS": "2"})
        log(f"one-bit {step}: exit {run.returncode} {(run.stdout + run.stderr).strip()[-300:]}")
        if run.returncode:
            hold.write_text(run.stderr[-2000:])


def build_inputs(complete: dict[str, bool]) -> None:
    """Round 2: once a model's pool traces are complete and graded, build its P1 sequences (CPU, seconds)."""
    for model, key in (("m1", "r2poolm1"), ("m2", "r2poolm2")):
        hold = EXP / "logs" / f"HOLD_r2inputs_{model}"
        if (EXP / f"data/round2/{model}_inputs.json").exists() or hold.exists() or not complete[key]:
            continue
        if not (EXP / RUNS[key]["dir"] / "graded_traces.jsonl.gz").exists():
            continue
        done = subprocess.run([PQ_PYTHON, "scripts/analysis/r2_inputs.py", "--model", model],
                              capture_output=True, text=True, cwd=EXP)
        log(f"r2 inputs {model}: {(done.stdout + done.stderr).strip()[-300:]}")
        if done.returncode:
            hold.write_text(done.stderr[-2000:])


def vr_dev_gate() -> None:
    """V rounding: when both development jobs are done, the checks of scripts/analysis/vr_devcheck.py run once (CPU,
    seconds). They write the release file of the held-out and answer-set jobs, or a failure record; a failure is
    not retried."""
    root = EXP / "runs/v_rounding"
    if (EXP / VR_DEV).exists() or (root / "report/dev_check_failed.json").exists():
        return
    if (root / "local/development/DONE").exists() and (root / "tf/development/DONE").exists():
        sh(PQ_PYTHON, "scripts/analysis/vr_devcheck.py")
        log("V rounding development check: " + ("passed, held-out jobs released" if (EXP / VR_DEV).exists() else "FAILED, nothing released"))


def summarize_measurements() -> None:
    """Round 2: a finished measurement is aggregated and turned into intervention files (CPU, seconds)."""
    for done in sorted(EXP.glob("runs/round2/measure/*/DONE")):
        directory = done.parent
        hold = EXP / "logs" / f"HOLD_r2summary_{directory.name}"
        if (directory / "summary.json").exists() or hold.exists():
            continue
        relative = str(directory.relative_to(EXP))
        steps = [[PQ_PYTHON, "scripts/analysis/r2_summarize.py", relative]]
        if directory.name.startswith("m1_"):
            steps.append([PQ_PYTHON, "scripts/analysis/r2_interventions.py", relative])
        for step in steps:
            result = subprocess.run(step, capture_output=True, text=True, cwd=EXP)
            log(f"{' '.join(step[1:])}: {(result.stdout + result.stderr).strip()[-300:]}")
            if result.returncode:
                hold.write_text(result.stderr[-2000:])
                (directory / "summary.json").unlink(missing_ok=True)
                break


def dar6_reports() -> None:
    """configs/dar/amendment_6.json: the CPU reports that carry its release rules (seconds). Each one is run again when one
    of its inputs is newer than its output; a failure is logged and holds that report only."""
    report = EXP / "runs/dar/report"
    jobs = [("zero_gptq_m1", [PQ_PYTHON, "scripts/analysis/dar_zero_gptq.py", "--model", "m1"], report / "zero_gptq_m1.json",
             [EXP / "runs/dar/wak/m1_zero_c0/DONE", EXP / "runs/dar/wak/m1_zero_zall/DONE"], 2),
            ("freegen_m2_dev32", [PQ_PYTHON, "scripts/analysis/dar_freegen_m2.py"], report / "freegen_m2_dev32.json",
             [EXP / f"runs/dar/freegen/m2_{tag}/graded_traces.jsonl.gz" for tag in ("c0", "zall", "zdar", "bf16")], 2),
            ("first_kl_m2", [PQ_PYTHON, "scripts/analysis/dar_first_kl_report.py", "--model", "m2"], report / "first_kl_m2.json",
             [EXP / "runs/dar/first4/m2_zall/DONE", EXP / "runs/dar/first4/m2_zdar/DONE"], 1)]
    for name, step, output, inputs, least in jobs:
        hold = EXP / "logs" / f"HOLD_report_{name}"
        present = [path for path in inputs if path.exists()]
        if hold.exists() or len(present) < least or (name in ("freegen_m2_dev32", "first_kl_m2") and not inputs[0].exists()):
            continue
        if output.exists() and output.stat().st_mtime >= max(path.stat().st_mtime for path in present):
            continue
        result = subprocess.run(step, capture_output=True, text=True, cwd=EXP)
        log(f"{' '.join(step[1:])}: {(result.stdout + result.stderr).strip()[-300:]}")
        if result.returncode:
            hold.write_text(result.stderr[-2000:])


def dp_steps(complete: dict[str, bool]) -> None:
    """The CPU steps of the data-parallel line, each one call of the kit's dp.sh (seconds to a few minutes): the selection
    at the halfway point and at the end, and for every formal set one grading when all its shards are done, then one
    comparison with the BF16 and MX0 runs of the same protocol. A failure is logged and holds that step only."""
    out = EXP / DP_OUT
    if (out / "FAULT").exists():
        return
    environment = {**os.environ, "KIT": str(EXP / "docs/2026-12-23c/kit"), "GPUS": "4", "GLOBAL_Q": str(DP_Q),
                   "PQ_PYTHON": PQ_PYTHON, "GRADER_PYTHON": GRADER_PYTHON}

    def step(name: str, *arguments: str) -> None:
        hold = EXP / "logs" / f"HOLD_dp_{name}"
        if hold.exists():
            return
        result = subprocess.run(["bash", "docs/2026-12-23c/kit/dp.sh", *arguments], capture_output=True, text=True, cwd=EXP, env=environment)
        log(f"dp.sh {' '.join(arguments)}: exit {result.returncode} {(result.stdout + result.stderr).strip()[-300:]}")
        if result.returncode:
            hold.write_text((result.stdout + result.stderr)[-3000:])

    dev = lambda key: (out / f"dev/q{key}/DP_DONE").exists()      # noqa: E731
    if not (out / "LOCKED.json").exists():
        if not (out / "GO_SECOND_HALF.json").exists():
            if (out / f"stage_{dp_label(512)}.DONE").exists() and all(dev(key) for key in ("mx0", 64, 256, 512)):
                step("select_half", "select")
        elif (out / f"stage_{dp_label(1024)}.DONE").exists() and all(dev(key) for key in (768, 1024)):
            step("select_end", "select")
    baseline = {"dev32": "mx0-dev", "aime120": "mx0-aime", "math500": "mx0-math"}
    for name, (count, shards, _time, _vars, bf16, mx0) in DP_SETS.items():
        final = out / "final" / name
        if not all((final / f"DP_DONE.{shard}of{shards}").exists() for shard in range(shards)):
            continue
        summary = final / "summary.json"
        if not summary.exists() or not json.loads(summary.read_text()).get("complete"):
            step(f"grade_{name}", "grade", name)
        elif not (final / "comparison.json").exists() and complete[baseline[name]] and (EXP / mx0 / "summary.json").exists() \
                and json.loads((EXP / mx0 / "summary.json").read_text()).get("complete"):
            step(f"compare_{name}", "compare", name, bf16, mx0)


def runs_pass(jobs: list[dict], free: dict[str, int], names: set[str], complete: dict[str, bool], low: bool) -> bool:
    all_done = True
    for key, run in RUNS.items():
        if bool(run.get("low")) != low:
            continue
        indices = indices_of(run)
        done = done_indices(run["dir"])
        shards = run["shards"]
        missing = sorted({position % shards for position, idx in enumerate(indices) if idx not in done})
        if missing:
            all_done = False
            if not all(complete[other] for other in run.get("after", [])):
                continue
            if run.get("needs") and not (EXP / run["needs"]).exists():
                continue
            for shard in missing:
                name = f"rq-{key}-{shard}of{shards}"
                if key.startswith("p1m2") and m3_waiting(jobs) \
                        and sum(job["name"].startswith("rq-p1m2") for job in jobs) >= M2_SLOTS and name not in names:
                    break
                if low and sum(any(job["name"].startswith(f"rq-{other}-") for other, spec in RUNS.items() if spec.get("low"))
                               for job in jobs) >= LOW_JOBS:
                    break
                if run.get("group") and name not in names and \
                        sum(job["name"].startswith(f"rq-{run['group'][0]}") for job in jobs) >= run["group"][1]:
                    break
                if name not in names:
                    submit(name, run["gpus"], run["qos"], run["time"], run["env"],
                           f"{run['cmd']} --out {run['dir']} --max-new-tokens {run.get('max_new', 32768)} --shard {shard}/{shards}",
                           jobs, free, run["batch"], run.get("mem"))
            continue
        if any(job["name"].startswith(f"rq-{key}-") for job in jobs):
            all_done = False        # a job of this run is still closing its files
            continue
        summary = EXP / run["dir"] / "summary.json"
        if not summary.exists() or not json.loads(summary.read_text()).get("complete"):
            log(f"{key}: all {len(indices)} traces present, grading")
            log(sh(GRADER_PYTHON, "scripts/finalize_run.py", run["dir"], "--expected", str(len(indices))).strip()[-400:])
    return all_done


def m3_waiting(jobs: list[dict]) -> bool:
    """An M3 run still has a shard with missing questions and no job in the queue: M2 keeps to its M2_SLOTS."""
    names = {job["name"] for job in jobs}
    for key, run in RUNS.items():
        if not key.startswith("p1m3"):
            continue
        indices, done = indices_of(run), done_indices(run["dir"])
        if any(f"rq-{key}-{shard}of{run['shards']}" not in names
               for shard in {position % run["shards"] for position, idx in enumerate(indices) if idx not in done}):
            return True
    return False


def tasks_pass(jobs: list[dict], free: dict[str, int], names: set[str], complete: dict[str, bool], late: bool = False,
               after: bool = False) -> bool:
    all_done = True
    for name, spec in TASKS.items():
        task = {**TASK_DEFAULTS, **spec}
        if bool(task.get("late")) != late:      # "late" tasks are submitted after the runs, into whatever is left
            continue
        if bool(task.get("after_runs")) != after:      # long analysis jobs: after the runs that are not "low"
            continue
        if late and (EXP / "slurm" / "HOLD_LATE").exists():      # the queue is needed for jobs that come first
            continue
        if late:      # at most two late jobs in the queue: with a run holding one of the two slots, the second one waits its turn
            if sum(bool(TASKS.get(job["name"], {}).get("late")) for job in jobs) >= ROSE_RUNNING:
                continue
        if (EXP / task["done"]).exists() or any((EXP / path).exists() for path in task.get("unless", [])):
            continue
        all_done = False
        if name in names or not all(complete[key] for key in task["after"]):
            continue
        if not all((EXP / path).exists() for path in task["needs"]):
            continue
        if any(job["name"].startswith(f"rq-{key}-") for key in task["after"] for job in jobs):
            continue
        command = task["cmd"]() if callable(task["cmd"]) else task["cmd"]
        submit(name, task["gpus"], task["qos"], task["time"], task["env"], command, jobs, free, mem=task.get("mem"), count=task.get("gpu_count", 1),
               script=task.get("script", "slurm/job.sh"))
    return all_done


if __name__ == "__main__":
    import sys
    if "--once" in sys.argv:      # one cycle
        try:
            if cycle():
                log("everything on the list is complete")
        except Exception as error:
            log(f"cycle error: {error!r}")
        sys.exit(0)
    log("driver started")
    while True:
        try:
            if cycle():
                log("everything on the list is complete; driver exits")
                break
        except Exception as error:   # a transient scheduler error must not end the driver
            log(f"cycle error: {error!r}")
        time.sleep(600)
