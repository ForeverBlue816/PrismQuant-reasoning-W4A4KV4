#!/usr/bin/env python3
"""Keeps the queue moving without a person at the keyboard.

Every cycle: for each evaluation run, find the shards with unfinished problems and no job in
the queue, and submit them; when a run is complete, grade it (finalize_run.py) and submit its
E2(b) job. State is read from the trace files and from squeue, so the driver can be stopped
and restarted at any time. Job names are rq-<run>-<shard>of<shards> and rq-e2b-<run>.

    python3 slurm/driver.py --once      # one cycle
    python3 slurm/driver.py             # loop, one cycle every 10 minutes
"""
from __future__ import annotations

import glob
import json
import subprocess
import time
from pathlib import Path

EXP = Path(__file__).resolve().parent.parent
GRADER_PYTHON = "/projects/river/envs/fq-reason/bin/python"
FQ_M1 = "/projects/nar/nar-validation/reasoning-w4a4kv4/models/flatquant/m1_w4a4kv4/DeepSeek-R1-Distill-Qwen-1.5B/w4a4/calib"
KILLABLE, ROSE = "override-limits-but-killable", "rose"
SUBMIT_LIMIT = {KILLABLE: 5, ROSE: 5}
PQ_GPUS = ["pro6000", "a6000", "6000ada", "l40", "a40", "rtx5090"]
FQ_GPUS = ["a40", "l40", "a6000", "6000ada"]          # the FlatQuant env has no Blackwell build
PQ_BATCH = {"rtx5090": 64}                            # 32 GB card; 125 elsewhere

RUNS = {
    "m1fq": {"dir": "runs/e1/m1_flatquant", "env": "fq", "shards": 4, "gpus": FQ_GPUS, "qos": [ROSE, KILLABLE],
             "time": "8:00:00", "batch": {None: 27},
             "cmd": f"scripts/gen_eval.py --backend flatquant --model m1 --checkpoint {FQ_M1}"},
    "m1c0": {"dir": "runs/e1/m1_prismquant_c0", "env": "pq", "shards": 1, "gpus": PQ_GPUS, "qos": [KILLABLE, ROSE],
             "time": "1:00:00", "batch": {None: 8},
             "cmd": "scripts/gen_eval.py --backend prismquant --model m1 --checkpoint c0", "e2b": "c0"},
    "m1c1": {"dir": "runs/e3/m1_prismquant_c1", "env": "pq", "shards": 4, "gpus": PQ_GPUS, "qos": [KILLABLE, ROSE],
             "time": "1:30:00", "batch": {None: 125, **PQ_BATCH},
             "cmd": "scripts/gen_eval.py --backend prismquant --model m1 --checkpoint c1", "e2b": "c1"},
    "m1c2": {"dir": "runs/e3/m1_prismquant_c2", "env": "pq", "shards": 4, "gpus": PQ_GPUS, "qos": [KILLABLE, ROSE],
             "time": "1:30:00", "batch": {None: 125, **PQ_BATCH},
             "cmd": "scripts/gen_eval.py --backend prismquant --model m1 --checkpoint c2", "e2b": "c2"},
}
ALL_500 = list(range(500))   # M1: positions in the item list are the MATH-500 indices 0..499
ABLATION_SUBSET = "configs/m1_ablation_subset_seed0_100.json"
M1_CORE = ["m1fq", "m1c0", "m1c1", "m1c2"]
MAX_SUBMISSIONS = 20         # per job name; a job that keeps failing is left for a person to look at
# Time limits are short on purpose: on a full cluster only short jobs are backfilled quickly. A job that
# runs out of time keeps its finished traces and the driver submits the shard again.

# One-factor ablations of PrismQuant C0 on a fixed 100-problem subset; they start when M1 is complete.
PREP = {
    "rq-quant-m1rtn": {"done": "runs/quantize/m1_prismquant_rtn.json", "after": M1_CORE, "time": "1:30:00",
                       "cmd": "scripts/pq_pipeline.py --model m1 --tag rtn --weights rtn "
                              "--record runs/quantize/m1_prismquant_rtn.json"},
    "rq-quant-m1had": {"done": "runs/quantize/m1_prismquant_had.json", "after": M1_CORE, "time": "1:30:00",
                       "cmd": "scripts/pq_pipeline.py --model m1 --tag had --rotation hadamard "
                              "--record runs/quantize/m1_prismquant_had.json"},
}


def ablation(checkpoint: str, config: str, needs: str | None = None) -> dict:
    return {"env": "pq", "shards": 2, "gpus": PQ_GPUS, "qos": [KILLABLE, ROSE], "time": "1:30:00",
            "batch": {None: 50}, "subset": ABLATION_SUBSET, "after": M1_CORE, "needs": needs,
            "cmd": f"scripts/gen_eval.py --backend prismquant --model m1 --checkpoint {checkpoint} "
                   f"--quant-config {config} --subset-file {ABLATION_SUBSET}"}


RUNS.update({
    "m1abkv": {"dir": "runs/ablation/m1_kv_per_token", **ablation("c0", "w4a4kv4_kvtoken")},
    "m1abact": {"dir": "runs/ablation/m1_act_per_token", **ablation("c0", "w4a4kv4_acttoken")},
    "m1abrtn": {"dir": "runs/ablation/m1_rtn_weights", **ablation("rtn", "w4a4kv4", PREP["rq-quant-m1rtn"]["done"])},
    "m1abhad": {"dir": "runs/ablation/m1_hadamard", **ablation("had", "w4a4kv4", PREP["rq-quant-m1had"]["done"])},
})


def indices_of(run: dict) -> list[int]:
    if run.get("subset"):
        return sorted(json.loads((EXP / run["subset"]).read_text())["indices"])
    return ALL_500


def submissions(name: str) -> int:
    path = EXP / "logs" / "commands.log"
    return sum(f" name={name} " in line for line in open(path)) if path.exists() else 0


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
    for line in sh("squeue", "-h", "-u", sh("whoami").strip(), "-o", "%i|%j|%T|%q|%r|%V").splitlines():
        job, name, state, qos, reason, submitted = line.split("|")
        rows.append({"id": job, "name": name, "state": state, "qos": qos, "reason": reason, "submitted": submitted})
    return rows


def free_gpus() -> dict[str, int]:
    free: dict[str, int] = {}
    blocks = sh("scontrol", "show", "node").split("\n\n")
    for block in blocks:
        if "Gres=gpu:" not in block or any(flag in block for flag in ("DRAIN", "DOWN", "NOT_RESPONDING")):
            continue
        model = block.split("Gres=gpu:")[1].split(":")[0]
        total = int(block.split("Gres=gpu:")[1].split(":")[1].split("(")[0].split()[0])
        used = int(block.split("gres/gpu=")[2].split(",")[0].split()[0]) if block.count("gres/gpu=") > 1 else 0
        free[model] = free.get(model, 0) + max(total - used, 0)
    return free


def submit(name: str, gpus: list[str], qos_order: list[str], time_limit: str, env: str, command: str,
           jobs: list[dict], free: dict[str, int], batch: dict | None = None) -> bool:
    for qos in qos_order:
        if sum(job["qos"] == qos for job in jobs) >= SUBMIT_LIMIT[qos]:
            continue
        gpu = next((model for model in gpus if free.get(model, 0) > 0), gpus[0])
        if batch is not None:
            command = f"{command} --batch-size {batch.get(gpu, batch[None])}"
        out = sh("sbatch", "--parsable", "--requeue", f"--gres=gpu:{gpu}:1", "--time", time_limit, "--qos", qos,
                 "--job-name", name, "--output", f"logs/{name}-%j.out", "slurm/job.sh", env, *command.split()).strip()
        if not out.isdigit():
            log(f"submit failed for {name}: {out!r}")
            return False
        commit = sh("git", "rev-parse", "--short", "HEAD").strip()
        stamp = time.strftime("%FT%TZ", time.gmtime())
        with open(EXP / "logs" / "commands.log", "a") as handle:
            handle.write(f"{stamp} job={out} name={name} gpu={gpu} qos={qos} commit={commit} cmd: {env} {command}\n")
        log(f"submitted {name} job {out} on {gpu} ({qos})")
        jobs.append({"id": out, "name": name, "state": "PENDING", "qos": qos, "reason": "", "submitted": ""})
        free[gpu] = free.get(gpu, 0) - 1
        return True
    return False


def run_complete(key: str) -> bool:
    run = RUNS[key]
    return set(indices_of(run)) <= done_indices(run["dir"])


def cycle() -> bool:
    jobs, free = queue(), free_gpus()
    names = {job["name"] for job in jobs}
    complete = {key: run_complete(key) for key in RUNS}
    all_done = True
    for name, prep in PREP.items():
        if (EXP / prep["done"]).exists():
            continue
        all_done = False
        if all(complete[key] for key in prep["after"]) and name not in names:
            if submissions(name) >= MAX_SUBMISSIONS:
                log(f"{name}: submitted {MAX_SUBMISSIONS} times without finishing; not submitting again")
            else:
                submit(name, PQ_GPUS, [KILLABLE, ROSE], prep["time"], "pq", prep["cmd"], jobs, free)
    for key, run in RUNS.items():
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
                if name in names:
                    continue
                if submissions(name) >= MAX_SUBMISSIONS:
                    log(f"{name}: submitted {MAX_SUBMISSIONS} times without finishing; not submitting again")
                    continue
                submit(name, run["gpus"], run["qos"], run["time"], run["env"],
                       f"{run['cmd']} --out {run['dir']} --max-new-tokens 32768 --shard {shard}/{shards}",
                       jobs, free, run["batch"])
            continue
        if any(job["name"].startswith(f"rq-{key}-") for job in jobs):
            all_done = False        # a job of this run is still closing its files
            continue
        summary = EXP / run["dir"] / "summary.json"
        if not summary.exists() or not json.loads(summary.read_text()).get("complete"):
            log(f"{key}: all {len(indices)} traces present, grading")
            log(sh(GRADER_PYTHON, "scripts/finalize_run.py", run["dir"], "--expected", str(len(indices))).strip()[-400:])
        tag = run.get("e2b")
        if tag:
            out_dir = f"runs/e2/m1_{tag}_b"
            if not (EXP / out_dir / "summary_b_own_traces.json").exists():
                all_done = False
                name = f"rq-e2b-m1{tag}"
                if name not in names and submissions(name) < MAX_SUBMISSIONS:
                    traces = ",".join(sorted(str(Path(p).relative_to(EXP)) for p in
                                             glob.glob(str(EXP / run["dir"] / "traces*.jsonl"))))
                    submit(name, ["pro6000", "a6000", "6000ada", "l40", "a40"], [KILLABLE, ROSE], "1:30:00", "pq",
                           f"scripts/e2_kl.py --model m1 --checkpoint {tag} --traces b_own_traces={traces} --out {out_dir}",
                           jobs, free)
    return all_done


if __name__ == "__main__":
    import sys
    if "--once" in sys.argv:      # one cycle
        try:
            if cycle():
                log("everything on the M1 list is complete")
        except Exception as error:
            log(f"cycle error: {error!r}")
        sys.exit(0)
    log("driver started")
    while True:
        try:
            if cycle():
                log("everything on the M1 list is complete; driver exits")
                break
        except Exception as error:   # a transient scheduler error must not end the driver
            log(f"cycle error: {error!r}")
        time.sleep(600)
