#!/usr/bin/env python3
"""Keeps the M1 queue moving without a person at the keyboard.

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
             "time": "4:30:00", "batch": {None: 8},
             "cmd": "scripts/gen_eval.py --backend prismquant --model m1 --checkpoint c0", "e2b": "c0"},
    "m1c1": {"dir": "runs/e3/m1_prismquant_c1", "env": "pq", "shards": 4, "gpus": PQ_GPUS, "qos": [KILLABLE, ROSE],
             "time": "6:00:00", "batch": {None: 125, **PQ_BATCH},
             "cmd": "scripts/gen_eval.py --backend prismquant --model m1 --checkpoint c1", "e2b": "c1"},
    "m1c2": {"dir": "runs/e3/m1_prismquant_c2", "env": "pq", "shards": 4, "gpus": PQ_GPUS, "qos": [KILLABLE, ROSE],
             "time": "6:00:00", "batch": {None: 125, **PQ_BATCH},
             "cmd": "scripts/gen_eval.py --backend prismquant --model m1 --checkpoint c2", "e2b": "c2"},
}
EXPECTED = 500   # M1: positions in the item list are the MATH-500 indices 0..499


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


def cycle() -> bool:
    jobs, free = queue(), free_gpus()
    names = {job["name"] for job in jobs}
    all_done = True
    for key, run in RUNS.items():
        done = done_indices(run["dir"])
        shards = run["shards"]
        missing = [s for s in range(shards) if any(i % shards == s and i not in done for i in range(EXPECTED))]
        if missing:
            all_done = False
            for shard in missing:
                name = f"rq-{key}-{shard}of{shards}"
                if name not in names:
                    submit(name, run["gpus"], run["qos"], run["time"], run["env"],
                           f"{run['cmd']} --out {run['dir']} --max-new-tokens 32768 --shard {shard}/{shards}",
                           jobs, free, run["batch"])
            continue
        if any(job["name"].startswith(f"rq-{key}-") for job in jobs):
            all_done = False        # a job of this run is still closing its files
            continue
        summary = EXP / run["dir"] / "summary.json"
        if not summary.exists() or not json.loads(summary.read_text()).get("complete"):
            log(f"{key}: all {EXPECTED} traces present, grading")
            log(sh(GRADER_PYTHON, "scripts/finalize_run.py", run["dir"], "--expected", str(EXPECTED)).strip()[-400:])
        tag = run.get("e2b")
        if tag:
            out_dir = f"runs/e2/m1_{tag}_b"
            if not (EXP / out_dir / "summary_b_own_traces.json").exists():
                all_done = False
                name = f"rq-e2b-m1{tag}"
                if name not in names:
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
