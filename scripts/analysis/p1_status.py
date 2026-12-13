#!/usr/bin/env python3
"""Phase 1 status: for every run, its job ids and their states, the number of distinct questions with a trace, whether
the run is graded, correct questions (graded runs only), and GPU time (elapsed time of all its jobs, one GPU each).
Writes runs/phase1/status.md and status.json."""
from __future__ import annotations

import glob
import gzip
import json
import subprocess
import sys
import time
from pathlib import Path

EXP = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(EXP / "slurm"))
sys.path.insert(0, str(EXP / "scripts/analysis"))
import driver  # noqa: E402
import p1_report as report  # noqa: E402

LIVE = ("RUNNING", "PENDING")


def logged_jobs() -> tuple[dict[str, list[str]], dict[str, list[str]]]:
    """Job ids from the command log, by job name and by the output directory of the command (--out)."""
    names: dict[str, list[str]] = {}
    outputs: dict[str, list[str]] = {}
    for line in open(EXP / "logs/commands.log"):
        head, _, command = line.partition(" cmd:")
        fields = dict(part.split("=", 1) for part in head.split()[1:] if "=" in part)
        if "job" not in fields or "name" not in fields:
            continue
        names.setdefault(fields["name"], []).append(fields["job"])
        words = command.split()
        if "--out" in words[:-1]:
            outputs.setdefault(words[words.index("--out") + 1], []).append(fields["job"])
    return names, outputs


def accounting(ids: list[str]) -> dict[str, dict]:
    out = {}
    for start in range(0, len(ids), 200):
        text = subprocess.run(["sacct", "-n", "-X", "-P", "-D", "-j", ",".join(ids[start:start + 200]), "-o", "JobID,State,ElapsedRaw"],
                              capture_output=True, text=True).stdout
        for line in text.splitlines():      # -D: a requeued job has one line per attempt; the last line is its current state
            job, state, seconds = line.split("|")[:3]
            out[job] = {"state": state.split()[0], "seconds": out.get(job, {}).get("seconds", 0) + int(seconds or 0)}
    return out


def written(directory: str) -> int:
    seen = set()
    for file in glob.glob(str(EXP / directory / "traces*.jsonl")):
        for line in open(file):
            if line.strip():
                seen.add(json.loads(line)["idx"])
    return len(seen)


def main() -> None:
    names, outputs = logged_jobs()
    account = accounting(sorted({job for ids in names.values() for job in ids}))
    rows, lines = [], [f"Status at {time.strftime('%F %H:%M', time.gmtime())} UTC. GPU time is the elapsed time of all jobs of the run, one GPU per job, "
                        "including jobs that were preempted or failed.", "",
                        "| model | benchmark | questions | method | completed (distinct questions) | graded | correct | jobs: finished / other | "
                        "running or queued job ids | GPU-hours |", "|---|---|---|---|---|---|---|---|---|---|"]
    seen = set()
    for model, benchmark, subset, directories, expected in report.SECTIONS:
        if model == "m2" and subset == "all 500":
            continue      # reported through its two parts
        for method, label in report.METHODS.items():
            for directory in directories:
                path = directory.format(m=method)
                if path in seen:
                    continue
                seen.add(path)
                ids = outputs.get(path, [])
                states = [account.get(job, {"state": "unknown", "seconds": 0}) for job in ids]
                live = [f"{job} ({account[job]['state'].lower()})" for job in ids if account.get(job, {}).get("state") in LIVE]
                count = written(path)
                summary = EXP / path / "summary.json"
                graded = summary.exists() and json.loads(summary.read_text()).get("complete")
                correct = None
                if graded:
                    correct = sum(bool(json.loads(line)["correct"]) for line in gzip.open(EXP / path / "graded_traces.jsonl.gz", "rt"))
                hours = sum(state["seconds"] for state in states) / 3600
                row = {"model": model, "benchmark": benchmark, "subset": subset, "method": method, "directory": path, "expected": expected,
                       "completed": count, "graded": bool(graded), "correct": correct, "job_ids": ids,
                       "completed_jobs": sum(state["state"] == "COMPLETED" for state in states), "live": live, "gpu_hours": hours}
                rows.append(row)
                if not count and not ids:
                    status = "not run" if method != "flatquant" else "not run (FlatQuant is kept at its existing results)"
                    lines.append(f"| {report.MODELS[model]} | {benchmark} | {subset} | {label} | {status} | | | | | |")
                    continue
                other = len(ids) - row["completed_jobs"] - len(live)
                known = [job for job in ids if job in account]
                jobs = f"{row['completed_jobs']} / {other}" if known else "not in the job log"
                lines.append(f"| {report.MODELS[model]} | {benchmark} | {subset} | {label} | {count} of {expected} | {'yes' if graded else 'no'} | "
                             f"{correct if graded else ''} | {jobs} | {', '.join(live) or '-'} | {f'{hours:.1f}' if known else 'not recorded'} |")
    lines += ["", "| task | state | job ids (state, elapsed) |", "|---|---|---|"]
    tasks = {}
    for name in ("rq-quant-m3c0", "rq-verify-m3c0", "rq-r4pair"):
        done = (EXP / driver.TASKS[name]["done"]).exists()
        hold = (EXP / "logs" / f"HOLD_{name}").exists()
        ids = names.get(name, [])
        detail = ", ".join(f"{job} ({account.get(job, {}).get('state', 'unknown').lower()}, {account.get(job, {}).get('seconds', 0) / 60:.0f} min)" for job in ids)
        tasks[name] = {"done": done, "hold": hold, "job_ids": ids}
        lines.append(f"| {name} | {'done' if done else 'on hold after a failure' if hold else 'not finished'} | {detail or '-'} |")
    out = EXP / "runs/phase1"
    (out / "status.md").write_text("\n".join(lines) + "\n")
    (out / "status.json").write_text(json.dumps({"runs": rows, "tasks": tasks}, indent=1))
    print("\n".join(lines))


if __name__ == "__main__":
    main()
