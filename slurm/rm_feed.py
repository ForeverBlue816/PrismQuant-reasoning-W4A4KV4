#!/usr/bin/env python3
"""Finite feeder of the mechanism study: rm_feed.py <list.json> [hours]

Entries {name, gpu, minutes, done, cmd} in order of priority. A job measures until its time budget is used and leaves
finished rows on disk; an entry is submitted again until its `done` file exists. Never two jobs of one name. An entry
whose job FAILED is held (logs/HOLD_<name>) and not submitted again before the file is removed; exit code 86 (job.sh: no
usable GPU on the node) is submitted again on other nodes. After three failures in a row within two minutes nothing is
submitted before logs/rm_feed_STOP is removed. `long` changes minutes and arguments of an entry on rose (not preempted),
`small` lists other GPU models for the preemptible QoS, the first with a free card and `mem` GB of free host memory is
taken. `qos` lists the only QoS an entry may use. An optional `check` is
a CPU command that has to end with 0 before the entry is submitted (75: ask again later, other: held). Ends when every
entry is done or held, or after the given number of hours.

rm_feed.py <list.json> --once: one round, called by slurm/driver.py --once from the project's existing cron line, so that
submission goes on when the login session with the service has ended. A lock keeps the two apart; job ids are kept in
logs/rm_feed_state.json."""
import fcntl
import getpass
import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path

EXP = Path(__file__).resolve().parents[1]
os.chdir(EXP)
QOS = {"rose": 3, "override-limits-but-killable": 5}               # submitted at most; rose runs two at a time
once = "--once" in sys.argv
end = time.time() + 3600 * float(sys.argv[2] if len(sys.argv) > 2 and not once else 12)
lock = open("logs/rm_feed.lock", "w")
try:
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
except BlockingIOError:
    sys.exit(0)                                                  # the other one is at work
state_file = Path("logs/rm_feed_state.json")
last, passed = json.loads(state_file.read_text()) if state_file.exists() else {}, {}
quick = last.pop("_quick", 0)                                    # failures within two minutes, one after the other


def out(cmd):
    return subprocess.run(cmd, capture_output=True, text=True, stdin=subprocess.DEVNULL).stdout


def free_cards():
    """[GPU model, unused cards, unused memory in GB] of every node that takes jobs."""
    free, bad = [], Path("logs/bad_nodes").read_text().split() if Path("logs/bad_nodes").exists() else []
    for line in out(["scontrol", "show", "node", "-o"]).splitlines():
        node = dict(x.split("=", 1) for x in line.split() if "=" in x)
        if node["NodeName"] in bad or any(x in node["State"] for x in ("DOWN", "DRAIN", "REBOOT", "NOT_RESP", "MAINT", "RESERVED")):
            continue
        total, used = (dict(re.findall(r"gres/gpu:([^=,]+)=(\d+)", node.get(k, ""))) for k in ("CfgTRES", "AllocTRES"))
        for model, n in total.items():
            free.append([model, int(n) - int(used.get(model, 0)), (int(node["RealMemory"]) - int(node["AllocMem"])) / 1024])
    return free


while time.time() < end:
    entries = json.load(open(sys.argv[1]))                     # read again every round: the list may be extended
    queue = [line.split() for line in out(["squeue", "-h", "-u", getpass.getuser(), "-o", "%j %q %T"]).splitlines()]
    names, load = {q[0] for q in queue}, {q: sum(x[1] == q for x in queue) for q in QOS}
    open_entries, asked, free = 0, set(), None
    waiting = sum(x[2] == "PENDING" and x[1] != "rose" for x in queue)
    for e in entries:
        hold = Path(f"logs/HOLD_{e['name']}")
        if Path(e["done"]).exists() or hold.exists():
            continue
        open_entries += 1
        if e["name"] in names:
            continue
        if e["name"] in last:
            state = out(["sacct", "-X", "-n", "-P", "-j", last[e["name"]], "-o", "State,ExitCode,ElapsedRaw"]).strip()
            if state.startswith(("PENDING", "RUNNING", "COMPLETING")) or not state:
                continue
            if state.startswith("NODE_FAIL") or "|86:" in state:     # the node, not the job: submitted again elsewhere
                print(time.strftime("%T"), "bad node", e["name"], state, flush=True)
            elif state.startswith(("FAILED", "OUT_OF_ME")):
                quick = quick + 1 if int(state.split("|")[2]) < 120 else 0
                hold.write_text(f"{last[e['name']]} {state}\n")
                print(time.strftime("%T"), "held", e["name"], state, flush=True)
                if quick >= 3:
                    Path("logs/rm_feed_STOP").write_text(f"{e['name']} {state}: three jobs in a row failed within two minutes\n")
                continue
            if state.startswith("COMPLETED"):
                quick = 0
        if Path("logs/rm_feed_STOP").exists():
            continue
        if e.get("check") and not passed.get(e["check"]):
            if e["check"] in asked:
                continue
            asked.add(e["check"])
            r = subprocess.run([sys.executable, *e["check"].split()], capture_output=True, text=True, stdin=subprocess.DEVNULL)
            if r.returncode not in (0, 75):
                hold.write_text(f"{e['check']}: {r.returncode} {r.stdout[-300:]} {r.stderr[-300:]}\n")
                print(time.strftime("%T"), "held", e["name"], r.stdout.strip(), flush=True)
            if r.returncode:
                continue
            passed[e["check"]] = True
            print(time.strftime("%T"), "check passed", r.stdout.strip(), flush=True)
        room = [q for q in QOS if q in e.get("qos", QOS) and load[q] < min(QOS[q], e.get("slots", QOS[q]))]               # `slots`: leaves room for others
        v, node, low = {}, None, "override-limits-but-killable"
        if "small" in e and low in room:                         # a card that is free now comes before waiting on rose
            free = free_cards() if free is None else free
            v, node = next(((w, n) for w in e["small"] for n in free if n[0] == w["gpu"] and n[1] > 0 and n[2] >= w["mem"]), ({}, None))
        if node:
            q = low
            node[1], node[2] = node[1] - 1, node[2] - v["mem"]
        elif not room:
            continue
        else:
            q = room[0]
            if q == "rose":
                v = e.get("long", {})
            elif waiting >= 2:                                   # two wait for a large card, the other places are for free ones
                continue
            else:
                waiting += 1
        cmd = e["cmd"].split()
        for flag, x in v.get("args", {}).items():
            cmd[cmd.index(flag) + 1] = str(x)
        text = out(["bash", "slurm/submit.sh", e["name"], v.get("gpu", e["gpu"]), str(v.get("minutes", e["minutes"])), q, "pq", *cmd])
        if "job=" in text:
            last[e["name"]] = text.split("job=")[1].split()[0]
            load[q] += 1
            print(time.strftime("%T"), "submitted", e["name"], last[e["name"]], q, flush=True)
        else:
            load[q] = QOS[q]
    if not open_entries:
        print("all done or held", flush=True)
        Path("logs/rm_feed_finished").touch()                    # driver.py stops calling until the list changes
        break
    tmp = state_file.with_suffix(".tmp")
    tmp.write_text(json.dumps({**last, "_quick": quick}))
    os.replace(tmp, state_file)
    if once:
        break
    time.sleep(30)
