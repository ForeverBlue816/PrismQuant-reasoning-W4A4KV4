#!/usr/bin/env python3
"""Finite feeder of the mechanism study: rm_feed.py <list.json> [hours]

Entries {name, gpu, minutes, done, cmd} in order of priority. A job measures until its time budget is used and leaves
finished rows on disk; an entry is submitted again until its `done` file exists. Never two jobs of one name. An entry
whose job FAILED is held (logs/HOLD_<name>) and not submitted again before the file is removed. An optional `check` is
a CPU command that has to end with 0 before the entry is submitted (75: ask again later, other: held). Ends when every
entry is done or held, or after the given number of hours.

rm_feed.py <list.json> --once: one round, called by slurm/driver.py --once from the project's existing cron line, so that
submission goes on when the login session with the service has ended. A lock keeps the two apart; job ids are kept in
logs/rm_feed_state.json."""
import fcntl
import getpass
import json
import os
import subprocess
import sys
import time
from pathlib import Path

EXP = Path(__file__).resolve().parents[1]
os.chdir(EXP)
QOS, SLOTS = ("rose", "override-limits-but-killable"), 5
once = "--once" in sys.argv
end = time.time() + 3600 * float(sys.argv[2] if len(sys.argv) > 2 and not once else 12)
lock = open("logs/rm_feed.lock", "w")
try:
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
except BlockingIOError:
    sys.exit(0)                                                  # the other one is at work
state_file = Path("logs/rm_feed_state.json")
last, passed = json.loads(state_file.read_text()) if state_file.exists() else {}, {}


def out(cmd):
    return subprocess.run(cmd, capture_output=True, text=True, stdin=subprocess.DEVNULL).stdout


while time.time() < end:
    entries = json.load(open(sys.argv[1]))                     # read again every round: the list may be extended
    queue = [line.split() for line in out(["squeue", "-h", "-u", getpass.getuser(), "-o", "%j %q"]).splitlines()]
    names, load = {q[0] for q in queue}, {q: sum(x[1] == q for x in queue) for q in QOS}
    open_entries, asked = 0, set()
    for e in entries:
        hold = Path(f"logs/HOLD_{e['name']}")
        if Path(e["done"]).exists() or hold.exists():
            continue
        open_entries += 1
        if e["name"] in names:
            continue
        if e["name"] in last:
            state = out(["sacct", "-X", "-n", "-j", last[e["name"]], "-o", "State"]).strip()
            if state.startswith(("PENDING", "RUNNING", "COMPLETING")) or not state:
                continue
            if state.startswith(("FAILED", "OUT_OF_ME", "NODE_FAIL")):
                hold.write_text(f"{last[e['name']]} {state}\n")
                print(time.strftime("%T"), "held", e["name"], state, flush=True)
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
        q = next((q for q in QOS if load[q] < min(SLOTS, e.get("slots", SLOTS))), None)      # `slots`: leaves room for others
        if q is None:
            continue
        text = out(["bash", "slurm/submit.sh", e["name"], e["gpu"], f"0:{e['minutes']:02d}:00", q, "pq", *e["cmd"].split()])
        if "job=" in text:
            last[e["name"]] = text.split("job=")[1].split()[0]
            load[q] += 1
            print(time.strftime("%T"), "submitted", e["name"], last[e["name"]], q, flush=True)
        else:
            load[q] = SLOTS
    if not open_entries:
        print("all done or held", flush=True)
        Path("logs/rm_feed_finished").touch()                    # driver.py stops calling until the list changes
        break
    tmp = state_file.with_suffix(".tmp")
    tmp.write_text(json.dumps(last))
    os.replace(tmp, state_file)
    if once:
        break
    time.sleep(30)
