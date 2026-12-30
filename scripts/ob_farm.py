#!/usr/bin/env python3
"""Workers of the one-bit study (docs/2026-12-30, configs/one_bit/prereg.json): every allocation takes the most urgent open unit,
so the stages follow each other without a new wait in the queue. Decoding is limited by the CPU launching kernels, but
the KV cache fills the card: one worker with a large batch on 48 GB, two on 96 GB.  ob_farm.py          the job: starts the workers
                       ob_farm.py --worker one worker
Units: open RL evaluation shards (their own unchanged command, before this worker loads a model) -> check -> tuning runs -> main runs
at the locked temperature (at 0.60 while the lock is not there yet) -> the paired runs if the gate passed. A unit is
claimed by a file that is touched every 30 s; a claim older than 10 minutes is dead. Finished rows are never repeated."""
import glob, json, os, subprocess, sys, threading, time
from pathlib import Path
HERE = Path(__file__).resolve().parent; EXP = HERE.parent; sys.path[:0] = [str(HERE), str(EXP / "docs/2026-12-30/kit")]
ROOT = EXP / "runs/one_bit"; CLAIMS = ROOT / "claims"; LOCK = EXP / "configs/one_bit/lock_temperature.json"; ARMS = EXP / "configs/one_bit/lock_arms.json"
PY, GRADER = "/projects/nar/nar-validation/venv/bin/python", "/projects/river/envs/fq-reason/bin/python"
FINAL = "runs/dar/mx_scale/dp_m1_g4_q16_01/final"
RL = [(f"rq-dp-eval-{s}-{i}of{n}", f"{FINAL}/{s}/DP_DONE.{i}of{n}", [*v, "eval", s, f"{i}/{n}"]) for s, n, v in (("dev32", 1, []), ("aime120", 4, []), ("math500", 4, ["EVAL_BATCH=48"])) for i in range(n)]
DEAD, MAXNEW = 600, 16384


def say(text): print(f"[farm {os.getpid()} {time.strftime('%H:%M:%S', time.gmtime())}] {text}", flush=True)


class Claim:
    def __init__(self, name):
        self.path, self.ok = CLAIMS / name.replace("/", "_"), False
        CLAIMS.mkdir(parents=True, exist_ok=True)
        try:
            if time.time() - self.path.stat().st_mtime > DEAD: self.path.rename(self.path.with_suffix(f".dead{os.getpid()}")); self.path.with_suffix(f".dead{os.getpid()}").unlink()
        except OSError: pass
        try:
            with open(self.path, "x") as h: h.write(json.dumps({"job": os.environ.get("SLURM_JOB_ID"), "pid": os.getpid(), "host_time": time.time()}))
            self.ok = True
        except FileExistsError: return
        self.stop = threading.Event(); threading.Thread(target=self._beat, daemon=True).start()
    def _beat(self):
        while not self.stop.wait(30):
            try: os.utime(self.path)
            except OSError: pass
    def release(self):
        self.stop.set()
        try: self.path.unlink()
        except OSError: pass


def rows_of(run):
    rows = [json.loads(l) for l in open(EXP / run["data"]) if l.strip()]
    return [r for r in rows if r["sample"] in run.get("samples", (0, 1, 2, 3))]


def done_of(run):
    out = set()
    for p in glob.glob(str(EXP / run["dir"] / "traces*.jsonl")):
        for l in open(p):
            if l.startswith('{"idx": ') and l.endswith("\n"): out.add(int(l[8:l.index(",")]))
    return out


def tune_runs(): return [{"dir": f"runs/one_bit/tune_t{t}", "data": "data/one_bit/m1_tune_x4.jsonl", "T": t / 100, "seed": t, "units": 3} for t in (60, 75, 85)]
def main_run(T): return {"dir": f"runs/one_bit/main_t{round(100 * T)}", "data": "data/one_bit/m1_main_x4.jsonl", "T": T, "seed": 2000, "units": 16}
def pair_runs():
    a = json.loads(ARMS.read_text())
    return [{"dir": f"runs/one_bit/pair_{x['name']}", "data": "data/one_bit/m1_fresh_x4.jsonl", "samples": (0,), "T": x["T"], "seed": x["seed"], "units": 6, "arm": x.get("arm")} for x in a["runs"]]


def complete(run):
    s = EXP / run["dir"] / "summary.json"
    return s.exists() and json.loads(s.read_text()).get("complete")


def cpu(*args):
    r = subprocess.run(args, capture_output=True, text=True, cwd=EXP, env={**os.environ, "OMP_NUM_THREADS": "2", "OPENBLAS_NUM_THREADS": "2", "CUDA_VISIBLE_DEVICES": ""})
    say(f"{' '.join(args[1:4])}: exit {r.returncode} {(r.stdout + r.stderr).strip()[-300:]}")
    if r.returncode: (ROOT / "FAILED").write_text(" ".join(args) + "\n" + r.stderr[-3000:]); raise SystemExit("a CPU step failed")


def stages():
    """Grade complete runs, do the CPU step that is due, return the runs that are open now (most urgent first)."""
    c = Claim("cpu_steps")
    if c.ok:
        try:
            runs = tune_runs() + ([main_run(json.loads(LOCK.read_text())["temperature"])] if LOCK.exists() else [main_run(.6)]) + (pair_runs() if ARMS.exists() else [])
            for run in runs:
                want = {r["idx"] for r in rows_of(run)}
                if not complete(run) and want <= done_of(run): cpu(GRADER, "scripts/finalize_run.py", run["dir"], "--expected", str(len(want)))
            if not LOCK.exists() and all(map(complete, tune_runs())): cpu(PY, "scripts/analysis/ob_report.py", "tune")
            if LOCK.exists() and not (ROOT / "report/screen.json").exists() and complete(main_run(json.loads(LOCK.read_text())["temperature"])): cpu(PY, "scripts/analysis/ob_report.py", "screen")
            if ARMS.exists() and not (ROOT / "report/pair.json").exists() and all(map(complete, pair_runs())): cpu(PY, "scripts/analysis/ob_report.py", "pair")
        finally: c.release()
    if not LOCK.exists(): return tune_runs() + [main_run(.6)]
    if not (ROOT / "report/screen.json").exists(): return [main_run(json.loads(LOCK.read_text())["temperature"])]
    return pair_runs() if ARMS.exists() and not (ROOT / "report/pair.json").exists() else []


def finished(): return (ROOT / "FAILED").exists() or (ROOT / "report/pair.json").exists() or ((ROOT / "report/screen.json").exists() and not ARMS.exists())


def rl_unit():
    """One open evaluation shard of the locked RL model; a queued job of the same shard is withdrawn first, a running one is left alone."""
    for name, marker, args in RL:
        if (EXP / marker).exists() or (EXP / f"logs/HOLD_{name}").exists(): continue
        c = Claim(name)
        if not c.ok: continue
        state = lambda: subprocess.run(["squeue", "-h", "-u", os.environ["USER"], "-n", name, "-o", "%i %T"], capture_output=True, text=True)      # noqa: E731
        q = state(); jobs = [l.split() for l in q.stdout.splitlines()]
        if q.returncode or any(s != "PENDING" for _, s in jobs): c.release(); continue
        for j, _ in jobs: subprocess.run(["scancel", "--state=PENDING", j]); say(f"withdrew the queued job {j} ({name}): the shard runs here")
        time.sleep(5); q = state()
        if q.returncode or q.stdout.strip(): c.release(); continue
        say(f"start {name}")
        with open(EXP / f"logs/{name}-farm{os.environ.get('SLURM_JOB_ID')}.out", "a") as log: code = subprocess.run(["bash", "slurm/dp_job.sh", marker, *args], cwd=EXP, stdout=log, stderr=subprocess.STDOUT).returncode
        say(f"{name}: exit {code}"); c.release()
        if code: (EXP / f"logs/HOLD_{name}").write_text(f"farm job {os.environ.get('SLURM_JOB_ID')} exit {code}\n")
        return True
    return False


def worker():
    os.environ["RQ_FAST_RUNTIME"] = "1"; number, count = int(os.environ["FARM_WORKER"]), int(os.environ["FARM_WORKERS"]); batch = int(os.environ["FARM_BATCH"])
    while os.environ.get("FARM_RL") == "1" and not (ROOT / "FAILED").exists() and rl_unit(): pass
    if finished(): return
    import torch
    import rq_common as rq, ob_core as ob, ob_generate as gen, pq_pipeline
    from nar import experiment as quantizer
    from transformers import AutoTokenizer
    torch.cuda.set_per_process_memory_fraction(float(os.environ["FARM_SHARE"]))
    tokenizer = AutoTokenizer.from_pretrained(rq.snapshot_path(rq.MODELS["m1"]["id"]))
    net, hooks, info = pq_pipeline.load_runtime("m1", "c0"); net._rq_hooks = hooks
    base, idle = dict(rq.MODELS["m1"]["sampling"]), 0
    (ROOT / f"LOADED.{os.environ.get('SLURM_JOB_ID')}.{number}").touch()
    if not (ROOT / "check/PASSED").exists():
        c = Claim("check")
        if c.ok:
            try: (ROOT / "check").mkdir(exist_ok=True); gen.check(net, tokenizer, quantizer, base, rq.eos_ids(net, tokenizer), ROOT / "check")
            except SystemExit: (ROOT / "FAILED").write_text("GPU check"); raise
            finally: c.release()
    while not finished():
        took = False
        for run in stages():
            rows, have = rows_of(run), done_of(run)
            mine, part = [], []      # several units in one batch: the time of a step hardly depends on the rows, the memory does
            for k in range(run["units"]):
                unit = rows[k::run["units"]]; left = sum(r["idx"] not in have for r in unit)
                if not left or (mine and sum(r["idx"] not in have for r in part) + left > batch): continue
                c = Claim(f"{run['dir'].split('/')[-1]}.u{k:02d}")
                if c.ok: mine.append((k, c)); part += unit
            if mine:
                k = mine[0][0]; name = f"{run['dir'].split('/')[-1]}.u" + "+".join(f"{x:02d}" for x, _ in mine)
                took = True; out = EXP / run["dir"]; out.mkdir(parents=True, exist_ok=True); sampling = {**base, "temperature": run["T"]}
                arm = run.get("arm"); rec = ob.Recorder(rq, net, quantizer, arm=arm, contexts=None).install(); started = time.time(); torch.cuda.reset_peak_memory_stats()
                say(f"start {name}: {sum(r['idx'] not in have for r in part)} rows, T {run['T']}")
                meta = {"command": "scripts/ob_farm.py", "args": {"max_new_tokens": MAXNEW, "seed": run["seed"], "batch_size": batch, "data": run["data"], "units": [x for x, _ in mine]}, "sampling": sampling, "arm": arm, "backend_info": info, "n_items": len(part), "job": os.environ.get("SLURM_JOB_ID"), "workers_on_the_card": count, **rq.environment_record()}
                try: rq.run_generation(net, tokenizer, part, out / f"traces.u{k:02d}.jsonl", seed=run["seed"], batch_size=batch, max_new_tokens=MAXNEW, extra={"temperature": run["T"]}, **sampling)
                finally:
                    rec.close()
                    for _, c in mine: c.release()
                (out / f"meta.u{k:02d}.json").write_text(json.dumps({**meta, "seconds": time.time() - started, "peak_gb": torch.cuda.max_memory_allocated() / 2 ** 30}, indent=1, default=str))
                say(f"done {name} in {(time.time() - started) / 60:.1f} min"); break
        idle = 0 if took else idle + 1
        if idle > 20: say("nothing open for 10 minutes"); return
        if not took: time.sleep(30)


def job():
    name = subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader,nounits"], capture_output=True, text=True).stdout.splitlines()[0]
    total = int(name.split(",")[1]) / 1024; n = 2 if total > 80 else 1
    env = {**os.environ, "FARM_WORKERS": str(n), "FARM_BATCH": "96" if total > 40 else "48", "OMP_NUM_THREADS": "1", "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True"}
    say(f"{name}: {n} workers"); procs = []
    for i in range(n):
        if finished(): break
        share = .97 / n
        procs.append(subprocess.Popen([sys.executable, str(HERE / "ob_farm.py"), "--worker"], cwd=EXP, env={**env, "FARM_WORKER": str(i), "FARM_RL": str(int(n == 2 and i == 0)), "FARM_SHARE": f"{share:.3f}",
                                                                                                           "RQ_GUARD_HIGH": f"{.93 * share:.3f}", "RQ_GUARD_LOW": f"{.75 * share:.3f}"})); time.sleep(75 if i < n - 1 else 0)      # one model load at a time: host memory
    codes = [p.wait() for p in procs]
    if finished() and not (ROOT / "FAILED").exists(): (ROOT / "COMPLETE").write_text(time.strftime("%F %T"))
    say(f"workers ended {codes}"); sys.exit(max(map(abs, codes), default=0) and 1)


if __name__ == "__main__":
    ROOT.mkdir(parents=True, exist_ok=True); worker() if "--worker" in sys.argv else job()
