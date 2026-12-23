"""Create two new sibling scripts from 5224dfa. Does not edit base files or submit jobs."""
import argparse
import ast
import hashlib
from pathlib import Path
import textwrap

EXPECTED = {
    "dar_mx_scale.py": "92eb61a662dc7b09a1d491d9782d5a744240290162bbadad8c7d831cb919c305",
    "dar_mx_rl.py": "e6864484f344fe0ae8d131f5767b03466b1a69a2776d6a50cbec4d618bcc11ea",
}

def replace(src, before, after):
    if src.count(before) != 1:
        raise ValueError(f"Expected one match for {before[:90]!r}")
    return src.replace(before, after)


def host_source(src):
    # Keep the exact random streams, probability ordering, compaction, K chunk and rolling V semantics.
    # A surviving row consumes exactly one token per iteration, including after other rows have stopped.
    src = replace(src, "            longest = int(position.max()) + 1", """            host_pos = [len(prompts[row]) + step for row in alive]
            longest = max(host_pos) + 1""")
    src = replace(src, """            leaving = torch.nonzero(old >= 0).squeeze(1)
            closing = [slot for slot in range(count) if int(position[slot]) % CHUNK == 0 and int(position[slot]) >= CHUNK]""",
    """            if min(host_pos) >= CHUNK:
                leaving = line
            else:
                leaving = torch.tensor([i for i,p in enumerate(host_pos) if p >= CHUNK], dtype=torch.long, device=DEVICE)
            closing = [i for i,p in enumerate(host_pos) if p >= CHUNK and p % CHUNK == 0]""")
    return replace(src, "                    at = int(position[slot])","                    at = host_pos[slot]")


DP_HELPERS = r'''
def dp_shards(prompts, streams, samples, num_devices):
    if not prompts or samples != 4 or len(prompts) != len(streams) or len(prompts) % (num_devices * samples):
        raise ValueError("Need whole groups of four, evenly split among GPUs")
    if len(set(map(tuple,streams))) != len(streams):
        raise ValueError("Repeated streams")
    tasks = []
    width = len(prompts)//num_devices
    for start in range(0,len(prompts),width):
        stop = start + width
        for i in range(start,stop,samples):
            if not all(p == prompts[i] for p in prompts[i:i+samples]):
                raise ValueError("Question group was split")
        tasks.append((start,stop))
    return tasks


def validate_rows(prompts, streams, rollouts, stop, limit):
    if len(rollouts)!=len(prompts) or len(streams)!=len(prompts) or len(set(map(tuple,streams)))!=len(streams):
        raise ValueError("Missing or duplicate sample")
    for row in rollouts:
        tokens = row["tokens"]
        if not 1 <= len(tokens) <= limit or len(tokens)!=len(row["logp"]) or not np.isfinite(row["logp"]).all():
            raise ValueError("Broken rollout / logp")
        if any(t in stop for t in tokens[:-1]) or bool(row["ended"])!=(tokens[-1] in stop) or (not row["ended"] and len(tokens)!=limit):
            raise ValueError("Inconsistent EOS / cap")


def sample_one(policy, task):
    if parameters_hash(policy) != task["sha"]:
        raise RuntimeError("Worker has stale LoRA parameters")
    policy.stop = set(task["stop"])
    started = time.monotonic()
    rolls = policy.sample(task["prompts"], task["streams"], max_new=task["max_new"])
    elapsed = time.monotonic() - started
    validate_rows(task["prompts"], task["streams"], rolls, policy.stop, task["max_new"])
    return {"rollouts": rolls, "binding":task["binding"], "sha":task["sha"],
            "indices":task["indices"], "seconds":elapsed}

def assemble(tasks, received):
    if len(tasks) != len(received):
        raise RuntimeError("Missing results")
    results, metrics = [], []
    for rank, (task, packet) in enumerate(zip(tasks,received)):
        if any(packet[k] != task[k] for k in ("sha","indices","binding")):
            raise RuntimeError(f"Wrong rank/step/model in sample {rank}")
        start, end = task["indices"]
        if start!=len(results) or end-start!=len(packet["rollouts"]):
            raise RuntimeError("Missing or duplicate rows")
        validate_rows(task["prompts"],task["streams"],packet["rollouts"],set(task["stop"]),task["max_new"])
        results.extend(packet["rollouts"])
        metrics.append({"rank":rank, "seconds":packet["seconds"],
                        "tokens":sum(len(x["tokens"]) for x in packet["rollouts"]),
                        "rows":end-start})
    return results, metrics
'''

DP_METHODS = r'''
    def require_workers(self):
        deadline = time.monotonic() + 1200
        while len(self.alive()) != len(self.processes):
            if time.monotonic()>deadline or any(p.poll() is not None for p in self.processes):
                raise RuntimeError("DP worker failed initialization or exited")
            time.sleep(.3)
        return self.alive()

    def sample(self, policy, prompts, streams, step, max_new):
        workers = self.require_workers()
        before = parameters_hash(policy)
        params = {key:[{k:v.cpu() for k,v in layer.items()} for layer in group]
                  for key,group in parameters_of(policy).items()}
        tasks, received = [], []
        for rank,(start,end) in enumerate(dp_shards(prompts, streams, SAMPLES, len(workers)+1)):
            task = {"op":"sample", "step":step, "indices":(start,end), "prompts":prompts[start:end],
                    "streams":streams[start:end], "max_new":max_new, "sha":before, "stop":sorted(policy.stop)}
            task["binding"] = digest_of(task)
            tasks.append(task)
            if rank:
                atomic_save({**task, "parameters":params}, self.work/f"task_sample_{step:04d}_w{rank}.pt")
        received.append(sample_one(policy, tasks[0]))
        deadline = time.monotonic() + 7200
        for rank in workers:
            path = self.work/f"result_sample_{step:04d}_w{rank}.pt"
            while not path.exists():
                if time.monotonic() > deadline or self.processes[rank-1].poll() is not None:
                    raise RuntimeError(f"Missing DP data from rank {rank}")
                time.sleep(.3)
            received.append(torch.load(path, map_location="cpu", weights_only=False))
            path.unlink()
        return assemble(tasks, received)

'''

def dp_source(src):
    src = replace(src,'import dar_mx_rl as rl', 'import dar_mx_rl_dp as rl')
    src = replace(src,'LINE = 2 ', 'LINE = 4 ')
    src = replace(src,'def worker(cli) -> None:',DP_HELPERS+'\ndef worker(cli) -> None:')
    src = replace(src,'        result = replay_gradient(policy, task["items"])','''        if task.get("op")=="sample":
            packet = sample_one(policy,task)
            atomic_save(packet,work/tasks[0].name.replace("task_","result_"))
            tasks[0].unlink()
            del packet, task
            continue
        result = replay_gradient(policy, task["items"])''')
    src = replace(src,'        extra = devices[1:cli.replay_devices] if cli.replay_devices else []','''        if len(devices)<cli.replay_devices or torch.cuda.device_count()<cli.replay_devices:
            raise RuntimeError("Need the requested number of visible GPUs on one node")
        extra = devices[1:cli.replay_devices]''')
    src = replace(src,'    def run(self, policy, items: list[dict], step: int) -> dict:',DP_METHODS+'    def run(self, policy, items: list[dict], step: int) -> dict:')
    # Local log-probability differences are CPU tensors. Keep remote differences on CPU
    # too. The gradient loop already moves every gradient explicitly to DEVICE.
    src = replace(src,'result = torch.load(path, map_location=DEVICE, weights_only=False)',
                      'result = torch.load(path, map_location="cpu", weights_only=False)')
    src = replace(src,'f"scripts/dar_mx_scale.py: {cli.name}', 'f"scripts/dar_mx_scale_dp.py: {cli.name}')
    src = replace(src,'        workers = self.alive()', '        workers = self.require_workers()')
    src = replace(src, "        total = replay_gradient(policy, shares[0])","""        total = replay_gradient(policy, shares[0])
        deadline = time.monotonic() + 7200""")
    src = replace(src, '                time.sleep(1.0)\n            if path.exists():','''                if time.monotonic()>deadline:
                    raise RuntimeError("Replay worker timed out")
                time.sleep(.3)
            if path.exists():''')
    a = src.index('                self.log(f"replay worker {number} ended;')
    b = src.index('            total["differences"].update',a)
    src = src[:a]+'''                raise RuntimeError(f"Worker {number} failed during replay, no optimizer step")
'''+src[b:]
    src = replace(src,'        total["devices"] = 1 + len(workers)','''        if sorted(total["differences"]) != sorted(item["index"] for item in items):
            raise RuntimeError("Bad DP replay coverage")
        total["devices"] = sum(bool(x) for x in shares.values())
        total["counts"] = [len(x) for x in shares.values()]''')
    src = replace(src, '            questions = pool[step * QUESTIONS:(step + 1) * QUESTIONS]', '''            questions = pool[step * QUESTIONS:(step + 1) * QUESTIONS]
            if len(questions)!=QUESTIONS:
                raise RuntimeError("Incomplete DP batch")''')
    src = replace(src, '            streams = [(cli.line, int(question["idx"]), sample, step) for question in questions for sample in range(SAMPLES)]',
                   '''            streams = [(cli.line, int(question["idx"]), sample, (step*QUESTIONS+n)//4)
                       for n,question in enumerate(questions) for sample in range(SAMPLES)]''')
    src = replace(src, '            if rollout_path.exists():','''            dp_metrics = []
            reused = rollout_path.exists()
            if reused:''')
    src = replace(src,'                rollouts = policy.sample(prompts, streams, max_new=cli.max_new, log=log)','''                rollouts,dp_metrics = replayers.sample(policy,prompts,streams,step,cli.max_new)''')
    src = replace(src,'            state["seconds"]["sampling"] += sampling_seconds','''            validate_rows(prompts,streams,rollouts,policy.stop,cli.max_new)
            state["seconds"]["sampling"] += sampling_seconds''')
    src = replace(src,'            entry = {"step": step, "questions": ids,','''            entry = {"step": step, "sample_ranks":dp_metrics, "reused":reused, "questions_seen":(step+1)*QUESTIONS, "questions": ids,''')
    src = replace(src,'entry.update({"replay_check": check,','entry.update({"replay_counts":result["counts"], "replay_check": check,')
    src = replace(src,'            batch_seconds.append(time.time() - started_batch)','            batch_seconds.append(max(time.time() - started_batch, sampling_seconds if reused else 0))')
    src = replace(src,'    target = min(cli.stop_at or cli.max_batches, cli.max_batches, len(pool) // QUESTIONS)','''    if cli.max_batches*QUESTIONS>len(pool) or not 1 <= (cli.stop_at or cli.max_batches) <= cli.max_batches:
        raise ValueError("Bad DP budget or insufficient pool")
    target = cli.stop_at or cli.max_batches''')
    src = replace(src,'    if stage.exists():\n        return\n    policy = rl.Policy(cli.model, cli.name, lora=True)','''    if (out/"FAULT").exists():
        raise RuntimeError("DP run paused for investigation")
    if stage.exists():
        return
    policy = rl.Policy(cli.model, cli.name, lora=True)''')
    src = replace(src, '        state = saved["state"]','''        state = saved["state"]
        if state["next_step"] in cli.snapshots:
            snapshot(out,state_path,state["next_step"],log)
        del saved''')
    src = replace(src, '        if sha256_file(path) != digest:\n            raise SystemExit(f"[dar_mx_scale] snapshot b{batches:03d} exists with other contents; it is not overwritten")\n        return','''        if sha256_file(path) != digest:
            raise SystemExit("Different DP snapshot at the same step")
        marker = path.with_suffix(".json")
        if not marker.exists():
            atomic_write(marker,json.dumps({"batches":batches,"sha256":digest,"written":time.strftime("%F %T")}))
        elif json.loads(marker.read_text())["sha256"] != digest:
            raise SystemExit("Different DP snapshot hash in metadata")
        return''')
    src = replace(src,'            log("batch " + json.dumps','''            if len(state["log"])>=16 and all("mixed" not in e["classes"] for e in state["log"][-16:]):
                atomic_write(out/"FAULT","16 consecutive batches without mixed rewards")
                raise RuntimeError("Inspect rollout rewards before resuming")
            if state["updates"] and all(e["decoded_weights_changed"]==0 for e in state["log"]):
                atomic_write(out/"FAULT","Optimizer updated but no decoded weight has ever changed. Inspect before resuming.")
                raise RuntimeError("Inspect MX merge / quantization")
            log("batch " + json.dumps''')
    src = replace(src,'    return {"line": cli.line,','''    return {"sampler":"sharded_v1", "devices":cli.replay_devices, "line": cli.line,''')
    src = replace(src,'def main() -> None:\n','def main() -> None:\n    global QUESTIONS\n')
    src = replace(src,'    cli = parser.parse_args()', '''    parser.add_argument("--global-questions",type=int,default=16)
    cli = parser.parse_args()
    QUESTIONS = cli.global_questions
    if cli.steps not in (["worker"],["snapshot-export"]):
        if cli.replay_devices not in (1,2,4,8) or QUESTIONS not in (4,8,16,32) or QUESTIONS % cli.replay_devices:
            parser.error("Require 4/8/16/32 questions evenly split over 1/2/4/8 GPUs")
        if QUESTIONS//cli.replay_devices > 4:
            parser.error("At most 4 questions per GPU to fit existing local sampler")
        if cli.max_new != rl.MAX_NEW and "test" not in Path(cli.out).name:
            parser.error("Short horizon only for a test directory")
        if cli.model!="m1" or cli.name!="mx0" or cli.max_batches*QUESTIONS>1024:
            parser.error("This implementation covers M1 MX0 and at most the main 1024 questions")
    if not Path(cli.out).name.startswith("dp_"):
        parser.error("Use a separate dp_* run directory")
    if cli.steps==["snapshot-export"] and (not cli.export_prefix.startswith("dp") or not re.fullmatch("[a-z0-9_]+",cli.export_prefix)):
        parser.error("Use a unique dp* export prefix")''')
    src = replace(src, 'parser.add_argument("--max-batches", type=int, default=256)', 'parser.add_argument("--max-batches", type=int, default=64)')
    src = replace(src, 'parser.add_argument("--replay-devices", type=int, default=8,', 'parser.add_argument("--replay-devices", type=int, default=4,')
    src = replace(src, 'default=list(SNAPSHOTS)', 'default=[4,16,32,48,64]')
    src = replace(src,'    import rq_common as rq\n    if not cli.pool','''    import fcntl
    run_lock = open(out/"DP.lock", "a")
    fcntl.flock(run_lock,fcntl.LOCK_EX | fcntl.LOCK_NB)
    import rq_common as rq
    if not cli.pool''')
    # Keep evaluation sidecar paths unique. Do not recycle v1's export prefix.
    src = src.replace('A worker that dies has its share recomputed here.', 'Worker failure aborts the batch before updating.')
    start, end = src.index('"""'), src.index('from __future__')
    return src[:start]+'''"""Single-node DP sampler + globally normalized RLOO. See accompanying plan.
Use a separate dp_* directory. Never resume an original v1 state in this file.
"""
'''+src[end:]


def main():
    cli = argparse.ArgumentParser()
    cli.add_argument("--repo",type=Path,default=Path.cwd())
    args = cli.parse_args()
    root = args.repo.resolve()/"scripts"
    files = []
    for name,transform in (("dar_mx_rl.py",host_source),("dar_mx_scale.py",dp_source)):
        base = root/name
        src = base.read_text()
        if hashlib.sha256(src.encode()).hexdigest()!=EXPECTED[name]:
            raise SystemExit(f"{base} differs from 5224dfa. Use an isolated matching checkout or port by hand.")
        result = transform(src)
        dest = base.with_name(base.stem+"_dp.py")
        ast.parse(result)
        compile(result,str(dest),"exec")
        if dest.exists() and dest.read_text()!=result:
            raise SystemExit(f"Refusing to overwrite {dest}")
        files.append((dest,result))
    for dest,result in files:
        if not dest.exists():
            with dest.open("x") as out:
                out.write(result)
        print(dest,hashlib.sha256(result.encode()).hexdigest())

if __name__=="__main__":
    main()
