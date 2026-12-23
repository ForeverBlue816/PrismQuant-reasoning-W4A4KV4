#!/usr/bin/env python3
"""Single-node DP sampler + globally normalized RLOO. See accompanying plan.
Use a separate dp_* directory. Never resume an original v1 state in this file.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
EXP = HERE.parent
sys.path.insert(0, str(HERE))
import dar_mx as mx  # noqa: E402
import dar_mx_rl_dp as rl  # noqa: E402

LINE = 4                                   # first element of every random stream of this line (the old trial: 0, tests: 1)
SNAPSHOTS = (16, 32, 64, 96, 128, 192, 256, 384, 512)
QUESTIONS, SAMPLES = rl.QUESTIONS, rl.SAMPLES
DEVICE = rl.DEVICE


def sha256_file(path: Path) -> str:
    return mx.sha256_of(path)


def atomic_write(path: Path, data: bytes | str) -> None:
    temporary = path.with_name(path.name + f".tmp{os.getpid()}")
    with open(temporary, "wb" if isinstance(data, bytes) else "w") as handle:
        handle.write(data)
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temporary, path)


def atomic_save(obj, path: Path) -> None:
    temporary = path.with_name(path.name + f".tmp{os.getpid()}")
    with open(temporary, "wb") as handle:
        torch.save(obj, handle)
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temporary, path)


def strict_integer(pred, gold: str) -> bool:
    """The grader's normalized boxed answer is an integer literal (leading zeros allowed) equal to the gold integer."""
    return isinstance(pred, str) and re.fullmatch(r"[0-9]+", pred.strip()) is not None and int(pred) == int(gold)


def parameters_hash(policy) -> str:
    digest = hashlib.sha256()
    for group in (policy.a, policy.b):
        for layer in group:
            for short in ("gate", "up"):
                digest.update(layer[short].detach().cpu().numpy().tobytes())
    return digest.hexdigest()


def parameters_of(policy) -> dict:
    return {"a": [{k: v.detach().clone() for k, v in layer.items()} for layer in policy.a],
            "b": [{k: v.detach().clone() for k, v in layer.items()} for layer in policy.b]}


def load_parameters(policy, saved: dict) -> None:
    for layer in range(policy.layers):
        for short in ("gate", "up"):
            policy.a[layer][short].data.copy_(saved["a"][layer][short].to(DEVICE))
            policy.b[layer][short].data.copy_(saved["b"][layer][short].to(DEVICE))
    policy.refresh()


def read_pool(cli) -> tuple[list[dict], dict]:
    path, record = EXP / cli.pool, json.loads((EXP / cli.pool_record).read_text())
    if sha256_file(path) != record["train_sha256"]:
        raise SystemExit("[dar_mx_scale] the training pool is not the frozen one")
    pool = [json.loads(line) for line in open(path)]
    if len({row["unique_id"] for row in pool}) != len(pool):
        raise SystemExit("[dar_mx_scale] a question appears twice in the pool")
    for count, expected in record["prefix_sha256"].items():
        text = "".join(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n" for row in pool[:int(count)])
        if hashlib.sha256(text.encode()).hexdigest() != expected:
            raise SystemExit(f"[dar_mx_scale] prefix {count} of the pool does not match its frozen hash")
    return pool, record


def configuration(cli, record: dict) -> dict:
    return {"sampler":"sharded_v1", "devices":cli.replay_devices, "line": cli.line, "model": cli.model, "name": cli.name, "pool": cli.pool, "pool_sha256": record["train_sha256"],
            "rank": rl.RANK, "alpha": rl.ALPHA, "init_std": rl.INIT_STD, "questions": QUESTIONS, "samples": SAMPLES,
            "max_new": cli.max_new, "temperature": rl.TEMPERATURE, "rate": rl.RATE, "clip": rl.CLIP_NORM,
            "replay_bounds": [rl.REPLAY_MEAN, rl.REPLAY_P99], "strict_integer": True, "manifest": rl.MANIFEST}


def digest_of(obj) -> str:
    return hashlib.sha256(json.dumps(obj, sort_keys=True).encode()).hexdigest()


# ------------------------------------------------------------------------------------- replay on several devices -----
def replay_gradient(policy, items: list[dict]) -> dict:
    """items: {index, ids, prompt, coefficient, logp}. Accumulates d/d(a, b) of sum_i coefficient_i * sum log p into
    the parameters' .grad and returns the differences to the sampler's log-probabilities."""
    differences, loss_value, finite = {}, 0.0, True
    for item in items:
        logp = policy.replay(torch.tensor(item["ids"]), item["prompt"], grad=True)
        differences[item["index"]] = (logp.detach() - torch.tensor(item["logp"], dtype=torch.float64, device=DEVICE)).abs().cpu()
        finite &= bool(torch.isfinite(logp).all())
        loss = item["coefficient"] * logp.sum()
        loss.backward()
        loss_value += float(loss)
        del logp, loss
    return {"differences": differences, "loss": loss_value, "finite": finite}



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

def worker(cli) -> None:
    """One extra GPU: waits for task files of the trainer, returns gradients. Ends when the trainer is gone."""
    work = EXP / cli.out / "replay_work"
    policy = rl.Policy(cli.model, cli.name, lora=True)
    policy.assert_whitelist()
    (work / f"ready_{cli.worker}").write_text(str(os.getpid()))
    parent = os.getppid()
    while os.getppid() == parent and not (work / "stop").exists():
        tasks = sorted(work.glob(f"task_*_w{cli.worker}.pt"))
        if not tasks:
            time.sleep(1.0)
            continue
        task = torch.load(tasks[0], map_location=DEVICE, weights_only=False)
        load_parameters(policy, task["parameters"])
        policy.assert_whitelist()
        for parameter in policy.parameters():
            parameter.grad = None
        if task.get("op")=="sample":
            packet = sample_one(policy,task)
            atomic_save(packet,work/tasks[0].name.replace("task_","result_"))
            tasks[0].unlink()
            del packet, task
            continue
        result = replay_gradient(policy, task["items"])
        result["grad"] = {"a": [{k: (v.grad.cpu() if v.grad is not None else None) for k, v in layer.items()} for layer in policy.a],
                          "b": [{k: (v.grad.cpu() if v.grad is not None else None) for k, v in layer.items()} for layer in policy.b]}
        result["parameters_sha256"] = parameters_hash(policy)
        atomic_save(result, work / tasks[0].name.replace("task_", "result_"))
        tasks[0].unlink()
        torch.cuda.empty_cache()


class Replayers:
    """The trainer's own device and one worker process per extra visible GPU."""
    def __init__(self, cli, out: Path, log):
        self.work, self.log, self.processes = out / "replay_work", log, []
        visible = os.environ.get("CUDA_VISIBLE_DEVICES", "")
        devices = [d for d in visible.split(",") if d] if visible else [str(i) for i in range(torch.cuda.device_count())]
        if len(devices)<cli.replay_devices or torch.cuda.device_count()<cli.replay_devices:
            raise RuntimeError("Need the requested number of visible GPUs on one node")
        extra = devices[1:cli.replay_devices]
        if self.work.exists():
            for path in self.work.iterdir():
                path.unlink()
        self.work.mkdir(exist_ok=True)
        for number, device in enumerate(extra, start=1):
            environment = {**os.environ, "CUDA_VISIBLE_DEVICES": device}
            command = [sys.executable, str(Path(__file__).resolve()), "--model", cli.model, "--name", cli.name, "--out", cli.out,
                       "--steps", "worker", "--worker", str(number)]
            self.processes.append(subprocess.Popen(command, env=environment, cwd=EXP))
        log(f"replay devices: 1 + {len(self.processes)} workers")

    def alive(self) -> list[int]:
        return [number for number, process in enumerate(self.processes, start=1)
                if process.poll() is None and (self.work / f"ready_{number}").exists()]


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

    def run(self, policy, items: list[dict], step: int) -> dict:
        """Gradients of all items into policy's .grad (sum over devices, the trainer's share first, then the workers in
        their order). Worker failure aborts the batch before updating."""
        workers = self.require_workers()
        shares: dict[int, list[dict]] = {number: [] for number in [0] + workers}
        load = {number: 0 for number in shares}
        for item in sorted(items, key=lambda item: -len(item["ids"])):      # longest first, to the least loaded device
            number = min(load, key=lambda n: (load[n], n))
            shares[number].append(item)
            load[number] += len(item["ids"]) ** 2
        parameters = {key: [{k: v.cpu() for k, v in layer.items()} for layer in group] for key, group in parameters_of(policy).items()}
        expected = parameters_hash(policy)
        for number in workers:
            if shares[number]:
                atomic_save({"parameters": parameters, "items": shares[number]}, self.work / f"task_{step:04d}_w{number}.pt")
        total = replay_gradient(policy, shares[0])
        deadline = time.monotonic() + 7200
        for number in workers:
            if not shares[number]:
                continue
            path = self.work / f"result_{step:04d}_w{number}.pt"
            while not path.exists() and self.processes[number - 1].poll() is None:
                if time.monotonic()>deadline:
                    raise RuntimeError("Replay worker timed out")
                time.sleep(.3)
            if path.exists():
                result = torch.load(path, map_location="cpu", weights_only=False)
                path.unlink()
                if result["parameters_sha256"] != expected:
                    raise SystemExit("[dar_mx_scale] a replay worker used other parameters")
                for key, group in (("a", policy.a), ("b", policy.b)):
                    for layer in range(policy.layers):
                        for short in ("gate", "up"):
                            gradient = result["grad"][key][layer][short]
                            if gradient is not None:
                                target = group[layer][short]
                                target.grad = gradient.to(DEVICE) if target.grad is None else target.grad + gradient.to(DEVICE)
            else:
                raise RuntimeError(f"Worker {number} failed during replay, no optimizer step")
            total["differences"].update(result["differences"])
            total["loss"] += result["loss"]
            total["finite"] &= result["finite"]
        if sorted(total["differences"]) != sorted(item["index"] for item in items):
            raise RuntimeError("Bad DP replay coverage")
        total["devices"] = sum(bool(x) for x in shares.values())
        total["counts"] = [len(x) for x in shares.values()]
        return total

    def close(self) -> None:
        (self.work / "stop").write_text("")
        for process in self.processes:
            try:
                process.wait(timeout=60)
            except subprocess.TimeoutExpired:
                process.kill()


# ---------------------------------------------------------------------------------------------- training ---------
def live_copy(policy) -> list[dict]:
    return [{short: policy.live[layer][short].clone() for short in ("gate", "up")} for layer in range(policy.layers)]


def train(cli, out: Path) -> None:
    deadline = time.time() + cli.hours * 3600
    pool, record = read_pool(cli)
    config = configuration(cli, record)
    config_sha = digest_of(config)
    if cli.max_batches*QUESTIONS>len(pool) or not 1 <= (cli.stop_at or cli.max_batches) <= cli.max_batches:
        raise ValueError("Bad DP budget or insufficient pool")
    target = cli.stop_at or cli.max_batches
    caps = {"rollouts": cli.max_batches * QUESTIONS * SAMPLES, "generated_tokens": cli.max_batches * QUESTIONS * SAMPLES * cli.max_new,
            "updates": cli.max_batches}
    stage = out / f"stage_b{target:03d}.DONE"

    def log(text: str) -> None:
        print(f"[dar_mx_scale] {time.strftime('%T')} {text}", flush=True)

    state_path = out / "state.pt"
    if (out/"FAULT").exists():
        raise RuntimeError("DP run paused for investigation")
    if stage.exists():
        return
    policy = rl.Policy(cli.model, cli.name, lora=True)
    policy.assert_whitelist()
    tokenizer = rl.tokenizer_of(cli.model)
    policy.stop = rl.stop_ids(cli.model, tokenizer)
    optimizer = torch.optim.AdamW(policy.parameters(), lr=rl.RATE, weight_decay=0.0)
    state = {"next_step": 0, "rollouts": 0, "generated_tokens": 0, "updates": 0, "log": [], "config_sha256": config_sha,
             "seconds": {"sampling": 0.0, "replay": 0.0}}
    if state_path.exists():
        saved = torch.load(state_path, map_location=DEVICE, weights_only=False)
        if saved["state"]["config_sha256"] != config_sha:
            raise SystemExit("[dar_mx_scale] the saved state belongs to another run configuration")
        load_parameters(policy, saved)
        optimizer.load_state_dict(saved["optimizer"])
        state = saved["state"]
        if state["next_step"] in cli.snapshots:
            snapshot(out,state_path,state["next_step"],log)
        del saved
    (out / "config.json").write_text(json.dumps({**config, "sha256": config_sha, "caps": caps}, indent=1))
    replayers = Replayers(cli, out, log)
    batch_seconds = []
    try:
        while state["next_step"] < target:
            step = state["next_step"]
            if state["updates"] >= caps["updates"] or state["rollouts"] + QUESTIONS * SAMPLES > caps["rollouts"] \
                    or state["generated_tokens"] >= caps["generated_tokens"]:
                log(f"a cap is reached before batch {step}: {json.dumps({k: state[k] for k in caps})}")
                break
            reserve = 1.25 * max(batch_seconds) if batch_seconds else 65 * 60
            if time.time() + reserve > deadline:
                log(f"time budget of this job used before batch {step}; the next job resumes")
                return
            started_batch = time.time()
            policy.assert_whitelist()
            questions = pool[step * QUESTIONS:(step + 1) * QUESTIONS]
            if len(questions)!=QUESTIONS:
                raise RuntimeError("Incomplete DP batch")
            ids = [question["unique_id"] for question in questions]
            if any(uid in seen for entry in state["log"] for seen in [set(entry["questions"])] for uid in ids):
                raise SystemExit(f"[dar_mx_scale] batch {step}: a question was already used")
            prompts = [rl.prompt_ids(tokenizer, question["problem"]) for question in questions for _ in range(SAMPLES)]
            streams = [(cli.line, int(question["idx"]), sample, (step*QUESTIONS+n)//4)
                       for n,question in enumerate(questions) for sample in range(SAMPLES)]
            if len(set(streams)) != QUESTIONS * SAMPLES:
                raise SystemExit("[dar_mx_scale] random streams are not distinct")
            before = parameters_hash(policy)
            binding = {"config_sha256": config_sha, "questions": ids, "streams": [list(s) for s in streams], "parameters_sha256": before}
            rollout_path = out / "rollouts" / f"b{step:04d}.json"
            rollout_path.parent.mkdir(exist_ok=True)
            dp_metrics = []
            reused = rollout_path.exists()
            if reused:
                saved_rollouts = json.loads(rollout_path.read_text())
                if saved_rollouts["binding"] != binding:
                    raise SystemExit(f"[dar_mx_scale] batch {step}: saved rollouts are bound to another configuration, question set, "
                                     "random stream or policy state; nothing is reused or overwritten")
                rollouts, sampling_seconds = saved_rollouts["rollouts"], saved_rollouts["seconds"]
            else:
                started = time.time()
                rollouts,dp_metrics = replayers.sample(policy,prompts,streams,step,cli.max_new)
                texts = [tokenizer.decode(r["tokens"], skip_special_tokens=True) for r in rollouts]
                grades = rl.grade([{"output": text, "answer": questions[i // SAMPLES]["answer"]} for i, text in enumerate(texts)], out)
                for index, (rollout, result, text) in enumerate(zip(rollouts, grades, texts)):
                    gold = questions[index // SAMPLES]["answer"]
                    strict = strict_integer(result["pred"], gold)
                    rollout.update({"length": len(rollout["tokens"]), "pred": result["pred"], "grader_correct": bool(result["correct"]),
                                    "strict_correct": strict, "correct": bool(result["correct"]) and strict,
                                    "valid_answer": result["pred"] is not None, "text_tail": text[-300:]})
                    rollout["reward"] = rl.reward_of(rollout["length"], rollout["correct"], rollout["ended"])
                sampling_seconds = time.time() - started
                atomic_write(rollout_path, json.dumps({"step": step, "binding": binding, "prompts": prompts, "seconds": sampling_seconds,
                                                       "rollouts": rollouts}))
                log(f"batch {step}: sampled {sum(r['length'] for r in rollouts)} tokens in {sampling_seconds / 60:.1f} min")
                if os.environ.get("MXSCALE_TEST_DIE_AFTER_SAMPLING") == str(step):      # test of the resume path only
                    os._exit(17)
            validate_rows(prompts,streams,rollouts,policy.stop,cli.max_new)
            state["seconds"]["sampling"] += sampling_seconds
            rewards = np.array([r["reward"] for r in rollouts]).reshape(QUESTIONS, SAMPLES)
            advantages = (rewards - rewards.mean(axis=1, keepdims=True)) * (SAMPLES / (SAMPLES - 1))
            signal = [bool(np.ptp(row) > 0) for row in rewards]
            rows = lambda key: [[r[key] for r in rollouts[i * SAMPLES:(i + 1) * SAMPLES]] for i in range(QUESTIONS)]      # noqa: E731
            classes = ["mixed" if 0 < (row > 0).sum() < SAMPLES else "all_zero" if (row > 0).sum() == 0 else
                       "length_only" if np.ptp(row) > 0 else "all_correct_equal" for row in rewards]
            reasons = {"positive": 0, "ended_wrong": 0, "ended_no_boxed_answer": 0, "truncated": 0, "grader_correct_strict_wrong": 0}
            for r in rollouts:
                reasons["positive" if r["reward"] > 0 else "truncated" if not r["ended"] else
                        "ended_no_boxed_answer" if not r["valid_answer"] else "ended_wrong"] += 1
                reasons["grader_correct_strict_wrong"] += int(r["grader_correct"] and not r["strict_correct"])
            entry = {"step": step, "sample_ranks":dp_metrics, "reused":reused, "questions_seen":(step+1)*QUESTIONS, "questions": ids, "bands": [q.get("bucket") for q in questions], "rewards": rewards.tolist(),
                     "correct": [[bool(v) for v in row] for row in rows("correct")], "ended": [[bool(v) for v in row] for row in rows("ended")],
                     "lengths": rows("length"), "classes": classes, "reasons": reasons,
                     "questions_with_reward_differences": int(sum(signal)),
                     "accuracy": float(np.mean([r["correct"] and r["ended"] for r in rollouts])), "mean_reward": float(rewards.mean()),
                     "generated_tokens": int(sum(r["length"] for r in rollouts)), "sampling_minutes": sampling_seconds / 60,
                     "parameters_sha256_before": before, "gpu": torch.cuda.get_device_name(0), "job": os.environ.get("SLURM_JOB_ID")}
            state["rollouts"] += len(rollouts)
            state["generated_tokens"] += entry["generated_tokens"]
            previous_live = live_copy(policy)
            if any(signal):
                optimizer.zero_grad(set_to_none=True)
                started = time.time()
                items = [{"index": index, "ids": prompts[index] + rollout["tokens"], "prompt": len(prompts[index]),
                          "coefficient": -float(advantages[index // SAMPLES, index % SAMPLES]) / len(rollouts), "logp": rollout["logp"]}
                         for index, rollout in enumerate(rollouts) if float(advantages[index // SAMPLES, index % SAMPLES]) != 0.0]
                result = replayers.run(policy, items, step)
                differences = torch.cat([result["differences"][item["index"]] for item in items])
                check = {"tokens": int(differences.numel()), "mean_abs_diff": float(differences.mean()),
                         "p99_abs_diff": float(torch.quantile(differences[:: max(1, differences.numel() // 4_000_000)], 0.99)),
                         "max_abs_diff": float(differences.max())}
                gradients_finite = all(bool(torch.isfinite(p.grad).all()) for p in policy.parameters() if p.grad is not None)
                entry.update({"replay_counts":result["counts"], "replay_check": check, "replay_minutes": (time.time() - started) / 60, "replay_devices": result["devices"]})
                state["seconds"]["replay"] += time.time() - started
                refusal = None
                if not (check["mean_abs_diff"] <= rl.REPLAY_MEAN and check["p99_abs_diff"] <= rl.REPLAY_P99):
                    refusal = "replay and sampling log-probabilities differ beyond the preset bounds"
                elif not (result["finite"] and gradients_finite and np.isfinite(result["loss"])):
                    refusal = "a non-finite log-probability, loss or gradient"
                if refusal:
                    entry["stopped"] = refusal + "; no update"
                    atomic_write(out / f"REFUSED_b{step:04d}.json", json.dumps(entry, indent=1))
                    raise SystemExit(f"[dar_mx_scale] batch {step}: {entry['stopped']}: {check}")
                old = [p.detach().clone() for p in policy.parameters()]
                norm = float(torch.nn.utils.clip_grad_norm_(policy.parameters(), rl.CLIP_NORM))
                optimizer.step()
                policy.refresh()
                state["updates"] += 1
                update_norm = float(sum((p.detach() - q).square().sum() for p, q in zip(policy.parameters(), old)).sqrt())
                entry.update({"effective_update": True, "loss": result["loss"], "gradient_norm_before_clipping": norm,
                              "clipped": norm > rl.CLIP_NORM, "update_norm": update_norm})
                del old
            else:
                entry.update({"effective_update": False, "skipped": "every question has four equal rewards"})
            with torch.no_grad():
                changed = sum(int((policy.live[layer][short] != previous_live[layer][short]).sum())
                              for layer in range(policy.layers) for short in ("gate", "up"))
            del previous_live
            entry.update({"effective_updates_so_far": state["updates"], "increment_norm": rl.increment_norm(policy), **rl.code_change(policy),
                          "decoded_weights_changed_by_this_batch": changed, "rollouts_so_far": state["rollouts"],
                          "generated_tokens_so_far": state["generated_tokens"], "parameters_sha256_after": parameters_hash(policy),
                          "batch_minutes": (time.time() - started_batch) / 60})
            state["log"].append(entry)
            state["next_step"] = step + 1
            atomic_save({**parameters_of(policy), "optimizer": optimizer.state_dict(), "state": state}, state_path)
            atomic_write(out / "train_log.json", json.dumps(state["log"], indent=1))
            batch_seconds.append(max(time.time() - started_batch, sampling_seconds if reused else 0))
            if state["next_step"] in cli.snapshots:
                snapshot(out, state_path, state["next_step"], log)
            if len(state["log"])>=16 and all("mixed" not in e["classes"] for e in state["log"][-16:]):
                atomic_write(out/"FAULT","16 consecutive batches without mixed rewards")
                raise RuntimeError("Inspect rollout rewards before resuming")
            if state["updates"] and all(e["decoded_weights_changed"]==0 for e in state["log"]):
                atomic_write(out/"FAULT","Optimizer updated but no decoded weight has ever changed. Inspect before resuming.")
                raise RuntimeError("Inspect MX merge / quantization")
            log("batch " + json.dumps({k: v for k, v in entry.items() if k not in ("questions", "correct", "ended", "lengths", "rewards")}))
    finally:
        replayers.close()
    if state["next_step"] >= target:
        atomic_write(stage, json.dumps({"finished": time.strftime("%F %T"), "batches_done": state["next_step"], "updates": state["updates"],
                                        "rollouts": state["rollouts"], "generated_tokens": state["generated_tokens"],
                                        "seconds": state["seconds"]}))


def snapshot(out: Path, state_path: Path, batches: int, log) -> None:
    directory = out / "snapshots"
    directory.mkdir(exist_ok=True)
    path, digest = directory / f"b{batches:03d}.pt", sha256_file(state_path)
    if path.exists():
        if sha256_file(path) != digest:
            raise SystemExit("Different DP snapshot at the same step")
        marker = path.with_suffix(".json")
        if not marker.exists():
            atomic_write(marker,json.dumps({"batches":batches,"sha256":digest,"written":time.strftime("%F %T")}))
        elif json.loads(marker.read_text())["sha256"] != digest:
            raise SystemExit("Different DP snapshot hash in metadata")
        return
    atomic_write(path, state_path.read_bytes())
    os.chmod(path, 0o444)
    atomic_write(directory / f"b{batches:03d}.json", json.dumps({"batches": batches, "sha256": digest, "written": time.strftime("%F %T")}))
    log(f"snapshot b{batches:03d} {digest[:16]}")


# ---------------------------------------------------------------------------------------------- export -----------
NAMES = {"q": "self_attn.q_proj", "k": "self_attn.k_proj", "v": "self_attn.v_proj", "o": "self_attn.o_proj",
         "gate": "mlp.gate_proj", "up": "mlp.up_proj", "down": "mlp.down_proj"}


def snapshot_export(cli, out: Path) -> None:
    """Reads snapshots/bNNN.pt (never the live state), writes the checkpoint mxwa_<prefix>_bNNN and export_bNNN/."""
    batches = cli.snapshot
    source, target = out / "snapshots" / f"b{batches:03d}.pt", out / f"export_b{batches:03d}"
    name = f"{cli.export_prefix}_b{batches:03d}"
    target.mkdir(exist_ok=True)
    if (target / "export.valid").exists():
        return
    digest = sha256_file(source)
    if digest != json.loads((out / "snapshots" / f"b{batches:03d}.json").read_text())["sha256"]:
        raise SystemExit("[dar_mx_scale] the snapshot does not match its recorded hash")
    saved = torch.load(source, map_location=DEVICE, weights_only=False)
    state = saved["state"]
    if state["next_step"] != batches:
        raise SystemExit("[dar_mx_scale] the snapshot holds another number of batches")
    policy = rl.Policy(cli.model, cli.name, lora=True)
    load_parameters(policy, saved)
    policy.assert_whitelist()
    change = rl.code_change(policy)
    training = {k: state[k] for k in ("next_step", "updates", "rollouts", "generated_tokens")}
    with torch.no_grad():
        merged = [{long: policy.effective(layer, short) if short in ("gate", "up") else policy.net.layers[layer][short][0]
                   for short, long in NAMES.items()} for layer in range(policy.layers)]
        record = mx.save_checkpoint(cli.model, name, "c0", merged, {
            "source": f"scripts/dar_mx_scale_dp.py: {cli.name} carriers + merged low-rank increments of gate_proj / up_proj after {batches} batches, codes recomputed",
            "command": " ".join(sys.argv), "snapshot_sha256": digest, "training": training, "change_against_mx0": change})
        del merged
        payload = torch.load(mx.checkpoint_paths(cli.model, name)[0], map_location=DEVICE, weights_only=True)
        codes_equal = exponents_equal = decoded_equal = True
        differ_from_mx0 = 0
        for layer, entry in enumerate(payload["layers"]):
            for short, long in NAMES.items():
                codes, scale = mx.unpack(entry[long]["p"]), entry[long]["s"]
                live = policy.live[layer][short] if short in ("gate", "up") else policy.net.layers[layer][short][0]
                live_codes, live_scale, _ = mx.encode(policy.effective(layer, short) if short in ("gate", "up") else live)
                codes_equal &= bool(torch.equal(codes.to(live_codes.device), live_codes))
                exponents_equal &= bool(torch.equal(scale.to(live_scale.device), live_scale))
                value = mx.decode(codes, scale, torch.float64)
                decoded_equal &= bool(torch.equal(value, live))
                before = mx.decode(*policy.codes0[layer][short], torch.float64) if short in ("gate", "up") else live
                differ_from_mx0 += int((value != before).sum())
        tokenizer = rl.tokenizer_of(cli.model)
        policy.stop = rl.stop_ids(cli.model, tokenizer)
        row = json.loads(open(EXP / f"data/dar/{cli.model}_construction.jsonl").readline())
        ids, first = torch.tensor(row["ids"][:1024]), row["measure_start"]
        live_logp = policy.replay(ids, first, temperature=1.0)
        live_decode = policy.sample([row["ids"][:first]], [(1, 0, 0, 997)], max_new=64, forced=[row["ids"][first:first + 64]])[0]
        for layer, entry in enumerate(payload["layers"]):                  # a policy that holds the exported codes only
            for short in ("gate", "up"):
                policy.live[layer][short] = mx.decode(mx.unpack(entry[NAMES[short]]["p"]), entry[NAMES[short]]["s"], torch.float64)
        policy.carrier, policy.a, policy.b = [], [], []
        export_logp = policy.replay(ids, first, temperature=1.0)
        export_decode = policy.sample([row["ids"][:first]], [(1, 0, 0, 997)], max_new=64, forced=[row["ids"][first:first + 64]])[0]
    report = {"export": record["name"], "sha256": record["sha256"], "snapshot": f"b{batches:03d}", "snapshot_sha256": digest,
              "codes_equal_to_the_training_state": codes_equal, "exponents_equal_to_the_training_state": exponents_equal,
              "decoded_weights_equal_to_the_training_state": decoded_equal, "weights_that_differ_from_mx0": differ_from_mx0,
              "identical_to_mx0": differ_from_mx0 == 0, "change_against_mx0": change,
              "fixed_prefix_logp_max_abs_diff_live_vs_export": float((live_logp - export_logp).abs().max()),
              "token_by_token_logp_max_abs_diff_live_vs_export": float(np.abs(np.array(live_decode["logp"]) - np.array(export_decode["logp"])).max()),
              "training": training}
    report["valid"] = bool(codes_equal and exponents_equal and decoded_equal
                           and report["fixed_prefix_logp_max_abs_diff_live_vs_export"] < 1e-9
                           and report["token_by_token_logp_max_abs_diff_live_vs_export"] < 1e-9)
    del policy
    torch.cuda.empty_cache()
    # the float32 deployment runtime on the reloaded checkpoint (amendment 5: reported next to the float64 comparison)
    try:
        import rq_common as rq
        deployed = rl.Policy(cli.model, name, lora=False, keep_runtime=True)
        with torch.no_grad():
            window = ids.to(DEVICE)
            output = deployed.runtime.model(input_ids=window.unsqueeze(0), position_ids=torch.arange(window.shape[0], device=DEVICE).unsqueeze(0),
                                            past_key_values=rq._new_cache(), use_cache=True)
            hidden = output[0] if isinstance(output, tuple) else output.last_hidden_state
            head = deployed.runtime.lm_head if hasattr(deployed.runtime, "lm_head") else None
            logits = (head(hidden) if head is not None else hidden).float()[0]
            runtime_logp = torch.log_softmax(logits.double(), dim=-1)
            mine = torch.log_softmax(deployed.net.logits(deployed.hidden(window)[0]), dim=-1)
            rows = slice(first - 1, window.shape[0] - 1)
            kl = (mine[rows].exp() * (mine[rows] - runtime_logp[rows])).sum(-1)
            report["float32_runtime_against_float64"] = {"positions": int(kl.numel()), "mean_kl": float(kl.mean()), "p99_kl": float(kl.quantile(0.99)),
                                                         "note": "one-pass float32 runtime against the float64 export-only policy on a 1,024-token prefix"}
        deployed.hooks.close()
    except Exception as error:  # noqa: BLE001 - a report item, not a validity condition
        report["float32_runtime_against_float64"] = {"error": repr(error)[:500]}
    atomic_write(target / "export.json", json.dumps(report, indent=1))
    print("[dar_mx_scale] export", json.dumps(report), flush=True)
    if not report["valid"]:
        raise SystemExit("[dar_mx_scale] the export does not reproduce the training state")
    atomic_write(target / "export.valid", json.dumps({"export": record["name"], "sha256": record["sha256"], "snapshot_sha256": digest}))


def main() -> None:
    global QUESTIONS
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="m1")
    parser.add_argument("--name", default="mx0")
    parser.add_argument("--steps", nargs="+", default=["selftest", "train"], choices=["selftest", "train", "snapshot-export", "worker"])
    parser.add_argument("--pool")
    parser.add_argument("--pool-record")
    parser.add_argument("--max-batches", type=int, default=64)
    parser.add_argument("--stop-at", type=int, help="stage: stop when this many batches are done")
    parser.add_argument("--snapshots", type=int, nargs="+", default=[4,16,32,48,64])
    parser.add_argument("--max-new", type=int, default=rl.MAX_NEW, help="tests only; part of the run configuration")
    parser.add_argument("--snapshot", type=int, help="snapshot-export: the number of batches of the snapshot")
    parser.add_argument("--export-prefix", default="sky")
    parser.add_argument("--replay-devices", type=int, default=4, help="use at most this many of the job's GPUs for the replay (1: none extra)")
    parser.add_argument("--worker", type=int)
    parser.add_argument("--line", type=int, default=LINE, help="first element of the random streams (tests: 3); part of the run configuration")
    parser.add_argument("--selftest-tokens", type=int, default=400)
    parser.add_argument("--hours", type=float, default=11.0, help="wall-clock budget of this job; training resumes in the next one")
    parser.add_argument("--out", required=True)
    parser.add_argument("--global-questions",type=int,default=16)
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
        parser.error("Use a unique dp* export prefix")
    out = EXP / cli.out
    out.mkdir(parents=True, exist_ok=True)
    if cli.steps == ["worker"]:
        worker(cli)
        return
    if cli.steps == ["snapshot-export"]:
        snapshot_export(cli, out)
        return
    import fcntl
    run_lock = open(out/"DP.lock", "a")
    fcntl.flock(run_lock,fcntl.LOCK_EX | fcntl.LOCK_NB)
    import rq_common as rq
    if not cli.pool or not cli.pool_record:
        raise SystemExit("[dar_mx_scale] --pool and --pool-record are required")
    rl.POOL_PATH = EXP / cli.pool
    meta = {"command": " ".join(sys.argv), "args": vars(cli), "manifest": rl.MANIFEST, "rank": rl.RANK, "alpha": rl.ALPHA, "rate": rl.RATE,
            "clip": rl.CLIP_NORM, "temperature": rl.TEMPERATURE, "job": os.environ.get("SLURM_JOB_ID"), "started": time.strftime("%F %T"),
            **rq.environment_record()}
    atomic_write(out / "meta.json", json.dumps(meta, indent=1, default=str))
    with open(out / "jobs.jsonl", "a") as handle:      # one line per job of this run
        handle.write(json.dumps(meta, default=str) + "\n")
    if "selftest" in cli.steps and not (out / "selftest.PASSED").exists():
        read_pool(cli)
        if not rl.selftest(cli, out):
            raise SystemExit("[dar_mx_scale] self-test failed; no training")
        (out / "selftest.PASSED").write_text(time.strftime("%F %T"))
    if "train" in cli.steps:
        if not (out / "selftest.PASSED").exists():
            raise SystemExit("[dar_mx_scale] no passed self-test")
        train(cli, out)


if __name__ == "__main__":
    main()
