#!/usr/bin/env python3
"""The locked checkpoint of the data-parallel M1 MX-WA RL line, verified by clean processes (docs/2026-12-23c section 4,
configs/dar/amendment_9.json).

  1. files       LOCKED.json, export.valid, the quantize record and the .pt agree on the sha256; the snapshot has its
                 recorded hash and the number of batches of the lock
  2. state       this process: snapshot -> policy (mx0 carriers + merged increments) -> E2M1 codes, E8M0 exponents and
                 decoded weights of the 7 linears of every layer, against the .pt
  3. deployment  a second process loads the checkpoint through scripts/pq_pipeline.load_runtime (the evaluation path)
                 and compares every module weight with the decoded payload; a third one runs scripts/gen_eval.py with
                 the locked quant config on two questions of the test pool (256 new tokens; a load check, no score)

Writes <run>/final/VERIFIED.json only if everything holds.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
EXP = HERE.parent
sys.path.insert(0, str(HERE))


def sha256_of(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for piece in iter(lambda: handle.read(1 << 24), b""):
            digest.update(piece)
    return digest.hexdigest()


def deploy(config: str, file: str) -> None:
    """Clean process: the runtime of the evaluations with the locked config; module weights against the payload."""
    import dar_mx as mx
    import pq_pipeline
    from nar import e14_w4a4kv4 as e14
    net, hooks, info = pq_pipeline.load_runtime("m1", "c0", config)
    payload = torch.load(file, map_location="cpu", weights_only=True)
    equal, linears = True, 0
    for layer, entry in zip(net.model.layers, payload["layers"]):
        modules = {linear: module for group in e14._linear_groups(layer) for linear, module in group}
        for linear, module in modules.items():
            value = mx.decode(mx.unpack(entry[linear]["p"].to(module.weight.device)), entry[linear]["s"].to(module.weight.device), torch.float32)
            equal &= bool(torch.equal(module.weight.data, value.to(module.weight.dtype)))
            linears += 1
    print("DEPLOY " + json.dumps({"module_weights_equal_to_the_decoded_payload": equal, "linears": linears, "runtime": info}, default=str), flush=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", required=True)
    parser.add_argument("--deploy", nargs=2, metavar=("CONFIG", "FILE"))
    cli = parser.parse_args()
    if cli.deploy:
        deploy(*cli.deploy)
        return
    root = EXP / "runs/dar/mx_scale" / cli.run
    lock = json.loads((root / "LOCKED.json").read_text())
    label, config, file = lock["step"], lock["quant_config"], Path(lock["file"])
    valid = json.loads((root / f"export_{label}" / "export.valid").read_text())
    record = json.loads((EXP / "runs/quantize" / f"m1_{config}.json").read_text())
    marker = json.loads((root / "snapshots" / f"{label}.json").read_text())
    snapshot = root / "snapshots" / f"{label}.pt"
    file_sha, snapshot_sha = sha256_of(file), sha256_of(snapshot)
    report = {"run": cli.run, "locked": {key: lock[key] for key in ("questions", "step", "quant_config", "sha256", "file")},
              "files": {"sha256_of_the_file": file_sha, "lock_equals_file": lock["sha256"] == file_sha,
                        "record_equals_file": record["sha256"] == file_sha, "export_valid_equals_file": valid["sha256"] == file_sha,
                        "record_file_is_the_locked_file": Path(record["file"]) == file,
                        "snapshot_sha256": snapshot_sha, "snapshot_equals_its_marker": marker["sha256"] == snapshot_sha,
                        "export_valid_names_the_snapshot": valid["snapshot_sha256"] == snapshot_sha,
                        "record": {key: record.get(key) for key in ("name", "rotation_tag", "weight", "activation", "kv", "rotation",
                                                                    "file_bytes", "logical_bytes", "training", "snapshot_sha256")}}}
    import dar_mx as mx
    import dar_mx_scale_dp as dp
    rl = dp.rl
    saved = torch.load(snapshot, map_location=rl.DEVICE, weights_only=False)
    policy = rl.Policy("m1", "mx0", lora=True)
    dp.load_parameters(policy, saved)
    policy.assert_whitelist()
    payload = torch.load(file, map_location=rl.DEVICE, weights_only=True)
    codes_equal = exponents_equal = decoded_equal = True
    differ, total = 0, 0
    with torch.no_grad():
        for layer, entry in enumerate(payload["layers"]):
            for short, long in dp.NAMES.items():
                codes, scale = mx.unpack(entry[long]["p"]), entry[long]["s"]
                live = policy.live[layer][short] if short in ("gate", "up") else policy.net.layers[layer][short][0]
                live_codes, live_scale, _ = mx.encode(policy.effective(layer, short) if short in ("gate", "up") else live)
                codes_equal &= bool(torch.equal(codes.to(live_codes.device), live_codes))
                exponents_equal &= bool(torch.equal(scale.to(live_scale.device), live_scale))
                value = mx.decode(codes, scale, torch.float64)
                decoded_equal &= bool(torch.equal(value, live))
                before = mx.decode(*policy.codes0[layer][short], torch.float64) if short in ("gate", "up") else live
                differ += int((value != before).sum())
                total += value.numel() if short in ("gate", "up") else 0
    report["state"] = {"snapshot_batches": saved["state"]["next_step"], "batches_of_the_lock": int(label[1:]),
                       "updates": saved["state"]["updates"], "rollouts": saved["state"]["rollouts"],
                       "generated_tokens": saved["state"]["generated_tokens"],
                       "codes_equal": codes_equal, "exponents_equal": exponents_equal, "decoded_weights_equal": decoded_equal,
                       "gate_up_weights": total, "weights_that_differ_from_mx0": differ, "identical_to_mx0": differ == 0}
    del policy, payload, saved
    torch.cuda.empty_cache()
    second = subprocess.run([sys.executable, str(Path(__file__).resolve()), "--run", cli.run, "--deploy", config, str(file)],
                            capture_output=True, text=True, cwd=EXP)
    line = next((row for row in second.stdout.splitlines() if row.startswith("DEPLOY ")), None)
    report["deployment"] = json.loads(line[7:]) if line else {"error": (second.stdout + second.stderr)[-1500:]}
    check = root / "final" / "load_check"
    check.mkdir(parents=True, exist_ok=True)
    rows = [json.loads(row) for row in open(EXP / "data/dar/mx_scale/m1_test8.jsonl")][:2]
    (check / "two.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rows))
    command = [sys.executable, "scripts/gen_eval.py", "--backend", "prismquant", "--model", "m1", "--checkpoint", "c0",
               "--quant-config", config, "--seed", "0", "--data", str((check / "two.jsonl").relative_to(EXP)), "--max-new-tokens", "256",
               "--batch-size", "2", "--out", str((check / f"gen_{int(time.time())}").relative_to(EXP))]
    third = subprocess.run(command, capture_output=True, text=True, cwd=EXP)
    traces = list((EXP / command[-1]).glob("traces*.jsonl"))
    generated = [json.loads(row)["n_tokens"] for path in traces for row in open(path)]
    report["load_command"] = {"command": " ".join(["$PQ_PYTHON", *command[1:]]), "environment": {key: os.environ.get(key) for key in ("RQ_FAST_RUNTIME", "RQ_ROOT")},
                              "exit": third.returncode, "rows": len(generated), "generated_tokens": generated,
                              "note": "two questions of the local test pool, 256 new tokens: a load check, not a score"}
    files, state, deployment = report["files"], report["state"], report["deployment"]
    report["verified"] = bool(files["lock_equals_file"] and files["record_equals_file"] and files["export_valid_equals_file"]
                              and files["record_file_is_the_locked_file"] and files["snapshot_equals_its_marker"]
                              and files["export_valid_names_the_snapshot"] and state["snapshot_batches"] == state["batches_of_the_lock"]
                              and state["codes_equal"] and state["exponents_equal"] and state["decoded_weights_equal"]
                              and deployment.get("module_weights_equal_to_the_decoded_payload") is True
                              and deployment.get("runtime", {}).get("mx", {}).get("sha256") == file_sha
                              and third.returncode == 0 and len(generated) == 2 and all(count > 0 for count in generated))
    report["written"] = time.strftime("%F %T")
    print(json.dumps(report, indent=1, default=str), flush=True)
    if not report["verified"]:
        (root / "final" / "VERIFY_FAILED.json").write_text(json.dumps(report, indent=1, default=str))
        raise SystemExit("[verify_dp_lock] the locked checkpoint is not verified")
    (root / "final" / "VERIFIED.json").write_text(json.dumps(report, indent=1, default=str))


if __name__ == "__main__":
    main()
