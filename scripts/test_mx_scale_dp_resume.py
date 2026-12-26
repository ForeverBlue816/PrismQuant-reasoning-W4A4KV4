#!/usr/bin/env python3
"""GPU test of scripts/dar_mx_scale_dp.py before the long job: interruption and resume, snapshot, separate export.

Short rollouts (1,024 new tokens) on a test pool that shares no question with the training or development pool; its own
directories; nothing of the real line is read or written.
  A  two batches without interruption
  B  batch 0, process ends; batch 1 is sampled, the process is killed before the update; a third process resumes
  -> B reused the saved rollouts of batch 1, used every question once and has consistent counters and snapshots; A and B
     are compared (CUDA backward passes are not bitwise reproducible, so equality of the parameters is reported, the
     pass condition is that batch 0, which starts from identical parameters, gives the same rollouts and the same update
     up to 1e-9)
  export of B's snapshot b002 in a separate process: valid, and the training state file is unchanged
"""
import hashlib, json, os, subprocess, sys, time

import torch
from pathlib import Path

EXP = Path(__file__).resolve().parents[1]
PY, SCRIPT = sys.executable, str(EXP / "scripts/dar_mx_scale_dp.py")
POOL, RECORD = "data/dar/mx_scale/m1_test8.jsonl", "configs/dar/mx_scale_pool_m1_test8.json"
BASE = ["--global-questions","4","--replay-devices","1","--model", "m1", "--pool", POOL, "--pool-record", RECORD, "--max-batches", "2", "--max-new", "8192", "--snapshots", "1", "2",
        "--line", "3", "--hours", "3", "--steps", "train"]


def run(out, *extra, env=None, expect=0):
    code = subprocess.run([PY, SCRIPT, *BASE, "--out", out, *extra], cwd=EXP, env={**os.environ, **(env or {})}).returncode
    assert code == expect, (out, extra, code)


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    root = "runs/dar/mx_scale/dp_test_resume"
    if (EXP/root/"PASSED").exists():
        return
    if (EXP/root).exists():
        raise RuntimeError("Existing unfinished test. Inspect and archive the test output before retrying.")
    report = {"started": time.strftime("%F %T")}
    for name in ("dp_test_a", "dp_test_b"):
        (EXP / root / name).mkdir(parents=True, exist_ok=True)
        (EXP / root / name / "selftest.PASSED").write_text("test directory: the self-test of the real line is separate")
    one = os.environ.get("CUDA_VISIBLE_DEVICES", "0").split(",")[0]
    single = {"CUDA_VISIBLE_DEVICES": one}
    run(f"{root}/dp_test_a", env=single)
    run(f"{root}/dp_test_b", "--stop-at", "1", env=single)
    run(f"{root}/dp_test_b", env={**single, "MXSCALE_TEST_DIE_AFTER_SAMPLING": "1"}, expect=17)
    before = sha(EXP / root / "dp_test_b/rollouts/b0001.json")
    run(f"{root}/dp_test_b", env=single)
    logs = {name: json.loads((EXP / root / name / "train_log.json").read_text()) for name in ("dp_test_a", "dp_test_b")}
    report["parameters_after_two_batches"] = {name: logs[name][-1]["parameters_sha256_after"] for name in logs}
    report["resume_equals_uninterrupted"] = logs["dp_test_a"][-1]["parameters_sha256_after"] == logs["dp_test_b"][-1]["parameters_sha256_after"]
    report["rollouts_of_the_killed_batch_reused"] = before == sha(EXP / root / "dp_test_b/rollouts/b0001.json")
    report["updates"] = {name: logs[name][-1]["effective_updates_so_far"] for name in logs}
    rollouts = {name: [json.loads((EXP / root / name / f"rollouts/b{step:04d}.json").read_text())["rollouts"] for step in (0, 1)] for name in logs}
    report["same_rollouts"] = [[r["tokens"] for r in rollouts["dp_test_a"][step]] == [r["tokens"] for r in rollouts["dp_test_b"][step]] for step in (0, 1)]
    first = {name: torch.load(EXP / root / name / "snapshots/b001.pt", map_location="cpu", weights_only=False) for name in logs}
    report["batch0_update_max_abs_diff"] = max(float((first["dp_test_a"][key][layer][short] - first["dp_test_b"][key][layer][short]).abs().max())
                                               for key in ("a", "b") for layer in range(len(first["dp_test_a"]["a"])) for short in ("gate", "up"))
    report["batch0_had_an_update"] = bool(logs["dp_test_a"][0]["effective_update"] and logs["dp_test_b"][0]["effective_update"])
    # configs/dar/amendment_9a.json: the update that is compared is the one of batch 0 or, if batch 0 gave no reward
    # difference, the one of batch 1 (in B that batch is sampled by the killed process and replayed by the resumed one)
    updated = [bool(logs["dp_test_a"][step]["effective_update"] and logs["dp_test_b"][step]["effective_update"]) for step in (0, 1)]
    report["update_checked_on_batch"] = 0 if updated[0] else 1 if updated[1] else None
    last = {name: torch.load(EXP / root / name / "snapshots/b002.pt", map_location="cpu", weights_only=False) for name in logs}
    report["final_update_max_abs_diff"] = max(float((last["dp_test_a"][key][layer][short] - last["dp_test_b"][key][layer][short]).abs().max())
                                              for key in ("a", "b") for layer in range(len(last["dp_test_a"]["a"])) for short in ("gate", "up"))
    report["replay_minutes"] = {name: [entry.get("replay_minutes") for entry in logs[name]] for name in logs}
    report["gpu"] = torch.cuda.get_device_name(0)
    final = torch.load(EXP / root / "dp_test_b/state.pt", map_location="cpu", weights_only=False)["state"]
    used = [uid for entry in final["log"] for uid in entry["questions"]]
    report["b_state"] = {"next_step": final["next_step"], "questions_used_once": len(used) == len(set(used)) == 8, "updates": final["updates"],
                         "updates_equal_batches_with_signal": final["updates"] == sum(e["effective_update"] for e in final["log"]),
                         "rollouts": final["rollouts"], "snapshot_b002_is_the_state": sha(EXP / root / "dp_test_b/snapshots/b002.pt") == sha(EXP / root / "dp_test_b/state.pt")}
    report["counters_equal"] = bool(final["next_step"] == 2 and final["rollouts"] == 32 and report["b_state"]["questions_used_once"]
                                    and report["b_state"]["updates_equal_batches_with_signal"] and report["b_state"]["snapshot_b002_is_the_state"])
    state = sha(EXP / root / "dp_test_b/state.pt")
    code = subprocess.run([PY, SCRIPT, "--model", "m1", "--out", f"{root}/dp_test_b", "--steps", "snapshot-export", "--snapshot", "2",
                           "--export-prefix", "dptestresume"], cwd=EXP, env={**os.environ, **single}).returncode
    export = json.loads((EXP / root / "dp_test_b/export_b002/export.json").read_text()) if (EXP / root / "dp_test_b/export_b002/export.json").exists() else {}
    report["export"] = {"exit": code, "valid": export.get("valid"), "valid_file": (EXP / root / "dp_test_b/export_b002/export.valid").exists(),
                        "training_state_unchanged": state == sha(EXP / root / "dp_test_b/state.pt"),
                        "no_DONE_in_training_directory": not (EXP / root / "dp_test_b/DONE").exists(),
                        "float32_runtime_against_float64": export.get("float32_runtime_against_float64"),
                        "change_against_mx0": export.get("change_against_mx0")}
    checked = report["update_checked_on_batch"]
    report["passed"] = bool(report["same_rollouts"][0] and report["batch0_update_max_abs_diff"] < 1e-9 and checked is not None
                            and report["same_rollouts"][checked] and (checked == 0 or report["final_update_max_abs_diff"] < 1e-9)
                            and report["rollouts_of_the_killed_batch_reused"] and report["counters_equal"]
                            and report["export"]["exit"] == 0 and report["export"]["valid"] and report["export"]["valid_file"]
                            and report["export"]["training_state_unchanged"] and report["export"]["no_DONE_in_training_directory"])
    (EXP / root / "report.json").write_text(json.dumps(report, indent=1))
    print(json.dumps(report, indent=1))
    if not report["passed"]:
        raise SystemExit("[test_mx_scale_gpu] failed")
    (EXP / root / "PASSED").write_text(time.strftime("%F %T"))


if __name__ == "__main__":
    main()
