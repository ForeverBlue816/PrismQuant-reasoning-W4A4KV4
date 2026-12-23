"""Adapt the upstream single-device interruption/export test to the sharded trainer.
The separate probe tests the multi-GPU path at the production local batch shape.
"""
from pathlib import Path
import hashlib
from install_dp import replace
f=Path("scripts/test_mx_scale_gpu.py")
src=f.read_text()
if hashlib.sha256(src.encode()).hexdigest()!="a8b07bd5f97b63b7f7e3202e0007e62911a79272c72d6869960b70f041bef8db":
    raise SystemExit("Port the resume test on the new revision")
src=src.replace("scripts/dar_mx_scale.py","scripts/dar_mx_scale_dp.py")
src=replace(src,'BASE = [','BASE = ["--global-questions","4","--replay-devices","1",')
src=replace(src,'root = "runs/dar/mx_scale/test_resume"','''root = "runs/dar/mx_scale/dp_test_resume"
    if (EXP/root/"PASSED").exists():
        return
    if (EXP/root).exists():
        raise RuntimeError("Existing unfinished test. Inspect and archive the test output before retrying.")''')
# A distinct test-only location for every branch, including all rollouts.
src=src.replace('for name in ("a", "b")','for name in ("dp_test_a", "dp_test_b")')
src=src.replace('["a"]','["dp_test_a"]').replace('["b"]','["dp_test_b"]')
# These are parameter group names, not output paths.
src=src.replace('["dp_test_a"]["dp_test_a"]','["dp_test_a"]["a"]')
src=src.replace('f"{root}/a"','f"{root}/dp_test_a"').replace('f"{root}/b"','f"{root}/dp_test_b"')
src=src.replace('"b/','"dp_test_b/').replace('"skytest"','"dptestresume"')
a=src.index('    if len(os.environ.get("CUDA_VISIBLE_DEVICES"')
b=src.index('    report["passed"]',a)
src=src[:a]+src[b:]
dst=f.with_name("test_mx_scale_dp_resume.py")
compile(src,str(dst),"exec")
if dst.exists() and dst.read_text()!=src:
    raise SystemExit(f"Not overwriting {dst}")
if not dst.exists():
    with dst.open("x") as handle:
        handle.write(src)
print(dst)
