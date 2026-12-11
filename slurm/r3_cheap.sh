#!/bin/bash
# Round 3 W0 and Addendum T forward passes, one GPU: two chains side by side.
#   chain A: W0(a,b) on the C1 calibration tokens, then N_eff of the BF16 traces (T2)
#   chain B: top-200 logit statistics (W0(c), T1) of the four M1 checkpoints
set -uo pipefail
export HF_HOME=/projects/nar/nar-validation/cache/huggingface HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_DATASETS_OFFLINE=1
export TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1 TMPDIR=/projects/river/tmp PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export RQ_ROOT=/projects/nar/nar-validation/reasoning-w4a4kv4
PY=/projects/nar/nar-validation/venv/bin/python
cd $RQ_ROOT/exp
echo "[job] $(date -u +%FT%TZ) job=${SLURM_JOB_ID:-none} gpu=$(nvidia-smi --query-gpu=name --format=csv,noheader | head -1)"
run() { echo "[job] $(date -u +%FT%TZ) cmd: $PY $*"; $PY "$@" || echo "[job] FAILED: $*"; }
(
  [ -f runs/round3/w0/w0_m1.json ] || run scripts/r3_w0.py --model m1 --tokens data/m1_c1_tokens_n32_l8192.pt --weights-out data/round3/m1_c1_w.pt --out runs/round3/w0/w0_m1.json
  [ -f runs/round3/theory/neff_m1_math500.json ] || run scripts/r2_swap.py neff --model m1 --traces runs/e1/m1_bf16 --out runs/round3/theory/neff_m1_math500.json
  [ -f runs/round3/theory/neff_m1_aime120.json ] || run scripts/r2_swap.py neff --model m1 --traces runs/aime/m1_bf16 --out runs/round3/theory/neff_m1_aime120.json
  [ -f runs/round3/theory/neff_m2_math500.json ] || run scripts/r2_swap.py neff --model m2 --traces runs/e1/m2_bf16 --chunk 256 --out runs/round3/theory/neff_m2_math500.json
) > logs/${SLURM_JOB_NAME:-r3cheap}-${SLURM_JOB_ID:-0}.a.out 2>&1 &
(
  for spec in "rtn rtn" "sym c0 --variant w4a4kv4_acttoken" "c0 c0" "c1 c1"; do
    set -- $spec; name=$1; shift
    [ -f runs/round3/top200/m1_prismquant_$name/DONE ] || run scripts/r3_top200.py --model m1 --checkpoint "$@" --inputs data/round2/m1_p1a.jsonl --out runs/round3/top200/m1_prismquant_$name
  done
) > logs/${SLURM_JOB_NAME:-r3cheap}-${SLURM_JOB_ID:-0}.b.out 2>&1 &
wait
echo "[job] $(date -u +%FT%TZ) finished"
