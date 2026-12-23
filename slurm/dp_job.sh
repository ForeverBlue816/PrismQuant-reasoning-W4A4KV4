#!/bin/bash
# One stage of the data-parallel M1 MX-WA RL line (docs/2026-12-23c, configs/dar/amendment_9.json) in one allocation:
#   dp_job.sh <marker|-> [VAR=VALUE ...] <arguments of docs/2026-12-23c/kit/dp.sh>
# The marker (a path under the project root) is written when the stage exits 0. A training stage that has not reached
# its target exits 75 in the kit: this wrapper ends with 0 and no marker, and the driver submits the identical command
# again. Any other failure keeps its exit code (the driver holds the job for a look).
set -uo pipefail
MARKER=$1; shift
export HF_HOME=/projects/nar/nar-validation/cache/huggingface HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_DATASETS_OFFLINE=1
export TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1 TMPDIR=/projects/river/tmp
export RQ_ROOT=/projects/nar/nar-validation/reasoning-w4a4kv4
export KIT=$RQ_ROOT/exp/docs/2026-12-23c/kit GPUS=4 GLOBAL_Q=16
export PQ_PYTHON=/projects/nar/nar-validation/venv/bin/python GRADER_PYTHON=/projects/river/envs/fq-reason/bin/python
while [[ "${1:-}" == *=* ]]; do export "$1"; shift; done
cd $RQ_ROOT/exp
# the evaluations use the runtime of the baselines (incremental KV once slurm/FAST_RUNTIME exists); the trainer sets its own
if [ -f slurm/FAST_RUNTIME ] && [ -z "${RQ_FAST_RUNTIME:-}" ]; then export RQ_FAST_RUNTIME=1; fi
OUT=runs/dar/mx_scale/dp_m1_g${GPUS}_q${GLOBAL_Q}_01
MODEL=$(scontrol show job "${SLURM_JOB_ID:-0}" 2>/dev/null | grep -o 'gres/gpu:[a-z0-9]*' | head -1 | cut -d: -f2)
echo "[dp_job] $(date -u +%FT%TZ) host=$(hostname) job=${SLURM_JOB_ID:-none} gpus=$(nvidia-smi --query-gpu=name --format=csv,noheader | sort | uniq -c | tr '\n' ';') commit=$(git rev-parse --short HEAD)"
echo "[dp_job] cmd: GPUS=$GPUS GLOBAL_Q=$GLOBAL_Q TRAIN_HOURS=${TRAIN_HOURS:-} EVAL_BATCH=${EVAL_BATCH:-} DEV_BATCH=${DEV_BATCH:-} bash $KIT/dp.sh $*"
if [ "$1" = train ]; then      # one GPU model for the whole run: the first training job fixes it
  mkdir -p "$OUT"
  [ -s "$OUT/gpu_model" ] || echo "$MODEL" > "$OUT/gpu_model"
  if [ "$(cat "$OUT/gpu_model")" != "$MODEL" ]; then echo "[dp_job] this run trains on $(cat "$OUT/gpu_model"), not $MODEL" >&2; exit 3; fi
fi
if [ "$1" = probe ]; then
  mkdir -p runs/dar/mx_scale/dp_checks
  bash "$KIT/dp.sh" "$@" 2>&1 | tee "runs/dar/mx_scale/dp_checks/probe_g${GPUS}_q${GLOBAL_Q}.job${SLURM_JOB_ID:-0}.log"
  CODE=${PIPESTATUS[0]}
else
  bash "$KIT/dp.sh" "$@"
  CODE=$?
fi
echo "[dp_job] $(date -u +%FT%TZ) exit $CODE"
if [ $CODE -eq 75 ]; then exit 0; fi
if [ $CODE -eq 0 ] && [ "$MARKER" != "-" ]; then mkdir -p "$(dirname "$MARKER")"; date -u +%FT%TZ > "$MARKER"; fi
exit $CODE
