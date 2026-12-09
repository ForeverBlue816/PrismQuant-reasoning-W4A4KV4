#!/bin/bash
# One job, one shard per GPU: job_multi.sh <pq|fq|fq3> <command...>
# "{S}" in the command is replaced by the shard index and "{N}" by the number of GPUs of the job.
set -uo pipefail
ENVNAME=$1; shift
export HF_HOME=/projects/nar/nar-validation/cache/huggingface HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_DATASETS_OFFLINE=1
export TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1 TMPDIR=/projects/river/tmp
export RQ_ROOT=/projects/nar/nar-validation/reasoning-w4a4kv4
if [ "$ENVNAME" = pq ]; then PY=/projects/nar/nar-validation/venv/bin/python
elif [ "$ENVNAME" = fq3 ]; then PY=/projects/river/envs/fq-reason-q3/bin/python
elif [ "$ENVNAME" = fqbw ]; then PY=/projects/river/envs/fq-reason-bw/bin/python   # fq env with torch 2.7.1+cu128 (Blackwell GPUs)
else PY=/projects/river/envs/fq-reason/bin/python; fi
cd $RQ_ROOT/exp
mapfile -t GPUS < <(nvidia-smi --query-gpu=index --format=csv,noheader)
N=${#GPUS[@]}
echo "[job] $(date -u +%FT%TZ) job=${SLURM_JOB_ID:-none} gpus=$N $(nvidia-smi --query-gpu=name --format=csv,noheader | head -1)"
PIDS=()
for S in $(seq 0 $((N - 1))); do
  ARGS=(); for A in "$@"; do A=${A//\{S\}/$S}; ARGS+=("${A//\{N\}/$N}"); done
  LOG=logs/${SLURM_JOB_NAME:-multi}-${SLURM_JOB_ID:-0}.s$S.out
  echo "[job] shard $S cmd: $PY ${ARGS[*]}  (log $LOG)"
  CUDA_VISIBLE_DEVICES=${GPUS[$S]} $PY "${ARGS[@]}" > "$LOG" 2>&1 &
  PIDS+=($!)
done
FAIL=0
for P in "${PIDS[@]}"; do wait $P || FAIL=1; done
echo "[job] $(date -u +%FT%TZ) finished fail=$FAIL"
exit $FAIL
