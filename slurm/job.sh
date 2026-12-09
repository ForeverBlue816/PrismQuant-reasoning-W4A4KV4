#!/bin/bash
# Generic wrapper: job.sh <pq|fq> <command...>   (pq = PrismQuant/BF16 env, fq = FlatQuant env)
set -euo pipefail
ENVNAME=$1; shift
export HF_HOME=/projects/nar/nar-validation/cache/huggingface HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_DATASETS_OFFLINE=1
export TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1 TMPDIR=/projects/river/tmp
export RQ_ROOT=/projects/nar/nar-validation/reasoning-w4a4kv4
if [ "$ENVNAME" = pq ]; then PY=/projects/nar/nar-validation/venv/bin/python
elif [ "$ENVNAME" = fq3 ]; then PY=/projects/river/envs/fq-reason-q3/bin/python
elif [ "$ENVNAME" = fqbw ]; then PY=/projects/river/envs/fq-reason-bw/bin/python   # fq env with torch 2.7.1+cu128 (Blackwell GPUs)
else PY=/projects/river/envs/fq-reason/bin/python; fi
cd $RQ_ROOT/exp
# Incremental KV runtime for PrismQuant jobs once slurm/FAST_RUNTIME exists (after scripts/test_fast_runtime.py passed)
if [ -f slurm/FAST_RUNTIME ] && [ -z "${RQ_FAST_RUNTIME:-}" ]; then export RQ_FAST_RUNTIME=1; fi
echo "[job] $(date -u +%FT%TZ) host=$(hostname) job=${SLURM_JOB_ID:-none} gpu=$(nvidia-smi --query-gpu=name --format=csv,noheader | head -1)"
echo "[job] cmd: $PY $*"
exec $PY "$@"
