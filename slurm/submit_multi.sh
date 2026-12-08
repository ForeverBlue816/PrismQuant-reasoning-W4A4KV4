#!/bin/bash
# submit_multi.sh <name> <gpu-model> <n-gpus> <time> <qos> <pq|fq|fq3> <command with {S}/{N}...>
set -euo pipefail
NAME=$1; GPU=$2; NGPU=$3; TIME=$4; QOS=$5; shift 5
cd /projects/nar/nar-validation/reasoning-w4a4kv4/exp
OUT=$(sbatch --parsable --requeue --gres=gpu:$GPU:$NGPU --time $TIME --qos $QOS --job-name $NAME --output logs/$NAME-%j.out slurm/job_multi.sh "$@")
echo "$(date -u +%FT%TZ) job=$OUT name=$NAME gpu=$GPU x$NGPU qos=$QOS commit=$(git rev-parse --short HEAD 2>/dev/null || echo none) cmd: $*" | tee -a logs/commands.log
