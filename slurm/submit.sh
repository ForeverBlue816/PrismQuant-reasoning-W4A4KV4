#!/bin/bash
# submit.sh <name> <gpu-model> <time> <qos> <pq|fq> <command...> ; logs the exact command
set -euo pipefail
NAME=$1; GPU=$2; TIME=$3; QOS=$4; shift 4
cd /projects/nar/nar-validation/reasoning-w4a4kv4/exp
BAD=$(sort -u logs/bad_nodes 2>/dev/null | paste -sd, || true)      # nodes whose GPU check in job.sh failed; one name per line
OUT=$(sbatch --parsable --requeue ${BAD:+--exclude=$BAD} --gres=gpu:$GPU:1 --time $TIME --qos $QOS --job-name $NAME --output logs/$NAME-%j.out slurm/job.sh "$@")
echo "$(date -u +%FT%TZ) job=$OUT name=$NAME gpu=$GPU qos=$QOS commit=$(git rev-parse --short HEAD 2>/dev/null || echo none) cmd: $*" | tee -a logs/commands.log
