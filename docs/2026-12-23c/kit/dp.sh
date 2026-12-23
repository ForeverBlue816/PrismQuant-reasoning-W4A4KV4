#!/usr/bin/env bash
# Run one command per allocation, from the root of the checked-out project.
# This wrapper does not request cluster resources, modify cron or stop other jobs.
set -euo pipefail
KIT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
P="${PQ_PYTHON:-/projects/nar/nar-validation/venv/bin/python}"
G="${GRADER_PYTHON:-/projects/river/envs/fq-reason/bin/python}"
N="${GPUS:-4}"
Q="${GLOBAL_Q:-16}"
case "$N-$Q" in 4-4|4-16|8-16|8-32) ;; *) echo 'Allowed GPUS-GLOBAL_Q are 4-4, 4-16, 8-16, 8-32' >&2; exit 2;; esac
RUN="dp_m1_g${N}_q${Q}_01"
OUT="runs/dar/mx_scale/$RUN"
CMD=scripts/dar_mx_scale_dp.py
MAX=$((1024/Q))
S=( $((64/Q)) $((256/Q)) $((512/Q)) $((768/Q)) $MAX )
function mxdp_step_for_questions() {
  case "$1" in 64|256|512|768|1024) B=$(($1/Q));; *) echo 'Use a scheduled question count' >&2; exit 2;; esac
  printf -v LABEL 'b%03d' "$B"
}
function mxdp_check_export() {
  test -f "$OUT/export_$LABEL/export.valid"
  test -s "runs/quantize/m1_mxwa_${RUN}_${LABEL}.json"
}
function mxdp_grade_complete() {
  "$G" scripts/finalize_run.py "$1" --expected "$2"
  "$P" -c 'import json,sys; s=json.load(open(sys.argv[1]+"/summary.json")); assert s["complete"] and s["n"]==int(sys.argv[2])' "$1" "$2"
}
case "${1:-help}" in
  setup)
    "$P" "$KIT/install_dp.py" --repo .
    "$P" "$KIT/test_plan.py" --repo .
    "$P" "$KIT/test_select.py"
    "$P" "$KIT/test_report.py"
    "$P" "$KIT/make_resume_test.py" ;;
  resume-test)
    "$P" scripts/test_mx_scale_dp_resume.py ;;
  compare)
    "$P" "$KIT/report_dp.py" --root "$OUT" --set "$2" --bf16 "$3" --mx0 "$4" ;;
  probe)
    "$P" "$KIT/probe_dp.py" --gpus "$N" --questions-per-gpu $((Q/N)) --tokens "${PROBE_TOKENS:-128}" ;;
  train)
    mxdp_step_for_questions "${2:?use train 512 or train 1024}"
    if (( $2>512 )); then test -f "$OUT/GO_SECOND_HALF.json"; fi
    "$P" "$CMD" --model m1 --name mx0 --line 4 --pool data/dar/mx_scale/m1_train.jsonl \
      --pool-record configs/dar/mx_scale_pool_m1.json --global-questions "$Q" --replay-devices "$N" \
      --max-batches "$MAX" --stop-at "$B" --snapshots "${S[@]}" --hours "${TRAIN_HOURS:-11}" --out "$OUT"
    if [[ ! -e "$OUT/stage_$LABEL.DONE" ]]; then
      echo "Stage incomplete; resume with the identical train command under the next allocation." >&2; exit 75
    fi ;;
  export)
    mxdp_step_for_questions "${2:?expected question count}"
    test -s "$OUT/snapshots/$LABEL.json"
    "$P" "$CMD" --steps snapshot-export --snapshot "$B" --model m1 --export-prefix "$RUN" --out "$OUT"
    mxdp_check_export ;;
  dev)
    if [[ "$2" == mx0 ]]; then
      CONFIG=mxwa_mx0
    else
      mxdp_step_for_questions "$2"; mxdp_check_export
      CONFIG="mxwa_${RUN}_${LABEL}"
    fi
    DIR="$OUT/dev/q$2"
    "$P" scripts/gen_eval.py --backend prismquant --model m1 --checkpoint c0 --quant-config "$CONFIG" \
      --seed 0 --data data/dar/mx_scale/m1_dev64.jsonl --max-new-tokens 8192 --batch-size "${DEV_BATCH:-64}" --out "$DIR"
    mxdp_grade_complete "$DIR" 64 ;;
  select)
    "$P" "$KIT/select_dp.py" --run "$RUN" --questions "$Q" ;;
  eval)
    LOCK="$OUT/LOCKED.json"; test -s "$LOCK"
    read -r CONFIG < <("$P" -c 'import json,sys; print(json.load(open(sys.argv[1]))["quant_config"])' "$LOCK")
    case "$2" in
      aime120) DATA=data/aime120.jsonl; BS=30;;
      math500) DATA=math500; BS=16;;
      dev32) DATA=data/dar/m1_free_generation_dev.jsonl; BS=32;;
      *) exit 2 ;;
    esac
    "$P" scripts/gen_eval.py --backend prismquant --model m1 --checkpoint c0 --quant-config "$CONFIG" \
      --seed 0 --data "$DATA" --max-new-tokens 32768 --shard "${3:-0/1}" --batch-size "${EVAL_BATCH:-$BS}" --out "$OUT/final/$2" ;;
  grade)
    case "$2" in
      aime120) COUNT=120;; math500) COUNT=500;; dev32) COUNT=32;; *) exit 2;;
    esac
    mxdp_grade_complete "$OUT/final/$2" "$COUNT" ;;
  *) echo 'Usage: bash dp.sh setup|resume-test|probe|train Q|export Q|dev Q|select|eval SET [i/n]|grade SET|compare SET BF16_DIR MX0_DIR'; exit 2 ;;
esac
