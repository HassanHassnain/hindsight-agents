#!/usr/bin/env bash
# Drive the Hindsight SWE-bench repair pipeline from 0/40 to a measured resolved rate
# on Apple silicon (MLX). Phases:
#
#   ceiling  Gold-patch sweep through the official Docker evaluator. Measures how many of
#            the repair targets can resolve offline AT ALL (the real denominator) and writes
#            the winnable-offline instance ids to resolvable_ids.txt.   [Docker, no model]
#   model    Pre-download the MLX coder model.                          [network/disk]
#   repair   Best-of-N repair generation on the winnable subset.        [MLX, no Docker]
#   eval     Official Docker evaluation of the generated predictions.   [Docker, no model]
#   all      ceiling -> repair -> eval
#
# Memory note (critical on a 24 GB Mac): the colima VM and a 7B-32B MLX model cannot both
# hold memory at once. The repair phase stops colima to free RAM for the model; the eval
# phase restarts it. Images built during the ceiling phase persist on the colima VM disk,
# so no rebuild is needed.
#
# Override any default via env, e.g.:
#   HINDSIGHT_REPAIR_MLX_MODEL=mlx-community/Qwen2.5-Coder-7B-Instruct-4bit \
#   NUM_SAMPLES=3 IDS_FILE=reports/swebench_forensics/fast_signal_ids.txt \
#   scripts/resolve_swebench.sh repair
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

PY="${PY:-$ROOT/.venv/bin/python}"
export HF_HOME="${HF_HOME:-$ROOT/.cache/huggingface}"

MODEL="${HINDSIGHT_REPAIR_MLX_MODEL:-mlx-community/Qwen2.5-Coder-14B-Instruct-4bit}"
NUM_SAMPLES="${NUM_SAMPLES:-5}"
TEMPERATURE="${TEMPERATURE:-0.6}"
MAX_TOKENS="${MAX_TOKENS:-2048}"
TIMEOUT="${TIMEOUT:-1800}"
PER_FILE_CHARS="${PER_FILE_CHARS:-8000}"
MAX_CONTEXT_FILES="${MAX_CONTEXT_FILES:-6}"
COLIMA_CPU="${COLIMA_CPU:-8}"
COLIMA_MEM="${COLIMA_MEM:-16}"
COLIMA_DISK="${COLIMA_DISK:-150}"
EVAL_WORKERS="${EVAL_WORKERS:-4}"

OUT="reports/swebench_forensics"
CEIL_DIR="$OUT/gold_ceiling"
REPAIR_DIR="$OUT/repair_mlx_coder"
RESOLVABLE="$CEIL_DIR/resolvable_ids.txt"
# Which instance ids to repair. Defaults to the ceiling's winnable subset; override IDS_FILE
# (e.g. reports/swebench_forensics/repair_targets_priority.txt) for a fast first signal.
IDS_FILE="${IDS_FILE:-$RESOLVABLE}"

log() { printf '\n=== %s ===\n' "$*"; }

colima_up() {
  if ! colima status >/dev/null 2>&1; then
    log "starting colima (${COLIMA_CPU} cpu / ${COLIMA_MEM}GB RAM / ${COLIMA_DISK}GB disk)"
    colima start --cpu "$COLIMA_CPU" --memory "$COLIMA_MEM" --disk "$COLIMA_DISK"
  fi
  docker info >/dev/null 2>&1 || { echo "docker daemon not reachable after colima start" >&2; exit 1; }
}

colima_down() {
  if colima status >/dev/null 2>&1; then
    log "stopping colima to free RAM for the MLX model (built images persist)"
    colima stop
  fi
}

phase_ceiling() {
  log "PHASE ceiling - gold-patch offline-resolvable sweep (Docker)"
  colima_up
  "$PY" -m hindsight.eval.swebench_gold_ceiling \
    --out "$CEIL_DIR/predictions.jsonl" \
    --report-dir "$CEIL_DIR" \
    --resolved-ids-out "$RESOLVABLE" \
    --run-evaluation --run-id gold_ceiling --max-workers "$EVAL_WORKERS"
  log "winnable-offline ids -> $RESOLVABLE"
  cat "$RESOLVABLE" 2>/dev/null || true
}

phase_model() {
  log "PHASE model - ensuring MLX model is present: $MODEL"
  "$PY" -c "from huggingface_hub import snapshot_download; print(snapshot_download('$MODEL'))"
}

phase_repair() {
  log "PHASE repair - best-of-${NUM_SAMPLES} MLX generation on winnable subset"
  [ -f "$IDS_FILE" ] || { echo "missing ids file: $IDS_FILE (run 'ceiling' first or set IDS_FILE)" >&2; exit 1; }
  colima_down
  phase_model
  HINDSIGHT_REPAIR_MLX_MODEL="$MODEL" "$PY" -m hindsight.eval.swebench_repair_agent \
    --instance-ids-file "$IDS_FILE" \
    --out-dir "$REPAIR_DIR" \
    --prediction-out "$REPAIR_DIR/predictions.jsonl" \
    --num-samples "$NUM_SAMPLES" \
    --temperature "$TEMPERATURE" \
    --max-tokens "$MAX_TOKENS" \
    --per-file-char-limit "$PER_FILE_CHARS" \
    --max-context-files "$MAX_CONTEXT_FILES" \
    --timeout "$TIMEOUT" \
    --apply-check
  log "predictions -> $REPAIR_DIR/predictions.jsonl"
}

phase_eval() {
  log "PHASE eval - official Docker evaluation of generated predictions"
  [ -s "$REPAIR_DIR/predictions.jsonl" ] || { echo "no predictions at $REPAIR_DIR/predictions.jsonl (run 'repair' first)" >&2; exit 1; }
  colima_up
  "$PY" -m swebench.harness.run_evaluation \
    --dataset_name princeton-nlp/SWE-bench --split test \
    --predictions_path "$REPAIR_DIR/predictions.jsonl" \
    --run_id hindsight_repair_mlx --max_workers "$EVAL_WORKERS"
  local summary="hindsight-repair-agent.hindsight_repair_mlx.json"
  if [ -f "$summary" ]; then
    log "RESULT"
    "$PY" - "$summary" <<'PY'
import json, sys
d = json.load(open(sys.argv[1]))
print(f"resolved: {len(d.get('resolved_ids', []))} / {d.get('completed_instances', '?')} completed "
      f"({d.get('submitted_instances','?')} submitted)")
print("resolved_ids:", d.get("resolved_ids", []))
PY
  fi
}

case "${1:-all}" in
  ceiling) phase_ceiling ;;
  model)   phase_model ;;
  repair)  phase_repair ;;
  eval)    phase_eval ;;
  all)     phase_ceiling; phase_repair; phase_eval ;;
  *) echo "usage: $0 {ceiling|model|repair|eval|all}" >&2; exit 2 ;;
esac
