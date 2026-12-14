#!/usr/bin/env bash
# Overnight pipeline: download -> backtest -> train-models -> finalize
# -> fetch-fixtures -> predict-fixtures -> settle -> reliability
# (-> update-snapshot). Resumable: per-league parts in clean-data/parts/
# are reused on rerun unless FRESH=1. Logs to logs/overnight-<timestamp>.log.
#
# Usage:
#   scripts/overnight_run.sh                  # fresh full run
#   FRESH=0 scripts/overnight_run.sh          # resume: only leagues without parts
#   DRY_RUN=1 scripts/overnight_run.sh        # print commands, execute nothing
#   LEAGUES=E0,SP1 FROM_SEASON=2014 scripts/overnight_run.sh
#   nohup scripts/overnight_run.sh >/dev/null 2>&1 &   # survive terminal close
#
# Env knobs:
#   ODDS_FETCH=0        do not price with The Odds API (default 1 when a key
#                       is configured in .env; still skipped without a key)
#   SETTLE=0            skip settling finished predictions in the ledger
#   GUARDIAN_FETCH=0    skip refreshing fixtures from the Guardian
#   FETCH_RETRIES=2     retries for fetch-fixtures (default 2, delay
#                       FETCH_RETRY_DELAY seconds, default 60)
#   UPDATE_SNAPSHOT=1   also refresh the Vercel snapshot files (publishing
#                       still needs commit + redeploy; default off so a
#                       weekly run never dirties the working tree)
set -u
set -o pipefail

cd "$(dirname "$0")/.." || exit 2

# Optional local secrets (gitignored .env with e.g. THE_ODDS_API_KEY=...)
if [ -f .env ]; then
  set -a
  # shellcheck disable=SC1091
  . ./.env
  set +a
fi

FROM_SEASON="${FROM_SEASON:-1314}"
LEAGUES="${LEAGUES:-E0,E1,E2,SP1,D1,I1,F1,N1,B1,P1}"
FRESH="${FRESH:-1}"
SKIP_DOWNLOAD="${SKIP_DOWNLOAD:-0}"
DRY_RUN="${DRY_RUN:-0}"
ODDS_FETCH="${ODDS_FETCH:-1}"
FETCH_RETRIES="${FETCH_RETRIES:-2}"
FETCH_RETRY_DELAY="${FETCH_RETRY_DELAY:-60}"
CLEAN_DIR="${CLEAN_DIR:-clean-data}"
MODELS_DIR="${MODELS_DIR:-models}"
FIXTURES_FILE="${FIXTURES_FILE:-soccer-data/fixtures.csv}"

mkdir -p logs
# Log retention: drop overnight logs older than 30 days.
find logs -name 'overnight-*.log' -mtime +30 -delete 2>/dev/null || true
LOG="logs/overnight-$(date +%Y%m%d-%H%M%S).log"
exec > >(tee -a "$LOG") 2>&1

# Single-instance lock: a second concurrent run skips cleanly instead of
# racing train-models/predict-fixtures (shared with any future daily job).
# AUTOMATION_LOCK overrides the path (used by tests to avoid clashing with
# a lock held by a parent automation process).
LOCK_FILE="${AUTOMATION_LOCK:-logs/.automation.lock}"
exec 9>"$LOCK_FILE"
if ! flock -n 9; then
  echo "SKIPPED $(date '+%F %T'): another automation run holds $LOCK_FILE"
  exit 0
fi

if command -v uv >/dev/null 2>&1; then
  CMD=(uv run football-predictions)
  PYCMD=(uv run python)
elif [ -x /usr/bin/uv ]; then
  CMD=(/usr/bin/uv run football-predictions)
  PYCMD=(/usr/bin/uv run python)
elif [ -x .venv/bin/football-predictions ]; then
  CMD=(.venv/bin/football-predictions)
  PYCMD=(.venv/bin/python)
else
  echo "ERROR: uv not found and .venv/bin/football-predictions missing — run: uv sync"
  exit 2
fi

FAILED_STEPS=()
_run_once() {
  local name="$1"; shift
  echo ""
  echo "=== STEP: $name  ($(date '+%F %T')) ==="
  echo "+ $*"
  if [ "$DRY_RUN" = "1" ]; then
    echo "[dry-run] skipped"
    return 0
  fi
  local start rc dur
  start=$(date +%s)
  "$@"
  rc=$?
  dur=$(( $(date +%s) - start ))
  if [ "$rc" -ne 0 ]; then
    echo "STEP $name FAILED rc=$rc (${dur}s)"
    return "$rc"
  fi
  echo "STEP $name OK (${dur}s)"
  return 0
}
run_step() {
  local name="$1"; shift
  if ! _run_once "$name" "$@"; then
    FAILED_STEPS+=("$name")
  fi
  return 0
}
# Retry wrapper for transient network steps (Guardian fetch): a single DNS
# blip must not fail the whole run. Total attempts = FETCH_RETRIES + 1.
run_step_retry() {
  local name="$1"; shift
  local attempt
  for attempt in $(seq 1 $((FETCH_RETRIES + 1))); do
    if _run_once "$name" "$@"; then
      return 0
    fi
    if [ "$attempt" -le "$FETCH_RETRIES" ]; then
      echo "$name failed (attempt $attempt) — retrying in ${FETCH_RETRY_DELAY}s"
      [ "$DRY_RUN" = "1" ] || sleep "$FETCH_RETRY_DELAY"
    fi
  done
  FAILED_STEPS+=("$name")
  return 0
}
step_failed() {
  local failed
  for failed in ${FAILED_STEPS[@]+"${FAILED_STEPS[@]}"}; do
    if [ "$failed" = "$1" ]; then
      return 0
    fi
  done
  return 1
}

echo "football-predictions overnight run"
echo "started $(date '+%F %T')  log=$LOG"
echo "FROM_SEASON=$FROM_SEASON LEAGUES=$LEAGUES FRESH=$FRESH DRY_RUN=$DRY_RUN SKIP_DOWNLOAD=$SKIP_DOWNLOAD"
START_TS=$(date +%s)

# 1) Download / refresh season data (valid cached files are skipped).
if [ "$SKIP_DOWNLOAD" = "1" ]; then
  echo "=== STEP: download SKIPPED (SKIP_DOWNLOAD=1) ==="
else
  run_step download "${CMD[@]}" download --leagues "$LEAGUES" --from-season "$FROM_SEASON"
fi

# 2) Backtest. FRESH=1 reruns every league; FRESH=0 resumes leagues whose
#    predictions part is missing, then finalizes from all parts present.
BT_LEAGUES="$LEAGUES"
FRESH_ARGS=()
if [ "$FRESH" = "1" ]; then
  FRESH_ARGS=(--fresh)
else
  MISSING=""
  IFS=',' read -ra LEAGUE_ARR <<< "$LEAGUES"
  for div in "${LEAGUE_ARR[@]}"; do
    if [ ! -s "$CLEAN_DIR/parts/${div}_predictions.csv" ]; then
      MISSING="${MISSING:+$MISSING,}$div"
    fi
  done
  BT_LEAGUES="$MISSING"
  if [ -z "$BT_LEAGUES" ]; then
    echo "=== STEP: backtest SKIPPED (all league parts present; FRESH=0) ==="
  fi
fi
if [ -n "$BT_LEAGUES" ]; then
  # shellcheck disable=SC2086
  run_step backtest "${CMD[@]}" backtest --leagues "$BT_LEAGUES" --from-season "$FROM_SEASON" \
    --clean-dir "$CLEAN_DIR" --no-download ${FRESH_ARGS[@]+"${FRESH_ARGS[@]}"}
fi

# 3) Train + persist full models for every configured league.
run_step train-models "${CMD[@]}" train-models --leagues "$LEAGUES" --models-dir "$MODELS_DIR"

# 4) Assemble final outputs/metrics from parts (idempotent). Must precede
#    predict-fixtures: finalize writes fixture_predictions.csv from parts
#    (empty when the source has no future fixtures), so the manual batch
#    predictions are written last and survive.
run_step finalize "${CMD[@]}" finalize --clean-dir "$CLEAN_DIR"

# 4b) Refresh fixtures from the Guardian (GUARDIAN_FETCH=0 to skip), with
#     retries for transient network failures.
if [ "${GUARDIAN_FETCH:-1}" = "1" ]; then
  run_step_retry fetch-fixtures "${CMD[@]}" fetch-fixtures --days "${FIXTURE_DAYS:-7}" --out "$FIXTURES_FILE"
fi

# 5) Batch-predict the fixture list, if present. Enrich with The Odds API
#    consensus prices when ODDS_FETCH=1 (the default) and a key is configured.
#    If this run's fixture fetch failed, skip instead of silently re-predicting
#    a stale fixtures file (GUARDIAN_FETCH=0 means the file is deliberate).
ODDS_ARGS=()
if [ "$ODDS_FETCH" = "1" ] && [ -n "${THE_ODDS_API_KEY:-}" ]; then
  ODDS_ARGS=(--odds)
fi
if [ "${GUARDIAN_FETCH:-1}" = "1" ] && step_failed fetch-fixtures; then
  echo "=== STEP: predict-fixtures SKIPPED (fetch-fixtures failed; $FIXTURES_FILE may be stale) ==="
elif [ -f "$FIXTURES_FILE" ]; then
  if [ -n "$(find "$FIXTURES_FILE" -mmin +2880 2>/dev/null)" ]; then
    echo "WARNING: $FIXTURES_FILE is older than 48h — predictions below may be stale"
  fi
  # shellcheck disable=SC2086
  run_step predict-fixtures "${CMD[@]}" predict-fixtures --file "$FIXTURES_FILE" \
    --clean-dir "$CLEAN_DIR" --models-dir "$MODELS_DIR" ${ODDS_ARGS[@]+"${ODDS_ARGS[@]}"}
else
  echo "=== STEP: predict-fixtures SKIPPED (no $FIXTURES_FILE) ==="
fi

# 5b) Settle finished predictions in the ledger and write the evaluation
#     summary (SETTLE=0 to skip).
if [ "${SETTLE:-1}" != "1" ]; then
  echo "=== STEP: settle SKIPPED (SETTLE != 1) ==="
elif [ -f prediction_log.csv ]; then
  run_step settle "${CMD[@]}" evaluate-predictions --ledger prediction_log.csv \
    --data-root soccer-data --clean-dir "$CLEAN_DIR"
else
  echo "=== STEP: settle SKIPPED (no prediction_log.csv yet) ==="
fi

# 6) Reliability diagnostics for the headline predictions.
run_step reliability "${PYCMD[@]}" scripts/reliability_report.py "adopted=$CLEAN_DIR/predictions.csv"

# 7) Refresh the committed Vercel snapshot (UPDATE_SNAPSHOT=1 opt-in).
#    Publishing still requires committing the snapshot + redeploying.
if [ "${UPDATE_SNAPSHOT:-0}" = "1" ]; then
  run_step update-snapshot bash scripts/update_vercel_snapshot.sh
else
  echo "=== STEP: update-snapshot SKIPPED (UPDATE_SNAPSHOT != 1) ==="
fi

TOTAL=$(( $(date +%s) - START_TS ))
echo ""
echo "=== SUMMARY $(date '+%F %T')  total=${TOTAL}s  log=$LOG ==="
if [ "${#FAILED_STEPS[@]}" -eq 0 ]; then
  echo "ALL STEPS OK"
  exit 0
else
  echo "FAILED STEPS: ${FAILED_STEPS[*]}"
  echo "Re-run with FRESH=0 to resume missing leagues."
  exit 1
fi
