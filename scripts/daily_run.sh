#!/usr/bin/env bash
# Daily pipeline: download (cached) -> finalize -> fetch-fixtures
# -> predict-fixtures -> settle -> update-snapshot -> publish.
# Light counterpart to overnight_run.sh: no backtest/train (weekly cycle
# owns model retraining); publishes fresh predictions to Vercel daily.
#
# Usage:
#   scripts/daily_run.sh
#   DRY_RUN=1 scripts/daily_run.sh        # print commands, execute nothing
#   PUBLISH_SNAPSHOT=0 scripts/daily_run.sh   # local-only refresh, no deploy
#
# Env knobs: ODDS_FETCH (default 1 when key set), SETTLE, GUARDIAN_FETCH,
# SKIP_DOWNLOAD, UPDATE_SNAPSHOT (default 1 via publish step's refresh),
# PUBLISH_SNAPSHOT (default 1), AUTOMATION_LOCK (tests).
set -u
set -o pipefail

cd "$(dirname "$0")/.." || exit 2

if [ -f .env ]; then
  set -a
  # shellcheck disable=SC1091
  . ./.env
  set +a
fi

LEAGUES="${LEAGUES:-E0,E1,E2,SP1,D1,I1,F1,N1,B1,P1}"
FROM_SEASON="${FROM_SEASON:-1314}"
DRY_RUN="${DRY_RUN:-0}"
ODDS_FETCH="${ODDS_FETCH:-1}"
PUBLISH_SNAPSHOT="${PUBLISH_SNAPSHOT:-1}"
UPDATE_SNAPSHOT="${UPDATE_SNAPSHOT:-1}"
CLEAN_DIR="${CLEAN_DIR:-clean-data}"
MODELS_DIR="${MODELS_DIR:-models}"
FIXTURES_FILE="${FIXTURES_FILE:-soccer-data/fixtures.csv}"

mkdir -p logs
LOCK_FILE="${AUTOMATION_LOCK:-logs/.automation.lock}"
exec 9>"$LOCK_FILE"
if ! flock -n 9; then
  echo "SKIPPED $(date '+%F %T'): another automation run holds $LOCK_FILE"
  exit 0
fi

if command -v uv >/dev/null 2>&1; then
  CMD=(uv run football-predictions)
else
  CMD=(.venv/bin/football-predictions)
fi

FAILED_STEPS=()
run_step() {
  local name="$1"; shift
  echo ""
  echo "=== STEP: $name  ($(date '+%F %T')) ==="
  echo "+ $*"
  if [ "$DRY_RUN" = "1" ]; then
    echo "[dry-run] skipped"
    return 0
  fi
  local rc start dur
  start=$(date +%s)
  "$@"
  rc=$?
  dur=$(( $(date +%s) - start ))
  if [ "$rc" -ne 0 ]; then
    echo "STEP $name FAILED rc=$rc (${dur}s)"
    FAILED_STEPS+=("$name")
  else
    echo "STEP $name OK (${dur}s)"
  fi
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

echo "daily predictions run"
echo "started $(date '+%F %T')  DRY_RUN=$DRY_RUN PUBLISH_SNAPSHOT=$PUBLISH_SNAPSHOT"

# 1) Refresh season data (valid cached files are skipped).
if [ "${SKIP_DOWNLOAD:-0}" = "1" ]; then
  echo "=== STEP: download SKIPPED (SKIP_DOWNLOAD=1) ==="
else
  run_step download "${CMD[@]}" download --leagues "$LEAGUES" --from-season "$FROM_SEASON"
fi

# 2) Assemble outputs from parts (idempotent).
run_step finalize "${CMD[@]}" finalize --clean-dir "$CLEAN_DIR"

# 3) Refresh fixtures from the Guardian (GUARDIAN_FETCH=0 to skip).
if [ "${GUARDIAN_FETCH:-1}" = "1" ]; then
  run_step fetch-fixtures "${CMD[@]}" fetch-fixtures --days "${FIXTURE_DAYS:-7}" --out "$FIXTURES_FILE"
fi

# 4) Batch-predict. Skip on a failed fetch instead of re-predicting stale
#    fixtures. Odds pricing on by default when a key is configured.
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

# 5) Settle finished predictions in the ledger (SETTLE=0 to skip).
if [ "${SETTLE:-1}" != "1" ]; then
  echo "=== STEP: settle SKIPPED (SETTLE != 1) ==="
elif [ -f prediction_log.csv ]; then
  run_step settle "${CMD[@]}" evaluate-predictions --ledger prediction_log.csv \
    --data-root soccer-data --clean-dir "$CLEAN_DIR"
else
  echo "=== STEP: settle SKIPPED (no prediction_log.csv yet) ==="
fi

# 6) Refresh the committed Vercel snapshot files (UPDATE_SNAPSHOT=1).
if [ "$UPDATE_SNAPSHOT" = "1" ]; then
  run_step update-snapshot bash scripts/update_vercel_snapshot.sh
else
  echo "=== STEP: update-snapshot SKIPPED (UPDATE_SNAPSHOT != 1) ==="
fi

# 7) Publish: commit snapshot+ledger, push, deploy (test-gated in the
#    publish script). Uses a separate lock file: this process holds the
#    main automation lock for the whole run.
if [ "$PUBLISH_SNAPSHOT" = "1" ]; then
  if [ "${#FAILED_STEPS[@]}" -gt 0 ] && [ "$DRY_RUN" != "1" ]; then
    echo "=== STEP: publish SKIPPED (earlier steps failed: ${FAILED_STEPS[*]}) ==="
  else
    run_step publish env AUTOMATION_LOCK=logs/.publish.lock bash scripts/publish_snapshot.sh
  fi
else
  echo "=== STEP: publish SKIPPED (PUBLISH_SNAPSHOT != 1) ==="
fi

echo ""
echo "=== SUMMARY $(date '+%F %T') ==="
if [ "${#FAILED_STEPS[@]}" -eq 0 ]; then
  echo "ALL STEPS OK"
  exit 0
fi
echo "FAILED STEPS: ${FAILED_STEPS[*]}"
exit 1
