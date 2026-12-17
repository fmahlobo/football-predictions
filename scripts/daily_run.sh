#!/usr/bin/env bash
# Daily pipeline: fetch fixtures → predict → settle ledger → snapshot refresh.
# Intended for daily runs (much lighter than weekly overnight).
# Env knobs: same as overnight plus DAILY=1
set -u
set -o pipefail

cd "$(dirname "$0")/.." || exit 2

# Single-instance lock
LOCK_FILE="${AUTOMATION_LOCK:-logs/.automation.lock}"
mkdir -p logs
exec 9>"$LOCK_FILE"
if ! flock -n 9; then
  echo "SKIPPED $(date '+%F %T'): another automation run holds $LOCK_FILE"
  exit 0
fi

export DRY_RUN="${DRY_RUN:-0}"
export ODDS_FETCH="${ODDS_FETCH:-1}"
export SETTLE="${SETTLE:-1}"
export UPDATE_SNAPSHOT="${UPDATE_SNAPSHOT:-0}"

echo "daily run $(date '+%F %T')"

# Step 1: download fresh data (skip if SKIP_DOWNLOAD=1)
if [ "${SKIP_DOWNLOAD:-0}" != "1" ]; then
  echo "=== STEP: download ==="
  if [ "${DRY_RUN:-0}" != "1" ]; then
    uv run football-predictions download --leagues E0,E1,E2,SP1,D1,I1,F1,N1,B1,P1 --from-season 1314
  else
    echo "[dry-run] download step would run"
  fi
else
  echo "=== STEP: download SKIPPED (SKIP_DOWNLOAD=1) ==="
fi

# Step 2: backtest+train SKIPPED for daily (keeps weekly cycle intact)
echo "=== STEP: daily SKIP backtest+train (keeps weekly state) ==="

# Step 3: finalize (idempotent; assembles metrics from parts)
echo "=== STEP: finalize ==="
if [ "${DRY_RUN:-0}" != "1" ]; then
  uv run football-predictions finalize --clean-dir clean-data
else
  echo "[dry-run] finalize skipped"
fi

# Step 4: fetch fixtures from Guardian (with retry logic from overnight script)
echo "=== STEP: fetch-fixtures ==="
if [ "${GUARDIAN_FETCH:-1}" = "1" ]; then
  uv run football-predictions fetch-fixtures --days 7 --out soccer-data/fixtures.csv
else
  echo "=== STEP: fetch-fixtures SKIPPED (GUARDIAN_FETCH=0) ==="
fi

# Step 5: predict fixtures + odds
echo "=== STEP: predict-fixtures ==="
if [ -f soccer-data/fixtures.csv ] && [ "$(date '+%u')" != "1" ] || [ "${GUARDIAN_FETCH:-1}" = "1" ]; then
  uv run football-predictions predict-fixtures --file soccer-data/fixtures.csv --clean-dir clean-data --models-dir models --odds
else
  echo "=== STEP: predict-fixtures SKIPPED (no fixtures or just refreshed) ==="
fi

# Step 6: settle the prediction ledger
echo "=== STEP: settle ==="
if [ "${SETTLE:-1}" = "1" ] && [ -f prediction_log.csv ]; then
  uv run football-predictions evaluate-predictions --ledger prediction_log.csv --data-root soccer-data --clean-dir clean-data
else
  echo "=== STEP: settle SKIPPED ==="
fi

# Step 7: optional Vercel snapshot refresh
if [ "${UPDATE_SNAPSHOT:-0}" = "1" ]; then
  echo "=== STEP: update-snapshot ==="
  if [ "${DRY_RUN:-0}" != "1" ]; then
    bash scripts/update_vercel_snapshot.sh
  else
    echo "[dry-run] update-snapshot skipped"
  fi
else
  echo "=== STEP: update-snapshot SKIPPED ==="
fi

echo "daily run complete $(date '+%F %T')"
