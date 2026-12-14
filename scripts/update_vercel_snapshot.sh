#!/usr/bin/env bash
# Refresh the committed Vercel snapshot from current local outputs, then
# commit + redeploy (`vercel deploy --prod`) to publish the refresh.
set -euo pipefail

cd "$(dirname "$0")/.."
# Flat layout (not snapshot/clean-data/...) so .gitignore/.vercelignore
# patterns for the local clean-data/ and soccer-data/ dirs don't match it.
mkdir -p snapshot/phase5
cp clean-data/fixture_predictions.csv clean-data/metrics.csv clean-data/reliability_bins.csv snapshot/
cp clean-data/phase5/baseline_phase3_snapshot.csv snapshot/phase5/
# Produced by the Guardian "press" step, not the overnight pipeline — copy
# only when present so an unattended snapshot refresh doesn't fail on it.
if [ -f soccer-data/today_unmodeled.csv ]; then
  cp soccer-data/today_unmodeled.csv snapshot/
else
  echo "WARNING: soccer-data/today_unmodeled.csv missing — keeping existing snapshot copy"
fi
if [ -f clean-data/backtest_history.csv ]; then cp clean-data/backtest_history.csv snapshot/; fi
echo "snapshot updated:"
find snapshot -type f | sort
echo "prediction_log.csv is served from the repo root (commit it with the snapshot)."
