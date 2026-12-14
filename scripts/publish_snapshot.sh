#!/usr/bin/env bash
# Publish the weekly snapshot unattended: refresh snapshot files -> verify
# the working tree only touches publishable paths -> run tests -> commit
# snapshot + prediction ledger -> push -> deploy to Vercel production.
#
# Run manually:  scripts/publish_snapshot.sh
# Env knobs:
#   DRY_RUN=1       print the commands, execute nothing (also skips gates)
#   RUN_TESTS=0     skip the pytest gate (not recommended)
#   FORCE_DEPLOY=1  deploy even when there are no snapshot changes
# Refuses to run on a detached HEAD or with unrelated dirty files, so an
# unattended run can never commit someone's work in progress.
set -u
set -o pipefail

cd "$(dirname "$0")/.." || exit 2
DRY_RUN="${DRY_RUN:-0}"

mkdir -p logs
LOCK_FILE="${AUTOMATION_LOCK:-logs/.automation.lock}"
exec 9>"$LOCK_FILE"
if ! flock -n 9; then
  echo "SKIPPED $(date '+%F %T'): another automation run holds $LOCK_FILE"
  exit 0
fi

run() {
  echo "+ $*"
  if [ "$DRY_RUN" = "1" ]; then
    return 0
  fi
  "$@"
}

echo "publishing snapshot from branch: $(git branch --show-current 2>/dev/null || echo '?')"

if [ "$DRY_RUN" != "1" ]; then
  if [ -z "$(git branch --show-current)" ]; then
    echo "ABORT: detached HEAD — refusing to auto-publish"
    exit 1
  fi
  # Only snapshot/ and prediction_log.csv may be dirty; anything else is
  # work in progress that must not be committed or deployed unattended.
  UNRELATED="$(git status --porcelain --untracked-files=all \
    | grep -vE '^.. (snapshot/|prediction_log\.csv$)' || true)"
  if [ -n "$UNRELATED" ]; then
    echo "ABORT: unrelated dirty files present — refusing to auto-publish:"
    echo "$UNRELATED"
    exit 1
  fi
  if [ "${RUN_TESTS:-1}" = "1" ]; then
    if ! run uv run pytest -q; then
      echo "ABORT: test suite failed — not publishing"
      exit 1
    fi
  else
    echo "WARNING: RUN_TESTS=0 — publishing without the test gate"
  fi
else
  echo "+ uv run pytest -q  [dry-run: gate skipped]"
fi

run bash scripts/update_vercel_snapshot.sh
run git add -- snapshot prediction_log.csv

if [ "$DRY_RUN" = "1" ]; then
  echo "+ git commit -m \"Weekly snapshot refresh $(date +%F)\"  [dry-run]"
  echo "+ git push origin HEAD  [dry-run]"
  echo "+ vercel deploy --prod --yes  [dry-run]"
  exit 0
fi

if git diff --cached --quiet; then
  echo "no snapshot/ledger changes to publish"
  if [ "${FORCE_DEPLOY:-0}" != "1" ]; then
    exit 0
  fi
  echo "FORCE_DEPLOY=1 — deploying unchanged snapshot anyway"
else
  run git commit -q -m "Weekly snapshot refresh $(date +%F)"
  run git push origin HEAD
fi

run vercel deploy --prod --yes
echo "published $(date '+%F %T') from $(git branch --show-current) @ $(git rev-parse --short HEAD)"
