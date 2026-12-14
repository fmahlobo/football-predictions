"""Dry-run checks for scripts/overnight_run.sh env knobs and step order."""
import os
import subprocess
from pathlib import Path

ROOT = Path(__file__).parent.parent
SCRIPT = ROOT / "scripts" / "overnight_run.sh"


def dry_run(tmp_path, **overrides):
    env = dict(os.environ)
    env["DRY_RUN"] = "1"
    # Isolate from any automation lock held by a parent process (e.g. the
    # publish script running the test gate while holding the real lock).
    env["AUTOMATION_LOCK"] = str(tmp_path / ".automation.lock")
    for key in ("UPDATE_SNAPSHOT", "SETTLE", "ODDS_FETCH", "GUARDIAN_FETCH"):
        env.pop(key, None)
    env.update(overrides)
    proc = subprocess.run(["bash", str(SCRIPT)], cwd=ROOT, env=env,
                          capture_output=True, text=True, timeout=60)
    assert proc.returncode == 0, proc.stdout + proc.stderr
    return proc.stdout


def commands(output):
    return [line[2:] for line in output.splitlines() if line.startswith("+ ")]


def test_default_pipeline_settles_and_skips_snapshot(tmp_path):
    out = dry_run(tmp_path)
    cmds = commands(out)
    joined = "\n".join(cmds)
    assert "evaluate-predictions --ledger prediction_log.csv" in joined
    assert "update_vercel_snapshot.sh" not in joined
    assert "update-snapshot SKIPPED" in out
    # Settle runs after predictions are logged.
    predict_at = next(i for i, c in enumerate(cmds) if "predict-fixtures" in c)
    settle_at = next(i for i, c in enumerate(cmds) if "evaluate-predictions" in c)
    assert settle_at > predict_at


def test_snapshot_opt_in(tmp_path):
    out = dry_run(tmp_path, UPDATE_SNAPSHOT="1")
    assert "bash scripts/update_vercel_snapshot.sh" in "\n".join(commands(out))


def test_odds_fetch_zero_disables_pricing(tmp_path):
    out = dry_run(tmp_path, ODDS_FETCH="0")
    predict = next(c for c in commands(out) if "predict-fixtures" in c and "fetch-fixtures" not in c)
    assert " --odds" not in predict


def test_settle_zero_skips_settle_step(tmp_path):
    out = dry_run(tmp_path, SETTLE="0")
    assert "settle SKIPPED" in out
    assert "evaluate-predictions" not in "\n".join(commands(out))


def test_fetch_retry_and_stale_fixture_guard_in_script():
    text = SCRIPT.read_text()
    assert "run_step_retry fetch-fixtures" in text
    assert "step_failed fetch-fixtures" in text
    assert "predict-fixtures SKIPPED (fetch-fixtures failed" in text
