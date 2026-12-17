"""Dry-run checks for scripts/daily_run.sh: step order, publish gate, DRY_RUN."""
import os
import subprocess
from pathlib import Path

ROOT = Path(__file__).parent.parent
SCRIPT = ROOT / "scripts" / "daily_run.sh"


def dry_run(tmp_path, **overrides):
    env = dict(os.environ)
    env["DRY_RUN"] = "1"
    env["AUTOMATION_LOCK"] = str(tmp_path / ".automation.lock")
    for key in ("PUBLISH_SNAPSHOT", "UPDATE_SNAPSHOT", "SETTLE", "ODDS_FETCH"):
        env.pop(key, None)
    env.update(overrides)
    proc = subprocess.run(["bash", str(SCRIPT)], cwd=ROOT, env=env,
                          capture_output=True, text=True, timeout=60)
    assert proc.returncode == 0, proc.stdout + proc.stderr
    return proc.stdout


def commands(output):
    return [line[2:] for line in output.splitlines() if line.startswith("+ ")]


def test_daily_pipeline_order_and_publish(tmp_path):
    out = dry_run(tmp_path)
    cmds = commands(out)
    joined = "\n".join(cmds)
    # Daily skips the weekly backtest/train entirely.
    assert "backtest" not in joined and "train-models" not in joined
    for step in ("download", "finalize", "fetch-fixtures", "predict-fixtures",
                 "evaluate-predictions", "update_vercel_snapshot.sh",
                 "publish_snapshot.sh"):
        assert step in joined, step
    fetch_at = next(i for i, c in enumerate(cmds) if "fetch-fixtures" in c)
    publish_at = next(i for i, c in enumerate(cmds) if "publish_snapshot.sh" in c)
    assert publish_at > fetch_at
    # DRY_RUN honored: nothing actually executed the fetch.
    assert "[dry-run] skipped" in out


def test_daily_publish_opt_out(tmp_path):
    out = dry_run(tmp_path, PUBLISH_SNAPSHOT="0")
    assert "publish SKIPPED" in out
    assert "publish_snapshot.sh" not in "\n".join(commands(out))


def test_daily_script_has_stale_fixture_guard():
    text = SCRIPT.read_text()
    assert "step_failed fetch-fixtures" in text
    assert "predict-fixtures SKIPPED (fetch-fixtures failed" in text
