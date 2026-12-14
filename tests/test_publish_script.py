"""Dry-run checks for scripts/publish_snapshot.sh."""
import os
import subprocess
from pathlib import Path

ROOT = Path(__file__).parent.parent
SCRIPT = ROOT / "scripts" / "publish_snapshot.sh"


def test_publish_dry_run_prints_full_pipeline(tmp_path):
    env = dict(os.environ, DRY_RUN="1",
               AUTOMATION_LOCK=str(tmp_path / ".automation.lock"))
    proc = subprocess.run(["bash", str(SCRIPT)], cwd=ROOT, env=env,
                          capture_output=True, text=True, timeout=60)
    assert proc.returncode == 0, proc.stdout + proc.stderr
    out = proc.stdout
    for expected in ("update_vercel_snapshot.sh", "git add", "git commit",
                     "git push origin HEAD", "vercel deploy --prod"):
        assert expected in out


def test_publish_script_has_safety_gates():
    text = SCRIPT.read_text()
    # Refuses unrelated dirty files and detached HEAD; only snapshot/ and
    # the prediction ledger may change.
    assert "detached HEAD" in text
    assert "snapshot/" in text and "prediction_log.csv" in text
    assert "refusing to auto-publish" in text
    # Test gate is on by default.
    assert 'RUN_TESTS:-1' in text
