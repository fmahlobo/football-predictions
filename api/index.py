"""Vercel serverless entrypoint: read-only snapshot of the local dashboard.

Serves the committed snapshot data (snapshot/, prediction_log.csv at the
repo root) with job triggers disabled. Refresh by re-running
scripts/update_vercel_snapshot.sh locally and redeploying.
"""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from football_predictions.web import create_app  # noqa: E402

app = create_app(
    root=ROOT,
    clean_dir=ROOT / "snapshot",
    data_root=ROOT / "snapshot",
    models_dir=ROOT / "snapshot" / "models",
    jobs_enabled=False,
)
