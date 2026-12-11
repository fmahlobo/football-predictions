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

_inner_app = create_app(
    root=ROOT,
    clean_dir=ROOT / "snapshot",
    data_root=ROOT / "snapshot",
    models_dir=ROOT / "snapshot" / "models",
    jobs_enabled=False,
    analytics_enabled=True,
)


class _StripIndexPrefix:
    """ASGI wrapper: log the scope Vercel passes and strip any /api/index(.py) prefix."""

    def __init__(self, inner):
        self.inner = inner

    async def __call__(self, scope, receive, send):
        if scope.get("type") == "http":
            for prefix in ("/api/index.py", "/api/index"):
                path = scope.get("path", "")
                if path == prefix or path.startswith(prefix + "/"):
                    scope = dict(scope)
                    scope["path"] = path[len(prefix):] or "/"
                    scope["raw_path"] = scope["path"].encode()
                    break
        await self.inner(scope, receive, send)


app = _StripIndexPrefix(_inner_app)
