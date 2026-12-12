#!/usr/bin/env python3
"""Build the slim backtest prediction archive (clean-data/backtest_history.csv).

Reads the walk-forward predictions from a backtest run and writes them in
ledger format so the dashboard History page can show the model's full
(out-of-sample) prediction history next to the live prediction log.
Run after a backtest:  uv run python scripts/build_backtest_history.py
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from football_predictions.prediction_log import build_backtest_history

if __name__ == "__main__":
    clean_dir = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("clean-data")
    n = build_backtest_history(clean_dir)
    print(f"wrote {n} backtest prediction rows -> {clean_dir / 'backtest_history.csv'}")
