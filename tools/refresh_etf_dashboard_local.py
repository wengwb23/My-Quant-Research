"""Render S002 and E007 from the latest verified local quotes."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from project_paths import run_source


if __name__=='__main__':
    sys.argv.insert(1, '--cached')
    run_source('etf_daily_review.py', globals())
