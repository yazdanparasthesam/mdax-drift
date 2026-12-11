#!/usr/bin/env bash
# Example cron wrapper: runs daily at 17:05 CET on weekdays
# crontab:  5 17 * * 1-5  /path/to/mdax-drift/ops/run.sh >> /var/log/mdax_drift.log 2>&1
set -euo pipefail
cd "$(dirname "$0")/.."
source venv/bin/activate 2>/dev/null || true
python main.py predict
