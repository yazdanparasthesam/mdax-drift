#!/usr/bin/env bash
# Convenience wrapper for cron / docker hosts.
# Usage: ops/run.sh [full|daily]
# Cron example (17:05 CET weekdays):
#   5 17 * * 1-5  /path/to/mdax-drift/ops/run.sh daily >> /var/log/mdax_drift.log 2>&1
set -euo pipefail
cd "$(dirname "$0")/.."
MODE="${1:-daily}"
if [ "$MODE" = "full" ]; then
    python main.py run_all
    python main.py report
else
    python main.py predict
fi
