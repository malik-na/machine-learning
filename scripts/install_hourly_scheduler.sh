#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
START_INTERVAL_SECONDS=3600 exec "$SCRIPT_DIR/install_scheduler.sh"
