#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PLIST_PATH="$HOME/Library/LaunchAgents/com.naeem.machinelearning.rmodauto.plist"
RUNNER_PATH="$ROOT_DIR/run_auto_pipeline.sh"
LOG_DIR="$ROOT_DIR/logs"
START_INTERVAL_SECONDS="${START_INTERVAL_SECONDS:-300}"

mkdir -p "$HOME/Library/LaunchAgents" "$LOG_DIR"

cat > "$PLIST_PATH" <<EOF
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
<dict>
  <key>Label</key>
  <string>com.naeem.machinelearning.rmodauto</string>
  <key>ProgramArguments</key>
  <array>
    <string>/bin/bash</string>
    <string>$RUNNER_PATH</string>
  </array>
  <key>StartInterval</key>
  <integer>$START_INTERVAL_SECONDS</integer>
  <key>WorkingDirectory</key>
  <string>$ROOT_DIR</string>
  <key>EnvironmentVariables</key>
  <dict>
    <key>WANDB_MODE</key>
    <string>offline</string>
  </dict>
  <key>StandardOutPath</key>
  <string>$LOG_DIR/pipeline.log</string>
  <key>StandardErrorPath</key>
  <string>$LOG_DIR/pipeline.err.log</string>
  <key>RunAtLoad</key>
  <true/>
</dict>
</plist>
EOF

launchctl unload "$PLIST_PATH" >/dev/null 2>&1 || true
launchctl load "$PLIST_PATH"

echo "Installed scheduler (every ${START_INTERVAL_SECONDS} seconds): $PLIST_PATH"
echo "Logs: $LOG_DIR/pipeline.log"
