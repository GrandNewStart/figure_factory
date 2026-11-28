#!/usr/bin/env bash
# Kill PID if system MemAvailable drops below a floor (default 2 GiB). Logs the minimum seen.
# Usage: tools/ram_watchdog.sh PID [FLOOR_MB]
# Exists because pinning too much RAM froze the workstation once (2026-11-28).
PID=$1; FLOOR=${2:-2048}; MIN=999999
while kill -0 "$PID" 2>/dev/null; do
  AVAIL=$(awk '/MemAvailable/ {print int($2/1024)}' /proc/meminfo)
  (( AVAIL < MIN )) && MIN=$AVAIL
  if (( AVAIL < FLOOR )); then
    echo "WATCHDOG: MemAvailable ${AVAIL}MB < ${FLOOR}MB, killing $PID"; kill -9 "$PID"; break
  fi
  sleep 0.3
done
echo "WATCHDOG: min MemAvailable ${MIN}MB"
