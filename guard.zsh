#!/usr/bin/env zsh
# macOS unified-memory watchdog: stops the model server cleanly before swap thrashing
# or critical VM compressor pressure locks up a 512 GB Mac Studio.
PID=$1
FLOOR_GIB=${2:-12}
COMP_MAX_GIB=${3:-24}
LOG=${4:-./logs/memguard-$PID.log}

[[ -n "${PID:-}" ]] || { echo "usage: guard.zsh PID [FLOOR_GIB] [COMP_MAX_GIB] [LOG]"; exit 1; }
mkdir -p "$(dirname "$LOG")"
echo "$(date '+%F %T') guard start: pid $PID, floor ${FLOOR_GIB} GiB, compressor threshold ${COMP_MAX_GIB} GiB" >> "$LOG"

stop_pid() {
  echo "$(date '+%F %T') $1: stopping pid $PID" >> "$LOG"
  kill "$PID" 2>/dev/null || true
  sleep 5
  if kill -0 "$PID" 2>/dev/null; then
    kill -9 "$PID" 2>/dev/null || true
    echo "$(date '+%F %T') sent SIGKILL" >> "$LOG"
  fi
}

n=0
swap_base=$(vm_stat | awk '/Swapouts:/ {print int($NF)}')

while kill -0 "$PID" 2>/dev/null; do
  read -r reclaim wired comp free filec <<< "$(vm_stat | awk '
    /Pages free|Pages speculative/ {gsub("\\.","",$NF); f+=$NF}
    /Pages purgeable/ {gsub("\\.","",$NF); p=$NF}
    /File-backed pages/ {gsub("\\.","",$NF); fb=$NF}
    /Pages wired down/ {gsub("\\.","",$NF); w=$NF}
    /occupied by compressor/ {gsub("\\.","",$NF); c=$NF}
    END {k=16384/2^30; printf "%d %d %d %d %d", (f+p+fb)*k, w*k, c*k, f*k, fb*k}')"
  if [[ -n "$reclaim" && -n "$comp" ]]; then
    (( n % 5 == 0 )) && echo "$(date '+%F %T') wired ${wired} reclaimable ${reclaim} compressor ${comp} free ${free} file-cache ${filec} (GiB)" >> "$LOG"
    pressure=$(sysctl -n kern.memorystatus_vm_pressure_level 2>/dev/null || echo 1)
    swapped=$(vm_stat | awk '/Swapouts:/ {print int($NF)}')
    if (( pressure >= 4 )); then stop_pid "critical memory pressure"; break; fi
    if (( swapped - swap_base >= 262144 )); then stop_pid "4 GiB new swapouts"; break; fi
    if (( comp >= COMP_MAX_GIB && (pressure >= 2 || reclaim < 24) )); then stop_pid "compressor ${comp} GiB >= ${COMP_MAX_GIB} GiB"; break; fi
    if (( reclaim < FLOOR_GIB )); then stop_pid "reclaimable ${reclaim} GiB < ${FLOOR_GIB} GiB"; break; fi
  fi
  n=$((n + 1))
  sleep 2
done
echo "$(date '+%F %T') guard exit" >> "$LOG"
