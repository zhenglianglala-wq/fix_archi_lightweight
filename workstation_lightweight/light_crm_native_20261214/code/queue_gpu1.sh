#!/usr/bin/env bash
set -euo pipefail
source "$(dirname -- "$0")/runtime.sh"
exec 9>"$ROOT/queue.lock"
flock -n 9 || { echo "Already queued"; exit 0; }
if [[ "${1:-}" == --preflight ]]; then
    CUDA_VISIBLE_DEVICES="" "$PY" code/check.py
    exit
fi
test -s preflight.json
if [[ -f completed.json ]]; then exit 0; fi
export CRM_GPU1_UUID="$(nvidia-smi -i 1 --query-gpu=uuid --format=csv,noheader)"
[[ "$CRM_GPU1_UUID" == GPU-* ]]
echo "$$" > queue.pid
printf '%s\n' "$@" > dependencies.txt
status() { echo "$(date -Is) $*" | tee "$ROOT/status.txt"; }
trap 's=$?; if (( s )); then status "EXIT $s. Inspect logs/queue.log and logs/train.log"; fi' EXIT
for pair in "$@"; do
    pid="${pair%%:*}"
    start="${pair#*:}"
    [[ "$pid" =~ ^[0-9]+$ && "$start" =~ ^[0-9]+$ ]]
    status "Waiting for predecessor $pid:$start"
    while [[ -r "/proc/$pid/stat" ]]; do
        row="$(awk '{print $3,$22}' "/proc/$pid/stat" 2>/dev/null || true)"
        if [[ "${row#* }" != "$start" || "${row%% *}" == Z ]]; then break; fi
        sleep 30
    done
done
status "Waiting for GPU1 idle"
idle=0
while (( idle < 3 )); do
    active="$(nvidia-smi -i "$CRM_GPU1_UUID" --query-compute-apps=pid --format=csv,noheader)"
    if [[ -z "$active" ]]; then idle=$((idle+1)); else idle=0; fi
    if (( idle < 3 )); then sleep 20; fi
done
export CUDA_VISIBLE_DEVICES="$CRM_GPU1_UUID"
status "GPU1 native CRM suite. Smoke check before each training run"
"$PY" code/train.py >> logs/train.log 2>&1
test -s completed.json
status "Completed"
