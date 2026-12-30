#!/usr/bin/env bash
set -euo pipefail
source "$(dirname -- "$0")/runtime.sh"
exec 9>"$ROOT/queue.lock"
flock -n 9 || { echo 'Active native X queue'; exit 1; }
if [[ "${1:-}" == --preflight ]]; then
    CUDA_VISIBLE_DEVICES="" "$PY" code/check.py
    exit
fi
test -s preflight.json
status() { echo "$(date -Is) $*" | tee "$ROOT/status.txt" >>logs/queue.log; }
trap 'rc=$?; if (( rc )); then status "Stopped with exit $rc"; fi' EXIT
echo "$$" > queue.pid
export X_GPU_UUID="$(nvidia-smi -i 1 --query-gpu=uuid --format=csv,noheader)"
[[ "$X_GPU_UUID" == GPU-* ]]
export CUDA_VISIBLE_DEVICES="$X_GPU_UUID"
for stage in x4 x2 x1 x5; do
    if [[ -s runs/$stage/final_report.json ]]; then continue; fi
    status "Waiting for GPU1 idle before $stage"
    count=0
    while (( count<3 )); do
        active="$(nvidia-smi -i "$X_GPU_UUID" --query-compute-apps=pid --format=csv,noheader)"
        if [[ -z "$active" ]]; then count=$((count+1)); else count=0; fi
        if (( count<3 )); then sleep 15; fi
    done
    micro=2
    if [[ "$stage" == x2 ]]; then micro=1; fi
    if [[ -s runs/$stage/config.json ]]; then
        micro="$("$PY" -c 'import json,sys; print(json.load(open(sys.argv[1]))["micro1024"])' runs/$stage/config.json)"
    fi
    while true; do
        status "Starting $stage native, 1024 microbatch $micro"
        if "$PY" code/train.py "$stage" --micro "$micro" >>"logs/$stage.log" 2>&1; then
            break
        else
            rc=$?
            if (( rc!=42 || micro==1 )) || [[ -f runs/$stage/config.json ]]; then exit "$rc"; fi
            status "GPU smoke OOM, reducing 1024 microbatch before training"
            micro=1
        fi
    done
    test -s "runs/$stage/final_report.json"
    status "Completed $stage"
done
status "Completed all four native X experiments"
