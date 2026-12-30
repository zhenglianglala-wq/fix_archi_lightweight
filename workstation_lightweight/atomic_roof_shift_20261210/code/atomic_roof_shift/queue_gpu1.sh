#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "$0")/../.."
root="$PWD"
exec 9>"$root/queue.lock"
flock -n 9
printf '%s\n' "$$" > "$root/queue.pid"

env_root="/run/media/sxzx409/c35499f3-7119-4995-a32d-8e552317e8ee/sxzx/zl/fix_architecture/convery/architecture_correction"
legacy="/home/sxzx409/roof_correction/lightweight/roof_light_iou76_r1r6_c98_20261205/code"
backbones="/home/sxzx409/roof_backbone2025_20261202"
export PYTHONPATH="$root/code:$root/code/shared_eval:$root/code/light_v3_fixed:$legacy:$legacy/light_correction:$legacy/region_guard"
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
export CC="/home/sxzx409/miniconda3/envs/cug_overlock/bin/x86_64-conda-linux-gnu-gcc"
gpu_uuid="$(nvidia-smi -i 1 --query-gpu=uuid --format=csv,noheader)"
runner=("$env_root/env/bin/python" "$root/code/atomic_roof_shift/train_atomic.py"
    --work-root "$root" --cache "$env_root/prepared/native_full_v1"
    --manifest "$root/native_manifest.json"
    --pretrained "$backbones/weights/vssm1_tiny_0230s_ckpt_epoch_264.pth"
    --vendor "$backbones/vendor/vmamba_src/models" --min-epochs 10 --patience 5)

if [[ "${1:-}" == "--preflight" ]]; then
    CUDA_VISIBLE_DEVICES="" "${runner[@]}" --cpu-preflight
    exit
fi
test -s "$root/data_preflight.json"
if [[ -s "$root/final_report.json" ]]; then
    echo 'A completed report already exists.'
    exit 0
fi

for dependency in "$@"; do
    dependency_pid="${dependency%%:*}"
    expected_start="${dependency#*:}"
    echo "Waiting for GPU1 predecessor $dependency_pid ($(date -Is))"
    while [[ -r "/proc/$dependency_pid/stat" ]]; do
        current_start="$(awk '{print $22}' "/proc/$dependency_pid/stat" 2>/dev/null || true)"
        if [[ "$current_start" != "$expected_start" ]]; then
            break
        fi
        if [[ "$(ps -o stat= -p "$dependency_pid")" == Z* ]]; then
            break
        fi
        sleep 30
    done
done

echo "Waiting for GPU1 to become idle ($(date -Is))"
while :; do
    processes="$(nvidia-smi -i "$gpu_uuid" --query-compute-apps=pid --format=csv,noheader)"
    if [[ -z "$processes" ]]; then
        sleep 15
        if [[ -z "$(nvidia-smi -i "$gpu_uuid" --query-compute-apps=pid --format=csv,noheader)" ]]; then
            break
        fi
    fi
    sleep 30
done
export CUDA_VISIBLE_DEVICES="$gpu_uuid"
echo "Running native BF16 smoke check on GPU1 ($(date -Is))"
"${runner[@]}" --gpu-smoke > "$root/gpu_smoke.log" 2>&1
echo "Starting training on GPU1 ($(date -Is))"
"${runner[@]}" > "$root/train.log" 2>&1
echo "Finished ($(date -Is))"
