#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."

mkdir -p evidence/logs evidence/validation
exec 9>evidence/.gpu.lock
if ! flock -w 2700 9; then
    echo 'Project 3 GPU lock did not become available' >&2
    exit 1
fi
mapfile -t usage < <(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits)
[[ ${#usage[@]} == 8 ]]
for used in "${usage[@]}"; do
    (( used <= 256 )) || { echo "GPU memory in use: $used MiB" >&2; exit 1; }
done

export CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 CUDA_HOME=/usr/local/cuda
export TORCH_CUDA_ARCH_LIST=12.0 OMP_NUM_THREADS=2 TOKENIZERS_PARALLELISM=false
export HF_HUB_OFFLINE=1 NCCL_DEBUG=WARN PYTHONDONTWRITEBYTECODE=1
export TORCH_EXTENSIONS_DIR="$PWD/assets/.torch-extensions"

stamp=$(date -u +%Y%m%dT%H%M%SZ)
validation="evidence/validation/$stamp"
mkdir "$validation"

run() {
    local label=$1 env=$2 launcher=$3 dest=$4
    shift 4
    local log="evidence/logs/$label-$stamp.log"
    printf '%s START %s\n' "$(date -Is)" "$label"
    if "$env/bin/python" -m torch.distributed.run --standalone --nproc_per_node=8 \
        "$launcher" --run-dir "$dest" "$@" >"$log" 2>&1; then
        printf '%s PASS %s\n' "$(date -Is)" "$label"
        return 0
    fi
    printf '%s FAIL %s (see %s)\n' "$(date -Is)" "$label" "$log"
    tail -18 "$log"
    return 1
}

ds=(.train-venv scripts/train_deepspeed.py)
mp=(.mcore-venv scripts/train_megatron.py)
short=(--model 1.5B --global-batch 8 --sequence-length 512 --warmup-steps 1)
failures=0

run megatron-tp2 "${mp[@]}" "$validation/tp2" "${short[@]}" --measured-steps 2 --tp 2 --pp 1 || failures=$((failures + 1))
run megatron-tp2-pp2 "${mp[@]}" "$validation/tp2-pp2" "${short[@]}" --measured-steps 2 --tp 2 --pp 2 || failures=$((failures + 1))
run zero3 "${ds[@]}" "$validation/zero3" "${short[@]}" --measured-steps 2 --zero-stage 3 || failures=$((failures + 1))
if run resume-continuous "${ds[@]}" "$validation/continuous" "${short[@]}" --measured-steps 4 --zero-stage 2 &&
   run resume-save "${ds[@]}" "$validation/save" "${short[@]}" --measured-steps 1 --zero-stage 2 --save-checkpoint &&
   run resume-load "${ds[@]}" "$validation/resumed" "${short[@]}" --measured-steps 2 --zero-stage 2 \
       --resume-checkpoint "$validation/save/checkpoint"; then
    .train-venv/bin/python scripts/validate_resume.py "$validation/continuous" "$validation/save" "$validation/resumed" \
        | tee "$validation/resume-check.json" || failures=$((failures + 1))
else
    failures=$((failures + 1))
fi

printf '%s DONE failures=%s artifacts=%s\n' "$(date -Is)" "$failures" "$validation"
(( failures == 0 ))
