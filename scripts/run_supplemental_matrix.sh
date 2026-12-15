#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
mkdir -p evidence/logs evidence/runs
exec 9>evidence/.gpu.lock
flock -w 5400 9
mapfile -t usage < <(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits)
[[ ${#usage[@]} == 8 ]]
for used in "${usage[@]}"; do
    (( used <= 256 )) || { echo "GPU memory in use: $used MiB" >&2; exit 1; }
done
export CUDA_HOME=/usr/local/cuda OMP_NUM_THREADS=2 TOKENIZERS_PARALLELISM=false
export TORCH_CUDA_ARCH_LIST=12.0 HF_HUB_OFFLINE=1 NCCL_DEBUG=WARN PYTHONDONTWRITEBYTECODE=1
export TORCH_EXTENSIONS_DIR="$PWD/assets/.torch-extensions"
stamp=$(date -u +%Y%m%dT%H%M%SZ)
failures=0

run() {
    local label=$1 visible=$2 env=$3 script=$4
    shift 4
    local -a devices
    IFS=, read -ra devices <<<"$visible"
    local dir="evidence/runs/$label-$stamp" log="evidence/logs/$label-$stamp.log"
    printf '%s START %s\n' "$(date -Is)" "$label"
    if CUDA_VISIBLE_DEVICES="$visible" "$env/bin/python" -m torch.distributed.run \
        --standalone --nproc_per_node="${#devices[@]}" "$script" --run-dir "$dir" "$@" >"$log" 2>&1; then
        printf '%s PASS %s\n' "$(date -Is)" "$label"
    else
        printf '%s FAIL %s\n' "$(date -Is)" "$label"
        tail -22 "$log"
        failures=$((failures + 1))
    fi
}

all=0,1,2,3,4,5,6,7
ds=(.train-venv scripts/train_deepspeed.py)
mp=(.mcore-venv scripts/train_megatron.py)
case "${1:-parallel}" in
    parallel)
        run 1.5b-zero3-standard "$all" "${ds[@]}" --model 1.5B --zero-stage 3
        run 1.5b-tp2-pp1 "$all" "${mp[@]}" --model 1.5B --tp 2 --pp 1
        run 1.5b-tp2-pp2 "$all" "${mp[@]}" --model 1.5B --tp 2 --pp 2
        run 7b-tp2-pp1 "$all" "${mp[@]}" --model 7B --tp 2 --pp 1
        run 7b-tp2-pp2 "$all" "${mp[@]}" --model 7B --tp 2 --pp 2
        run 7b-tp4-pp1 "$all" "${mp[@]}" --model 7B --tp 4 --pp 1
        ;;
    optimization)
        run 7b-zero1-repeat "$all" "${ds[@]}" --model 7B --zero-stage 1
        run 7b-zero1-no-overlap "$all" "${ds[@]}" --model 7B --zero-stage 1 --no-overlap-comm
        run 7b-zero1-micro2 "$all" "${ds[@]}" --model 7B --zero-stage 1 --micro-batch 2
        run 7b-zero1-recompute "$all" "${ds[@]}" --model 7B --zero-stage 1 --activation-checkpointing
        run 7b-zero1-four-local 4,5,6,7 "${ds[@]}" --model 7B --zero-stage 1
        run 7b-zero1-four-split 0,1,4,5 "${ds[@]}" --model 7B --zero-stage 1
        ;;
    supplemental)
        unset NCCL_ALGO NCCL_PROTO
        train=(--model 7B --zero-stage 1 --warmup-steps 10 --measured-steps 30)
        NCCL_DEBUG=INFO NCCL_DEBUG_SUBSYS=INIT,ENV run 7b-nccl-auto "$all" "${ds[@]}" "${train[@]}"
        NCCL_DEBUG=INFO NCCL_DEBUG_SUBSYS=INIT,ENV NCCL_ALGO=Ring run 7b-nccl-ring "$all" "${ds[@]}" "${train[@]}"
        NCCL_DEBUG=INFO NCCL_DEBUG_SUBSYS=INIT,ENV NCCL_PROTO=Simple run 7b-nccl-simple "$all" "${ds[@]}" "${train[@]}"
        train=(--model 7B --tp 2 --pp 2 --warmup-steps 10 --measured-steps 30)
        run 7b-tp2-pp2-recompute-control "$all" "${mp[@]}" "${train[@]}"
        run 7b-tp2-pp2-recompute-attention "$all" "${mp[@]}" "${train[@]}" --recompute-attention
        ;;
    *) echo 'Expected parallel, optimization or supplemental' >&2; exit 2 ;;
esac
python3 -B scripts/summarize.py
printf '%s DONE failures=%s\n' "$(date -Is)" "$failures"
(( failures == 0 ))
