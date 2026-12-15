#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."

mkdir -p evidence/logs evidence/runs
exec 9>evidence/.gpu.lock
flock -n 9 || { echo 'Another Project 3 GPU run holds the lock' >&2; exit 1; }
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
failures=0

run() {
    local model=$1 stage=$2 variant=$3
    shift 3
    local label="${model,,}-zero${stage}-${variant}-$stamp"
    echo "$(date -Is) START $label"
    if .train-venv/bin/python -m torch.distributed.run --standalone --nproc_per_node=8 \
        scripts/train_deepspeed.py --model "$model" --zero-stage "$stage" \
        --run-dir "evidence/runs/$label" "$@" >"evidence/logs/$label.log" 2>&1; then
        echo "$(date -Is) PASS $label"
    else
        echo "$(date -Is) FAIL $label"
        tail -20 "evidence/logs/$label.log"
        failures=$((failures + 1))
    fi
}

case "${1:-matrix}" in
    matrix)
        run 1.5B 0 standard
        run 1.5B 1 standard
        run 1.5B 2 standard
        run 1.5B 3 standard
        run 7B 1 standard
        run 7B 2 standard
        run 7B 3 standard
        ;;
    ablation)
        run 7B 2 no-overlap --no-overlap-comm
        run 7B 2 micro2 --micro-batch 2
        run 7B 2 recompute --activation-checkpointing
        ;;
    *) echo 'Expected matrix or ablation' >&2; exit 2 ;;
esac
echo "$(date -Is) DONE failures=$failures"
(( failures == 0 ))
