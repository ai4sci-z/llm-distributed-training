#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."

mkdir -p evidence/logs evidence/runs evidence/mfu-sweep
exec 9>evidence/.gpu.lock
flock -w 3600 9
mapfile -t usage < <(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits)
[[ ${#usage[@]} == 8 ]]
for used in "${usage[@]}"; do
    (( used <= 256 )) || { echo "GPU memory in use: $used MiB" >&2; exit 1; }
done

export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_HOME=/usr/local/cuda OMP_NUM_THREADS=2
export TOKENIZERS_PARALLELISM=false TORCH_CUDA_ARCH_LIST=12.0 HF_HUB_OFFLINE=1
export NCCL_DEBUG=WARN PYTHONDONTWRITEBYTECODE=1
export TORCH_EXTENSIONS_DIR="$PWD/assets/.torch-extensions"
stamp=$(date -u +%Y%m%dT%H%M%SZ)
batch="evidence/mfu-sweep/$stamp"
mkdir "$batch"
nvidia-smi topo -m >"$batch/topology.txt"
nvidia-smi --query-gpu=index,name,pci.bus_id,memory.total,clocks.max.sm,driver_version --format=csv >"$batch/gpus.csv"

run() {
    local label=$1 stage=$2 micro=$3 devices=0,1,2,3,4,5,6,7
    local -a gpu_ids
    IFS=, read -ra gpu_ids <<<"$devices"
    shift 3
    local run="7b-mfu-$label-$stamp"
    local dir="evidence/runs/$run" log="evidence/logs/$run.log"
    local -a command=(.train-venv/bin/python -m torch.distributed.run --standalone
        --nproc_per_node="${#gpu_ids[@]}" scripts/train_deepspeed.py
        --model 7B --zero-stage "$stage" --global-batch 32 --sequence-length 2048
        --micro-batch "$micro" --warmup-steps 5 --measured-steps 25
        --dense-bf16-tflops-per-gpu 467.80416 --run-dir "$dir" "$@")
    printf '%q ' "${command[@]}" >"$batch/$label.command"
    printf '\n' >>"$batch/$label.command"
    printf '%s START %s\n' "$(date -Is)" "$run"
    if "${command[@]}" >"$log" 2>&1; then
        test -s "$dir/summary.json"
        printf '%s PASS %s\n' "$(date -Is)" "$run"
        return 0
    fi
    printf '%s FAIL %s\n' "$(date -Is)" "$run"
    tail -28 "$log"
    return 1
}

failures=0
run zero1-micro4 1 4 || failures=$((failures + 1))
run zero1-micro4-recompute 1 4 --activation-checkpointing || failures=$((failures + 1))
run zero2-micro4 2 4 || failures=$((failures + 1))
run zero2-micro4-recompute 2 4 --activation-checkpointing || failures=$((failures + 1))
run zero2-micro2-recompute 2 2 --activation-checkpointing || failures=$((failures + 1))

python3 -B scripts/summarize.py --runs evidence/runs \
    --dense-bf16-tflops-per-gpu 467.80416 --output "$batch/summary"
printf '%s DONE failures=%s artifacts=%s\n' "$(date -Is)" "$failures" "$batch"
(( failures == 0 ))
