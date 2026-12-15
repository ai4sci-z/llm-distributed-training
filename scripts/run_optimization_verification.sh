#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."

mkdir -p evidence/runs evidence/logs evidence/optimization
exec 9>evidence/.gpu.lock
flock -w 3600 9
mapfile -t usage < <(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits)
[[ ${#usage[@]} == 8 ]]
for used in "${usage[@]}"; do
    (( used <= 256 )) || { echo "GPU memory in use: $used MiB" >&2; exit 1; }
done

export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_HOME=/usr/local/cuda OMP_NUM_THREADS=2
export TOKENIZERS_PARALLELISM=false TORCH_CUDA_ARCH_LIST=12.0 HF_HUB_OFFLINE=1
export NCCL_DEBUG=INFO NCCL_DEBUG_SUBSYS=INIT,ENV PYTHONDONTWRITEBYTECODE=1
export TORCH_EXTENSIONS_DIR="$PWD/assets/.torch-extensions"
unset NCCL_ALGO NCCL_PROTO
stamp=$(date -u +%Y%m%dT%H%M%SZ)
batch="evidence/optimization/$stamp"
mkdir "$batch"
nvidia-smi topo -m >"$batch/topology.txt"
nvidia-smi --query-gpu=index,name,pci.bus_id,memory.total,clocks.max.sm,driver_version --format=csv >"$batch/gpus.csv"

all=0,1,2,3,4,5,6,7
ds=(.train-venv/bin/python scripts/train_deepspeed.py --model 7B --zero-stage 1)
mp=(.mcore-venv/bin/python scripts/train_megatron.py --model 7B --tp 2 --pp 2)
peak=(--dense-bf16-tflops-per-gpu 467.80416)
short=(--warmup-steps 10 --measured-steps 30)

run() {
    local name=$1 devices=$2 executable=$3 entrypoint=$4
    shift 4
    local -a gpu_ids
    IFS=, read -ra gpu_ids <<<"$devices"
    local label="7b-verify-$name-$stamp"
    local dir="evidence/runs/$label" log="evidence/logs/$label.log"
    local -a command=("$executable" -m torch.distributed.run --standalone
        --nproc_per_node="${#gpu_ids[@]}" "$entrypoint" --run-dir "$dir" "${peak[@]}" "$@")
    printf '%q ' env "CUDA_VISIBLE_DEVICES=$devices" "CUDA_DEVICE_ORDER=$CUDA_DEVICE_ORDER" \
        "NCCL_ALGO=${NCCL_ALGO-}" "NCCL_PROTO=${NCCL_PROTO-}" "${command[@]}" >"$batch/$name.command"
    printf '\n' >>"$batch/$name.command"
    printf '%s START %s\n' "$(date -Is)" "$label"
    if ! CUDA_VISIBLE_DEVICES="$devices" "${command[@]}" >"$log" 2>&1; then
        tail -30 "$log"
        return 1
    fi
    test -s "$dir/summary.json"
    printf '%s PASS %s\n' "$(date -Is)" "$label"
}

case "${1:-performance}" in
    performance)
        run micro2 "$all" "${ds[@]}" --micro-batch 2
        run baseline "$all" "${ds[@]}"
        run no-overlap "$all" "${ds[@]}" "${short[@]}" --no-overlap-comm
        run overlap "$all" "${ds[@]}" "${short[@]}"
        ;;
    supplementary)
        NCCL_PROTO=Simple run nccl-simple "$all" "${ds[@]}" "${short[@]}"
        NCCL_ALGO=Ring run nccl-ring "$all" "${ds[@]}" "${short[@]}"
        run nccl-auto "$all" "${ds[@]}" "${short[@]}"
        run four-split 0,1,4,5 "${ds[@]}" "${short[@]}"
        run four-local 4,5,6,7 "${ds[@]}" "${short[@]}"
        run recompute-attention "$all" "${mp[@]}" "${short[@]}" --recompute-attention
        run recompute-control "$all" "${mp[@]}" "${short[@]}"
        ;;
    *) echo 'Expected performance or supplementary' >&2; exit 2 ;;
esac
printf '%s DONE %s\n' "$(date -Is)" "$batch"
