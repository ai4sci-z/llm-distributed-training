#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."

mkdir -p evidence/pcie
exec 9>evidence/.gpu.lock
flock -n 9 || { echo 'Another Project 3 job holds the GPU lock' >&2; exit 1; }
check_gpus() {
    mapfile -t usage < <(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits)
    [[ ${#usage[@]} == 8 ]]
    for used in "${usage[@]}"; do
        (( used <= 256 )) || { echo "GPU already using $used MiB" >&2; exit 1; }
    done
}
check_gpus

export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
export CUDA_HOME=/usr/local/cuda OMP_NUM_THREADS=2 TOKENIZERS_PARALLELISM=false
export TORCH_CUDA_ARCH_LIST=12.0 HF_HUB_OFFLINE=1 NCCL_DEBUG=WARN PYTHONDONTWRITEBYTECODE=1
export TORCH_EXTENSIONS_DIR="$PWD/assets/.torch-extensions"
stamp=$(date -u +%Y%m%dT%H%M%SZ)
root="evidence/pcie/$stamp"
mkdir "$root"
printf 'Evidence %s\n' "$root"
nvidia-smi topo -m >"$root/topology.txt"
dcgmi --version >"$root/dcgm-version.txt"
dcgmi dmon -i "$CUDA_VISIBLE_DEVICES" -e 1009,1010,1091,1092 -d 1000 -c 5 >"$root/idle.txt"

run() {
    local label=$1 runtime=$2 trainer=$3
    shift 3
    check_gpus
    printf '%s START %s\n' "$(date -Is)" "$label"
    python3 -B scripts/collect_pcie.py --output "$root/$label" --gpus "$CUDA_VISIBLE_DEVICES" -- \
        "$runtime/bin/python" -m torch.distributed.run --standalone --nproc_per_node=8 \
        "$trainer" --run-dir "$root/$label/train" --warmup-steps 10 --measured-steps 30 "$@"
    printf '%s PASS %s\n' "$(date -Is)" "$label"
}

ds=(.train-venv scripts/train_deepspeed.py)
mp=(.mcore-venv scripts/train_megatron.py)
case "${1:-zero}" in
    zero)
        run 7b-zero1 "${ds[@]}" --model 7B --zero-stage 1
        run 7b-zero2 "${ds[@]}" --model 7B --zero-stage 2
        run 7b-zero3 "${ds[@]}" --model 7B --zero-stage 3
        ;;
    parallel)
        run 1.5b-ddp "${ds[@]}" --model 1.5B --zero-stage 0
        run 1.5b-tp2-pp1 "${mp[@]}" --model 1.5B --tp 2 --pp 1
        run 1.5b-tp2-pp2 "${mp[@]}" --model 1.5B --tp 2 --pp 2
        ;;
    *) echo 'Expected zero or parallel' >&2; exit 2 ;;
esac
python3 -B scripts/analyze_pcie.py "$root"/*/ --output "$root/summary.csv" | tee "$root/summary.txt"
