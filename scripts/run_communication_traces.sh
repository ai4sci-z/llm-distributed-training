#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
mkdir -p evidence/communication
exec 9>evidence/.gpu.lock
flock -w 3600 9
mapfile -t usage < <(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits)
[[ ${#usage[@]} == 8 ]]
for used in "${usage[@]}"; do
    (( used <= 256 )) || { echo "GPU memory in use: $used MiB" >&2; exit 1; }
done

export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
export CUDA_HOME=/usr/local/cuda OMP_NUM_THREADS=2 TOKENIZERS_PARALLELISM=false
export TORCH_CUDA_ARCH_LIST=12.0 HF_HUB_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1
export TORCH_EXTENSIONS_DIR="$PWD/assets/.torch-extensions"
stamp=$(date -u +%Y%m%dT%H%M%SZ)
root="$PWD/evidence/communication/$stamp"
mkdir "$root"
nvidia-smi topo -m >"$root/topology.txt"
status=0

run() {
    local label=$1 runtime=$2 trainer=$3
    shift 3
    local dir="$root/$label"
    local -a command=("$runtime/bin/python" -m torch.distributed.run --standalone
        --nproc_per_node=8 "$trainer" --run-dir "$dir" --warmup-steps 2
        --measured-steps 1 --communication-trace "$@")
    printf '%q ' "${command[@]}" >"$root/$label.command"
    printf '\n' >>"$root/$label.command"
    printf '%s START %s\n' "$(date -Is)" "$label"
    if "${command[@]}" >"$root/$label.log" 2>&1 &&
       test -s "$dir/summary.json" &&
       [[ $(find "$dir" -name 'comm-rank-*.json' | wc -l) -eq 8 ]]; then
        printf '%s PASS %s\n' "$(date -Is)" "$label"
    else
        printf '%s FAIL %s (%s)\n' "$(date -Is)" "$label" "$dir"
        tail -20 "$root/$label.log"
        status=1
    fi
}

ds=(.train-venv scripts/train_deepspeed.py)
mp=(.mcore-venv scripts/train_megatron.py)
run 1.5b-ddp "${ds[@]}" --model 1.5B --zero-stage 0
run 7b-zero1 "${ds[@]}" --model 7B --zero-stage 1
run 7b-zero2 "${ds[@]}" --model 7B --zero-stage 2
run 7b-zero3 "${ds[@]}" --model 7B --zero-stage 3
run 1.5b-tp2-pp1 "${mp[@]}" --model 1.5B --tp 2 --pp 1
run 1.5b-tp2-pp2 "${mp[@]}" --model 1.5B --tp 2 --pp 2
printf '%s DONE status=%s artifacts=%s\n' "$(date -Is)" "$status" "$root"
exit "$status"
