#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
mkdir -p evidence/profiles
exec 9>evidence/.gpu.lock
flock -w 7200 9
mapfile -t usage < <(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits)
[[ ${#usage[@]} == 8 ]]
for used in "${usage[@]}"; do
    (( used <= 256 )) || { echo "GPU memory in use: $used MiB" >&2; exit 1; }
done

export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
export CUDA_HOME=/usr/local/cuda OMP_NUM_THREADS=2 TOKENIZERS_PARALLELISM=false
export TORCH_CUDA_ARCH_LIST=12.0 HF_HUB_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1
export TORCH_EXTENSIONS_DIR="$PWD/assets/.torch-extensions"
export NCCL_DEBUG=INFO NCCL_DEBUG_SUBSYS=INIT,GRAPH
stamp=$(date -u +%Y%m%dT%H%M%SZ)
root="$PWD/evidence/profiles/$stamp"
mkdir "$root"
nvidia-smi topo -m >"$root/topology.txt"
nsys --version >"$root/nsys-version.txt"
status=0

run() {
    local label=$1 runtime=$2 trainer=$3 ranks
    shift 3
    local dir="$root/$label"
    mkdir "$dir"
    local -a devices
    IFS=, read -ra devices <<<"$CUDA_VISIBLE_DEVICES"
    ranks=${#devices[@]}
    printf '%s START %s\n' "$(date -Is)" "$label"
    if NCCL_DEBUG_FILE="$dir/nccl.%p.log" nsys profile \
        --trace=cuda,nvtx,osrt --sample=none --cpuctxsw=none --wait=all \
        --capture-range=cudaProfilerApi --capture-range-end=stop \
        --output="$dir/trace" "$runtime/bin/python" -m torch.distributed.run \
        --standalone --nproc_per_node="$ranks" "$trainer" --run-dir "$dir/train" \
        --warmup-steps 3 --measured-steps 3 --profile-steps 3 "$@" >"$dir/launch.log" 2>&1 &&
       test -s "$dir/trace.nsys-rep" &&
       nsys stats --report cuda_gpu_kern_sum,cuda_gpu_trace,nvtx_pushpop_trace \
           --format csv --output "$dir/stats" "$dir/trace.nsys-rep" >"$dir/stats.log" 2>&1 &&
       test -s "$dir/stats_cuda_gpu_trace.csv"; then
        printf '%s PASS %s\n' "$(date -Is)" "$label"
    else
        printf '%s FAIL %s (%s)\n' "$(date -Is)" "$label" "$dir"
        tail -15 "$dir/launch.log"
        status=1
    fi
}

ds=(.train-venv scripts/train_deepspeed.py)
mp=(.mcore-venv scripts/train_megatron.py)
run 7b-zero1 "${ds[@]}" --model 7B --zero-stage 1
run 7b-zero2 "${ds[@]}" --model 7B --zero-stage 2
run 1.5b-tp2-pp1 "${mp[@]}" --model 1.5B --tp 2 --pp 1
run 1.5b-tp2-pp2 "${mp[@]}" --model 1.5B --tp 2 --pp 2
CUDA_VISIBLE_DEVICES=4,5,6,7 run 7b-four-local "${ds[@]}" --model 7B --zero-stage 1
CUDA_VISIBLE_DEVICES=0,1,4,5 run 7b-four-split "${ds[@]}" --model 7B --zero-stage 1
printf '%s DONE status=%s artifacts=%s\n' "$(date -Is)" "$status" "$root"
exit "$status"
