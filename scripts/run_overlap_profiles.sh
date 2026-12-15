#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."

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
export TORCH_EXTENSIONS_DIR="$PWD/assets/.torch-extensions" NCCL_DEBUG=WARN
unset NCCL_ALGO NCCL_PROTO
stamp=$(date -u +%Y%m%dT%H%M%SZ)
root="evidence/profiles/overlap-$stamp"
mkdir "$root"
nvidia-smi topo -m >"$root/topology.txt"
nsys --version >"$root/nsys-version.txt"
sha256sum scripts/train_deepspeed.py data/wikitext103-qwen25-2048.npy >"$root/inputs.sha256"

launcher=(.train-venv/bin/python -m torch.distributed.run --standalone --nproc_per_node=8
    scripts/train_deepspeed.py --model 7B --zero-stage 1 --global-batch 32
    --micro-batch 1 --sequence-length 2048 --warmup-steps 3 --measured-steps 3
    --dense-bf16-tflops-per-gpu 467.80416)
run() {
    local dir=$1
    shift
    mkdir -p "$dir"
    printf '%q ' "$@" >"$dir/command.txt"
    printf '\n' >>"$dir/command.txt"
    printf '%s START %s\n' "$(date -Is)" "$dir"
    if ! timeout --signal=TERM --kill-after=30 420 "$@" >"$dir/launch.log" 2>&1; then
        tail -30 "$dir/launch.log"
        return 1
    fi
}
for mode in off on; do
    flags=(--no-overlap-comm)
    if [[ $mode == on ]]; then
        flags=(--overlap-comm)
    fi
    dir="$root/$mode"
    run "$dir/torch" "${launcher[@]}" "${flags[@]}" --run-dir "$dir/torch/train" --torch-profile
    test -s "$dir/torch/train/torch-profiler.json"
    run "$dir/nsys" nsys profile --trace=cuda,nvtx,osrt --sample=none --cpuctxsw=none --wait=all \
        --capture-range=cudaProfilerApi --capture-range-end=stop --output="$dir/nsys/trace" \
        "${launcher[@]}" "${flags[@]}" --run-dir "$dir/nsys/train" --profile-steps 3
    test -s "$dir/nsys/trace.nsys-rep"
    nsys stats --report cuda_gpu_kern_sum,cuda_gpu_trace,cuda_api_trace \
        --format csv --output "$dir/nsys/stats" "$dir/nsys/trace.nsys-rep" >"$dir/nsys/stats.log" 2>&1
    test -s "$dir/nsys/trace.sqlite"
done
printf '%s DONE %s\n' "$(date -Is)" "$root"
