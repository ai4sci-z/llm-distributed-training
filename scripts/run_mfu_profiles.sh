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
export TORCH_EXTENSIONS_DIR="$PWD/assets/.torch-extensions" NCCL_DEBUG=INFO NCCL_DEBUG_SUBSYS=INIT,GRAPH
stamp=$(date -u +%Y%m%dT%H%M%SZ)
profile_root="evidence/profiles/mfu-$stamp"
mkdir -p "$profile_root/torch-profiler" "$profile_root/nsys"
nvidia-smi topo -m >"$profile_root/topology.txt"
nsys --version >"$profile_root/nsys-version.txt"

run=(scripts/train_deepspeed.py --model 7B --zero-stage 1
    --global-batch 256 --micro-batch 2 --sequence-length 2048
    --data data/wikitext103-qwen25-2048-large.npy
    --dense-bf16-tflops-per-gpu 467.80416)

torch_dir="$profile_root/torch-profiler/run"
printf '%q ' .train-venv/bin/python -m torch.distributed.run --standalone --nproc_per_node=8 \
    "${run[@]}" --run-dir "$torch_dir" --warmup-steps 2 --measured-steps 3 --torch-profile \
    >"$profile_root/torch-profiler/command.txt"
printf '\n' >>"$profile_root/torch-profiler/command.txt"
if ! .train-venv/bin/python -m torch.distributed.run --standalone --nproc_per_node=8 \
    "${run[@]}" --run-dir "$torch_dir" --warmup-steps 2 --measured-steps 3 --torch-profile \
    >"$profile_root/torch-profiler/launch.log" 2>&1; then
    tail -30 "$profile_root/torch-profiler/launch.log"
    exit 1
fi
test -s "$torch_dir/torch-profiler.json"

nsys_dir="$profile_root/nsys"
printf '%q ' nsys profile --trace=cuda,nvtx,osrt --sample=none --cpuctxsw=none --wait=all \
    --capture-range=cudaProfilerApi --capture-range-end=stop --output="$nsys_dir/trace" \
    .train-venv/bin/python -m torch.distributed.run --standalone --nproc_per_node=8 \
    "${run[@]}" --run-dir "$nsys_dir/run" --warmup-steps 3 --measured-steps 3 --profile-steps 3 \
    >"$nsys_dir/command.txt"
printf '\n' >>"$nsys_dir/command.txt"
if ! nsys profile --trace=cuda,nvtx,osrt --sample=none --cpuctxsw=none --wait=all \
    --capture-range=cudaProfilerApi --capture-range-end=stop --output="$nsys_dir/trace" \
    .train-venv/bin/python -m torch.distributed.run --standalone --nproc_per_node=8 \
    "${run[@]}" --run-dir "$nsys_dir/run" --warmup-steps 3 --measured-steps 3 --profile-steps 3 \
    >"$nsys_dir/launch.log" 2>&1; then
    tail -30 "$nsys_dir/launch.log"
    exit 1
fi
nsys stats --report cuda_gpu_kern_sum,cuda_gpu_trace,nvtx_pushpop_trace \
    --format csv --output "$nsys_dir/stats" "$nsys_dir/trace.nsys-rep" >"$nsys_dir/stats.log" 2>&1
test -s "$nsys_dir/trace.nsys-rep" -a -s "$nsys_dir/stats_cuda_gpu_trace.csv"
printf '%s DONE %s\n' "$(date -Is)" "$profile_root"
