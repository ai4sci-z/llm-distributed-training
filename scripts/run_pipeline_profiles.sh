#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
mkdir -p evidence/profiles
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

stamp=$(date -u +%Y%m%dT%H%M%SZ)
root="$PWD/evidence/profiles/pipeline-$stamp"
mkdir "$root"
nvidia-smi topo -m >"$root/topology.txt"
nsys --version >"$root/nsys-version.txt"
printf 'Pipeline profile directory %s\n' "$root"
for model in 1.5B 7B; do
    for pp in 1 2; do
        dir="$root/${model,,}-tp2-pp$pp"
        mkdir "$dir"
        cmd=(nsys profile --trace=cuda,nvtx,osrt --sample=none --cpuctxsw=none --wait=all
            --capture-range=cudaProfilerApi --capture-range-end=stop --output="$dir/trace"
            .mcore-venv/bin/python -m torch.distributed.run --standalone --nproc_per_node=8
            scripts/profile_pipeline.py --run-dir "$dir/train" --model "$model" --tp 2
            --pp "$pp" --warmup-steps 3 --measured-steps 3 --profile-steps 3)
        printf '%q ' "${cmd[@]}" >"$dir/profile.command"
        printf '\n' >>"$dir/profile.command"
        printf '%s START %s PP%s\n' "$(date -Is)" "$model" "$pp"
        "${cmd[@]}" >"$dir/launch.log" 2>&1
        nsys export --type=sqlite --force-overwrite=true --output="$dir/trace.sqlite" \
            "$dir/trace.nsys-rep" >"$dir/export.log" 2>&1
        test -s "$dir/train/summary.json"
        test -s "$dir/trace.sqlite"
        printf '%s PASS %s PP%s\n' "$(date -Is)" "$model" "$pp"
    done
done
