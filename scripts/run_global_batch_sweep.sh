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

for global_batch in 320 384 512; do
    label="7b-mfu-gb${global_batch}-mb2-$stamp"
    dir="evidence/runs/$label"
    log="evidence/logs/$label.log"
    command=(.train-venv/bin/python -m torch.distributed.run --standalone --nproc_per_node=8
        scripts/train_deepspeed.py --model 7B --zero-stage 1 --global-batch "$global_batch"
        --sequence-length 2048 --micro-batch 2 --warmup-steps 5 --measured-steps 25
        --data data/wikitext103-qwen25-2048-large.npy
        --dense-bf16-tflops-per-gpu 467.80416 --run-dir "$dir")
    printf '%q ' "${command[@]}" >"$batch/global-batch-$global_batch.command"
    printf '\n' >>"$batch/global-batch-$global_batch.command"
    printf '%s START %s\n' "$(date -Is)" "$label"
    if timeout --signal=TERM --kill-after=30 900 "${command[@]}" >"$log" 2>&1; then
        test -s "$dir/summary.json"
        printf '%s PASS %s\n' "$(date -Is)" "$label"
    else
        printf '%s FAIL %s\n' "$(date -Is)" "$label"
        tail -24 "$log"
        exit 1
    fi
done

python3 -B scripts/summarize.py --runs evidence/runs \
    --dense-bf16-tflops-per-gpu 467.80416 --output "$batch/summary"
printf '%s DONE artifacts=%s\n' "$(date -Is)" "$batch"
