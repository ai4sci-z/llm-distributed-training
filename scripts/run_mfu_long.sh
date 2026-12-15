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
export TORCH_CUDA_ARCH_LIST=12.0 HF_HUB_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1 NCCL_DEBUG=WARN
export TORCH_EXTENSIONS_DIR="$PWD/assets/.torch-extensions"
unset NCCL_ALGO NCCL_PROTO
stamp=$(date -u +%Y%m%dT%H%M%SZ)
root="evidence/mfu-sweep/long-$stamp"
mkdir "$root"
nvidia-smi topo -m >"$root/topology.txt"
data="$root/train.npy"
.prep-venv/bin/python scripts/prepare_repeated_pack.py "$data"
label="7b-mfu-long-gb512-mb2-$stamp"
command=(.train-venv/bin/python -m torch.distributed.run --standalone --nproc_per_node=8
    scripts/train_deepspeed.py --model 7B --zero-stage 1 --global-batch 512
    --sequence-length 2048 --micro-batch 2 --warmup-steps 20 --measured-steps 100
    --data "$data" --dense-bf16-tflops-per-gpu 467.80416 --run-dir "evidence/runs/$label")
printf '%q ' "${command[@]}" >"$root/command.txt"
printf '\n' >>"$root/command.txt"
printf '%s START %s\n' "$(date -Is)" "$label"
timeout --signal=TERM --kill-after=30 4500 "${command[@]}"
test -s "evidence/runs/$label/summary.json"
printf '%s DONE %s\n' "$(date -Is)" "$label"
