#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."

python=.mcore-venv/bin/python
trainer=scripts/train_megatron.py
analyzer=scripts/analyze_megatron_recompute_capacity.py
model=assets/models/Qwen2.5-7B
pack=data/wikitext103-qwen25-2048.npy
peak=467.80416
warmup=5
measured=15

preflight() {
    CUDA_VISIBLE_DEVICES= "$python" -B "$trainer" --help >/dev/null
    "$python" -B "$analyzer" --help >/dev/null
    "$python" -B - "$model" "$pack" "$((32 * 2048 * (warmup + measured) + 1))" <<'PY'
import json
import sys
from pathlib import Path

import numpy as np

model, pack = map(Path, sys.argv[1:3])
config = json.loads((model / "config.json").read_text())
assert config["model_type"] == "qwen2"
index = json.loads((model / "model.safetensors.index.json").read_text())
for name in set(index["weight_map"].values()):
    if not (model / name).is_file():
        raise FileNotFoundError(model / name)
ids = np.load(pack, mmap_mode="r", allow_pickle=False)
if ids.ndim != 1 or ids.dtype != np.dtype("<u4") or ids.size < int(sys.argv[3]):
    raise ValueError(f"Expected at least {sys.argv[3]} flat uint32 token IDs in {pack}")
print(f"CPU preflight passed. Token pack contains {ids.size:,} IDs.")
PY
}

if [[ ${1:-} == --check ]]; then
    preflight
    exit
fi

out=${1:?provide a new evidence directory}
deadline=${2:?provide the authorized GPU deadline as a Unix timestamp}
[[ $deadline =~ ^[0-9]+$ ]]
preflight
exec 9>evidence/.gpu.lock
flock -n 9
mapfile -t usage < <(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits)
[[ ${#usage[@]} == 8 ]]
for used in "${usage[@]}"; do
    (( used <= 256 )) || { echo "GPU memory in use: $used MiB" >&2; exit 1; }
done
gpu_processes=$(nvidia-smi --query-compute-apps=pid --format=csv,noheader,nounits)
[[ -z $gpu_processes ]]

mkdir "$out"
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
export CUDA_HOME=/usr/local/cuda TORCH_CUDA_ARCH_LIST=12.0 OMP_NUM_THREADS=2
export TOKENIZERS_PARALLELISM=false HF_HUB_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1 NCCL_DEBUG=WARN
export TORCH_EXTENSIONS_DIR="$PWD/assets/.torch-extensions"
unset NCCL_ALGO NCCL_PROTO NCCL_MIN_CTAS NCCL_MAX_CTAS NCCL_MIN_NCHANNELS NCCL_MAX_NCHANNELS
unset PYTORCH_ALLOC_CONF PYTORCH_CUDA_ALLOC_CONF
nvidia-smi topo -m >"$out/topology.txt"
nvidia-smi --query-gpu=index,name,memory.total,driver_version --format=csv >"$out/gpus.csv"
sha256sum "$0" "$trainer" "$analyzer" scripts/summarize.py "$pack" \
    "$model"/config.json "$model"/*.safetensors >"$out/inputs.sha256"
printf 'label\tmicro_batch\trecompute\tallocator\tstarted\texit_code\n' >"$out/arms.tsv"

run_arm() {
    local micro=$1 recompute=$2 allocator=$3
    local label="micro$1-recompute-$2-$3"
    local remaining=$((deadline - $(date +%s) - 45))
    local limit=420 code=75 started=no
    if (( remaining >= 390 )); then
        if (( remaining < limit )); then limit=$remaining; fi
        local -a command=(env -u PYTORCH_ALLOC_CONF -u PYTORCH_CUDA_ALLOC_CONF)
        if [[ $allocator == expandable ]]; then
            command+=(PYTORCH_ALLOC_CONF=backend:native,expandable_segments:True)
        fi
        command+=("$python" -m torch.distributed.run --standalone --nproc_per_node=8
            "$trainer" --model 7B --tp 2 --pp 2 --global-batch 32 --micro-batch "$micro"
            --sequence-length 2048 --warmup-steps "$warmup" --measured-steps "$measured"
            --dense-bf16-tflops-per-gpu "$peak" --run-dir "$out/$label")
        if [[ $recompute == on ]]; then command+=(--recompute-attention); fi
        { printf '%q ' "${command[@]}"; printf '\n'; } >"$out/$label.command"
        printf '%s START %s limit=%ss\n' "$(date -Is)" "$label" "$limit"
        started=yes
        code=0
        timeout --signal=TERM --kill-after=40 "$limit" "${command[@]}" >"$out/$label.log" 2>&1 || code=$?
    fi
    printf '%s\t%s\t%s\t%s\t%s\t%s\n' "$label" "$micro" "$recompute" "$allocator" "$started" "$code" >>"$out/arms.tsv"
    printf '%s FINISH %s started=%s exit=%s\n' "$(date -Is)" "$label" "$started" "$code"
}

# Pair the two previously blocked cases. Microbatch 4 with recomputation
# provides a known-feasible reference under each allocator.
for setting in '4 off' '8 on' '4 on'; do
    read -r micro recompute <<<"$setting"
    run_arm "$micro" "$recompute" default
    run_arm "$micro" "$recompute" expandable
done

"$python" -B "$analyzer" "$out" --warmup "$warmup" --measured "$measured"
