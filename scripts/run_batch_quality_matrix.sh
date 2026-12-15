#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."

interval=1048576
train_tokens=33554432
sequence_length=2048
target_nll=1.90
budget_seconds=${BATCH_QUALITY_BUDGET_SECONDS:-9000}
train="data/wikitext103-qwen25-2048-large.npy"
validation="data/wikitext103-qwen25-2048-validation.npy"
test="data/wikitext103-qwen25-2048-test.npy"
trainer="scripts/train_deepspeed.py"
comparison="scripts/compare_batch_quality_matrix.py"
model="assets/models/Qwen2.5-7B"
labels=(gb32-fixed gb128-fixed gb512-fixed gb128-scaled gb512-scaled)
batches=(32 128 512 128 512)
learning_rates=(1e-5 1e-5 1e-5 2e-5 4e-5)

usage() {
    printf 'Usage: %s [--preflight | OUTPUT_DIR]\n' "$0"
}
if [[ ${1:-} == --help ]]; then usage; exit 0; fi
if (( $# > 1 )); then usage >&2; exit 2; fi
[[ $budget_seconds =~ ^[1-9][0-9]*$ ]] || { echo 'Invalid BATCH_QUALITY_BUDGET_SECONDS' >&2; exit 2; }

.prep-venv/bin/python -B - "$train" "$validation" "$test" "$train_tokens" "$sequence_length" <<'PY'
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

training_tokens, length = map(int, sys.argv[4:])
assets = zip(sys.argv[1:4], ("train", "validation", "test"), strict=True)
for path, split in assets:
    pack = Path(path)
    metadata = json.loads(pack.with_suffix(".json").read_text())
    tokens = np.load(pack, mmap_mode="r", allow_pickle=False)
    expected = training_tokens if split == "train" else 96 * length
    if tokens.shape != (expected + 1,) or tokens.dtype != np.dtype("<u4"):
        raise ValueError(f"Unexpected token count or dtype in {pack}")
    if metadata["source"]["split"] != split:
        raise ValueError(f"Unexpected dataset split for {pack}")
    with pack.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != metadata["sha256"]:
            raise ValueError(f"Checksum mismatch for {pack}")
    print(f"Verified {split} data, {expected:,} tokens plus one lookahead")
PY
PYTHONDONTWRITEBYTECODE=1 .train-venv/bin/python -B "$trainer" --help | grep -- '--test-data' >/dev/null
for asset in "$model/config.json" "$model/model.safetensors.index.json" "$model/tokenizer.json" "$comparison"; do
    test -s "$asset"
done
if [[ ${1:-} == --preflight ]]; then exit 0; fi

exec 9>evidence/.gpu.lock
flock -n 9 || { echo 'Another Project 3 GPU run holds the lock' >&2; exit 1; }
mapfile -t usage < <(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits)
[[ ${#usage[@]} == 8 ]]
for used in "${usage[@]}"; do
    (( used <= 256 )) || { echo "GPU memory in use: $used MiB" >&2; exit 1; }
done
out=${1:-"evidence/validation/batch-quality-matrix-$(date -u +%Y%m%dT%H%M%SZ)"}
mkdir "$out"

export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
export CUDA_HOME=/usr/local/cuda TORCH_CUDA_ARCH_LIST=12.0 OMP_NUM_THREADS=2
export TOKENIZERS_PARALLELISM=false HF_HUB_OFFLINE=1 NCCL_DEBUG=WARN PYTHONDONTWRITEBYTECODE=1
export TORCH_EXTENSIONS_DIR="$PWD/assets/.torch-extensions"
unset NCCL_ALGO NCCL_PROTO
sha256sum "$train" "$validation" "$test" "$trainer" "$comparison" "$0" config/sources.json \
    "$model/config.json" "$model/model.safetensors.index.json" "$model/tokenizer.json" >"$out/input-sha256.txt"
nvidia-smi topo -m >"$out/topology.txt"
nvidia-smi --query-gpu=index,name,memory.total,driver_version --format=csv >"$out/gpus.csv"
printf '%s\t%s\t%s\n' label global_batch learning_rate >"$out/plan.tsv"
for i in "${!labels[@]}"; do
    printf '%s\t%s\t%s\n' "${labels[i]}" "${batches[i]}" "${learning_rates[i]}" >>"$out/plan.tsv"
done

launcher=(.train-venv/bin/python -m torch.distributed.run --standalone --nproc_per_node=8
    "$trainer" --model 7B --zero-stage 1 --micro-batch 2 --overlap-comm
    --sequence-length "$sequence_length" --data "$train" --validation-data "$validation" --test-data "$test"
    --seed 20261129 --weight-decay 0.01 --gradient-clip 1.0
    --warmup-steps 1 --dense-bf16-tflops-per-gpu 467.80416
    --validation-interval-tokens "$interval")
deadline=$((SECONDS + budget_seconds))
arm_status=0
for i in "${!labels[@]}"; do
    label=${labels[i]}
    batch=${batches[i]}
    lr=${learning_rates[i]}
    steps=$((train_tokens / (batch * sequence_length)))
    estimate=$((train_tokens / 36000 + 180))
    if (( batch == 32 )); then estimate=$((train_tokens / 21000 + 180)); fi
    if (( batch == 128 )); then estimate=$((train_tokens / 31000 + 180)); fi
    remaining=$((deadline - SECONDS))
    if (( remaining < estimate )); then
        printf '%s SKIP %s (%ss remain, estimated %ss needed)\n' "$(date -Is)" "$label" "$remaining" "$estimate"
        arm_status=124
        break
    fi
    command=("${launcher[@]}" --global-batch "$batch" --learning-rate "$lr"
        --measured-steps "$((steps - 1))" --run-dir "$out/$label")
    printf '%q ' "${command[@]}" >"$out/$label.command"
    printf '\n' >>"$out/$label.command"
    printf '%s START %s (%s updates)\n' "$(date -Is)" "$label" "$steps"
    if timeout --signal=TERM --kill-after=15 "$remaining" "${command[@]}" >"$out/$label.log" 2>&1; then
        printf '%s PASS %s\n' "$(date -Is)" "$label"
    else
        arm_status=$?
        tail -25 "$out/$label.log"
        printf '%s FAIL %s (%s)\n' "$(date -Is)" "$label" "$arm_status" >&2
        break
    fi
    python3 -B "$comparison" "$out" "$interval" "$train_tokens" "$target_nll"
done
python3 -B "$comparison" "$out" "$interval" "$train_tokens" "$target_nll"
printf '%s FINISH %s (%s)\n' "$(date -Is)" "$out" "$arm_status"
exit "$arm_status"
