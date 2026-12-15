#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."

out=${1:?Provide an evidence directory}
deadline=${2:?Provide the authorized end time as Unix seconds}
${OLMO_PREP_PYTHON:-.prep-venv/bin/python} -B scripts/olmo_stage_evidence.py check

export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
export CUDA_HOME=/usr/local/cuda TORCH_CUDA_ARCH_LIST=12.0 OMP_NUM_THREADS=2
export TOKENIZERS_PARALLELISM=false HF_HUB_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1 NCCL_DEBUG=WARN
export TORCH_EXTENSIONS_DIR="$PWD/assets/.torch-extensions"
unset NCCL_ALGO NCCL_PROTO NCCL_MIN_CTAS NCCL_MAX_CTAS

exec 9>evidence/.gpu.lock
flock -n 9
mapfile -t gpu_usage < <(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits)
[[ ${#gpu_usage[@]} == 8 ]]
for used in "${gpu_usage[@]}"; do
    (( used <= 256 )) || { echo "GPU memory in use: $used MiB" >&2; exit 1; }
done
[[ -z $(nvidia-smi --query-compute-apps=pid --format=csv,noheader,nounits) ]]

remaining=$(( deadline - $(date +%s) ))
if (( remaining < 600 )); then
    printf '%s Skipped paired OLMo benchmark with %s seconds remaining\n' "$(date -Is)" "$remaining"
    exit 75
fi

mkdir "$out"
trap 'rc=$?; printf "%s\n" "$rc" >"$out/exit-code"' EXIT
trainer=scripts/train_deepspeed.py
pack=data/wikitext103-olmo2-2048.npy
sha256sum "$0" "$trainer" scripts/olmo_stage_evidence.py "$pack" "${pack%.npy}.json" >"$out/inputs.sha256"
nvidia-smi topo -m >"$out/topology.txt"
nvidia-smi --query-gpu=index,name,memory.total,driver_version --format=csv >"$out/gpus.csv"
launcher=(.train-venv/bin/python -m torch.distributed.run --standalone --nproc_per_node=8
    "$trainer" --model 7B --zero-stage 1 --micro-batch 2 --sequence-length 2048
    --global-batch 128 --warmup-steps 5 --measured-steps 15 --data "$pack"
    --dense-bf16-tflops-per-gpu 467.80416)
for stage in 2T 3.9T; do
    model="assets/models/OLMo-2-1124-7B-stage1-$stage"
    cp "$model/weights.sha256" "$out/$stage-weights.sha256"
    cp "$model/.verified-revision" "$out/$stage-revision.txt"
    sha256sum "$model/config.json" "$model/tokenizer.json" >>"$out/inputs.sha256"
    remaining=$(( deadline - $(date +%s) - 60 ))
    limit=$remaining
    if [[ $stage == 2T ]]; then
        limit=$(( (remaining - 30) / 2 ))
    fi
    if (( limit > 600 )); then
        limit=600
    fi
    (( limit >= 240 )) || exit 75
    command=("${launcher[@]}" --run-dir "$out/$stage" --model-dir "$model")
    printf '%q ' "${command[@]}" >"$out/$stage.command"
    printf '\n' >>"$out/$stage.command"
    printf '%s START %s (%s-second timeout)\n' "$(date -Is)" "$stage" "$limit"
    timeout --signal=TERM --kill-after=45 "$limit" "${command[@]}" >"$out/$stage.log" 2>&1
    test -s "$out/$stage/summary.json"
    printf '%s PASS %s\n' "$(date -Is)" "$stage"
done
python3 -B scripts/olmo_stage_evidence.py compare "$out"
