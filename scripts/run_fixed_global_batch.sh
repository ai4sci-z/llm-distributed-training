#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."

trainer=scripts/train_deepspeed_attention.py
pack=evidence/mfu-sweep/long-20261129T004821Z/train.npy
model=assets/models/Qwen2.5-7B
python=.train-venv/bin/python
peak=467.80416
batch=512
sequence=2048
warmup=5
measured=25
arm_limit=1800

preflight() {
    "$python" -B "$trainer" --help >/dev/null
    test -f "$model/config.json"
    test -f "$model/model.safetensors.index.json"
    "$python" -B - "$pack" "$batch" "$sequence" "$((warmup + measured))" <<'PY'
import sys

import numpy as np

pack, batch, sequence, steps = sys.argv[1:]
tokens = np.load(pack, mmap_mode="r", allow_pickle=False)
needed = int(batch) * int(sequence) * int(steps) + 1
if tokens.ndim != 1 or tokens.dtype != np.dtype("<u4") or len(tokens) < needed:
    raise ValueError(f"Expected a flat uint32 input with at least {needed:,} token IDs")
print(f"Training pack has {len(tokens):,} IDs. Each arm uses the first {needed:,} IDs.")
PY
}

if [[ ${1:-} == --check ]]; then
    preflight
    exit
fi

out=${1:?provide a new evidence directory}
deadline=${2:-0}
[[ $deadline =~ ^[0-9]+$ ]]
preflight
exec 9>evidence/.gpu.lock
flock -n 9
mapfile -t usage < <(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits)
[[ ${#usage[@]} == 8 ]]
for used in "${usage[@]}"; do
    (( used <= 256 )) || { echo "GPU memory in use: $used MiB" >&2; exit 1; }
done
[[ -z $(nvidia-smi --query-compute-apps=pid --format=csv,noheader,nounits) ]]

mkdir "$out"
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
export CUDA_HOME=/usr/local/cuda TORCH_CUDA_ARCH_LIST=12.0 OMP_NUM_THREADS=2
export TOKENIZERS_PARALLELISM=false HF_HUB_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1 NCCL_DEBUG=WARN
export TORCH_EXTENSIONS_DIR="$PWD/assets/.torch-extensions"
unset NCCL_ALGO NCCL_PROTO
nvidia-smi topo -m >"$out/topology.txt"
nvidia-smi --query-gpu=index,name,memory.total,driver_version --format=csv >"$out/gpus.csv"
sha256sum "$0" "$trainer" "$pack" "$model"/config.json "$model"/*.safetensors >"$out/inputs.sha256"

run_arm() {
    local label=$1 micro=$2 overlap_option=$3 limit=$arm_limit
    if (( deadline )); then
        local left=$((deadline - $(date +%s) - 45))
        (( left >= 1100 )) || { echo "Insufficient GPU time for $label: $left seconds" >&2; return 1; }
        if (( left < limit )); then
            limit=$left
        fi
    fi
    local -a command=("$python" -m torch.distributed.run --standalone --nproc_per_node=8
        "$trainer" --model 7B --zero-stage 1 --global-batch "$batch" --micro-batch "$micro"
        --sequence-length "$sequence" --warmup-steps "$warmup" --measured-steps "$measured"
        --dense-bf16-tflops-per-gpu "$peak" --native-causal-gqa --data "$pack"
        "$overlap_option" --run-dir "$out/$label")
    {
        printf '%q ' "${command[@]}"
        printf '\n'
    } >"$out/$label.command"
    printf '%s START %s limit=%ss\n' "$(date -Is)" "$label" "$limit"
    timeout --signal=TERM --kill-after=45 "$limit" "${command[@]}" >"$out/$label.log" 2>&1
    test -s "$out/$label/summary.json"
    printf '%s PASS %s\n' "$(date -Is)" "$label"
}

run_arm overlap-off-micro1 1 --no-overlap-comm
run_arm overlap-on-micro1 1 --overlap-comm
run_arm overlap-on-micro2 2 --overlap-comm

python3 -B - "$out" "$peak" "$batch" "$sequence" "$warmup" "$measured" <<'PY'
import csv
import json
import math
import sys
from pathlib import Path
from statistics import mean, stdev

root = Path(sys.argv[1])
peak = float(sys.argv[2])
batch, sequence, warmup, measured = map(int, sys.argv[3:])
expected_arms = (
    ("overlap-off-micro1", 1, False),
    ("overlap-on-micro1", 1, True),
    ("overlap-on-micro2", 2, True),
)
runs = {}
losses = {}
reference_args = None
reference_params = None
for label, micro, overlap in expected_arms:
    arm = root / label
    summary = json.loads((arm / "summary.json").read_text())
    config = json.loads((arm / "config.json").read_text())
    arguments = config["arguments"]
    accumulation = batch // (8 * micro)
    if (
        config["model"] != "Qwen2.5-7B"
        or config["world_size"] != 8
        or config["accumulation_steps"] != accumulation
        or not arguments["native_causal_gqa"]
        or config["deep_speed_config"]["zero_optimization"]["overlap_comm"] != overlap
        or summary["zero_stage"] != 1
        or summary["global_batch"] != batch
        or summary["sequence_length"] != sequence
        or summary["micro_batch"] != micro
        or summary["tokens_per_step"] != batch * sequence
    ):
        raise ValueError(f"Unexpected experiment configuration in {arm}")
    for variable in ("run_dir", "micro_batch", "overlap_comm"):
        del arguments[variable]
    if reference_args is None:
        reference_args = arguments
        reference_params = summary["parameters"]
    if arguments != reference_args or summary["parameters"] != reference_params:
        raise ValueError(f"Unexpected changes in shared configuration in {arm}")
    with (arm / "steps.csv").open() as stream:
        rows = list(csv.DictReader(stream))
    if [int(row["optimizer_step"]) for row in rows] != list(range(warmup + 1, warmup + measured + 1)):
        raise ValueError(f"Wrong measurement window in {arm}")
    durations = [float(row["step_seconds_rank_max"]) for row in rows]
    losses[label] = [float(row["loss_rank_mean"]) for row in rows]
    if not all(math.isfinite(value) and value > 0 for value in durations):
        raise ValueError(f"Invalid step duration in {arm}")
    if not all(math.isfinite(value) for value in losses[label]):
        raise ValueError(f"Non-finite loss in {arm}")
    throughput = batch * sequence / mean(durations)
    mfu = 6 * summary["parameters"] * throughput / (8 * peak * 1e12)
    if not math.isclose(throughput, summary["throughput_tokens_s"], rel_tol=1e-8):
        raise ValueError(f"Throughput mismatch in {arm}")
    if not math.isclose(mfu, summary["mfu_estimate"], rel_tol=1e-8):
        raise ValueError(f"MFU mismatch in {arm}")
    runs[label] = {
        "overlap_comm": overlap,
        "micro_batch": micro,
        "accumulation_steps": accumulation,
        "timed_steps": measured,
        "tokens_per_second": throughput,
        "mfu_estimate": mfu,
        "mean_step_seconds": mean(durations),
        "step_cv_pct": 100 * stdev(durations) / mean(durations),
        "peak_allocated_gib": summary["peak_allocated_bytes"] / 2**30,
        "peak_reserved_gib": summary["peak_reserved_bytes"] / 2**30,
        "final_measured_loss": losses[label][-1],
    }


def compare(before, after):
    control = runs[before]
    experiment = runs[after]
    return {
        "from": before,
        "to": after,
        "throughput_gain_pct": 100 * (experiment["tokens_per_second"] / control["tokens_per_second"] - 1),
        "mfu_gain_percentage_points": 100 * (experiment["mfu_estimate"] - control["mfu_estimate"]),
        "max_measured_training_loss_abs_difference": max(
            abs(left - right) for left, right in zip(losses[before], losses[after], strict=True)
        ),
    }


report = {
    "global_batch": batch,
    "sequence_length": sequence,
    "warmup_steps": warmup,
    "bf16_tflops_per_gpu": peak,
    "runs": runs,
    "overlap_effect": compare("overlap-off-micro1", "overlap-on-micro1"),
    "micro_batch_and_accumulation_effect": compare("overlap-on-micro1", "overlap-on-micro2"),
    "combined_effect": compare("overlap-off-micro1", "overlap-on-micro2"),
}
output = json.dumps(report, indent=2, allow_nan=False) + "\n"
temporary = root / "comparison.json.tmp"
temporary.write_text(output)
temporary.replace(root / "comparison.json")
print(output, end="")
PY
