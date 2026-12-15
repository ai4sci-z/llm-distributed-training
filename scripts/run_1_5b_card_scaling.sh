#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."

trainer=scripts/train_deepspeed.py
python=.train-venv/bin/python
pack=data/wikitext103-qwen25-2048.npy
model=assets/models/Qwen2.5-1.5B
peak=467.80416
batch=32
length=2048
warmup=20
measured=100

preflight() {
    "$python" -B "$trainer" --help >/dev/null
    test -s "$model/config.json"
    test -s "$model/model.safetensors"
    "$python" -B - "$pack" "$((batch * length * (warmup + measured) + 1))" <<'PY'
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

pack = Path(sys.argv[1])
needed = int(sys.argv[2])
tokens = np.load(pack, mmap_mode="r", allow_pickle=False)
if tokens.ndim != 1 or tokens.dtype != np.dtype("<u4") or tokens.size < needed:
    raise ValueError(f"Expected at least {needed:,} uint32 tokens in {pack}")
metadata = json.loads(pack.with_suffix(".json").read_text())
with pack.open("rb") as stream:
    observed = hashlib.file_digest(stream, "sha256").hexdigest()
if observed != metadata["sha256"]:
    raise ValueError(f"Checksum mismatch in {pack}")
print(f"Verified {pack}; each arm reads {needed - 1:,} training tokens and one label lookahead")
PY
}

if [[ ${1:-} == --check ]]; then
    preflight
    exit
fi

out=${1:?provide a new evidence directory}
deadline=${2:?provide the GPU reservation end as a Unix timestamp}
[[ $deadline =~ ^[1-9][0-9]*$ ]]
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
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_HOME=/usr/local/cuda OMP_NUM_THREADS=2
export TORCH_CUDA_ARCH_LIST=12.0 TOKENIZERS_PARALLELISM=false HF_HUB_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1
export NCCL_DEBUG=WARN TORCH_EXTENSIONS_DIR="$PWD/assets/.torch-extensions"
unset NCCL_ALGO NCCL_PROTO NCCL_MIN_CTAS
nvidia-smi topo -m >"$out/topology.txt"
nvidia-smi --query-gpu=index,pci.bus_id,name,memory.total,driver_version --format=csv >"$out/gpus.csv"
sha256sum "$0" "$trainer" "$pack" "$model/config.json" "$model/model.safetensors" >"$out/inputs.sha256"

run_arm() {
    local label=$1 visible=$2 count=$3
    local remaining=$((deadline - $(date +%s) - 45))
    if (( remaining < 250 )); then
        printf '%s SKIP %s (%ss remain before cleanup)\n' "$(date -Is)" "$label" "$remaining"
        return 124
    fi
    local limit=390
    if (( remaining < limit )); then
        limit=$remaining
    fi
    local -a command=("$python" -m torch.distributed.run --standalone --nproc_per_node="$count"
        "$trainer" --model 1.5B --zero-stage 1 --global-batch "$batch" --micro-batch 1
        --sequence-length "$length" --warmup-steps "$warmup" --measured-steps "$measured"
        --dense-bf16-tflops-per-gpu "$peak" --data "$pack" --overlap-comm --run-dir "$out/$label")
    {
        printf 'CUDA_VISIBLE_DEVICES=%q ' "$visible"
        printf '%q ' "${command[@]}"
        printf '\n'
    } >"$out/$label.command"
    printf '%s START %s with GPUs %s\n' "$(date -Is)" "$label" "$visible"
    local status=0
    CUDA_VISIBLE_DEVICES="$visible" timeout --signal=TERM --kill-after=30 "$limit" \
        "${command[@]}" >"$out/$label.log" 2>&1 || status=$?
    if (( status == 0 )) && [[ -s "$out/$label/summary.json" ]]; then
        printf '%s PASS %s\n' "$(date -Is)" "$label"
        return 0
    fi
    if (( status == 0 )); then
        status=1
    fi
    printf '%s FAIL %s (%s)\n' "$(date -Is)" "$label" "$status" >&2
    tail -20 "$out/$label.log" >&2
    return "$status"
}

status=0
run_arm four-local 4,5,6,7 4 || status=$?
if (( status == 0 )); then run_arm four-split 0,1,4,5 4 || status=$?; fi
if (( status == 0 )); then run_arm eight 0,1,2,3,4,5,6,7 8 || status=$?; fi

python3 -B - "$out" "$batch" "$length" "$warmup" "$measured" "$peak" <<'PY'
import csv
import json
import math
import sys
from pathlib import Path
from statistics import mean, stdev

root = Path(sys.argv[1])
batch, length, warmup, measured = map(int, sys.argv[2:6])
peak = float(sys.argv[6])
arms = {"four-local": "4,5,6,7", "four-split": "0,1,4,5", "eight": "0,1,2,3,4,5,6,7"}
runs = {}
reference_args = None
reference_optimizer = None
for label, devices in arms.items():
    folder = root / label
    if not (folder / "summary.json").is_file():
        continue
    summary = json.loads((folder / "summary.json").read_text())
    config = json.loads((folder / "config.json").read_text())
    with (folder / "steps.csv").open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    world = len(devices.split(","))
    if (summary["world_size"], summary["accumulation_steps"], config["devices"]) != (world, batch // world, devices):
        raise ValueError(f"Unexpected GPU placement or accumulation in {folder}")
    if (summary["model"], summary["zero_stage"], summary["micro_batch"], summary["global_batch"],
        summary["sequence_length"], summary["parameters"]) != ("Qwen2.5-1.5B", 1, 1, batch, length, 1543714304):
        raise ValueError(f"Unexpected training workload in {folder}")
    if [int(row["optimizer_step"]) for row in rows] != list(range(warmup + 1, warmup + measured + 1)):
        raise ValueError(f"Unexpected timed steps in {folder}")
    times = [float(row["step_seconds_rank_max"]) for row in rows]
    losses = [float(row["loss_rank_mean"]) for row in rows]
    if not all(math.isfinite(t) and t > 0 for t in times) or not all(map(math.isfinite, losses)):
        raise ValueError(f"Invalid timings or losses in {folder}")
    rate = batch * length / mean(times)
    mfu = 6 * summary["parameters"] * rate / (world * peak * 1e12)
    if not math.isclose(rate, summary["throughput_tokens_s"], rel_tol=1e-8) or not math.isclose(mfu, summary["mfu_estimate"], rel_tol=1e-8):
        raise ValueError(f"Stored throughput or MFU disagrees with logs in {folder}")
    arguments = dict(config["arguments"])
    del arguments["run_dir"]
    optimizer = config["deep_speed_config"]["optimizer"]
    if reference_args is None:
        reference_args = arguments
        reference_optimizer = optimizer
    if (arguments, optimizer) != (reference_args, reference_optimizer):
        raise ValueError(f"Training arguments changed in {folder}")
    runs[label] = {
        "devices": devices,
        "world_size": world,
        "accumulation_steps": summary["accumulation_steps"],
        "throughput_tokens_s": rate,
        "throughput_per_gpu_tokens_s": rate / world,
        "mfu_estimate": mfu,
        "step_cv_pct": 100 * stdev(times) / mean(times),
        "allocated_gib": summary["peak_allocated_bytes"] / 2**30,
        "reserved_gib": summary["peak_reserved_bytes"] / 2**30,
    }
result = {"runs": runs, "missing_arms": [label for label in arms if label not in runs]}
for numerator, denominator, key in (
    ("four-local", "four-split", "four_local_over_split"),
    ("eight", "four-local", "eight_over_four_local"),
):
    if numerator in runs and denominator in runs:
        result[key] = runs[numerator]["throughput_tokens_s"] / runs[denominator]["throughput_tokens_s"]
temporary = root / "comparison.json.tmp"
temporary.write_text(json.dumps(result, indent=2) + "\n")
temporary.replace(root / "comparison.json")
print(json.dumps(result, indent=2))
PY
exit "$status"
