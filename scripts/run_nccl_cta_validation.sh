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
warmup=3
measured=7
arm_limit=300
shutdown_seconds=30

if [[ ${1:-} == --check ]]; then
    "$python" -B "$trainer" --help >/dev/null
    test -s "$model/config.json"
    test -s "$model/model.safetensors.index.json"
    "$python" -B - "$pack" "$((batch * sequence * (warmup + measured) + 1))" <<'PY'
import sys
import numpy as np

tokens = np.load(sys.argv[1], mmap_mode="r", allow_pickle=False)
required = int(sys.argv[2])
if tokens.ndim != 1 or tokens.dtype != np.dtype("<u4") or len(tokens) < required:
    raise ValueError(f"Expected a flat uint32 pack with at least {required:,} IDs")
print(f"NCCL training pack OK. Each arm uses the first {required:,} IDs.")
PY
    exit
fi

out=${1:?provide a new evidence directory}
deadline=${2:?provide the reservation deadline as a Unix timestamp}
[[ $deadline =~ ^[0-9]+$ ]]
labels=(auto-1 min-ctas4-1 min-ctas4-2 auto-2)
case ${3:-abba} in
    abba) ;;
    aba) labels=(auto-1 min-ctas4-1 auto-2) ;;
    *) echo 'Expected abba or aba' >&2; exit 2 ;;
esac
needed_seconds=$((arm_limit * ${#labels[@]} + shutdown_seconds))
if (( deadline - $(date +%s) < needed_seconds )); then
    echo "NCCL validation needs a ${needed_seconds}s reservation for ${#labels[@]} arms" >&2
    exit 2
fi

bash "$0" --check
exec 9>evidence/.gpu.lock
flock -n 9 || { echo 'Another Project 3 job holds the GPU lock' >&2; exit 1; }
mapfile -t memory_used < <(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits)
[[ ${#memory_used[@]} == 8 ]]
for used in "${memory_used[@]}"; do
    (( used <= 256 )) || { echo "GPU memory in use: $used MiB" >&2; exit 1; }
done
[[ -z $(nvidia-smi --query-compute-apps=pid --format=csv,noheader,nounits) ]]

mkdir "$out"
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
export CUDA_HOME=/usr/local/cuda TORCH_CUDA_ARCH_LIST=12.0 OMP_NUM_THREADS=2
export TOKENIZERS_PARALLELISM=false HF_HUB_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1
export TORCH_EXTENSIONS_DIR="$PWD/assets/.torch-extensions"
export NCCL_DEBUG=INFO NCCL_DEBUG_SUBSYS=INIT,ENV,GRAPH
unset NCCL_ALGO NCCL_PROTO NCCL_MIN_CTAS NCCL_MAX_CTAS NCCL_MIN_NCHANNELS NCCL_MAX_NCHANNELS
nvidia-smi topo -m >"$out/topology.txt"
nvidia-smi --query-gpu=index,name,pci.bus_id,memory.total,driver_version --format=csv >"$out/gpus.csv"
sha256sum "$0" "$trainer" "$pack" "$model/config.json" >"$out/inputs.sha256"

for label in "${labels[@]}"; do
    seconds_left=$((deadline - $(date +%s) - shutdown_seconds))
    if (( seconds_left < 250 )); then
        echo "Insufficient GPU time for $label: ${seconds_left}s" >&2
        exit 1
    fi
    limit=$((seconds_left < arm_limit ? seconds_left : arm_limit))
    nccl_env=(env -u NCCL_MIN_CTAS)
    if [[ $label == min-ctas4-* ]]; then
        nccl_env+=(NCCL_MIN_CTAS=4)
    fi
    command=("${nccl_env[@]}" "$python" -m torch.distributed.run --standalone --nproc_per_node=8
        "$trainer" --model 7B --zero-stage 1 --global-batch "$batch" --micro-batch 2
        --sequence-length "$sequence" --warmup-steps "$warmup" --measured-steps "$measured"
        --dense-bf16-tflops-per-gpu "$peak" --native-causal-gqa --overlap-comm --data "$pack"
        --run-dir "$out/$label")
    printf '%q ' "${command[@]}" >"$out/$label.command"
    printf '\n' >>"$out/$label.command"
    printf '%s START %s limit=%ss\n' "$(date -Is)" "$label" "$limit"
    timeout --signal=TERM --kill-after="$shutdown_seconds" "$limit" "${command[@]}" >"$out/$label.log" 2>&1
    test -s "$out/$label/summary.json"
    printf '%s PASS %s\n' "$(date -Is)" "$label"
done

python3 -B - "$out" "$peak" "$batch" "$sequence" "$warmup" "$measured" "${labels[@]}" <<'PY'
import csv
import json
import math
import re
import sys
from pathlib import Path
from statistics import mean, stdev

root = Path(sys.argv[1])
peak = float(sys.argv[2])
batch, sequence, warmup, measured = map(int, sys.argv[3:7])
labels = sys.argv[7:]
runs = {}
reference_config = None
reference_loss = None
reference_parameters = None
for label in labels:
    arm = root / label
    config = json.loads((arm / "config.json").read_text())
    summary = json.loads((arm / "summary.json").read_text())
    arguments = config["arguments"]
    if (
        config["model"] != "Qwen2.5-7B" or config["world_size"] != 8
        or config["accumulation_steps"] != 32 or config["devices"] != "0,1,2,3,4,5,6,7"
        or not arguments["native_causal_gqa"] or not arguments["overlap_comm"]
        or summary["zero_stage"] != 1 or summary["micro_batch"] != 2
        or summary["global_batch"] != batch or summary["sequence_length"] != sequence
    ):
        raise ValueError(f"Unexpected training configuration in {arm}")
    del arguments["run_dir"]
    if reference_config is None:
        reference_config = config
        reference_parameters = summary["parameters"]
    if config != reference_config or summary["parameters"] != reference_parameters:
        raise ValueError(f"Configuration changed in {arm}")
    with (arm / "steps.csv").open() as stream:
        rows = list(csv.DictReader(stream))
    if [int(row["optimizer_step"]) for row in rows] != list(range(warmup + 1, warmup + measured + 1)):
        raise ValueError(f"Unexpected timed steps in {arm}")
    seconds = [float(row["step_seconds_rank_max"]) for row in rows]
    loss = [float(row["loss_rank_mean"]) for row in rows]
    if not all(math.isfinite(value) and value > 0 for value in seconds) or not all(map(math.isfinite, loss)):
        raise ValueError(f"Invalid timing or loss in {arm}")
    if reference_loss is None:
        reference_loss = loss
    throughput = batch * sequence / mean(seconds)
    mfu = 6 * summary["parameters"] * throughput / (8 * peak * 1e12)
    if not math.isclose(throughput, summary["throughput_tokens_s"], rel_tol=1e-8):
        raise ValueError(f"Throughput mismatch in {arm}")
    if not math.isclose(mfu, summary["mfu_estimate"], rel_tol=1e-8):
        raise ValueError(f"MFU mismatch in {arm}")
    log = (root / f"{label}.log").read_text()
    channels = sorted(set(map(int, re.findall(r"(\d+) coll channels,", log))))
    transports = sorted(set(re.findall(r"Channel \d+ : [^\n]+? via (\S+)", log)))
    if not channels or not transports:
        raise ValueError(f"NCCL did not log the requested channel and transport evidence in {arm}")
    runs[label] = {
        "min_ctas": 4 if label.startswith("min-ctas4-") else None,
        "coll_channels_reported": channels,
        "transports_reported": transports,
        "tokens_per_second": throughput,
        "mfu_estimate": mfu,
        "mean_step_seconds": mean(seconds),
        "step_cv_pct": 100 * stdev(seconds) / mean(seconds),
        "peak_allocated_gib": summary["peak_allocated_bytes"] / 2**30,
        "max_training_loss_abs_diff_vs_auto_1": max(abs(a - b) for a, b in zip(reference_loss, loss, strict=True)),
    }

auto = [runs[label] for label in labels if label.startswith("auto-")]
four_ctas = [runs[label] for label in labels if label.startswith("min-ctas4-")]
auto_rate = mean(run["tokens_per_second"] for run in auto)
cta_rate = mean(run["tokens_per_second"] for run in four_ctas)
report = {
    "order": labels,
    "global_batch": batch,
    "sequence_length": sequence,
    "warmup_steps": warmup,
    "timed_steps_per_run": measured,
    "runs": runs,
    "min_ctas_4_throughput_gain_pct": 100 * (cta_rate / auto_rate - 1),
    "min_ctas_4_mfu_gain_percentage_points": 100 * (
        mean(run["mfu_estimate"] for run in four_ctas) - mean(run["mfu_estimate"] for run in auto)
    ),
    "auto_last_minus_first_pct": 100 * (auto[-1]["tokens_per_second"] / auto[0]["tokens_per_second"] - 1),
    "all_min_ctas_4_runs_faster_than_auto": min(run["tokens_per_second"] for run in four_ctas)
    > max(run["tokens_per_second"] for run in auto),
    "min_ctas_4_channel_count_changed_in_all_runs": all(
        all(run["coll_channels_reported"] != control["coll_channels_reported"] for control in auto)
        for run in four_ctas
    ),
}
output = json.dumps(report, indent=2, allow_nan=False) + "\n"
temporary = root / "comparison.json.tmp"
temporary.write_text(output)
temporary.replace(root / "comparison.json")
print(output, end="")
PY
