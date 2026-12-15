#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."

mode=${1:?provide --check, screen, or profile}
python=.train-venv/bin/python
trainer=scripts/train_deepspeed_bucket.py
pack=evidence/mfu-sweep/long-20261129T004821Z/train.npy
validation=data/wikitext103-qwen25-2048-validation.npy
batch=512
sequence=2048
peak=467.80416
warmup=5
measured=8

preflight() {
    bash -n "$0"
    "$python" -B "$trainer" --help >/dev/null
    test -s "$pack" -a -s "$validation"
    test -s assets/models/Qwen2.5-7B/model.safetensors.index.json
    "$python" -B - "$pack" "$validation" "$batch" "$sequence" "$((warmup + measured))" <<'PY'
import sys

import numpy as np

training, validation, batch, length, steps = sys.argv[1:]
length = int(length)
for path, minimum in ((training, int(batch) * length * int(steps) + 1), (validation, length * 8 + 1)):
    tokens = np.load(path, mmap_mode="r", allow_pickle=False)
    if tokens.ndim != 1 or tokens.dtype != np.dtype("<u4") or tokens.size < minimum:
        raise ValueError(f"{path}: expected at least {minimum:,} flat uint32 token IDs")
    if path == validation and ((tokens.size - 1) // length) % 8:
        raise ValueError(f"{path}: validation sequences must divide evenly across eight ranks")
PY
}

if [[ $mode == --check ]]; then
    preflight
    command -v nsys
    exit
fi

out=${2:?provide a new evidence directory}
deadline=${3:?provide the GPU reservation deadline as Unix seconds}
case "$mode" in
    screen) ;;
    profile)
        command -v nsys >/dev/null
        ;;
    *)
        echo "Unknown mode: $mode" >&2
        exit 2
        ;;
esac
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
unset NCCL_ALGO NCCL_PROTO NCCL_MIN_CTAS
nvidia-smi topo -m >"$out/topology.txt"
nvidia-smi --query-gpu=index,name,memory.total,driver_version --format=csv >"$out/gpus.csv"
sha256sum "$0" "$trainer" scripts/train_deepspeed_attention.py scripts/analyze_profiles.py \
    "$pack" "$validation" assets/models/Qwen2.5-7B/config.json >"$out/inputs.sha256"

run_arm() {
    local label=$1 bucket=$2 capture=$3
    local left=$((deadline - $(date +%s) - 45))
    local limit=900 arm_steps=$measured
    local -a arguments=(--validation-data "$validation")
    local -a prefix=()
    if (( capture )); then
        arm_steps=3
        arguments=(--profile-steps 3)
        prefix=(nsys profile --trace=cuda,nvtx,osrt --sample=none --cpuctxsw=none --wait=all
            --capture-range=cudaProfilerApi --capture-range-end=stop --output="$out/trace")
    fi
    if (( left < 500 )); then
        printf '%s SKIP %s only %s seconds in reservation\n' "$(date -Is)" "$label" "$left"
        return 1
    fi
    if (( left < limit )); then
        limit=$left
    fi
    local -a command=("${prefix[@]}" "$python" -m torch.distributed.run --standalone --nproc_per_node=8
        "$trainer" --model 7B --zero-stage 1 --global-batch "$batch" --micro-batch 2
        --sequence-length "$sequence" --warmup-steps "$warmup" --measured-steps "$arm_steps"
        --dense-bf16-tflops-per-gpu "$peak" --native-causal-gqa --overlap-comm --data "$pack"
        --reduce-bucket-size "$bucket" --run-dir "$out/$label" "${arguments[@]}")
    {
        printf '%q ' "${command[@]}"
        printf '\n'
    } >"$out/$label.command"
    printf '%s START %s limit=%ss\n' "$(date -Is)" "$label" "$limit"
    if timeout --signal=TERM --kill-after=45 "$limit" "${command[@]}" >"$out/$label.log" 2>&1 \
        && test -s "$out/$label/summary.json"; then
        printf '%s PASS %s\n' "$(date -Is)" "$label"
    else
        printf '%s FAIL %s (see %s)\n' "$(date -Is)" "$label" "$out/$label.log" >&2
        return 1
    fi
}

if [[ $mode == profile ]]; then
    nsys --version >"$out/nsys-version.txt"
    run_arm profile-25m 25000000 1
    nsys export --type=sqlite --output="$out/trace.sqlite" "$out/trace.nsys-rep" >"$out/export.log" 2>&1
    "$python" -B - "$out" <<'PY'
import json
import sys
from pathlib import Path
from statistics import mean

sys.path.insert(0, "scripts")
from analyze_profiles import capture

out = Path(sys.argv[1])
summary = json.loads((out / "profile-25m/summary.json").read_text())
rows = capture(out / "trace.sqlite")
steps = summary["measured_steps"]
if len(rows) != 8 or steps != 3:
    raise ValueError("Expected three profiled steps on eight devices")
keys = (
    "compute_union_ms", "nccl_union_ms", "nccl_compute_overlap_ms", "nccl_without_compute_ms",
    "allreduce_calls", "allreduce_sum_ms", "allgather_calls", "allgather_sum_ms",
)
mean_per_gpu_per_step = {key: mean(row[key] for row in rows) / steps for key in keys}
result = {
    "configuration": "Qwen2.5-7B, 8 GPUs, ZeRO-1, native causal GQA, batch 512, microbatch 2, sequence 2048",
    "steps": steps,
    "mean_profiled_step_ms": summary["mean_step_seconds"] * 1000,
    "mean_per_gpu_per_step": mean_per_gpu_per_step,
    "exposed_nccl_pct_of_profiled_step": (
        100 * mean_per_gpu_per_step["nccl_without_compute_ms"] / (1000 * summary["mean_step_seconds"])
    ),
    "per_device_capture_totals": rows,
}
(out / "timeline.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
print(json.dumps(result["mean_per_gpu_per_step"], indent=2))
PY
    exit
fi

failed=0
run_arm control-25m-a 25000000 0 || failed=1
run_arm reduce-12m5 12500000 0 || failed=1
run_arm reduce-50m 50000000 0 || failed=1
run_arm reduce-100m 100000000 0 || failed=1
run_arm control-25m-b 25000000 0 || failed=1

"$python" -B - "$out" "$measured" "$warmup" "$peak" <<'PY'
import csv
import json
import math
import sys
from pathlib import Path
from statistics import mean, stdev

out = Path(sys.argv[1])
measured, warmup = map(int, sys.argv[2:4])
peak = float(sys.argv[4])
labels = {
    "control-25m-a": 25_000_000, "reduce-12m5": 12_500_000,
    "reduce-50m": 50_000_000, "reduce-100m": 100_000_000, "control-25m-b": 25_000_000,
}
runs = {}
losses = {}
missing = []
reference = None
for label, count in labels.items():
    arm = out / label
    if not (arm / "summary.json").is_file():
        missing.append(label)
        continue
    summary = json.loads((arm / "summary.json").read_text())
    config = json.loads((arm / "config.json").read_text())
    args = config["arguments"]
    assert args["native_causal_gqa"] and args["overlap_comm"]
    assert config["deep_speed_config"]["zero_optimization"]["reduce_bucket_size"] == count
    assert summary["zero_stage"] == 1 and config["world_size"] == 8
    assert (summary["global_batch"], summary["micro_batch"], summary["sequence_length"]) == (512, 2, 2048)
    for key in ("run_dir", "reduce_bucket_size"):
        del args[key]
    if reference is None:
        reference = args
    assert args == reference
    with (arm / "steps.csv").open() as stream:
        rows = list(csv.DictReader(stream))
    assert [int(row["optimizer_step"]) for row in rows] == list(range(warmup + 1, warmup + measured + 1))
    seconds = [float(row["step_seconds_rank_max"]) for row in rows]
    loss = [float(row["loss_rank_mean"]) for row in rows]
    assert all(math.isfinite(value) and value > 0 for value in seconds)
    assert all(math.isfinite(value) for value in loss)
    losses[label] = loss
    rate = summary["tokens_per_step"] / mean(seconds)
    mfu = 6 * summary["parameters"] * rate / (8 * peak * 1e12)
    assert math.isclose(rate, summary["throughput_tokens_s"], rel_tol=1e-8)
    assert math.isclose(mfu, summary["mfu_estimate"], rel_tol=1e-8)
    validation = json.loads((arm / "validation.json").read_text())
    runs[label] = {
        "reduce_bucket_elements": count,
        "timed_steps": measured,
        "throughput_tokens_s": rate,
        "mfu_estimate": mfu,
        "step_cv_pct": 100 * stdev(seconds) / mean(seconds),
        "peak_allocated_gib": summary["peak_allocated_bytes"] / 2**30,
        "peak_reserved_gib": summary["peak_reserved_bytes"] / 2**30,
        "initial_validation_nll": validation["initial"]["nll"],
        "final_validation_nll": validation["final"]["nll"],
    }

controls = [key for key in ("control-25m-a", "control-25m-b") if key in runs]
if controls:
    baseline = mean(runs[key]["throughput_tokens_s"] for key in controls)
    for key, row in runs.items():
        row["throughput_delta_vs_mean_control_pct"] = 100 * (row["throughput_tokens_s"] / baseline - 1)
        row["max_step_loss_abs_difference_vs_first_control"] = max(
            abs(a - b) for a, b in zip(losses[key], losses[controls[0]], strict=True)
        )
        row["final_validation_nll_delta_vs_first_control"] = (
            row["final_validation_nll"] - runs[controls[0]]["final_validation_nll"]
        )

result = {"runs": runs, "missing_or_failed_arms": missing, "baseline_arms": controls}
(out / "comparison.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
print(json.dumps(result, indent=2))
PY
exit "$failed"
