#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
out=${1:?provide a new output directory}
exec 9>evidence/.gpu.lock
flock -n 9
mapfile -t gpu_usage < <(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits)
[[ ${#gpu_usage[@]} == 8 ]]
for used in "${gpu_usage[@]}"; do
    (( used <= 256 )) || { echo "GPU memory in use: $used MiB" >&2; exit 1; }
done
[[ -z $(nvidia-smi --query-compute-apps=pid --format=csv,noheader,nounits) ]]
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
export CUDA_HOME=/usr/local/cuda TORCH_CUDA_ARCH_LIST=12.0 OMP_NUM_THREADS=2
export TOKENIZERS_PARALLELISM=false HF_HUB_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1 NCCL_DEBUG=WARN
export TORCH_EXTENSIONS_DIR="$PWD/assets/.torch-extensions"
unset NCCL_ALGO NCCL_PROTO
trainer=scripts/train_deepspeed_attention.py
pack=evidence/mfu-sweep/long-20261129T004821Z/train.npy
short_pack=data/wikitext103-qwen25-2048-large.npy
validation=data/wikitext103-qwen25-2048-validation.npy
mkdir -p "$(dirname "$out")"
mkdir "$out"
nvidia-smi topo -m >"$out/topology.txt"
nvidia-smi --query-gpu=index,name,memory.total,driver_version --format=csv >"$out/gpus.csv"
sha256sum "$0" "$trainer" "$pack" "$short_pack" "$validation" assets/models/Qwen2.5-7B/*.safetensors >"$out/inputs.sha256"
launcher=(.train-venv/bin/python -m torch.distributed.run --standalone --nproc_per_node=8
    "$trainer" --model 7B --zero-stage 1 --micro-batch 2 --sequence-length 2048
    --dense-bf16-tflops-per-gpu 467.80416)
run() {
    local label=$1 limit=$2
    shift 2
    local -a command=("${launcher[@]}" --run-dir "$out/$label" "$@")
    printf '%q ' "${command[@]}" >"$out/$label.command"
    printf '\n' >>"$out/$label.command"
    printf '%s START %s\n' "$(date -Is)" "$label"
    timeout --signal=TERM --kill-after=45 "$limit" "${command[@]}" >"$out/$label.log" 2>&1
    test -s "$out/$label/summary.json"
    printf '%s PASS %s\n' "$(date -Is)" "$label"
}
run smoke 300 --global-batch 32 --warmup-steps 3 --measured-steps 1 \
    --data "$short_pack" --native-causal-gqa --torch-profile
python3 -B - "$out" <<'PY'
import json
import sys
from collections import Counter
from pathlib import Path

root = Path(sys.argv[1])
trace = json.loads((root / "smoke/torch-profiler.json").read_text())
names = Counter(event.get("name") for event in trace["traceEvents"] if event.get("cat") == "cpu_op")
keys = ["aten::_scaled_dot_product_flash_attention", "aten::_scaled_dot_product_flash_attention_backward"]
observations = {key: names[key] for key in keys}
if min(observations.values()) < 1:
    raise RuntimeError(f"Flash forward/backward missing: {observations}")
(root / "flash-dispatch.json").write_text(json.dumps(observations, indent=2) + "\n")
print(observations)
PY
long_args=(--global-batch 512 --warmup-steps 20 --measured-steps 100 --data "$pack" --validation-data "$validation")
run control 4500 "${long_args[@]}"
run gqa 4500 "${long_args[@]}" --native-causal-gqa
python3 -B - "$out" <<'PY'
import csv
import json
import math
import sys
from pathlib import Path
from statistics import mean, stdev

root = Path(sys.argv[1])
results = {}
for label in ("control", "gqa"):
    run = root / label
    summary = json.loads((run / "summary.json").read_text())
    validation = json.loads((run / "validation.json").read_text())
    with (run / "steps.csv").open() as stream:
        rows = list(csv.DictReader(stream))
    assert [int(row["optimizer_step"]) for row in rows] == list(range(21, 121))
    durations = [float(row["step_seconds_rank_max"]) for row in rows]
    assert all(math.isfinite(value) and value > 0 for value in durations)
    losses = [float(row["loss_rank_mean"]) for row in rows]
    rate = 512 * 2048 / mean(durations)
    assert math.isclose(rate, summary["throughput_tokens_s"], rel_tol=1e-8)
    factor = 6 * summary["parameters"] / (8 * 467.80416e12)
    results[label] = {
        "timed_steps": len(rows), "throughput_tokens_s": rate, "mfu": rate * factor,
        "step_cv_pct": 100 * stdev(durations) / mean(durations),
        "allocated_gib": summary["peak_allocated_bytes"] / 2**30,
        "reserved_gib": summary["peak_reserved_bytes"] / 2**30,
        "initial_validation_nll": validation["initial"]["nll"],
        "final_validation_nll": validation["final"]["nll"],
        "training_losses": losses,
    }
control, gqa = results.values()
max_delta = max(abs(a-b) for a, b in zip(control.pop("training_losses"), gqa.pop("training_losses"), strict=True))
comparison = {
    "runs": results,
    "throughput_gain_pct": 100 * (gqa["throughput_tokens_s"] / control["throughput_tokens_s"] - 1),
    "max_timed_training_loss_abs_difference": max_delta,
    "final_validation_nll_gqa_minus_control": gqa["final_validation_nll"] - control["final_validation_nll"],
    "validation_attention": "Both runs use the common default evaluation path.",
    "training_input": "Fixed repeated token pack used for throughput; validation is held out.",
}
(root / "comparison.json").write_text(json.dumps(comparison, indent=2) + "\n")
print(json.dumps(comparison, indent=2))
PY
