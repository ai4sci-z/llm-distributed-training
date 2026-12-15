#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."

phase=${1:?provide screen, confirm-liger, or confirm-pytorch}
out=${2:?provide a new evidence directory}
deadline=${3:?provide the authorized GPU deadline as a Unix timestamp}
[[ $deadline =~ ^[0-9]+$ ]]

case "$phase" in
    screen) backends=(liger pytorch); warmup=5; measured=12; arm_limit=1100; min_arm_time=640 ;;
    confirm-liger|confirm-pytorch)
        backends=("${phase#confirm-}"); warmup=20; measured=100; arm_limit=4500; min_arm_time=2950 ;;
    *) echo "Unknown phase: $phase" >&2; exit 2 ;;
esac

python=.train-venv/bin/python
trainer=scripts/train_deepspeed_linear_ce.py
wrapper=scripts/qwen_chunked_linear_ce.py
checker=scripts/check_linear_ce.py
pack=evidence/mfu-sweep/long-20261129T004821Z/train.npy
validation=data/wikitext103-qwen25-2048-validation.npy
model=assets/models/Qwen2.5-7B
chunk_size=1024
peak=467.80416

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
export PYTHONPATH="$PWD/assets/.linear-ce-deps${PYTHONPATH:+:$PYTHONPATH}"
unset NCCL_ALGO NCCL_PROTO NCCL_MIN_CTAS NCCL_MAX_CTAS
nvidia-smi topo -m >"$out/topology.txt"
nvidia-smi --query-gpu=index,name,memory.total,driver_version --format=csv >"$out/gpus.csv"
sha256sum "$0" "$trainer" "$wrapper" "$checker" "$pack" "$validation" \
    "$model"/config.json "$model"/*.safetensors assets/.linear-ce-deps/liger_kernel-*/RECORD >"$out/inputs.sha256"
CUDA_VISIBLE_DEVICES= "$python" -B -c 'from importlib.metadata import version; print(version("liger-kernel"))' >"$out/liger-version.txt"

passed=()
failed=0
for backend in "${backends[@]}"; do
    seconds_left=$((deadline - $(date +%s) - 30))
    (( seconds_left >= 180 )) || break
    printf '%s CHECK %s numerical equivalence\n' "$(date -Is)" "$backend"
    if CUDA_VISIBLE_DEVICES=0 timeout --signal=TERM --kill-after=20 140 "$python" -B "$checker" \
        --device cuda --backend "$backend" --chunk-size "$chunk_size" --full-head \
        >"$out/$backend-numerics.json" 2>"$out/$backend-numerics.log"; then
        passed+=("$backend")
    else
        failed=1
        printf '%s FAIL %s numerical equivalence\n' "$(date -Is)" "$backend"
    fi
done
((${#passed[@]} > 0))

run_arm() {
    local label=$1 limit=$arm_limit seconds_left
    shift
    seconds_left=$((deadline - $(date +%s) - 60))
    (( seconds_left >= min_arm_time )) || { echo "Remaining GPU time is ${seconds_left}s for $label" >&2; return 1; }
    if (( seconds_left < limit )); then
        limit=$seconds_left
    fi
    local -a command=("$python" -m torch.distributed.run --standalone --nproc_per_node=8
        "$trainer" --model 7B --zero-stage 1 --global-batch 512 --micro-batch 2
        --sequence-length 2048 --warmup-steps "$warmup" --measured-steps "$measured"
        --dense-bf16-tflops-per-gpu "$peak" --native-causal-gqa --data "$pack"
        --validation-data "$validation" --run-dir "$out/$label" "$@")
    {
        printf '%q ' "${command[@]}"
        printf '\n'
    } >"$out/$label.command"
    printf '%s START %s limit=%ss\n' "$(date -Is)" "$label" "$limit"
    timeout --signal=TERM --kill-after=45 "$limit" "${command[@]}" >"$out/$label.log" 2>&1 || return
    test -s "$out/$label/summary.json" || return
    printf '%s PASS %s\n' "$(date -Is)" "$label"
}

run_arm control
for backend in "${passed[@]}"; do
    option=(--liger-linear-ce)
    if [[ $backend == pytorch ]]; then
        option=(--linear-ce-chunk-size "$chunk_size")
    fi
    run_arm "$backend" "${option[@]}" || failed=1
done

"$python" -B - "$out" "$phase" "$measured" "${passed[@]}" <<'PY'
import csv
import json
import math
import sys
from pathlib import Path
from statistics import mean, stdev

root = Path(sys.argv[1])
phase = sys.argv[2]
expected_steps = int(sys.argv[3])
runs = {}
losses = {}
control_args = None
for label in ("control", *sys.argv[4:]):
    arm = root / label
    if not (arm / "summary.json").exists():
        continue
    summary = json.loads((arm / "summary.json").read_text())
    validation = json.loads((arm / "validation.json").read_text())
    arguments = json.loads((arm / "config.json").read_text())["arguments"]
    arguments.pop("run_dir")
    chunk_size = arguments.pop("linear_ce_chunk_size")
    is_liger = arguments.pop("liger_linear_ce")
    assert is_liger == (label == "liger")
    assert (chunk_size is not None) == (label == "pytorch")
    if control_args is None:
        control_args = arguments
    assert arguments == control_args, label
    assert arguments["native_causal_gqa"] and summary["parameters"] == 7_615_616_512
    assert (summary["world_size"], summary["global_batch"], summary["micro_batch"], summary["sequence_length"]) == (8, 512, 2, 2048)
    with (arm / "steps.csv").open() as stream:
        rows = list(csv.DictReader(stream))
    warmup = arguments["warmup_steps"]
    assert [int(row["optimizer_step"]) for row in rows] == list(range(warmup + 1, warmup + expected_steps + 1))
    durations = [float(row["step_seconds_rank_max"]) for row in rows]
    assert all(math.isfinite(value) and value > 0 for value in durations)
    losses[label] = [float(row["loss_rank_mean"]) for row in rows]
    throughput = 512 * 2048 / mean(durations)
    mfu = 6 * summary["parameters"] * throughput / (8 * 467.80416e12)
    assert math.isclose(throughput, summary["throughput_tokens_s"], rel_tol=1e-8)
    assert math.isclose(mfu, summary["mfu_estimate"], rel_tol=1e-8)
    runs[label] = {
        "timed_steps": len(rows),
        "throughput_tokens_s": throughput,
        "mfu": mfu,
        "step_cv_pct": 100 * stdev(durations) / mean(durations),
        "peak_allocated_gib": summary["peak_allocated_bytes"] / 2**30,
        "peak_reserved_gib": summary["peak_reserved_bytes"] / 2**30,
        "initial_validation_nll": validation["initial"]["nll"],
        "final_validation_nll": validation["final"]["nll"],
        "validation_tokens": validation["final"]["tokens"],
        "linear_ce_chunk_size": chunk_size,
    }
control = runs["control"]
for label, result in runs.items():
    if label == "control":
        continue
    assert math.isclose(result["initial_validation_nll"], control["initial_validation_nll"], abs_tol=0.001)
    assert result["validation_tokens"] == control["validation_tokens"]
    result["throughput_gain_pct"] = 100 * (result["throughput_tokens_s"] / control["throughput_tokens_s"] - 1)
    result["peak_allocated_delta_gib"] = result["peak_allocated_gib"] - control["peak_allocated_gib"]
    result["max_training_loss_abs_difference"] = max(abs(a - b) for a, b in zip(losses[label], losses["control"], strict=True))
    result["final_validation_nll_delta"] = result["final_validation_nll"] - control["final_validation_nll"]
comparison = {
    "phase": phase,
    "validation": "Explicit logits and FP32 CE for every arm on the same held-out token set",
    "training": "Same fixed repeated tokens for every arm",
    "runs": runs,
}
(root / "comparison.json").write_text(json.dumps(comparison, indent=2, allow_nan=False) + "\n")
print(json.dumps(comparison, indent=2, allow_nan=False))
PY

exit "$failed"
