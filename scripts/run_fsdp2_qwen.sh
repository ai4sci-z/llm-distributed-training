#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."

python=.train-venv/bin/python
fsdp=scripts/train_fsdp2_qwen.py
reference=scripts/train_deepspeed_tuned.py
model=assets/models/Qwen2.5-7B
pack=evidence/mfu-sweep/long-20261129T004821Z/train.npy
validation=data/wikitext103-qwen25-2048-validation.npy
warmup=5
measured=10
peak=467.80416

preflight() {
    CUDA_VISIBLE_DEVICES='' "$python" -B "$fsdp" --help >/dev/null
    CUDA_VISIBLE_DEVICES='' "$python" -B "$reference" --help >/dev/null
    "$python" -B - "$model" "$pack" "$validation" "$((512 * 2048 * (warmup + measured) + 1))" <<'PY'
import json
from pathlib import Path
import sys

import numpy as np
from safetensors import safe_open

model, training, validation = map(Path, sys.argv[1:4])
index = json.loads((model / "model.safetensors.index.json").read_text())
for filename in sorted(set(index["weight_map"].values())):
    with safe_open(model / filename, framework="pt", device="cpu") as shard:
        for key in shard.keys():
            if shard.get_slice(key).get_dtype() != "BF16":
                raise ValueError(f"{filename}: {key} does not have BF16 checkpoint values")
train_ids = np.load(training, mmap_mode="r", allow_pickle=False)
eval_ids = np.load(validation, mmap_mode="r", allow_pickle=False)
for ids in (train_ids, eval_ids):
    if ids.ndim != 1 or ids.dtype != np.dtype("<u4"):
        raise ValueError("Expected flat uint32 token packs")
if train_ids.size < int(sys.argv[4]) or eval_ids.size < 8 * 2048 + 1:
    raise ValueError("Training or validation token pack is too short")
if (eval_ids.size - 1) // 2048 % 8:
    raise ValueError("Validation sequences must divide evenly across eight ranks")
print("FSDP2 model, token packs, and CLI preflight passed")
PY
}

if [[ ${1:-} == --check ]]; then
    preflight
    exit
fi

out=${1:?provide a new evidence directory}
deadline=${2:?provide the authorized GPU deadline as Unix seconds}
ce=${3:-torch}
[[ $deadline =~ ^[0-9]+$ ]]
ce_args=()
case "$ce" in
    torch) ;;
    liger)
        ce_args=(--liger-logits-ce)
        export PYTHONPATH="$PWD/assets/.linear-ce-deps${PYTHONPATH:+:$PYTHONPATH}"
        ;;
    *) echo "Unknown cross entropy implementation: $ce" >&2; exit 2 ;;
esac
preflight

exec 9>evidence/.gpu.lock
flock -n 9
mkdir "$out"
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
export CUDA_HOME=/usr/local/cuda TORCH_CUDA_ARCH_LIST=12.0 OMP_NUM_THREADS=2
export TOKENIZERS_PARALLELISM=false HF_HUB_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1 NCCL_DEBUG=WARN
export TORCH_EXTENSIONS_DIR="$PWD/assets/.torch-extensions"
unset NCCL_ALGO NCCL_PROTO NCCL_MAX_CTAS NCCL_MIN_NCHANNELS NCCL_MAX_NCHANNELS
unset PYTORCH_ALLOC_CONF PYTORCH_CUDA_ALLOC_CONF
export NCCL_MIN_CTAS=4
nvidia-smi topo -m >"$out/topology.txt"
nvidia-smi --query-gpu=index,name,memory.total,driver_version --format=csv >"$out/gpus.csv"
sha256sum "$0" "$fsdp" "$reference" scripts/summarize.py scripts/liger_logits_ce.py \
    "$model"/config.json "$model"/*.safetensors "$pack" "$validation" >"$out/inputs.sha256"
printf 'label\texit_code\n' >"$out/status.tsv"

run_arm() {
    local label=$1 budget=$2 code=0
    shift 2
    if (( $(date +%s) + budget + 60 >= deadline )); then
        code=75
    else
        local processes usage used
        processes=$(nvidia-smi --query-compute-apps=pid --format=csv,noheader,nounits)
        [[ -z $processes ]] || { echo "GPU compute processes are still active" >&2; return 1; }
        usage=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits)
        local -a gpu_usage
        mapfile -t gpu_usage <<<"$usage"
        [[ ${#gpu_usage[@]} == 8 ]] || return 1
        for used in "${gpu_usage[@]}"; do
            (( used <= 256 )) || { echo "GPU memory in use: $used MiB" >&2; return 1; }
        done
        local -a command=(env NCCL_MIN_CTAS=4 "$python" -m torch.distributed.run --standalone
            --nproc_per_node=8 "$@" --run-dir "$out/$label" --data "$pack"
            --validation-data "$validation" --warmup-steps "$warmup" --measured-steps "$measured"
            "${ce_args[@]}")
        { printf '%q ' "${command[@]}"; printf '\n'; } >"$out/$label.command"
        printf '%s START %s limit=%ss\n' "$(date -Is)" "$label" "$budget"
        timeout --signal=TERM --kill-after=45 "$budget" "${command[@]}" >"$out/$label.log" 2>&1 || code=$?
        if (( code == 0 )) && [[ ! -s $out/$label/summary.json ]]; then code=1; fi
    fi
    printf '%s\t%s\n' "$label" "$code" >>"$out/status.tsv"
    printf '%s FINISH %s exit=%s\n' "$(date -Is)" "$label" "$code"
}

run_arm zero1 600 "$reference" --model 7B --zero-stage 1 --global-batch 512 --micro-batch 2 \
    --sequence-length 2048 --native-causal-gqa --overlap-comm --reduce-bucket-size 50000000 \
    --dense-bf16-tflops-per-gpu "$peak"
if [[ -s $out/zero1/summary.json ]] && grep -qx $'zero1\t0' "$out/status.tsv"; then
    run_arm fsdp2 850 "$fsdp"
fi

"$python" -B - "$out" "$ce" "$warmup" "$measured" <<'PY'
import csv
import json
from math import isclose
from pathlib import Path
import sys

sys.path.insert(0, "scripts")
from summarize import load
from train_deepspeed_tuned import write_json

root = Path(sys.argv[1])
ce = sys.argv[2]
warmup, measured = map(int, sys.argv[3:])
runs, losses, configs = {}, {}, {}
expected = {
    "model": "Qwen2.5-7B", "parameters": 7_615_616_512, "world_size": 8, "dp": 8, "tp": 1, "pp": 1,
    "global_batch": 512, "micro_batch": 2, "sequence_length": 2048, "accumulation_steps": 32,
    "warmup_steps": warmup, "measured_steps": measured, "activation_checkpointing": False,
    "dense_bf16_tflops_per_gpu": 467.80416,
}
with (root / "status.tsv").open(newline="") as stream:
    statuses = list(csv.DictReader(stream, delimiter="\t"))
for status in statuses:
    label = status["label"]
    exit_code = int(status["exit_code"])
    row = runs[label] = {"exit_code": exit_code}
    if exit_code:
        continue
    arm = root / label
    summary = load(arm / "summary.json", expected["dense_bf16_tflops_per_gpu"])
    if summary is None or any(summary.get(key) != value for key, value in expected.items()):
        raise ValueError(f"{label}: unexpected training workload")
    framework, zero_stage = ("deepspeed", 1) if label == "zero1" else ("pytorch-fsdp2", None)
    if summary["framework"] != framework or summary["zero_stage"] != zero_stage:
        raise ValueError(f"{label}: unexpected framework")
    if not isclose(summary["mfu_estimate"], summary["mfu_pct"] / 100, rel_tol=1e-8):
        raise ValueError(f"{label}: logged MFU differs from recomputation")
    config = json.loads((arm / "config.json").read_text())
    args = config["arguments"]
    if args["liger_logits_ce"] != (ce == "liger"):
        raise ValueError(f"{label}: unexpected CE backend")
    if label == "zero1":
        zero = config["deep_speed_config"]["zero_optimization"]
        if not args["native_causal_gqa"] or not zero["overlap_comm"] or zero["reduce_bucket_size"] != 50_000_000:
            raise ValueError("Unexpected tuned ZeRO-1 settings")
    elif not (
        config["native_causal_gqa"] and config["gradient_sync"] == "final_microstep"
        and config["reshard_after_backward"] == "final_microstep" and not config["reshard_after_forward"]
        and config["param_dtype"] == config["reduce_dtype"] == "bfloat16"
        and config["optimizer_parameter_dtype"] == "float32"
    ):
        raise ValueError("Unexpected FSDP2 precision or accumulation settings")
    configs[label] = config
    with (arm / "steps.csv").open(newline="") as stream:
        steps = list(csv.DictReader(stream))
    if [int(step["optimizer_step"]) for step in steps] != list(range(warmup + 1, warmup + measured + 1)):
        raise ValueError(f"{label}: missing or reordered timed steps")
    losses[label] = [float(step["loss_rank_mean"]) for step in steps]
    validation = json.loads((arm / "validation.json").read_text())
    row.update({key: summary[key] for key in (
        "throughput_tokens_s", "mfu_pct", "step_cv_pct", "allocated_gib", "reserved_gib",
    )})
    row.update(initial_nll=validation["initial"]["nll"], final_nll=validation["final"]["nll"],
               validation_tokens=validation["final"]["tokens"])

result = {"cross_entropy": ce, "timed_steps": measured, "runs": runs}
if set(losses) == {"zero1", "fsdp2"}:
    control, trial = configs["zero1"], configs["fsdp2"]
    for key in ("seed", "data", "validation_data", "warmup_steps", "measured_steps"):
        if control["arguments"][key] != trial["arguments"][key]:
            raise ValueError(f"Unmatched input: {key}")
    optimizer = control["deep_speed_config"]["optimizer"]
    if optimizer["type"] != trial["optimizer"]:
        raise ValueError("Mismatched optimizer")
    for key in ("lr", "betas", "eps", "weight_decay", "foreach"):
        mapped = {"lr": "learning_rate", "weight_decay": "weight_decay"}.get(key, f"optimizer_{key}")
        if optimizer["params"][key] != trial[mapped]:
            raise ValueError(f"Mismatched AdamW setting: {key}")
    if control["deep_speed_config"]["gradient_clipping"] != trial["gradient_clip"]:
        raise ValueError("Mismatched gradient clipping")
    baseline, candidate = runs["zero1"], runs["fsdp2"]
    if baseline["validation_tokens"] != candidate["validation_tokens"]:
        raise ValueError("Mismatched validation token count")
    result.update(
        throughput_gain_pct=100 * (candidate["throughput_tokens_s"] / baseline["throughput_tokens_s"] - 1),
        mfu_gain_percentage_points=candidate["mfu_pct"] - baseline["mfu_pct"],
        initial_nll_delta=candidate["initial_nll"] - baseline["initial_nll"],
        final_nll_delta=candidate["final_nll"] - baseline["final_nll"],
        max_timed_loss_abs_delta=max(abs(a - b) for a, b in zip(losses["zero1"], losses["fsdp2"], strict=True)),
    )
write_json(root / "comparison.json", result)
print(json.dumps(result, indent=2, allow_nan=False))
if set(losses) != {"zero1", "fsdp2"}:
    raise SystemExit(1)
PY
