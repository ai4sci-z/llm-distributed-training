#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."

python=.mcore-venv/bin/python
trainer=scripts/train_megatron.py
pack=data/wikitext103-qwen25-2048.npy
model=assets/models/Qwen2.5-7B
peak=467.80416
batch=32
sequence=2048
warmup=5
measured=15

preflight() {
    "$python" -B "$trainer" --help >/dev/null
    test -r "$model/config.json"
    "$python" -B - "$model" "$pack" "$((batch * sequence * (warmup + measured) + 1))" <<'PY'
import json
import sys
from pathlib import Path

import numpy as np

model = Path(sys.argv[1])
index = json.loads((model / "model.safetensors.index.json").read_text())
for name in set(index["weight_map"].values()):
    if not (model / name).is_file():
        raise FileNotFoundError(model / name)
tokens = np.load(sys.argv[2], mmap_mode="r", allow_pickle=False)
if tokens.ndim != 1 or tokens.dtype.kind != "u" or tokens.size < int(sys.argv[3]):
    raise ValueError("Token pack is too small or has an unexpected layout")
print(f"Token pack has {tokens.size:,} IDs. Each arm uses the first {int(sys.argv[3]):,} IDs.")
PY
}

if [[ ${1:-} == --check ]]; then
    preflight
    exit
fi

out=${1:?provide a new evidence directory}
deadline=${2:?provide the GPU release time as Unix seconds}
[[ $deadline =~ ^[0-9]+$ ]]
preflight
exec 9>evidence/.gpu.lock
flock -n 9
(( deadline - $(date +%s) >= 1020 )) || { echo "Insufficient GPU time for Megatron recomputation matrix" >&2; exit 1; }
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
sha256sum "$0" "$trainer" scripts/summarize.py "$pack" "$model"/config.json \
    "$model"/model.safetensors.index.json >"$out/inputs.sha256"
printf 'label\tmicro_batch\trecompute\tstatus\texit_code\n' >"$out/arms.tsv"

run_arm() {
    local micro=$1 recompute=$2 label="micro$1-recompute-$2"
    local limit=$((deadline - $(date +%s) - 35))
    local status=not_run_time exit_code=0
    if (( limit >= 140 )); then
        if (( limit > 210 )); then limit=210; fi
        local -a command=("$python" -m torch.distributed.run --standalone --nproc_per_node=8
            "$trainer" --model 7B --tp 2 --pp 2 --global-batch "$batch" --micro-batch "$micro"
            --sequence-length "$sequence" --warmup-steps "$warmup" --measured-steps "$measured"
            --dense-bf16-tflops-per-gpu "$peak" --run-dir "$out/$label")
        if [[ $recompute == on ]]; then command+=(--recompute-attention); fi
        { printf '%q ' "${command[@]}"; printf '\n'; } >"$out/$label.command"
        printf '%s START %s limit=%ss\n' "$(date -Is)" "$label" "$limit"
        status=error
        if timeout --signal=TERM --kill-after=20 "$limit" "${command[@]}" >"$out/$label.log" 2>&1; then
            if [[ -s "$out/$label/summary.json" ]]; then status=pass; fi
        else
            exit_code=$?
            if grep -m1 -E 'torch\.(cuda\.)?OutOfMemoryError|CUDA out of memory' "$out/$label.log" \
                >"$out/$label.oom.txt"; then
                status=oom
            elif (( exit_code == 124 || exit_code == 137 )); then
                status=timeout
            fi
            if [[ $status != oom ]]; then rm -f "$out/$label.oom.txt"; fi
        fi
    fi
    printf '%s\t%s\t%s\t%s\t%s\n' "$label" "$micro" "$recompute" "$status" "$exit_code" >>"$out/arms.tsv"
    printf '%s %s %s\n' "$(date -Is)" "$status" "$label"
}

for micro in 1 2 4; do
    run_arm "$micro" off
    run_arm "$micro" on
done
if grep -Eq '^micro4-recompute-(off|on)[[:space:]]+4[[:space:]]+(off|on)[[:space:]]+pass' "$out/arms.tsv"; then
    run_arm 8 off
    run_arm 8 on
fi

python3 -B - "$out" "$peak" "$batch" "$sequence" "$warmup" "$measured" <<'PY'
import csv
import json
import math
import sys
from pathlib import Path

sys.path.insert(0, "scripts")
from summarize import load

root = Path(sys.argv[1])
peak = float(sys.argv[2])
batch, sequence, warmup, measured = map(int, sys.argv[3:])
runs = {}
losses = {}
with (root / "arms.tsv").open(newline="") as stream:
    arms = list(csv.DictReader(stream, delimiter="\t"))
for arm in arms:
    label = arm.pop("label")
    micro = int(arm["micro_batch"])
    recompute = arm["recompute"] == "on"
    arm.update(micro_batch=micro, recompute=recompute, exit_code=int(arm["exit_code"]))
    runs[label] = arm
    if arm["status"] != "pass":
        continue
    run_dir = root / label
    record = load(run_dir / "summary.json", peak)
    expected = {
        "model": "Qwen2.5-7B", "framework": "megatron-core", "world_size": 8,
        "dp": 2, "tp": 2, "pp": 2, "global_batch": batch, "sequence_length": sequence,
        "warmup_steps": warmup, "measured_steps": measured, "micro_batch": micro,
        "accumulation_steps": batch // (2 * micro), "activation_checkpointing": recompute,
        "overlap_comm": True, "dense_bf16_tflops_per_gpu": peak,
    }
    if any(record.get(key) != value for key, value in expected.items()):
        raise ValueError(f"Mismatched Megatron settings in {run_dir}")
    if not math.isclose(record["mfu_pct"], 100 * record["mfu_estimate"], rel_tol=1e-8):
        raise ValueError(f"Invalid MFU in {run_dir}")
    with (run_dir / "steps.csv").open(newline="") as stream:
        steps = list(csv.DictReader(stream))
    if [int(step["optimizer_step"]) for step in steps] != list(range(warmup + 1, warmup + measured + 1)):
        raise ValueError(f"Invalid step window in {run_dir}")
    losses[label] = [float(step["loss_rank_mean"]) for step in steps]
    metrics = ("accumulation_steps", "throughput_tokens_s", "mfu_pct", "allocated_gib", "reserved_gib",
               "mean_step_seconds", "step_cv_pct", "initial_loss", "final_loss")
    arm.update({key: record[key] for key in metrics})


def compare(before, after):
    control, trial = runs[before], runs[after]
    return {
        "from": before, "to": after,
        "throughput_gain_pct": 100 * (trial["throughput_tokens_s"] / control["throughput_tokens_s"] - 1),
        "mfu_gain_percentage_points": trial["mfu_pct"] - control["mfu_pct"],
        "allocated_change_gib": trial["allocated_gib"] - control["allocated_gib"],
        "max_measured_loss_abs_difference": max(abs(a - b) for a, b in zip(losses[before], losses[after])),
    }


fastest = {}
for enabled in False, True:
    names = [label for label in losses if runs[label]["recompute"] == enabled]
    if names:
        fastest["on" if enabled else "off"] = max(names, key=lambda label: runs[label]["throughput_tokens_s"])
same_micro_effects = []
for micro in 1, 2, 4, 8:
    before, after = f"micro{micro}-recompute-off", f"micro{micro}-recompute-on"
    if before in losses and after in losses:
        same_micro_effects.append(compare(before, after))
report = {
    "model": "Qwen2.5-7B", "parallelism": "DP2/TP2/PP2", "global_batch": batch,
    "sequence_length": sequence, "warmup_steps": warmup, "timed_steps": measured,
    "dense_bf16_tflops_per_gpu": peak, "runs": runs, "same_micro_batch_effects": same_micro_effects,
    "fastest_observed": fastest,
    "fastest_with_vs_without_recompute": compare(fastest["off"], fastest["on"]) if len(fastest) == 2 else None,
}
output = json.dumps(report, indent=2, allow_nan=False) + "\n"
temporary = root / "comparison.json.tmp"
temporary.write_text(output)
temporary.replace(root / "comparison.json")
print(output, end="")
if any(runs.get(f"micro{m}-recompute-{r}", {}).get("status") not in ("pass", "oom")
       for m in (1, 2, 4) for r in ("off", "on")) or len(fastest) != 2:
    sys.exit("Core matrix did not complete")
PY
