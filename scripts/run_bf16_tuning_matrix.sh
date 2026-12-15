#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."

out=${1:?provide a new evidence directory}
deadline=${2:?provide the authorized GPU deadline as a Unix timestamp}
[[ $deadline =~ ^[0-9]+$ ]]

python=.train-venv/bin/python
trainer=scripts/train_deepspeed_bucket.py
pack=evidence/mfu-sweep/long-20261129T004821Z/train.npy
validation=data/wikitext103-qwen25-2048-validation.npy
model=assets/models/Qwen2.5-7B

exec 9>evidence/.gpu.lock
flock -w 300 9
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
unset NCCL_ALGO NCCL_PROTO NCCL_MIN_CTAS NCCL_MAX_CTAS NCCL_MIN_NCHANNELS NCCL_MAX_NCHANNELS
nvidia-smi topo -m > "$out/topology.txt"
nvidia-smi --query-gpu=index,name,memory.total,driver_version --format=csv > "$out/gpus.csv"
sha256sum "$0" "$trainer" scripts/train_deepspeed_attention.py "$pack" "$validation" \
    "$model"/config.json "$model"/*.safetensors > "$out/inputs.sha256"
printf 'label\tctas\tbucket\twarmup\tmeasured\texit_code\n' > "$out/status.tsv"

run_arm() {
    local label=$1 ctas=$2 bucket=$3 warmup=$4 measured=$5 budget=$6 code=0
    if (( $(date +%s) + budget + 60 >= deadline )); then
        code=75
    else
        local -a command=(env)
        if [[ $ctas != auto ]]; then command+=("NCCL_MIN_CTAS=$ctas"); fi
        command+=("$python" -m torch.distributed.run --standalone --nproc_per_node=8
            "$trainer" --model 7B --zero-stage 1 --global-batch 512 --micro-batch 2
            --sequence-length 2048 --warmup-steps "$warmup" --measured-steps "$measured"
            --dense-bf16-tflops-per-gpu 467.80416 --native-causal-gqa --overlap-comm
            --reduce-bucket-size "$bucket" --data "$pack" --validation-data "$validation"
            --run-dir "$out/$label")
        printf '%q ' "${command[@]}" > "$out/$label.command"
        printf '\n' >> "$out/$label.command"
        printf '%s START %s\n' "$(date -Is)" "$label"
        timeout --signal=TERM --kill-after=45 "$budget" "${command[@]}" > "$out/$label.log" 2>&1 || code=$?
        if (( code == 0 )) && [[ ! -s $out/$label/summary.json ]]; then code=1; fi
    fi
    printf '%s\t%s\t%s\t%s\t%s\t%s\n' "$label" "$ctas" "$bucket" "$warmup" "$measured" "$code" >> "$out/status.tsv"
    printf '%s FINISH %s exit=%s\n' "$(date -Is)" "$label" "$code"
}

summarize() {
    "$python" -B - "$out" <<'PY'
import csv
import json
import math
import sys
from pathlib import Path
from statistics import mean, stdev

root = Path(sys.argv[1])
runs = {}
for status in csv.DictReader((root / "status.tsv").open(), delimiter="\t"):
    label = status["label"]
    row = {field: int(status[field]) for field in ("bucket", "warmup", "measured", "exit_code")}
    row["ctas"] = status["ctas"]
    runs[label] = row
    if row["exit_code"] != 0:
        continue
    run = root / label
    summary = json.loads((run / "summary.json").read_text())
    config = json.loads((run / "config.json").read_text())
    validation = json.loads((run / "validation.json").read_text())
    with (run / "steps.csv").open() as stream:
        steps = list(csv.DictReader(stream))
    expected = range(row["warmup"] + 1, row["warmup"] + row["measured"] + 1)
    if [int(step["optimizer_step"]) for step in steps] != list(expected):
        raise ValueError(f"{label}: unexpected timed steps")
    if (summary["global_batch"], summary["sequence_length"], summary["world_size"],
        summary["zero_stage"], summary["parameters"], config["accumulation_steps"]) != (
            512, 2048, 8, 1, 7_615_616_512, 32):
        raise ValueError(f"{label}: unexpected workload")
    if config["deep_speed_config"]["zero_optimization"]["reduce_bucket_size"] != row["bucket"]:
        raise ValueError(f"{label}: unexpected reduce bucket")
    times = [float(step["step_seconds_rank_max"]) for step in steps]
    losses = [float(step["loss_rank_mean"]) for step in steps]
    rate = (512 * 2048) / mean(times)
    mfu = 6 * summary["parameters"] * rate / (8 * 467.80416e12)
    if not (math.isclose(rate, summary["throughput_tokens_s"], rel_tol=1e-8)
            and math.isclose(mfu, summary["mfu_estimate"], rel_tol=1e-8)):
        raise ValueError(f"{label}: summary and step timing disagree")
    row.update(
        tokens_s=rate,
        mfu=mfu,
        step_cv_pct=100 * stdev(times) / mean(times),
        allocated_gib=summary["peak_allocated_bytes"] / 2**30,
        reserved_gib=summary["peak_reserved_bytes"] / 2**30,
        initial_nll=validation["initial"]["nll"],
        final_nll=validation["final"]["nll"],
        timed_losses=losses,
    )

reference = runs["auto25-first"]
end = runs.get("auto25-last", {})
baseline = mean(run["tokens_s"] for run in (reference, end) if "tokens_s" in run)
candidates = []
for label, row in runs.items():
    if row["exit_code"] != 0:
        continue
    row["gain_vs_short_baseline_pct"] = 100 * (row["tokens_s"] / baseline - 1)
    if row["measured"] == reference["measured"]:
        row["final_nll_delta"] = row["final_nll"] - reference["final_nll"]
        row["max_timed_loss_delta"] = max(abs(a - b) for a, b in zip(
            row["timed_losses"], reference["timed_losses"], strict=True))
        if row["ctas"] != "auto" and (
            abs(row["initial_nll"] - reference["initial_nll"]) <= 0.001
            and abs(row["final_nll_delta"]) <= 0.002
            and row["max_timed_loss_delta"] <= 0.02
            and row["gain_vs_short_baseline_pct"] >= 0.5
        ):
            candidates.append((row["tokens_s"], label))
for row in runs.values():
    row.pop("timed_losses", None)
selection = max(candidates)[1] if candidates else None
result = {"short_baseline_tokens_s": baseline, "selected_for_long_run": selection, "runs": runs}
temporary = root / "comparison.json.tmp"
temporary.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
temporary.replace(root / "comparison.json")
if selection:
    row = runs[selection]
    print(row["ctas"], row["bucket"])
PY
}

run_arm auto25-first auto 25000000 5 10 450
[[ -s $out/auto25-first/summary.json ]]
run_arm cta4-25 4 25000000 5 10 450
run_arm cta4-50 4 50000000 5 10 450
run_arm cta8-50 8 50000000 5 10 450
run_arm cta6-50 6 50000000 5 10 450
run_arm cta2-50 2 50000000 5 10 450
run_arm auto25-last auto 25000000 5 10 450

selection=$(summarize)
if [[ -n $selection ]]; then
    read -r ctas bucket <<< "$selection"
    run_arm best-confirm "$ctas" "$bucket" 20 100 3800
    summarize >/dev/null
fi
