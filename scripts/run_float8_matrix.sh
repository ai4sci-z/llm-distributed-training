#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."

out=${1:?provide a new evidence directory}
deadline=${2:?provide the authorized GPU deadline as a Unix timestamp}
bf16=${3:?provide the preceding BF16 comparison directory}
[[ $deadline =~ ^[0-9]+$ ]]

python=.train-venv/bin/python
trainer=scripts/train_deepspeed_float8.py
pack=evidence/mfu-sweep/long-20261129T004821Z/train.npy
validation=data/wikitext103-qwen25-2048-validation.npy
model=assets/models/Qwen2.5-7B
deps="$PWD/assets/.fp8-deps"
test -d "$deps/torchao"

exec 9>evidence/.gpu.lock
wait_seconds=$((deadline - $(date +%s) - 950))
(( wait_seconds > 0 ))
flock -w "$wait_seconds" 9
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
export PYTHONPATH="$deps${PYTHONPATH:+:$PYTHONPATH}"
unset NCCL_ALGO NCCL_PROTO NCCL_MIN_CTAS NCCL_MAX_CTAS NCCL_MIN_NCHANNELS NCCL_MAX_NCHANNELS
read -r ctas bucket < <("$python" -B - "$bf16/comparison.json" <<'PY'
import json
import sys
from pathlib import Path

path = Path(sys.argv[1])
if path.is_file():
    result = json.loads(path.read_text())
    best = result["runs"].get("best-confirm", {})
    if best.get("exit_code") == 0:
        print(best["ctas"], best["bucket"])
        raise SystemExit
print(4, 25_000_000)
PY
)
export NCCL_MIN_CTAS="$ctas"
nvidia-smi topo -m > "$out/topology.txt"
nvidia-smi --query-gpu=index,name,memory.total,driver_version --format=csv > "$out/gpus.csv"
sha256sum "$0" "$trainer" scripts/train_deepspeed_attention.py "$pack" "$validation" \
    "$model"/config.json "$model"/*.safetensors "$deps"/torchao-*.dist-info/RECORD > "$out/inputs.sha256"
printf 'label\trecipe\tscope\twarmup\tmeasured\texit_code\n' > "$out/status.tsv"

run_arm() {
    local label=$1 recipe=$2 scope=$3 warmup=$4 measured=$5 budget=$6 code=0
    if (( $(date +%s) + budget + 60 >= deadline )); then
        code=75
    else
        local -a command=(env "NCCL_MIN_CTAS=$ctas" "$python" -m torch.distributed.run
            --standalone --nproc_per_node=8 "$trainer" --model 7B --zero-stage 1
            --global-batch 512 --micro-batch 2 --sequence-length 2048
            --warmup-steps "$warmup" --measured-steps "$measured" --native-causal-gqa --overlap-comm
            --float8 "$recipe" --float8-scope "$scope" --reduce-bucket-size "$bucket"
            --data "$pack" --validation-data "$validation" --run-dir "$out/$label")
        printf '%q ' "${command[@]}" > "$out/$label.command"
        printf '\n' >> "$out/$label.command"
        printf '%s START %s\n' "$(date -Is)" "$label"
        timeout --signal=TERM --kill-after=45 "$budget" "${command[@]}" > "$out/$label.log" 2>&1 || code=$?
        if (( code == 0 )) && [[ ! -s $out/$label/summary.json ]]; then code=1; fi
    fi
    printf '%s\t%s\t%s\t%s\t%s\t%s\n' "$label" "$recipe" "$scope" "$warmup" "$measured" "$code" >> "$out/status.tsv"
    printf '%s FINISH %s exit=%s\n' "$(date -Is)" "$label" "$code"
}

summarize() {
    "$python" -B - "$out" "$ctas" "$bucket" <<'PY'
import csv
import json
import math
import sys
from pathlib import Path
from statistics import mean, stdev

root = Path(sys.argv[1])
ctas, bucket = map(int, sys.argv[2:4])
with (root / "status.tsv").open() as stream:
    statuses = list(csv.DictReader(stream, delimiter="\t"))
runs = {}
losses = {}
for status in statuses:
    label = status.pop("label")
    for field in ("warmup", "measured", "exit_code"):
        status[field] = int(status[field])
    runs[label] = status
    if status["exit_code"] != 0:
        continue
    run = root / label
    summary = json.loads((run / "summary.json").read_text())
    config = json.loads((run / "config.json").read_text())
    validation = json.loads((run / "validation.json").read_text())
    with (run / "steps.csv").open() as stream:
        steps = list(csv.DictReader(stream))
    expected = range(status["warmup"] + 1, status["warmup"] + status["measured"] + 1)
    if [int(s["optimizer_step"]) for s in steps] != list(expected):
        raise ValueError(f"{label}: unexpected timed steps")
    if (summary["global_batch"], summary["sequence_length"], summary["world_size"],
        summary["micro_batch"], summary["zero_stage"], summary["parameters"],
        config["deep_speed_config"]["zero_optimization"]["reduce_bucket_size"],
        config["arguments"]["float8"]) != (512, 2048, 8, 2, 1, 7_615_616_512, bucket, status["recipe"]):
        raise ValueError(f"{label}: unexpected workload")
    if status["recipe"] != "off":
        status["fp8_linear_count"] = len(json.loads((run / "float8-layers.json").read_text())["layers"])
    times = [float(s["step_seconds_rank_max"]) for s in steps]
    losses[label] = [float(s["loss_rank_mean"]) for s in steps]
    if not all(map(math.isfinite, losses[label])) or not all(math.isfinite(t) and t > 0 for t in times):
        raise ValueError(f"{label}: non-finite training values")
    rate = (512 * 2048) / mean(times)
    if not math.isclose(rate, summary["throughput_tokens_s"], rel_tol=1e-8):
        raise ValueError(f"{label}: the summary and step timings disagree")
    status.update(
        tokens_s=rate,
        bf16_equivalent_compute_fraction=6 * summary["parameters"] * rate / (8 * 467.80416e12),
        step_cv_pct=100 * stdev(times) / mean(times),
        allocated_gib=summary["peak_allocated_bytes"] / 2**30,
        reserved_gib=summary["peak_reserved_bytes"] / 2**30,
        initial_nll=validation["initial"]["nll"],
        final_nll=validation["final"]["nll"],
        validation_tokens=validation["final"]["tokens"],
    )

candidates = []
for name, row in runs.items():
    if row["recipe"] == "off" or row["exit_code"]:
        continue
    ref_name = "bf16-confirm" if name == "fp8-confirm" else "bf16-screen"
    ref = runs.get(ref_name, {})
    if "tokens_s" not in ref:
        continue
    row["throughput_gain_pct"] = 100 * (row["tokens_s"] / ref["tokens_s"] - 1)
    row["initial_nll_delta"] = row["initial_nll"] - ref["initial_nll"]
    row["final_nll_delta"] = row["final_nll"] - ref["final_nll"]
    row["max_timed_loss_delta"] = max(abs(a - b) for a, b in zip(losses[name], losses[ref_name], strict=True))
    row["qualifies"] = (
        row["validation_tokens"] == ref["validation_tokens"]
        and abs(row["initial_nll_delta"]) <= 0.001
        and abs(row["final_nll_delta"]) <= 0.005
        and row["max_timed_loss_delta"] <= 0.03
        and row["throughput_gain_pct"] >= 1
    )
    if name != "fp8-confirm" and row["qualifies"]:
        candidates.append((row["tokens_s"], name))
selection = max(candidates)[1] if candidates else None
report = {"nccl_min_ctas": ctas, "reduce_bucket_size": bucket,
          "selected_for_long_run": selection, "runs": runs}
temporary = root / "comparison.json.tmp"
temporary.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
temporary.replace(root / "comparison.json")
if selection:
    print(runs[selection]["recipe"], runs[selection]["scope"])
PY
}

run_arm bf16-screen off decoder 5 10 550
[[ -s $out/bf16-screen/summary.json ]]
for recipe in tensorwise rowwise; do
    for scope in mlp decoder; do
        run_arm "$recipe-$scope" "$recipe" "$scope" 5 10 800
        summarize >/dev/null
    done
done
selection=$(summarize)
if [[ -n $selection ]]; then
    read -r recipe scope <<< "$selection"
    run_arm bf16-confirm off decoder 20 100 3650
    if [[ -s $out/bf16-confirm/summary.json ]]; then
        run_arm fp8-confirm "$recipe" "$scope" 20 100 3900
    fi
    summarize >/dev/null
fi
