#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."

out=${1:?provide a new evidence directory}
deadline=${2:?provide the authorized GPU deadline as a Unix timestamp}
[[ $deadline =~ ^[0-9]+$ ]]

python=.train-venv/bin/python
trainer=scripts/train_deepspeed_linear_ce.py
pack=evidence/mfu-sweep/long-20261129T004821Z/train.npy
validation=data/wikitext103-qwen25-2048-validation.npy
model=assets/models/Qwen2.5-7B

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
unset NCCL_ALGO NCCL_PROTO NCCL_MIN_CTAS NCCL_MAX_CTAS PYTORCH_CUDA_ALLOC_CONF PYTORCH_ALLOC_CONF
nvidia-smi topo -m > "$out/topology.txt"
nvidia-smi --query-gpu=index,name,memory.total,driver_version --format=csv > "$out/gpus.csv"
sha256sum "$0" "$trainer" scripts/qwen_chunked_linear_ce.py "$pack" "$validation" \
    "$model"/config.json "$model"/*.safetensors > "$out/inputs.sha256"
printf 'label\texit_code\n' > "$out/status.tsv"

run_arm() {
    local label=$1 micro=$2 code=0
    shift 2
    local limit=$((deadline - $(date +%s) - 60))
    if (( limit < 480 )); then
        printf '%s\t75\n' "$label" >> "$out/status.tsv"
        return 0
    fi
    if (( limit > 800 )); then limit=800; fi
    local -a command=("$python" -m torch.distributed.run --standalone --nproc_per_node=8
        "$trainer" --model 7B --zero-stage 1 --global-batch 512 --micro-batch "$micro"
        --sequence-length 2048 --warmup-steps 5 --measured-steps 12
        --dense-bf16-tflops-per-gpu 467.80416 --native-causal-gqa --data "$pack"
        --validation-data "$validation" --run-dir "$out/$label" "$@")
    printf '%q ' "${command[@]}" > "$out/$label.command"
    printf '\n' >> "$out/$label.command"
    printf '%s START %s\n' "$(date -Is)" "$label"
    timeout --signal=TERM --kill-after=45 "$limit" "${command[@]}" > "$out/$label.log" 2>&1 || code=$?
    if (( code == 0 )) && [[ ! -s $out/$label/summary.json ]]; then code=1; fi
    printf '%s\t%s\n' "$label" "$code" >> "$out/status.tsv"
    printf '%s FINISH %s exit=%s\n' "$(date -Is)" "$label" "$code"
}

run_arm micro2-control 2
run_arm micro4-control 4
run_arm micro4-chunked 4 --linear-ce-chunk-size 1024

"$python" -B - "$out" <<'PY'
import csv
import json
import math
import re
import sys
from pathlib import Path
from statistics import mean, stdev

root = Path(sys.argv[1])
runs = {}
for status in csv.DictReader((root / "status.tsv").open(), delimiter="\t"):
    label = status["label"]
    code = int(status["exit_code"])
    result = {"exit_code": code}
    runs[label] = result
    if code != 0:
        log = root / f"{label}.log"
        if log.exists():
            lines = log.read_text(errors="replace").splitlines()
            details = [line for line in lines if re.search(r"out of memory|OutOfMemoryError", line, re.I)]
            result["oom"] = bool(details)
            if details:
                result["first_oom_line"] = details[0]
        continue

    run = root / label
    summary = json.loads((run / "summary.json").read_text())
    validation = json.loads((run / "validation.json").read_text())
    with (run / "steps.csv").open() as stream:
        rows = list(csv.DictReader(stream))
    assert [int(row["optimizer_step"]) for row in rows] == list(range(6, 18))
    assert summary["global_batch"] == 512 and summary["sequence_length"] == 2048
    assert summary["world_size"] == 8 and summary["zero_stage"] == 1
    assert summary["parameters"] == 7_615_616_512
    times = [float(row["step_seconds_rank_max"]) for row in rows]
    rate = (512 * 2048) / mean(times)
    mfu = 6 * summary["parameters"] * rate / (8 * 467.80416e12)
    assert math.isclose(rate, summary["throughput_tokens_s"], rel_tol=1e-8)
    assert math.isclose(mfu, summary["mfu_estimate"], rel_tol=1e-8)
    result.update({
        "timed_steps": len(times),
        "throughput_tokens_s": rate,
        "mfu": mfu,
        "step_cv_pct": 100 * stdev(times) / mean(times),
        "peak_allocated_gib": summary["peak_allocated_bytes"] / 2**30,
        "peak_reserved_gib": summary["peak_reserved_bytes"] / 2**30,
        "initial_validation_nll": validation["initial"]["nll"],
        "final_validation_nll": validation["final"]["nll"],
    })

control = runs["micro2-control"]
if control["exit_code"] == 0:
    for label, result in runs.items():
        if label == "micro2-control" or result["exit_code"]:
            continue
        assert math.isclose(result["initial_validation_nll"], control["initial_validation_nll"], abs_tol=0.001)
        result["gain_vs_micro2_pct"] = 100 * (result["throughput_tokens_s"] / control["throughput_tokens_s"] - 1)
        result["validation_nll_delta_vs_micro2"] = result["final_validation_nll"] - control["final_validation_nll"]

payload = json.dumps({"runs": runs}, indent=2, allow_nan=False)
(root / "comparison.json").write_text(payload + "\n")
print(payload)
if control["exit_code"]:
    raise SystemExit("The microbatch 2 reference failed")
PY
