#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."

phase=${1:?expected perf or quality}
out=${2:?expected a new output directory}
deadline=${3:?expected the reservation deadline in Unix seconds}
[[ $deadline =~ ^[0-9]+$ ]]
case "$phase" in
    perf|quality) ;;
    *) echo "Unknown phase: $phase" >&2; exit 2 ;;
esac

trainer=scripts/train_deepspeed_tuned.py
python=.train-venv/bin/python
dev=assets/models/Qwen2.5-7B
validation=data/wikitext103-qwen25-2048-validation.npy
test_pack=data/wikitext103-qwen25-2048-test.npy
perf_pack=evidence/mfu-sweep/long-20261129T004821Z/train.npy
quality_pack=data/wikitext103-qwen25-2048-large.npy
peak=467.80416

exec 9>evidence/.gpu.lock
flock -n 9
gpu_processes=$(nvidia-smi --query-compute-apps=pid --format=csv,noheader,nounits)
[[ -z $gpu_processes ]]
mapfile -t usage < <(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits)
[[ ${#usage[@]} == 8 ]]
for used in "${usage[@]}"; do (( used <= 256 )); done
mkdir "$out"

export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
export CUDA_HOME=/usr/local/cuda TORCH_CUDA_ARCH_LIST=12.0 OMP_NUM_THREADS=2
export TOKENIZERS_PARALLELISM=false HF_HUB_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1 NCCL_DEBUG=WARN
export PYTHONPATH="$PWD/assets/.linear-ce-deps${PYTHONPATH:+:$PYTHONPATH}"
export TORCH_EXTENSIONS_DIR="$PWD/assets/.torch-extensions"
unset NCCL_ALGO NCCL_PROTO NCCL_MIN_CTAS NCCL_MAX_CTAS NCCL_MIN_NCHANNELS NCCL_MAX_NCHANNELS
sha256sum "$0" "$trainer" scripts/liger_logits_ce.py "$dev"/config.json "$dev"/*.safetensors \
    "$validation" "$test_pack" "$perf_pack" "$quality_pack" >"$out/inputs.sha256"
nvidia-smi --query-gpu=index,name,memory.total,driver_version --format=csv >"$out/gpus.csv"
printf 'label\texit_code\n' >"$out/status.tsv"

run() {
    local label=$1 budget=$2 code=0
    shift 2
    if (( $(date +%s) + budget + 60 >= deadline )); then
        echo "Insufficient reservation time for $label" >&2
        return 75
    fi
    local -a command=(env NCCL_MIN_CTAS=4 "$python" -m torch.distributed.run
        --standalone --nproc_per_node=8 "$trainer" --model 7B --zero-stage 1
        --micro-batch 2 --sequence-length 2048 --native-causal-gqa --overlap-comm
        --reduce-bucket-size 50000000 --dense-bf16-tflops-per-gpu "$peak"
        --validation-data "$validation" --test-data "$test_pack" --run-dir "$out/$label" "$@")
    printf '%q ' "${command[@]}" >"$out/$label.command"
    printf '\n' >>"$out/$label.command"
    printf '%s START %s\n' "$(date -Is)" "$label"
    timeout --signal=TERM --kill-after=45 "$budget" "${command[@]}" >"$out/$label.log" 2>&1 || code=$?
    if (( code == 0 )) && [[ ! -s $out/$label/summary.json ]]; then code=1; fi
    printf '%s\t%s\n' "$label" "$code" >>"$out/status.tsv"
    printf '%s FINISH %s exit=%s\n' "$(date -Is)" "$label" "$code"
    return "$code"
}

if [[ $phase == perf ]]; then
    workload=(--global-batch 512 --warmup-steps 20 --measured-steps 100 --data "$perf_pack")
    run torch-ce 3300 "${workload[@]}"
    run liger-ce 3300 "${workload[@]}" --liger-logits-ce
    "$python" -B - "$out" <<'PY'
import csv
import json
import math
import sys
from pathlib import Path
from statistics import mean

root = Path(sys.argv[1])
runs = {}
losses = {}
configs = []
for label in ("torch-ce", "liger-ce"):
    run = root / label
    summary = json.loads((run / "summary.json").read_text())
    config = json.loads((run / "config.json").read_text())
    arguments = config["arguments"]
    assert arguments.pop("liger_logits_ce") == (label == "liger-ce")
    arguments.pop("run_dir")
    configs.append(config)
    validation = json.loads((run / "validation.json").read_text())
    test = json.loads((run / "test.json").read_text())
    with (run / "steps.csv").open() as stream:
        steps = list(csv.DictReader(stream))
    assert [int(s["optimizer_step"]) for s in steps] == list(range(21, 121))
    rate = 512 * 2048 / mean(float(s["step_seconds_rank_max"]) for s in steps)
    assert summary["parameters"] == 7_615_616_512
    mfu = 6 * summary["parameters"] * rate / (8 * 467.80416e12)
    assert math.isclose(rate, summary["throughput_tokens_s"], rel_tol=1e-8)
    assert math.isclose(mfu, summary["mfu_estimate"], rel_tol=1e-8)
    assert validation["final"]["tokens"] == test["tokens"] == 196608
    runs[label] = {
        "tokens_s": rate, "mfu": mfu,
        "allocated_gib": summary["peak_allocated_bytes"] / 2**30,
        "reserved_gib": summary["peak_reserved_bytes"] / 2**30,
        "initial_validation_nll": validation["initial"]["nll"],
        "validation_nll": validation["final"]["nll"], "test_nll": test["nll"],
    }
    losses[label] = [float(s["loss_rank_mean"]) for s in steps]
assert configs[0] == configs[1]
control, candidate = runs.values()
result = {
    "runs": runs, "measured_steps": 100,
    "throughput_gain_pct": 100 * (candidate["tokens_s"] / control["tokens_s"] - 1),
    "max_timed_loss_delta": max(abs(x - y) for x, y in zip(*losses.values(), strict=True)),
    "validation_nll_delta": candidate["validation_nll"] - control["validation_nll"],
    "test_nll_delta": candidate["test_nll"] - control["test_nll"],
}
temp = root / "comparison.json.tmp"
temp.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
temp.replace(root / "comparison.json")
print(json.dumps(result, indent=2))
PY
else
    comparison=${4:?expected preceding performance comparison JSON}
    ce=()
    if [[ -s $comparison ]] && "$python" -B - "$comparison" <<'PY'
import json
import sys
from pathlib import Path

v = json.loads(Path(sys.argv[1]).read_text())
raise SystemExit(not (
    v["throughput_gain_pct"] >= 0.5 and v["max_timed_loss_delta"] <= 0.02
    and abs(v["validation_nll_delta"]) <= 0.002 and abs(v["test_nll_delta"]) <= 0.002
))
PY
    then
        ce=(--liger-logits-ce)
    fi
    printf '%s\n' "${ce[*]:-torch-ce}" >"$out/cross-entropy.txt"
    interval=1048576
    tokens=33554432
    printf 'label\tglobal_batch\tlearning_rate\n' >"$out/plan.tsv"
    for batch in 32 128 512; do printf 'gb%s\t%s\t1e-5\n' "$batch" "$batch"; done >>"$out/plan.tsv"
    status=0
    for batch in 32 128 512; do
        budget=2000
        if (( batch == 32 )); then budget=2500; fi
        run "gb$batch" "$budget" --warmup-steps 1 --global-batch "$batch" \
            --measured-steps "$((tokens / (batch * 2048) - 1))" --data "$quality_pack" \
            --learning-rate 1e-5 --validation-interval-tokens "$interval" "${ce[@]}" || status=$?
        "$python" -B scripts/compare_batch_quality_matrix.py "$out" "$interval" "$tokens" 1.90
    done
    exit "$status"
fi
