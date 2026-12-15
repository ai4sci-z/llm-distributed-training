#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."

tag=${1:?provide the initial run tag}
deadline=${2:?provide the authorized GPU deadline as Unix seconds}
[[ $tag =~ ^[0-9]{8}T[0-9]{6}Z$ && $deadline =~ ^[0-9]+$ ]]
logs=evidence/logs
output=evidence/optimization
scaling_pid_file="$logs/dec1-card-scaling-$tag.pid"

wait_for_scaling() {
    local pid original_start state started
    read -r pid < "$scaling_pid_file"
    [[ $pid =~ ^[0-9]+$ ]]
    if [[ ! -r /proc/$pid/stat ]]; then return 0; fi
    original_start=$(awk '{print $22}' "/proc/$pid/stat" 2>/dev/null) || return 0
    while read -r state started < <(awk '{print $3, $22}' "/proc/$pid/stat" 2>/dev/null); do
        [[ $state != Z && $started == "$original_start" ]] || break
        (( $(date +%s) < deadline )) || return 75
        sleep 10
    done
}

run_stage() {
    local label=$1 estimate=$2 artifact=$3
    shift 3
    local remaining=$((deadline - $(date +%s))) code=0
    if [[ -s $artifact ]]; then
        printf '%s EXISTING %s %s\n' "$(date -Is)" "$label" "$artifact"
        return 0
    fi
    if (( remaining < estimate )); then
        printf '%s SKIP %s (%ss remain, need %ss)\n' "$(date -Is)" "$label" "$remaining" "$estimate"
        return 0
    fi
    printf '%s START %s\n' "$(date -Is)" "$label"
    "$@" || code=$?
    if (( code == 0 )) && [[ ! -s $artifact ]]; then code=1; fi
    printf '%s FINISH %s exit=%s\n' "$(date -Is)" "$label" "$code"
    printf '%s\t%s\t%s\n' "$(date -Is)" "$label" "$code" >> "$logs/dec1-extended-$tag.status"
}

retry_recompute() (
    local out=$1
    local gpu_processes
    exec 9>evidence/.gpu.lock || return
    flock -n 9 || return
    gpu_processes=$(nvidia-smi --query-compute-apps=pid --format=csv,noheader,nounits) || return
    [[ -z $gpu_processes ]] || return 1
    mkdir "$out" || return
    export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
    export CUDA_HOME=/usr/local/cuda TORCH_CUDA_ARCH_LIST=12.0 OMP_NUM_THREADS=2
    export TOKENIZERS_PARALLELISM=false HF_HUB_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1 NCCL_DEBUG=WARN
    unset NCCL_ALGO NCCL_PROTO NCCL_MIN_CTAS
    printf 'label\texit_code\tsummary\n' > "$out/status.tsv"
    for label in micro4-recompute-off micro8-recompute-on; do
        local limit=$((deadline - $(date +%s) - 60)) code=0
        if (( limit < 480 )); then return 75; fi
        if (( limit > 540 )); then limit=540; fi
        local -a command=(.mcore-venv/bin/python -m torch.distributed.run --standalone --nproc_per_node=8
            scripts/train_megatron.py --model 7B --tp 2 --pp 2 --global-batch 32
            --micro-batch "${label:5:1}" --sequence-length 2048 --warmup-steps 5
            --measured-steps 15 --dense-bf16-tflops-per-gpu 467.80416 --run-dir "$out/$label")
        if [[ $label == *-on ]]; then command+=(--recompute-attention); fi
        printf '%q ' "${command[@]}" > "$out/$label.command"
        printf '\n' >> "$out/$label.command"
        timeout --signal=TERM --kill-after=45 "$limit" "${command[@]}" > "$out/$label.log" 2>&1 || code=$?
        local summary=missing
        if [[ -s $out/$label/summary.json ]]; then summary=present; fi
        printf '%s\t%s\t%s\n' "$label" "$code" "$summary" >> "$out/status.tsv"
    done
)

[[ -s $scaling_pid_file ]]
printf '%s Waiting for the 1.5B card scaling queue\n' "$(date -Is)"
wait_for_scaling

retry="$output/selective-recompute-retry-$tag"
profile="$output/gqa-timeline-$tag"
buckets="$output/zero1-buckets-$tag"
linear="$output/linear-ce-screen-$tag"

run_stage recompute-retry 1200 "$retry/status.tsv" retry_recompute "$retry"
run_stage gqa-timeline 600 "$profile/timeline.json" bash scripts/run_zero1_buckets.sh profile "$profile" "$deadline"
run_stage zero1-buckets 2200 "$buckets/comparison.json" bash scripts/run_zero1_buckets.sh screen "$buckets" "$deadline"
run_stage linear-ce 2100 "$linear/comparison.json" bash scripts/run_linear_ce_benchmark.sh screen "$linear" "$deadline"

if [[ -s $linear/comparison.json ]]; then
    best=$(python3 -B - "$linear/comparison.json" <<'PY'
import json
import sys
from pathlib import Path

runs = json.loads(Path(sys.argv[1]).read_text())["runs"]
qualified = [
    (row["throughput_gain_pct"], backend)
    for backend, row in runs.items()
    if backend != "control"
    and row["throughput_gain_pct"] >= 0.5
    and abs(row["final_validation_nll_delta"]) <= 0.002
    and row["max_training_loss_abs_difference"] <= 0.02
]
if qualified:
    print(max(qualified)[1])
PY
    )
    if [[ -n $best ]]; then
        confirm="$output/linear-ce-100-steps-$tag"
        run_stage "linear-ce-100-steps-$best" 6300 "$confirm/comparison.json" \
            bash scripts/run_linear_ce_benchmark.sh "confirm-$best" "$confirm" "$deadline"
    fi
fi

printf '%s Extension queue finished\n' "$(date -Is)"
