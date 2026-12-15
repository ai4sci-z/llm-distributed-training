#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."

large_batch_steps=${1:-25}
[[ "$large_batch_steps" =~ ^[0-9]+$ ]] && (( large_batch_steps >= 2 && large_batch_steps <= 32 )) || {
    echo 'Expected 2–32 optimizer steps for global batch 512' >&2
    exit 1
}
train_data=data/wikitext103-qwen25-2048-large.npy
validation_data=data/wikitext103-qwen25-2048-validation.npy
[[ -s "$train_data" && -s "$validation_data" ]]

mkdir -p evidence/validation
exec 9>evidence/.gpu.lock
flock -n 9 || { echo 'Another Project 3 GPU run holds the lock' >&2; exit 1; }
mapfile -t usage < <(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits)
[[ ${#usage[@]} == 8 ]]
for used in "${usage[@]}"; do
    (( used <= 256 )) || { echo "GPU memory in use: $used MiB" >&2; exit 1; }
done

export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
export CUDA_HOME=/usr/local/cuda TORCH_CUDA_ARCH_LIST=12.0 OMP_NUM_THREADS=2
export TOKENIZERS_PARALLELISM=false HF_HUB_OFFLINE=1 NCCL_DEBUG=WARN PYTHONDONTWRITEBYTECODE=1
export TORCH_EXTENSIONS_DIR="$PWD/assets/.torch-extensions"

out="evidence/validation/batch-quality-$(date -u +%Y%m%dT%H%M%SZ)"
mkdir "$out"
sha256sum "$train_data" "$validation_data" scripts/train_deepspeed.py >"$out/input-sha256.txt"
nvidia-smi topo -m >"$out/topology.txt"
launcher=(.train-venv/bin/python -m torch.distributed.run --standalone --nproc_per_node=8
    scripts/train_deepspeed.py --model 7B --zero-stage 1 --micro-batch 2
    --sequence-length 2048 --data "$train_data" --validation-data "$validation_data"
    --seed 20261129 --learning-rate 1e-5 --weight-decay 0.01 --gradient-clip 1.0
    --warmup-steps 1 --dense-bf16-tflops-per-gpu 467.80416)

run() {
    local batch=$1
    local steps=$2
    local label="gb$batch"
    local -a command=("${launcher[@]}" --global-batch "$batch" --measured-steps "$((steps - 1))" --run-dir "$out/$label")
    printf '%q ' "${command[@]}" >"$out/$label.command"
    printf '\n' >>"$out/$label.command"
    printf '%s START %s (%s updates)\n' "$(date -Is)" "$label" "$steps"
    timeout --signal=TERM --kill-after=30 3600 "${command[@]}" >"$out/$label.log" 2>&1
    test -s "$out/$label/summary.json"
    test -s "$out/$label/validation.json"
    printf '%s PASS %s\n' "$(date -Is)" "$label"
}

run 512 "$large_batch_steps"
run 32 "$((large_batch_steps * 16))"

python3 -B - "$out" <<'PY' | tee "$out/comparison.json"
import json
import math
import sys
from pathlib import Path

root = Path(sys.argv[1])
runs = {}
for batch in (32, 512):
    path = root / f"gb{batch}"
    summary = json.loads((path / "summary.json").read_text())
    validation = json.loads((path / "validation.json").read_text())
    if validation["starting_training_tokens"] != 0:
        raise ValueError("Expected both runs to start from the base model")
    if summary["ending_optimizer_step"] != validation["ending_optimizer_step"]:
        raise ValueError("Evaluation and training optimizer steps differ")
    if validation["ending_training_tokens"] != summary["ending_optimizer_step"] * summary["tokens_per_step"]:
        raise ValueError("Evaluation and training token counts differ")
    runs[batch] = {
        "global_batch": batch,
        **validation,
        "throughput_tokens_s": summary["throughput_tokens_s"],
        "mfu_estimate": summary["mfu_estimate"],
    }
small, large = runs.values()
if small["ending_training_tokens"] != large["ending_training_tokens"]:
    raise ValueError("Compared runs must consume the same token count")
for run in runs.values():
    if run["initial"]["tokens"] != run["final"]["tokens"]:
        raise ValueError("Initial and final evaluations must use the same validation length")
if small["initial"]["tokens"] != large["initial"]["tokens"]:
    raise ValueError("Compared runs must use the same validation length")
if not math.isclose(small["initial"]["nll"], large["initial"]["nll"], rel_tol=0, abs_tol=1e-5):
    raise ValueError("Initial held-out losses differ across configurations")
print(json.dumps({
    "runs": runs,
    "final_nll_gb512_minus_gb32": large["final"]["nll"] - small["final"]["nll"],
    "final_perplexity_gb512_minus_gb32": large["final"]["perplexity"] - small["final"]["perplexity"],
}, indent=2, allow_nan=False))
PY
printf '%s PASS batch quality comparison (%s)\n' "$(date -Is)" "$out"
