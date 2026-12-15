#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."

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

out="evidence/validation/resume-fault-$(date -u +%Y%m%dT%H%M%SZ)"
mkdir "$out"
printf 'Checkpoint validation artifacts: %s\n' "$out"
launcher=(.train-venv/bin/python -m torch.distributed.run --standalone --nproc_per_node=8
    scripts/train_deepspeed.py --model 1.5B --zero-stage 2 --global-batch 32
    --sequence-length 512 --micro-batch 1 --warmup-steps 1)

run() {
    local label=$1
    shift
    local -a command=("${launcher[@]}" --run-dir "$out/$label" "$@")
    printf '%q ' "${command[@]}" >"$out/$label.command"
    printf '\n' >>"$out/$label.command"
    printf '%s START %s\n' "$(date -Is)" "$label"
    "${command[@]}" >"$out/$label.log" 2>&1
}

run continuous --measured-steps 4
run save --measured-steps 1 --save-checkpoint

# Reference the original shards from a separate directory and mutate only its metadata.
original="$out/save/checkpoint/resume.json"
corrupt="$out/bad-checkpoint/resume.json"
mkdir "$out/bad-checkpoint"
python3 -B - "$original" "$corrupt" <<'PY'
import json
import sys
from pathlib import Path

source, destination = map(Path, sys.argv[1:])
metadata = json.loads(source.read_text())
metadata["next_sequence"] += metadata["workload"]["global_batch"]
for entry in source.parent.iterdir():
    if entry != source:
        (destination.parent / entry.name).symlink_to(entry.resolve())
destination.write_text(json.dumps(metadata, indent=2) + "\n")
PY

negative_status=0
run corrupt-cursor --measured-steps 2 --resume-checkpoint "$out/bad-checkpoint" || negative_status=$?
if (( negative_status == 0 )); then
    echo 'Expected a checkpoint cursor failure' >&2
    exit 1
fi
grep -m 1 'ValueError: Invalid checkpoint data cursor' "$out/corrupt-cursor.log"
[[ ! -e "$out/corrupt-cursor/summary.json" ]]

run resumed --measured-steps 2 --resume-checkpoint "$out/save/checkpoint"
python3 -B scripts/validate_resume.py "$out/continuous" "$out/save" "$out/resumed" --atol 0 \
    | tee "$out/resume-check.json"
python3 -B - "$out" "$negative_status" <<'PY' | tee "$out/cursor-check.json"
import json
import sys
from pathlib import Path

root = Path(sys.argv[1])
original = json.loads((root / "save/checkpoint/resume.json").read_text())
corrupt = json.loads((root / "bad-checkpoint/resume.json").read_text())
resumed = json.loads((root / "resumed/summary.json").read_text())
accumulation = resumed["accumulation_steps"]
if accumulation != 4 or resumed["starting_optimizer_step"] != original["step"]:
    raise RuntimeError("Expected a four-microbatch continuation from the saved optimizer step")
print(json.dumps({
    "status": "pass",
    "accumulation_steps": accumulation,
    "checkpoint_step": original["step"],
    "recorded_next_sequence": original["next_sequence"],
    "corrupt_next_sequence": corrupt["next_sequence"],
    "negative_control_exit_status": int(sys.argv[2]),
    "negative_control_error": "ValueError: Invalid checkpoint data cursor",
    "resume_state_verified": resumed["resume_state_verified"],
}, indent=2))
PY
printf '%s PASS checkpoint fault and resume checks (%s)\n' "$(date -Is)" "$out"
