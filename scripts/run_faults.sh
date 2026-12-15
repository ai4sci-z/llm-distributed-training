#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
exec 9>evidence/.gpu.lock
flock -w 7200 9
mapfile -t usage < <(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits)
[[ ${#usage[@]} == 8 ]]
for used in "${usage[@]}"; do (( used <= 256 )) || exit 2; done
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
export CUDA_HOME=/usr/local/cuda OMP_NUM_THREADS=2 TOKENIZERS_PARALLELISM=false
export HF_HUB_OFFLINE=1 NCCL_DEBUG=WARN PYTHONDONTWRITEBYTECODE=1
out="evidence/faults/$(date -u +%Y%m%dT%H%M%SZ)"
mkdir -p "$out"
run() {
    local tag=$1
    shift
    printf '%s START %s\n' "$(date -Is)" "$tag"
    .train-venv/bin/python -m torch.distributed.run --standalone --nproc_per_node=8 \
        scripts/train_deepspeed.py --model 1.5B --zero-stage 2 --global-batch 8 \
        --sequence-length 512 --warmup-steps 1 --run-dir "$out/$tag" "$@" \
        >"$out/$tag.log" 2>&1
}
if run oom --allocator-fraction .04 --measured-steps 2; then
    echo 'Expected a CUDA allocation failure' >&2
    exit 1
fi
grep -im 1 'CUDA out of memory' "$out/oom.log"
run recovered --measured-steps 7
run lr-spike --fault-lr-step 3 --fault-lr .03 --measured-steps 7
run torch-profiler --torch-profile --measured-steps 2
test -s "$out/torch-profiler/torch-profiler.json"
.train-venv/bin/python - "$out" <<'PY'
import csv
import json
import sys
from pathlib import Path

root = Path(sys.argv[1])
def losses(label):
    with (root / label / "steps.csv").open() as stream:
        return {int(r["optimizer_step"]): float(r["loss_rank_mean"]) for r in csv.DictReader(stream)}

control, spike = losses("recovered"), losses("lr-spike")
assert all(abs(control[i] - spike[i]) < 1e-5 for i in (2, 3))
assert spike[4] - control[4] > 1.0
print(json.dumps({
    "oom_recovery": "pass",
    "torch_profiler": "pass",
    "lr_injection_update": 3,
    "first_affected_loss_step": 4,
    "control_loss": control[4],
    "injected_loss": spike[4],
    "mitigation": "discard the faulty update and replay from identical starting weights with the original LR",
}, indent=2))
PY
