#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."

phase=${1:?provide --check, screen, or confirm}
python=.train-venv/bin/python
trainer=scripts/train_deepspeed_compile_mlp.py
model=assets/models/Qwen2.5-7B
pack=evidence/mfu-sweep/long-20261129T004821Z/train.npy
validation=data/wikitext103-qwen25-2048-validation.npy
peak=467.80416
warmup=5
measured=10
control_budget=450
compile_budget=850
case "$phase" in
    --check|screen) ;;
    confirm) warmup=20; measured=100; control_budget=3300; compile_budget=3700 ;;
    *) echo "Unknown phase: $phase" >&2; exit 2 ;;
esac

preflight() {
    "$python" -B "$trainer" --help >/dev/null
    "$python" -B - "$model" "$pack" "$validation" "$((512 * 2048 * (warmup + measured) + 1))" <<'PY'
import json
import sys
from pathlib import Path

import numpy as np

model, pack, validation = map(Path, sys.argv[1:4])
config = json.loads((model / "config.json").read_text())
if config["hidden_act"] != "silu" or config["num_hidden_layers"] != 28:
    raise ValueError(f"Unexpected Qwen model in {model}")
index = json.loads((model / "model.safetensors.index.json").read_text())
for name in set(index["weight_map"].values()):
    if not (model / name).is_file():
        raise FileNotFoundError(model / name)
training = np.load(pack, mmap_mode="r", allow_pickle=False)
evaluation = np.load(validation, mmap_mode="r", allow_pickle=False)
if any(tokens.ndim != 1 or tokens.dtype != np.dtype("<u4") for tokens in (training, evaluation)):
    raise ValueError("Expected flat uint32 token packs")
if training.size < int(sys.argv[4]):
    raise ValueError("The training pack is too short")
sequences = (evaluation.size - 1) // 2048
if sequences < 8 or sequences % 8:
    raise ValueError("Validation sequences must divide evenly over eight ranks")
PY
}

if [[ $phase == --check ]]; then
    preflight
    exit
fi

out=${2:?provide a new evidence directory}
deadline=${3:?provide the authorized reservation deadline as Unix seconds}
ce=${4:-torch}
[[ $deadline =~ ^[0-9]+$ ]]
ce_args=()
case "$ce" in
    torch) ;;
    liger)
        ce_args=(--liger-logits-ce)
        export PYTHONPATH="$PWD/assets/.linear-ce-deps${PYTHONPATH:+:$PYTHONPATH}"
        ;;
    *) echo "Unknown loss implementation: $ce" >&2; exit 2 ;;
esac
preflight

exec 9>evidence/.gpu.lock
flock -n 9
mkdir "$out"
out=$(realpath "$out")
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
export CUDA_HOME=/usr/local/cuda TORCH_CUDA_ARCH_LIST=12.0 OMP_NUM_THREADS=2
export TOKENIZERS_PARALLELISM=false HF_HUB_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1 NCCL_DEBUG=WARN
export TORCH_EXTENSIONS_DIR="$PWD/assets/.torch-extensions"
export TORCHINDUCTOR_COMPILE_THREADS=1 TORCHINDUCTOR_CACHE_DIR="$out/inductor-cache"
unset NCCL_ALGO NCCL_PROTO NCCL_MAX_CTAS NCCL_MIN_NCHANNELS NCCL_MAX_NCHANNELS
unset PYTORCH_ALLOC_CONF PYTORCH_CUDA_ALLOC_CONF
export NCCL_MIN_CTAS=4
nvidia-smi topo -m >"$out/topology.txt"
nvidia-smi --query-gpu=index,name,memory.total,driver_version --format=csv >"$out/gpus.csv"
sha256sum "$0" "$trainer" scripts/train_deepspeed_tuned.py scripts/summarize.py \
    scripts/liger_logits_ce.py "$pack" "$validation" "$model"/config.json "$model"/*.safetensors >"$out/inputs.sha256"
printf 'label\tbackend\texit_code\n' >"$out/status.tsv"

run_arm() {
    local label=$1 backend=$2 budget=$3 code=0
    if (( $(date +%s) + budget + 60 >= deadline )); then
        code=75
    else
        local gpu_processes
        gpu_processes=$(nvidia-smi --query-compute-apps=pid --format=csv,noheader,nounits) || return
        [[ -z $gpu_processes ]] || { echo "GPU compute processes are still active" >&2; return 1; }
        mapfile -t usage < <(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits)
        [[ ${#usage[@]} == 8 ]] || return 1
        for used in "${usage[@]}"; do
            (( used <= 256 )) || { echo "GPU memory in use: $used MiB" >&2; return 1; }
        done
        local -a command=(env NCCL_MIN_CTAS=4 "$python" -m torch.distributed.run --standalone
            --nproc_per_node=8 "$trainer" --model 7B --zero-stage 1 --global-batch 512
            --micro-batch 2 --sequence-length 2048 --warmup-steps "$warmup" --measured-steps "$measured"
            --native-causal-gqa --overlap-comm --reduce-bucket-size 50000000
            --data "$pack" --validation-data "$validation" --dense-bf16-tflops-per-gpu "$peak"
            --swiglu-backend "$backend" --run-dir "$out/$label" "${ce_args[@]}")
        if [[ $backend == inductor ]]; then
            command=(env TORCH_LOGS=inductor,recompiles,fusion "${command[@]}")
        fi
        { printf '%q ' "${command[@]}"; printf '\n'; } >"$out/$label.command"
        printf '%s START %s limit=%ss\n' "$(date -Is)" "$label" "$budget"
        timeout --signal=TERM --kill-after=45 "$budget" "${command[@]}" >"$out/$label.log" 2>&1 || code=$?
        if (( code == 0 )) && [[ ! -s $out/$label/summary.json ]]; then code=1; fi
    fi
    printf '%s\t%s\t%s\n' "$label" "$backend" "$code" >>"$out/status.tsv"
    printf '%s FINISH %s exit=%s\n' "$(date -Is)" "$label" "$code"
}

run_arm eager-first eager "$control_budget"
run_arm inductor inductor "$compile_budget"
if [[ $phase == screen ]]; then
    run_arm eager-last eager "$control_budget"
fi

"$python" -B - "$out" "$phase" "$ce" "$warmup" "$measured" <<'PY'
import csv
import json
import math
import re
import sys
from pathlib import Path
from statistics import mean

sys.path.insert(0, "scripts")
from summarize import load

root = Path(sys.argv[1])
phase, ce = sys.argv[2:4]
warmup, measured = map(int, sys.argv[4:])
expected = {"model": "Qwen2.5-7B", "zero_stage": 1, "world_size": 8,
            "parameters": 7_615_616_512, "global_batch": 512, "micro_batch": 2,
            "sequence_length": 2048, "accumulation_steps": 32, "warmup_steps": warmup,
            "measured_steps": measured, "overlap_comm": True, "activation_checkpointing": False}
runs, losses = {}, {}
reference = None
with (root / "status.tsv").open(newline="") as stream:
    statuses = list(csv.DictReader(stream, delimiter="\t"))
for status in statuses:
    label = status["label"]
    backend = status["backend"]
    record = runs[label] = {"backend": backend, "exit_code": int(status["exit_code"])}
    if record["exit_code"] != 0:
        continue
    run = root / label
    summary = load(run / "summary.json", 467.80416)
    if summary is None or any(summary.get(key) != value for key, value in expected.items()):
        raise ValueError(f"Unexpected training configuration for {label}")
    if not math.isclose(summary["mfu_pct"] / 100, summary["mfu_estimate"], rel_tol=1e-8):
        raise ValueError(f"MFU mismatch for {label}")
    config = json.loads((run / "config.json").read_text())
    arguments = config["arguments"]
    if (
        arguments.pop("swiglu_backend") != backend
        or not arguments["native_causal_gqa"]
        or arguments["liger_logits_ce"] != (ce == "liger")
        or config["deep_speed_config"]["zero_optimization"]["reduce_bucket_size"] != 50_000_000
    ):
        raise ValueError(f"Unexpected experiment configuration for {label}")
    arguments.pop("run_dir")
    if reference is None:
        reference = config
    if config != reference:
        raise ValueError(f"Compared configurations differ for {label}")
    patch = json.loads((run / "swiglu.json").read_text())
    if patch["layers"] != 28 or patch["backend"] != backend:
        raise ValueError(f"MLP patch metadata mismatch for {label}")
    with (run / "steps.csv").open(newline="") as stream:
        steps = list(csv.DictReader(stream))
    if [int(step["optimizer_step"]) for step in steps] != list(range(warmup + 1, warmup + measured + 1)):
        raise ValueError(f"Missing or reordered measured steps for {label}")
    losses[label] = [float(step["loss_rank_mean"]) for step in steps]
    validation = json.loads((run / "validation.json").read_text())
    record.update({key: summary[key] for key in (
        "throughput_tokens_s", "mfu_pct", "step_cv_pct", "allocated_gib", "reserved_gib",
    )})
    record.update(initial_nll=validation["initial"]["nll"], final_nll=validation["final"]["nll"])
    if backend == "inductor":
        log = (root / f"{label}.log").read_text(errors="replace")
        record["recompile_log_lines"] = len(re.findall(r"Recompiling function swiglu", log))
        warmup_end = re.search(rf"^step {warmup}/\d+ ", log, flags=re.M)
        record["recompiled_after_warmup"] = (
            bool(re.search(r"Recompiling function swiglu", log[warmup_end.end():]))
            if warmup_end else None
        )

comparison = {"phase": phase, "cross_entropy": ce, "runs": runs}
if all(row["exit_code"] == 0 for row in runs.values()):
    controls = [label for label in losses if runs[label]["backend"] == "eager"]
    trial = runs["inductor"]
    baseline = mean(runs[label]["throughput_tokens_s"] for label in controls)
    gain = 100 * (trial["throughput_tokens_s"] / baseline - 1)
    drift = (
        100 * abs(runs[controls[0]]["throughput_tokens_s"] - runs[controls[1]]["throughput_tokens_s"]) / baseline
        if len(controls) == 2 else None
    )
    nll_delta = max(abs(trial["final_nll"] - runs[label]["final_nll"]) for label in controls)
    initial_delta = max(abs(trial["initial_nll"] - runs[label]["initial_nll"]) for label in controls)
    max_loss_delta = max(
        abs(a - b) for label in controls for a, b in zip(losses["inductor"], losses[label], strict=True)
    )
    comparison.update(
        throughput_gain_pct=gain, eager_drift_pct=drift,
        max_initial_nll_abs_delta=initial_delta, max_final_nll_abs_delta=nll_delta,
        max_timed_loss_abs_delta=max_loss_delta,
        screen_pass=(phase == "screen" and gain >= max(0.5, drift) and initial_delta <= 0.001
                     and nll_delta <= 0.002 and max_loss_delta <= 0.02
                     and trial["recompiled_after_warmup"] is False),
    )
temporary = root / "comparison.json.tmp"
temporary.write_text(json.dumps(comparison, indent=2, allow_nan=False) + "\n")
temporary.replace(root / "comparison.json")
print(json.dumps(comparison, indent=2))
if any(row["exit_code"] != 0 for row in runs.values()):
    raise SystemExit(1)
PY
