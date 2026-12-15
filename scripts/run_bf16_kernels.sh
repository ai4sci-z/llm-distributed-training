#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."

phase=${1:?expected screen or confirm}
out=${2:?expected a new evidence directory}
deadline=${3:?expected the reservation deadline in Unix seconds}
ce_comparison=${4:?expected tuned cross-entropy comparison path}
screen=${5:-}
[[ $deadline =~ ^[0-9]+$ ]]
case "$phase" in
    screen) warmup=5; measured=12; budget=600 ;;
    confirm) warmup=20; measured=100; budget=3300; test -s "$screen" ;;
    *) exit 2 ;;
esac

python=.train-venv/bin/python
trainer=scripts/train_deepspeed_bf16_kernels.py
model=assets/models/Qwen2.5-7B
pack=evidence/mfu-sweep/long-20261129T004821Z/train.npy
validation=data/wikitext103-qwen25-2048-validation.npy
test_pack=data/wikitext103-qwen25-2048-test.npy

CUDA_VISIBLE_DEVICES= "$python" -B "$trainer" --help >/dev/null
loss=$($python -B - "$ce_comparison" <<'PY'
import json
import sys
from pathlib import Path

path = Path(sys.argv[1])
if path.is_file():
    result = json.loads(path.read_text())
    if (
        result["throughput_gain_pct"] >= 0.5 and result["max_timed_loss_delta"] <= 0.02
        and abs(result["validation_nll_delta"]) <= 0.002 and abs(result["test_nll_delta"]) <= 0.002
    ):
        print("liger-ce")
        raise SystemExit
print("torch-ce")
PY
)
if [[ $phase == confirm ]]; then
    read -r candidate loss < <("$python" -B - "$screen" <<'PY'
import json
import sys
from pathlib import Path

result = json.loads(Path(sys.argv[1]).read_text())
candidate = result["selected_for_confirmation"]
if candidate is not None:
    print(candidate, result["runs"][candidate]["loss"])
PY
    ) || exit 65
fi

exec 9>evidence/.gpu.lock
flock -n 9
mkdir "$out"
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
export CUDA_HOME=/usr/local/cuda TORCH_CUDA_ARCH_LIST=12.0 OMP_NUM_THREADS=2
export TOKENIZERS_PARALLELISM=false HF_HUB_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1 NCCL_DEBUG=WARN
export PYTHONPATH="$PWD/assets/.linear-ce-deps${PYTHONPATH:+:$PYTHONPATH}"
unset TORCH_BLAS_PREFER_CUBLASLT TORCH_BLAS_PREFER_HIPBLASLT
unset NCCL_ALGO NCCL_PROTO NCCL_MAX_CTAS NCCL_MIN_NCHANNELS NCCL_MAX_NCHANNELS
unset PYTORCH_ALLOC_CONF PYTORCH_CUDA_ALLOC_CONF
export NCCL_MIN_CTAS=4
nvidia-smi topo -m >"$out/topology.txt"
nvidia-smi --query-gpu=index,name,memory.total,driver_version --format=csv >"$out/gpus.csv"
sha256sum "$0" "$trainer" scripts/train_deepspeed_tuned.py scripts/liger_logits_ce.py \
    scripts/summarize.py "$pack" "$validation" "$test_pack" "$model"/config.json "$model"/*.safetensors \
    >"$out/inputs.sha256"
printf 'label\tloss\texit_code\n' >"$out/status.tsv"

run() {
    local label=$1 loss_impl=$2 code=0 micro=2
    local -a options=()
    case "$label" in
        control-*|liger-reference) ;;
        cublaslt) options+=(--blas-backend cublaslt) ;;
        cudnn) options+=(--attention-backend cudnn) ;;
        fused-adamw) options+=(--fused-adamw) ;;
        micro4) micro=4 ;;
        *) return 2 ;;
    esac
    if [[ $loss_impl == liger-ce ]]; then options+=(--liger-logits-ce); fi
    if (( $(date +%s) + budget + 60 >= deadline )); then
        code=75
    else
        local gpu_processes
        gpu_processes=$(nvidia-smi --query-compute-apps=pid --format=csv,noheader,nounits)
        [[ -z $gpu_processes ]]
        mapfile -t usage < <(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits)
        [[ ${#usage[@]} == 8 ]]
        for used in "${usage[@]}"; do (( used <= 256 )); done
        local -a command=(env NCCL_MIN_CTAS=4 "$python" -m torch.distributed.run --standalone --nproc_per_node=8
            "$trainer" --model 7B --zero-stage 1 --global-batch 512 --micro-batch "$micro" --sequence-length 2048
            --warmup-steps "$warmup" --measured-steps "$measured" --native-causal-gqa --overlap-comm --reduce-bucket-size 50000000
            --data "$pack" --validation-data "$validation" --test-data "$test_pack" --dense-bf16-tflops-per-gpu 467.80416
            --run-dir "$out/$label" "${options[@]}")
        { printf '%q ' "${command[@]}"; printf '\n'; } >"$out/$label.command"
        printf '%s START %s loss=%s\n' "$(date -Is)" "$label" "$loss_impl"
        timeout --signal=TERM --kill-after=45 "$budget" "${command[@]}" >"$out/$label.log" 2>&1 || code=$?
        if (( code == 0 )) && [[ ! -s $out/$label/summary.json ]]; then code=1; fi
    fi
    printf '%s\t%s\t%s\n' "$label" "$loss_impl" "$code" >>"$out/status.tsv"
    printf '%s FINISH %s exit=%s\n' "$(date -Is)" "$label" "$code"
}

if [[ $phase == screen ]]; then
    run control-first "$loss"
    run cublaslt "$loss"
    run cudnn "$loss"
    run fused-adamw "$loss"
    if [[ $loss == torch-ce ]]; then run liger-reference liger-ce; fi
    run micro4 liger-ce
    run control-last "$loss"
else
    run control-first "$loss"
    run "$candidate" "$loss"
fi

"$python" -B - "$out" "$phase" "$warmup" "$measured" <<'PY'
import csv
import json
import math
import sys
from pathlib import Path
from statistics import mean

sys.path.insert(0, "scripts")
from summarize import load

root = Path(sys.argv[1])
phase = sys.argv[2]
warmup, measured = map(int, sys.argv[3:])
runs, losses, configs = {}, {}, {}
with (root / "status.tsv").open() as stream:
    for row in csv.DictReader(stream, delimiter="\t"):
        label = row["label"]
        record = runs[label] = {"exit_code": int(row["exit_code"]), "loss": row["loss"]}
        if record["exit_code"]:
            continue
        work = root / label
        summary = load(work / "summary.json", 467.80416)
        config = json.loads((work / "config.json").read_text())
        assert summary is not None
        assert summary["parameters"] == 7_615_616_512 and summary["world_size"] == 8
        assert summary["global_batch"] == 512 and summary["sequence_length"] == 2048
        assert summary["micro_batch"] == (4 if label == "micro4" else 2)
        assert summary["accumulation_steps"] == 64 // summary["micro_batch"]
        assert math.isclose(summary["mfu_pct"], 100 * summary["mfu_estimate"], rel_tol=1e-8)
        args, ds = config["arguments"], config["deep_speed_config"]
        assert args.pop("blas_backend") == ("cublaslt" if label == "cublaslt" else "default")
        assert args.pop("attention_backend") == ("cudnn" if label == "cudnn" else "default")
        assert args.pop("fused_adamw") == (label == "fused-adamw")
        assert ds["optimizer"]["params"].pop("fused", False) == (label == "fused-adamw")
        assert args.pop("liger_logits_ce") == (record["loss"] == "liger-ce")
        args.pop("run_dir")
        args.pop("micro_batch")
        ds.pop("train_micro_batch_size_per_gpu")
        ds.pop("gradient_accumulation_steps")
        config.pop("accumulation_steps")
        configs[label] = config
        with (work / "steps.csv").open() as samples:
            steps = list(csv.DictReader(samples))
        assert [int(step["optimizer_step"]) for step in steps] == list(range(warmup + 1, warmup + measured + 1))
        losses[label] = [float(step["loss_rank_mean"]) for step in steps]
        validation = json.loads((work / "validation.json").read_text())
        test = json.loads((work / "test.json").read_text())
        assert validation["final"]["tokens"] == test["tokens"] == 196608
        record.update({key: summary[key] for key in ("throughput_tokens_s", "mfu_pct", "step_cv_pct",
                                                     "allocated_gib", "reserved_gib")})
        log = (root / f"{label}.log").read_text(errors="replace")
        record.update(initial_nll=validation["initial"]["nll"], final_nll=validation["final"]["nll"],
                      test_nll=test["nll"], allocator_retries_notices=log.count("allocator cache flush"))

assert not configs or all(value == next(iter(configs.values())) for value in configs.values())
control_labels = [label for label in runs if label.startswith("control-")]
matched = {}
for label, record in runs.items():
    if label.startswith("control-") or label == "liger-reference" or record["exit_code"]:
        continue
    reference = [arm for arm in control_labels if runs[arm]["loss"] == record["loss"]]
    if not reference and "liger-reference" in runs:
        reference = ["liger-reference"]
    if not reference or any(runs[arm]["exit_code"] for arm in reference):
        continue
    baseline = mean(runs[arm]["throughput_tokens_s"] for arm in reference)
    drift = 100 * (max(runs[arm]["throughput_tokens_s"] for arm in reference)
                   - min(runs[arm]["throughput_tokens_s"] for arm in reference)) / baseline
    gain = 100 * (record["throughput_tokens_s"] / baseline - 1)
    loss_delta = max(abs(a - b) for arm in reference for a, b in zip(losses[label], losses[arm], strict=True))
    validation_delta = max(abs(record["final_nll"] - runs[arm]["final_nll"]) for arm in reference)
    test_delta = max(abs(record["test_nll"] - runs[arm]["test_nll"]) for arm in reference)
    matched[label] = {
        "references": reference, "throughput_gain_pct": gain, "control_drift_pct": drift,
        "max_timed_loss_abs_delta": loss_delta, "max_final_validation_nll_abs_delta": validation_delta,
        "max_final_test_nll_abs_delta": test_delta,
        "passed": gain >= max(0.5, drift) and loss_delta <= 0.02 and max(validation_delta, test_delta) <= 0.002,
    }

eligible = [label for label, result in matched.items() if result["passed"]]
selected = max(eligible, key=lambda label: runs[label]["throughput_tokens_s"], default=None)
result = {"phase": phase, "measured_steps": measured, "runs": runs, "matched": matched,
          "selected_for_confirmation": selected if phase == "screen" else None,
          "confirmed": selected if phase == "confirm" else None}
temporary = root / "comparison.json.tmp"
temporary.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
temporary.replace(root / "comparison.json")
print(json.dumps(result, indent=2))
if any(runs[label]["exit_code"] for label in control_labels):
    raise SystemExit(1)
if phase == "confirm" and any(row["exit_code"] for row in runs.values()):
    raise SystemExit(1)
PY
