#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."

out=${1:?expected a new evidence directory}
deadline=${2:?expected the reservation deadline in Unix seconds}
comparison=${3:?expected the tuned CE comparison path}
mode=${4:-tuned}
[[ $deadline =~ ^[0-9]+$ ]]
measured=100
case "$mode" in
    tuned) budget=3600 ;;
    reference) budget=4500 ;;
    endurance) budget=12000; measured=400 ;;
    *) exit 2 ;;
esac
if (( $(date +%s) + budget + 60 >= deadline )); then exit 75; fi

python=.train-venv/bin/python
trainer=scripts/train_deepspeed_tuned.py
model=assets/models/Qwen2.5-7B
train=data/fineweb-10bt-qwen25-2048-b512-s$((20 + measured)).npy
validation=data/wikitext103-qwen25-2048-validation.npy
test=data/wikitext103-qwen25-2048-test.npy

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
unset NCCL_ALGO NCCL_PROTO NCCL_MAX_CTAS NCCL_MIN_NCHANNELS NCCL_MAX_NCHANNELS
unset TORCH_BLAS_PREFER_CUBLASLT TORCH_BLAS_PREFER_HIPBLASLT
sha256sum "$0" "$trainer" scripts/liger_logits_ce.py "$model"/config.json "$model"/*.safetensors \
    scripts/train_deepspeed_bf16_kernels.py scripts/train_deepspeed_compile_mlp.py \
    "$train" "$validation" "$test" "${train%.npy}.json" "${validation%.npy}.json" "${test%.npy}.json" \
    >"$out/inputs.sha256"
nvidia-smi --query-gpu=index,name,memory.total,driver_version --format=csv >"$out/gpus.csv"
nvidia-smi topo -m >"$out/topology.txt"

selection=$($python -B - "$out" "$comparison" "$mode" "$measured" "$train" "$validation" "$test" <<'PY'
import json
import sys
from pathlib import Path

import numpy as np

out, comparison = map(Path, sys.argv[1:3])
mode = sys.argv[3]
measured = int(sys.argv[4])
packs = list(map(Path, sys.argv[5:]))
training_tokens = (measured + 20) * 512 * 2048
checksums = dict(line.split(maxsplit=1)[::-1] for line in (out / "inputs.sha256").read_text().splitlines())
manifests = {}
for split, path, count in zip(("train", "validation", "test"), packs, (training_tokens, 196608, 196608), strict=True):
    manifest = json.loads(path.with_suffix(".json").read_text())
    data = np.load(path, mmap_mode="r", allow_pickle=False)
    if (
        data.shape != (count + 1,) or data.dtype != np.dtype("<u4")
        or manifest["stored_token_ids"] != count + 1 or manifest["training_tokens"] != count
        or manifest["source"]["split"] != split or manifest["sha256"] != checksums[str(path)]
    ):
        raise ValueError(f"Invalid {split} pack: {path}")
    manifests[split] = {**manifest, "pack_path": str(path), "repeat": False}
if len({item["tokenizer_git_blob"] for item in manifests.values()}) != 1:
    raise ValueError("The token packs use different tokenizers")
(out / "train-manifest.json").write_text(json.dumps(manifests.pop("train"), indent=2) + "\n")
(out / "evaluation-manifest.json").write_text(json.dumps(manifests, indent=2) + "\n")

source = Path("evidence/optimization/bf16-tuning-20261201T001249Z/comparison.json")
best = (0, "torch-ce", "standard", None)
if mode != "reference":
    baseline = json.loads(source.read_text())["runs"]["best-confirm"]
    if baseline["exit_code"] != 0 or baseline["measured"] != 100:
        raise ValueError("Expected a completed 100-step BF16 baseline")
    best = (baseline["tokens_s"], "torch-ce", "standard", str(source))
if mode != "reference" and comparison.is_file():
    result = json.loads(comparison.read_text())
    if (
        result["throughput_gain_pct"] >= 0.5 and result["max_timed_loss_delta"] <= 0.02
        and abs(result["validation_nll_delta"]) <= 0.002 and abs(result["test_nll_delta"]) <= 0.002
    ):
        rate = result["runs"]["liger-ce"]["tokens_s"]
        if mode == "tuned" or rate > best[0]:
            best = (rate, "liger-ce", "standard", str(comparison))

if mode == "endurance":
    kernels = Path("evidence/optimization/bf16-kernel-confirm-20261201T034000Z/comparison.json")
    if kernels.is_file():
        result = json.loads(kernels.read_text())
        selected = result["confirmed"]
        if selected in {"cublaslt", "cudnn", "fused-adamw", "micro4"} and result["measured_steps"] == 100:
            run = result["runs"][selected]
            candidate = (run["throughput_tokens_s"], run["loss"], selected, str(kernels))
            if run["exit_code"] == 0 and candidate[0] > best[0]:
                best = candidate
    compiled = Path("evidence/optimization/compile-mlp-confirm-20261201T034000Z/comparison.json")
    if compiled.is_file():
        result = json.loads(compiled.read_text())
        run = result["runs"]["inductor"]
        if (
            result["phase"] == "confirm" and run["exit_code"] == 0
            and result.get("throughput_gain_pct", 0) >= 0.5
            and result["max_initial_nll_abs_delta"] <= 0.001
            and result["max_final_nll_abs_delta"] <= 0.002
            and result["max_timed_loss_abs_delta"] <= 0.02
            and run["recompiled_after_warmup"] is False
            and run["throughput_tokens_s"] > best[0]
        ):
            ce = "liger-ce" if result["cross_entropy"] == "liger" else "torch-ce"
            best = (run["throughput_tokens_s"], ce, "inductor", str(compiled))

rate, loss, variant, source = best
if mode == "reference":
    rate, source = None, None
(out / "cross-entropy.txt").write_text(loss + "\n")
(out / "selection.json").write_text(json.dumps({
    "loss": loss, "variant": variant, "source": source,
    "previous_tokens_s": rate, "measured_steps": measured,
}, indent=2) + "\n")
print(loss, variant)
PY
)
read -r loss variant <<<"$selection"
environment=(env)
options=()
micro=2
if [[ $mode != reference ]]; then
    environment+=(NCCL_MIN_CTAS=4)
    options+=(--native-causal-gqa --reduce-bucket-size 50000000)
fi
case "$variant" in
    standard) ;;
    micro4) micro=4 ;;
    cublaslt|cudnn|fused-adamw)
        trainer=scripts/train_deepspeed_bf16_kernels.py
        case "$variant" in
            cublaslt) options+=(--blas-backend cublaslt) ;;
            cudnn) options+=(--attention-backend cudnn) ;;
            fused-adamw) options+=(--fused-adamw) ;;
        esac
        ;;
    inductor)
        trainer=scripts/train_deepspeed_compile_mlp.py
        options+=(--swiglu-backend inductor)
        python_include=$("$python" -c 'import sysconfig; print(sysconfig.get_path("include"))')
        export CPATH="$python_include${CPATH:+:$CPATH}"
        export TORCHINDUCTOR_COMPILE_THREADS=1 TORCHINDUCTOR_CACHE_DIR="$PWD/$out/inductor-cache"
        ;;
    *) exit 2 ;;
esac
if [[ $mode == endurance ]]; then options+=(--validation-interval-tokens 52428800); fi
if [[ $loss == liger-ce ]]; then options+=(--liger-logits-ce); fi
command=("${environment[@]}" "$python" -m torch.distributed.run --standalone --nproc_per_node=8
    "$trainer" --model 7B --zero-stage 1 --global-batch 512 --micro-batch "$micro" --sequence-length 2048
    --warmup-steps 20 --measured-steps "$measured" --overlap-comm
    --data "$train" --validation-data "$validation" --test-data "$test" --dense-bf16-tflops-per-gpu 467.80416
    --run-dir "$out/selected" "${options[@]}")
{ printf '%q ' "${command[@]}"; printf '\n'; } >"$out/selected.command"
printf 'label\texit_code\n' >"$out/status.tsv"
code=0
if (( $(date +%s) + budget + 60 >= deadline )); then exit 75; fi
timeout --signal=TERM --kill-after=45 "$budget" "${command[@]}" >"$out/selected.log" 2>&1 || code=$?
if (( code == 0 )); then
    "$python" -B - "$out" "$mode" <<'PY' || code=$?
import csv
import json
import math
import sys
from pathlib import Path
from statistics import mean, stdev

out = Path(sys.argv[1])
mode = sys.argv[2]
selection = json.loads((out / "selection.json").read_text())
measured = selection["measured_steps"]
training_tokens = (measured + 20) * 512 * 2048
run = out / "selected"
summary = json.loads((run / "summary.json").read_text())
validation = json.loads((run / "validation.json").read_text())
test = json.loads((run / "test.json").read_text())
config = json.loads((run / "config.json").read_text())
with (run / "steps.csv").open() as stream:
    steps = list(csv.DictReader(stream))
times = [float(step["step_seconds_rank_max"]) for step in steps]
rate = 512 * 2048 / mean(times)
mfu = 6 * summary["parameters"] * rate / (8 * 467.80416e12)
assert [int(step["optimizer_step"]) for step in steps] == list(range(21, 21 + measured))
assert all(math.isfinite(time) and time > 0 for time in times)
assert all(math.isfinite(float(step["loss_rank_mean"])) for step in steps)
assert summary["parameters"] == 7_615_616_512
args = config["arguments"]
tuned = mode != "reference"
assert args["liger_logits_ce"] == (selection["loss"] == "liger-ce")
assert args["micro_batch"] == (4 if selection["variant"] == "micro4" else 2)
assert args["native_causal_gqa"] == tuned
assert args["reduce_bucket_size"] == (50_000_000 if tuned else 25_000_000)
assert math.isclose(rate, summary["throughput_tokens_s"], rel_tol=1e-8)
assert math.isclose(mfu, summary["mfu_estimate"], rel_tol=1e-8)
assert validation["ending_training_tokens"] == test["ending_training_tokens"] == training_tokens
assert validation["initial"]["tokens"] == validation["final"]["tokens"] == test["tokens"] == 196608
if mode == "endurance":
    assert [point["optimizer_step"] for point in validation["curve"]] == [0, *range(50, 421, 50), 420]
result = {
    "cross_entropy": selection["loss"], "cross_entropy_selection_source": selection["source"],
    "mode": mode, "variant": selection["variant"], "native_causal_gqa": tuned,
    "nccl_min_ctas": 4 if tuned else None,
    "reduce_bucket_size": args["reduce_bucket_size"],
    "measured_steps": len(steps), "total_training_tokens": training_tokens, "data_repeated": False,
    "tokens_s": rate, "mfu": mfu, "step_cv_pct": 100 * stdev(times) / mean(times),
    "first_100_tokens_s": 512 * 2048 / mean(times[:100]),
    "last_100_tokens_s": 512 * 2048 / mean(times[-100:]),
    "allocated_gib": summary["peak_allocated_bytes"] / 2**30,
    "reserved_gib": summary["peak_reserved_bytes"] / 2**30,
    "initial_validation_nll": validation["initial"]["nll"],
    "validation_nll": validation["final"]["nll"], "test_nll": test["nll"],
}
temp = out / "comparison.json.tmp"
temp.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
temp.replace(out / "comparison.json")
print(json.dumps(result, indent=2))
PY
fi
printf 'selected\t%s\n' "$code" >>"$out/status.tsv"
exit "$code"
