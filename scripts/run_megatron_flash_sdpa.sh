#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."

python=.mcore-venv/bin/python
baseline=scripts/train_megatron.py
flash=scripts/train_megatron_flash_sdpa.py
check=scripts/check_megatron_flash_sdpa.py
if [[ ${1:-} == --check ]]; then
    CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=2 "$python" -B "$check"
    exit
fi

out=${1:?provide a new evidence directory}
deadline=${2:?provide the authorized GPU deadline as a Unix timestamp}
shift 2
[[ $deadline =~ ^[0-9]+$ ]]
if (( $# == 0 )); then set -- flash-2 flash-4 flash-8 local-2 local-4 local-8; fi
for arm in "$@"; do
    [[ $arm =~ ^(flash|local)-(2|4|8)(-recompute)?$ ]] || { printf 'Invalid arm: %s\n' "$arm" >&2; exit 2; }
done

warmup=2
measured=5
peak=467.80416
pack=data/wikitext103-qwen25-2048.npy
model=assets/models/Qwen2.5-7B
test -s "$model/config.json"
test -s "$pack"
exec 9>evidence/.gpu.lock
flock -n 9

export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
export CUDA_HOME=/usr/local/cuda TORCH_CUDA_ARCH_LIST=12.0 OMP_NUM_THREADS=2
export TOKENIZERS_PARALLELISM=false HF_HUB_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1 NCCL_DEBUG=WARN
export TORCH_EXTENSIONS_DIR="$PWD/assets/.torch-extensions"
unset NCCL_ALGO NCCL_PROTO NCCL_MIN_CTAS NCCL_MAX_CTAS NCCL_MIN_NCHANNELS NCCL_MAX_NCHANNELS
unset PYTORCH_ALLOC_CONF PYTORCH_CUDA_ALLOC_CONF

assert_devices_idle() {
    local memory gpu_processes used
    memory=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits)
    mapfile -t usage <<<"$memory"
    [[ ${#usage[@]} == 8 ]]
    for used in "${usage[@]}"; do
        (( used <= 256 )) || { echo "GPU memory in use: $used MiB" >&2; return 1; }
    done
    gpu_processes=$(nvidia-smi --query-compute-apps=pid --format=csv,noheader,nounits)
    [[ -z $gpu_processes ]] || { echo 'GPU processes present' >&2; return 1; }
}

assert_devices_idle
mkdir "$out"
nvidia-smi topo -m >"$out/topology.txt"
sha256sum "$0" "$baseline" "$flash" "$check" "$pack" "$model/config.json" >"$out/inputs.sha256"
printf 'arm\tbackend\tmicro_batch\trecompute\tstarted\texit_code\n' >"$out/arms.tsv"

run_arm() {
    local label=$1 backend micro recompute trainer
    IFS=- read -r backend micro recompute <<<"$label"
    recompute=${recompute:-off}
    trainer=$baseline
    if [[ $backend == flash ]]; then trainer=$flash; fi
    local remaining=$((deadline - $(date +%s) - 45))
    local limit=180 code=75 started=no
    if (( remaining >= 120 )); then
        assert_devices_idle
        if (( remaining < limit )); then limit=$remaining; fi
        local -a command=("$python" -m torch.distributed.run --standalone --nproc_per_node=8
            "$trainer" --model 7B --tp 2 --pp 2 --global-batch 32 --micro-batch "$micro"
            --sequence-length 2048 --warmup-steps "$warmup" --measured-steps "$measured"
            --dense-bf16-tflops-per-gpu "$peak" --run-dir "$out/$label")
        if [[ $recompute == recompute ]]; then command+=(--recompute-attention); fi
        { printf '%q ' "${command[@]}"; printf '\n'; } >"$out/$label.command"
        printf '%s START %s limit=%ss\n' "$(date -Is)" "$label" "$limit"
        started=yes
        code=0
        timeout --signal=TERM --kill-after=40 "$limit" "${command[@]}" >"$out/$label.log" 2>&1 || code=$?
        if [[ $code == 0 && ! -s $out/$label/summary.json ]]; then code=74; fi
    fi
    printf '%s\t%s\t%s\t%s\t%s\t%s\n' "$label" "$backend" "$micro" "$recompute" "$started" "$code" >>"$out/arms.tsv"
    printf '%s FINISH %s started=%s exit=%s\n' "$(date -Is)" "$label" "$started" "$code"
}

for arm in "$@"; do run_arm "$arm"; done
if find "$out" -mindepth 2 -maxdepth 2 -name summary.json -print -quit | grep -q .; then
    "$python" -B scripts/summarize.py --runs "$out" --output "$out" --dense-bf16-tflops-per-gpu "$peak"
fi
