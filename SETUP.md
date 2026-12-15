# Setup

The measured environment used Linux x86-64, Python 3.12.3, PyTorch 2.13.0+cu130, DeepSpeed 0.20.1, Megatron Core 0.20.1, NCCL 2.29.7, and NVIDIA driver 580.173.02. The CUDA toolkit is used to build CUDA extensions. The scripts expect `nvidia-smi` on the path and use `/usr/local/cuda` for the reference system's CUDA toolkit. Some launch scripts also use `flock`, `timeout`, and `sha256sum`. Nsight Systems is needed for traces recorded with `nsys`.

The eight-GPU setup used RTX PRO 6000 Blackwell Server Edition cards with 97,887 MiB reported per GPU. The baseline scripts can be launched directly with `torch.distributed.run`. The tensor- and pipeline-parallel degrees must multiply to a divisor of the GPU count. The global batch must be divisible by the data-parallel degree times the per-rank microbatch size.

## Create environments

Run the commands from the repository root. The GPU environments use a Blackwell-compatible PyTorch build. The explicit version below matches the benchmark environment. Use the appropriate CUDA wheel source for your system. [PyTorch installation](https://pytorch.org/get-started/locally/)

```bash
python3.12 -m venv .prep-venv
.prep-venv/bin/python -m pip install -r requirements-prep.txt

python3.12 -m venv .train-venv
.train-venv/bin/python -m pip install --index-url https://download.pytorch.org/whl/cu130 'torch==2.13.0+cu130'
.train-venv/bin/python -m pip install -r requirements-deepspeed.txt

python3.12 -m venv .mcore-venv
.mcore-venv/bin/python -m pip install --index-url https://download.pytorch.org/whl/cu130 'torch==2.13.0+cu130'
.mcore-venv/bin/python -m pip install -r requirements-megatron.txt
```

The Liger cross-entropy comparison additionally uses `liger-kernel==0.8.1` in the DeepSpeed environment. The base DeepSpeed and Megatron Core runs use the separate requirements files above.

## Get the model weights and pack the data

Preparation downloads pinned Qwen2.5 Base weight files and a pinned WikiText-103 Raw training shard. It checks the expected size and content hash of each input. It tokenizes each line with a trailing newline and constructs contiguous 2,048-token sequences, with one extra token for the shifted labels. The default pack holds 4,096 sequences and the extended pack holds 16,384 sequences. [Input revisions and hashes](config/sources.json)

```bash
.prep-venv/bin/python scripts/prepare.py fetch
.prep-venv/bin/python scripts/prepare.py prepare
.prep-venv/bin/python scripts/prepare.py verify

.prep-venv/bin/python scripts/prepare.py prepare \
  --output data/wikitext103-qwen25-2048-large.npy --sequences 16384
.prep-venv/bin/python scripts/prepare.py verify \
  --output data/wikitext103-qwen25-2048-large.npy --sequences 16384
.prep-venv/bin/python scripts/prepare_validation.py
.prep-venv/bin/python scripts/prepare_test.py
.prep-venv/bin/python scripts/prepare_repeated_pack.py \
  evidence/mfu-sweep/long-20261129T004821Z/train.npy
```

The repeated pack supplies 61,440 sequences for the 120-step runs at global batch 512. The validation and test packs each supply 196,608 tokens and use separate dataset splits.

## Run the baseline configurations

Each command writes its results to a new directory. The first 20 steps warm up the GPUs and allocate optimizer state. The following 100 steps contribute to the reported throughput.

```bash
export CUDA_DEVICE_ORDER=PCI_BUS_ID
export CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
export CUDA_HOME=/usr/local/cuda
export TORCH_CUDA_ARCH_LIST=12.0
export OMP_NUM_THREADS=2
export TOKENIZERS_PARALLELISM=false
export HF_HUB_OFFLINE=1
export NCCL_DEBUG=WARN

.train-venv/bin/python -m torch.distributed.run --standalone --nproc_per_node=8 \
  scripts/train_deepspeed.py \
  --model 7B --zero-stage 1 --global-batch 32 --micro-batch 1 --sequence-length 2048 \
  --warmup-steps 20 --measured-steps 100 \
  --dense-bf16-tflops-per-gpu 467.80416 --run-dir evidence/runs/local-7b-zero1

.mcore-venv/bin/python -m torch.distributed.run --standalone --nproc_per_node=8 \
  scripts/train_megatron.py \
  --model 7B --tp 2 --pp 2 --global-batch 32 --micro-batch 1 --sequence-length 2048 \
  --warmup-steps 20 --measured-steps 100 \
  --dense-bf16-tflops-per-gpu 467.80416 --run-dir evidence/runs/local-7b-tp2-pp2
```

Use `--zero-stage 0` with the 1.5B model for the DDP baseline. With eight GPUs and `--tp 2 --pp 2`, Megatron Core uses a data-parallel degree of two and accumulates 16 microbatches per optimizer step at global batch 32 and microbatch 1.

## Run the paired attention comparison

Prepare the extended, validation, and repeated packs first. Use a new output path so the script can create its directory. The script runs a short Flash SDPA dispatch check and then the two 120-step configurations. [Attention benchmark launcher](scripts/run_gqa_paired_long.sh)

```bash
bash scripts/run_gqa_paired_long.sh evidence/local-gqa-pair
```

For the paired cross-entropy benchmark, install Liger, prepare the test pack, and run the `perf` phase. The third argument is the Unix timestamp at which access to the GPUs expires. [Cross-entropy benchmark launcher](scripts/run_tuned_training.sh)

```bash
.train-venv/bin/python -m pip install 'liger-kernel==0.8.1'
deadline=$(date -d '+3 hours' +%s)
bash scripts/run_tuned_training.sh perf evidence/local-ce-pair "$deadline"
```
