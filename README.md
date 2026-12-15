# LLM Distributed Training Benchmarks

Single-node benchmarks for full-parameter training of Qwen2.5-1.5B and Qwen2.5-7B on eight NVIDIA RTX PRO 6000 Blackwell Server Edition GPUs. The throughput comparisons start from pinned Base model weights with fresh optimizer state. The experiments compare training throughput, memory, communication, and short-run validation loss.

- **Parallelism.** PyTorch Distributed Data Parallel (DDP), DeepSpeed Zero Redundancy Optimizer (ZeRO) stages 1–3, and Megatron Core tensor and pipeline parallelism. [Parallel strategy results](evidence/report/mfu-dense-bf16/comparison.csv)
- **Communication and profiling.** Compare gradient accumulation, communication overlap, activation recomputation, and GPU topology. PyTorch Profiler and NVIDIA Nsight Systems traces were used to inspect collective payloads and pipeline fill and drain windows. [Collective payloads](evidence/report/communication_logical_bytes.csv) · [Pipeline timing](evidence/report/pipeline_gpu_windows.csv)
- **Checkpoint recovery.** A 1.5B ZeRO-2 run saved at optimizer step 2 and resumed through step 5 with a maximum absolute per-step loss difference of 0. An intentionally corrupted input cursor was rejected. [Recovery result](evidence/validation/resume-fault-20261128T205428Z/resume-check.json) · [Cursor check](evidence/validation/resume-fault-20261128T205428Z/cursor-check.json)

## Qwen2.5-7B throughput

The paired measurements use eight GPUs, BF16, ZeRO-1, a global batch of 512 sequences, and a sequence length of 2,048. Each run times 100 optimizer steps after 20 warmup steps. Comparisons start from the same weights and use the same fixed token stream within each pair.

| Paired comparison | Global tokens/s | Estimated MFU | Throughput change |
| --- | ---: | ---: | ---: |
| Expanded keys and values with an explicit mask → native causal grouped-query attention (GQA) using Flash scaled dot-product attention (SDPA) | 38,657 → 48,567 | 47.20% → 59.30% | +25.64% |
| PyTorch cross-entropy → Liger logits cross-entropy with the same tuned attention and communication settings | 49,679 → 50,736 | 60.66% → 61.95% | +2.13% |

The final validation negative log-likelihood (NLL) changed by +0.000200 for the attention pair and +0.000382 for the cross-entropy pair. The fixed token pack repeats to provide 120 steps of input. The results describe short-run throughput and validation behavior on the measured system. [Attention comparison](evidence/optimization/gqa-long-20261130T174807Z/comparison.json) · [Cross-entropy comparison](evidence/optimization/tuned-ce-perf-20261201T030723Z/comparison.json)

A separate fixed-token experiment compared global batches of 32, 128, and 512. At the same learning rate, batch 512 processed more tokens per second, while batch 32 reached the validation NLL target of 1.90 sooner. Batch 128 ended with the lowest independent test NLL of the completed configurations. [Batch and quality results](evidence/validation/batch-quality-matrix-20261130T174807Z/comparison.json)

## Measurement

```text
global tokens/s = global batch × sequence length / mean(slowest rank step time)
estimated MFU  = 6 × trainable parameters × global tokens/s / aggregate dense BF16 peak FLOP/s
```

Model FLOPs utilization (MFU) uses the `6N` training estimate and a per-GPU dense BF16 peak of 467.80416 TFLOP/s. The denominator uses 188 streaming multiprocessors, a 2.430 GHz maximum clock, and 1,024 dense BF16 Tensor Core FLOPs per multiprocessor per cycle. The numerator approximates forward and backward model FLOPs and omits explicit sequence-length-dependent attention terms, optimizer updates, and recomputation. [GPU peak calibration](evidence/optimization/bf16-gemm-20261129T024205Z/peak-calibration.json) · [MFU background](https://arxiv.org/abs/2204.02311)

The measured host had two four-GPU NUMA groups connected over PCIe. Report throughput and MFU together when comparing GPU counts. Collective payload bytes are measured at the API boundary. PCIe endpoint traffic is measured separately.

## Reproduce

The repository contains training and analysis scripts, pinned model and data manifests, and selected benchmark artifacts such as per-step timing CSV files and validation summaries. The setup builds token packs locally from their upstream sources. [Setup and commands](SETUP.md) · [Source manifest](config/sources.json)
