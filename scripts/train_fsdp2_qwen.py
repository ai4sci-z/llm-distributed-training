#!/usr/bin/env python3
"""Train Qwen2.5 with BF16 FSDP2 and one gradient reduction per update."""

import argparse
import csv
import math
import os
from datetime import timedelta
from pathlib import Path
from statistics import mean, median
from time import perf_counter

import torch
import torch.distributed as dist
from torch.distributed.device_mesh import init_device_mesh
from torch.distributed.fsdp import FSDPModule, MixedPrecisionPolicy, fully_shard
from torch.distributed.tensor import DTensor, Shard

from train_deepspeed_tuned import MODELS, evaluate, read_batch, write_json


PEAK = 467.80416
PARAMETERS = 7_615_616_512
GLOBAL_BATCH = 512
MICRO_BATCH = 2
LENGTH = 2048
LEARNING_RATE = 1e-5
WEIGHT_DECAY = 0.01
MAX_NORM = 1.0


def shard_model(model, blocks, mesh, dtype=torch.bfloat16):
    policy = MixedPrecisionPolicy(param_dtype=dtype, reduce_dtype=dtype)
    for module in (*blocks, model):
        fully_shard(module, mesh=mesh, mp_policy=policy, reshard_after_forward=False)


def make_optimizer(model, lr=LEARNING_RATE):
    return torch.optim.AdamW(
        model.parameters(), lr=lr, betas=(0.9, 0.999), eps=1e-8,
        weight_decay=WEIGHT_DECAY, foreach=False, fused=False,
    )


def accumulation_boundary(model, last):
    model.set_requires_gradient_sync(last, recurse=True)
    model.set_reshard_after_backward(last, recurse=True)
    model.set_is_last_backward(last)


def clip_sharded_gradients(optimizer, mesh, max_norm=MAX_NORM):
    """Clip the global L2 norm with one FP32 scalar SUM across the shard mesh."""
    gradients = []
    for group in optimizer.param_groups:
        for param in group["params"]:
            gradient = param.grad
            if not isinstance(gradient, DTensor) or gradient.dtype != torch.float32:
                raise RuntimeError("Expected a completed FP32 gradient shard for every trainable parameter")
            gradients.append(gradient.to_local())
    local_norms = torch.stack(torch._foreach_norm(gradients, 2))
    squared_norm = local_norms.square().sum()
    dist.all_reduce(squared_norm, op=dist.ReduceOp.SUM, group=mesh.get_group())
    norm = squared_norm.sqrt()
    if not torch.isfinite(norm).item():
        raise RuntimeError("Non-finite global gradient norm")
    scale = (max_norm / (norm + 1e-6)).clamp(max=1.0)
    with torch.no_grad():
        torch._foreach_mul_(gradients, scale)
    return norm


def verify_shards(model, optimizer, mesh, check_states=False):
    named = tuple(model.named_parameters())
    model_parameters = {id(param) for _, param in named}
    optimizer_parameters = {id(param) for group in optimizer.param_groups for param in group["params"]}
    if model_parameters != optimizer_parameters:
        raise RuntimeError("Optimizer parameters differ from the active FSDP2 shards")
    for name, param in named:
        if (
            not isinstance(param, DTensor) or param.device_mesh != mesh
            or param.placements != (Shard(0),) or param.dtype != torch.float32
        ):
            raise RuntimeError(f"{name}: expected an FP32 parameter shard on the data-parallel mesh")
        if check_states:
            for key in ("exp_avg", "exp_avg_sq"):
                state = optimizer.state[param][key]
                if (not isinstance(state, DTensor) or state.dtype != torch.float32
                        or state.device_mesh != mesh or state.placements != param.placements):
                    raise RuntimeError(f"{name}: expected sharded FP32 AdamW state {key}")


def reshard_model(model):
    for module in reversed(tuple(model.modules())):
        if isinstance(module, FSDPModule):
            module.reshard()


def validate(model, tokens, np, rank, world, device):
    # Keep gathered weights for this evaluation. Restore every shard before
    # returning to the training loop since no backward will reshard them.
    try:
        return evaluate(model, tokens, LENGTH, torch, dist, np, rank, world, device)
    finally:
        reshard_model(model)


def train(args, rank, world, device):
    import numpy as np
    from transformers import AutoModelForCausalLM, __version__ as transformers_version

    torch.manual_seed(args.seed)
    steps = args.warmup_steps + args.measured_steps
    accumulation = GLOBAL_BATCH // (world * MICRO_BATCH)
    tokens = np.load(args.data, mmap_mode="r", allow_pickle=False)
    validation_tokens = np.load(args.validation_data, mmap_mode="r", allow_pickle=False)
    needed = steps * GLOBAL_BATCH * LENGTH + 1
    if any(data.ndim != 1 or data.dtype != np.dtype("<u4") for data in (tokens, validation_tokens)):
        raise ValueError("Expected flat uint32 train and validation token packs")
    if tokens.size < needed:
        raise ValueError(f"Expected at least {needed:,} consecutive token IDs")

    # DeepSpeed creates FP32 master shards from its BF16-loaded values.
    # Load those values directly into FP32 storage before FSDP2 shards them.
    model = AutoModelForCausalLM.from_pretrained(
        MODELS / "Qwen2.5-7B", local_files_only=True, trust_remote_code=False,
        dtype=torch.float32, attn_implementation="sdpa",
    )
    if model.config.tie_word_embeddings or len(model.model.layers) != 28:
        raise ValueError("Expected untied embeddings and 28 Qwen2.5-7B decoder layers")
    model.config.use_cache = False
    parameter_count = sum(param.numel() for param in model.parameters() if param.requires_grad)
    if parameter_count != PARAMETERS:
        raise ValueError(f"Unexpected trainable parameter count: {parameter_count:,}")
    mesh = init_device_mesh("cuda", (world,))
    shard_model(model, model.model.layers, mesh)
    optimizer = make_optimizer(model)
    verify_shards(model, optimizer, mesh)
    config = {
        "arguments": {key: str(value) if isinstance(value, Path) else value for key, value in vars(args).items()},
        "model": "Qwen2.5-7B", "world_size": world, "accumulation_steps": accumulation,
        "global_batch": GLOBAL_BATCH, "micro_batch": MICRO_BATCH, "sequence_length": LENGTH,
        "native_causal_gqa": True, "param_dtype": "bfloat16", "reduce_dtype": "bfloat16",
        "optimizer_parameter_dtype": "float32", "optimizer": "AdamW",
        "learning_rate": LEARNING_RATE, "weight_decay": WEIGHT_DECAY, "gradient_clip": MAX_NORM,
        "optimizer_betas": [0.9, 0.999], "optimizer_eps": 1e-8, "optimizer_foreach": False,
        "optimizer_fused": False, "optimizer_initial_values": "BF16 checkpoint promoted to FP32",
        "reshard_after_forward": False, "reshard_after_backward": "final_microstep",
        "gradient_sync": "final_microstep", "compile": False,
        "devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
    }
    if rank == 0:
        write_json(args.run_dir / "config.json", config)

    model.train()
    validation = {"initial": validate(model, validation_tokens, np, rank, world, device)}
    verify_shards(model, optimizer, mesh)
    if rank == 0:
        write_json(args.run_dir / "validation.json", validation)
        print(f"Initial validation NLL: {validation['initial']['nll']:.8f}", flush=True)
    if args.liger_logits_ce:
        from liger_logits_ce import liger_logits_cross_entropy

        loss_fn = liger_logits_cross_entropy
    else:
        def loss_fn(logits, targets):
            return torch.nn.functional.cross_entropy(logits.flatten(0, 1).float(), targets)

    timed = []
    losses = torch.empty(steps, device=device, dtype=torch.float32)
    for step in range(steps):
        if step == args.warmup_steps:
            dist.barrier(device_ids=[device.index])
            torch.cuda.synchronize(device)
            torch.cuda.reset_peak_memory_stats(device)
        start = perf_counter()
        optimizer.zero_grad(set_to_none=True)
        loss_total = torch.zeros((), device=device)
        for micro in range(accumulation):
            last = micro + 1 == accumulation
            if micro == 0 or last:
                accumulation_boundary(model, last)
            offset = step * GLOBAL_BATCH + (micro * world + rank) * MICRO_BATCH
            inputs, labels = read_batch(tokens, offset, MICRO_BATCH, LENGTH, torch, np, device)
            logits = model(input_ids=inputs, use_cache=False, attention_mask={"full_attention": None}).logits
            if logits.dtype != torch.bfloat16:
                raise RuntimeError(f"Expected BF16 logits, saw {logits.dtype}")
            loss = loss_fn(logits, labels.flatten())
            del logits
            loss_total.add_(loss.detach())
            (loss / accumulation).backward()
        clip_sharded_gradients(optimizer, mesh)
        optimizer.step()
        if step == 0:
            verify_shards(model, optimizer, mesh, check_states=True)
        losses[step].copy_(loss_total / accumulation)
        torch.cuda.synchronize(device)
        elapsed = perf_counter() - start
        if step >= args.warmup_steps:
            timed.append(elapsed)
        if rank == 0 and (step == 0 or step + 1 in (args.warmup_steps, steps) or (step + 1) % 10 == 0):
            print(f"step {step + 1}/{steps} local_loss={losses[step].item():.6f} seconds={elapsed:.4f}", flush=True)

    peak_bytes = torch.tensor(
        (torch.cuda.max_memory_allocated(device), torch.cuda.max_memory_reserved(device)),
        dtype=torch.int64, device=device,
    )
    durations = torch.tensor(timed, dtype=torch.float64, device=device)
    dist.all_reduce(peak_bytes, op=dist.ReduceOp.MAX)
    dist.all_reduce(durations, op=dist.ReduceOp.MAX)
    dist.all_reduce(losses, op=dist.ReduceOp.SUM)
    loss_values = (losses / world).tolist()
    if not all(map(math.isfinite, loss_values)):
        raise RuntimeError("Training produced a non-finite loss")
    validation["final"] = validate(model, validation_tokens, np, rank, world, device)
    if rank == 0:
        write_json(args.run_dir / "validation.json", validation)
        seconds = durations.tolist()
        token_count = GLOBAL_BATCH * LENGTH
        throughput = token_count / mean(seconds)
        with (args.run_dir / "steps.csv").open("w", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(("optimizer_step", "step_seconds_rank_max", "loss_rank_mean"))
            writer.writerows(zip(range(args.warmup_steps + 1, steps + 1), seconds, loss_values[args.warmup_steps:], strict=True))
        write_json(args.run_dir / "summary.json", {
            "model": "Qwen2.5-7B", "framework": "pytorch-fsdp2", "world_size": world,
            "dp": world, "tp": 1, "pp": 1, "zero_stage": None, "micro_batch": MICRO_BATCH,
            "global_batch": GLOBAL_BATCH, "sequence_length": LENGTH, "accumulation_steps": accumulation,
            "warmup_steps": args.warmup_steps, "measured_steps": args.measured_steps,
            "mean_step_seconds": mean(seconds), "median_step_seconds": median(seconds),
            "throughput_tokens_s": throughput, "peak_allocated_bytes": peak_bytes[0].item(),
            "peak_reserved_bytes": peak_bytes[1].item(),
            "mfu_estimate": 6 * parameter_count * throughput / (world * PEAK * 1e12),
            "parameters": parameter_count, "tokens_per_step": token_count,
            "dense_bf16_tflops_per_gpu": PEAK, "activation_checkpointing": False,
            "overlap_comm": None, "profile_steps": 0,
            "initial_loss": loss_values[0], "final_loss": loss_values[-1],
            "versions": {"torch": torch.__version__, "cuda": torch.version.cuda, "transformers": transformers_version},
        })
        print(f"Completed {steps} updates, {throughput:,.0f} token/s, validation NLL {validation['final']['nll']:.8f}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--validation-data", type=Path, required=True)
    parser.add_argument("--warmup-steps", type=int, default=5)
    parser.add_argument("--measured-steps", type=int, default=10)
    parser.add_argument("--seed", type=int, default=20261129)
    parser.add_argument("--liger-logits-ce", action="store_true")
    args = parser.parse_args()
    if min(args.warmup_steps, args.measured_steps) < 1 or args.data.resolve() == args.validation_data.resolve():
        parser.error("Expected positive step counts and different training and validation packs")
    rank, local_rank, world = (int(os.environ[key]) for key in ("RANK", "LOCAL_RANK", "WORLD_SIZE"))
    if world != 8 or torch.cuda.device_count() != 8:
        raise RuntimeError("This experiment requires eight visible CUDA devices and eight ranks")
    device = torch.device("cuda", local_rank)
    torch.cuda.set_device(device)
    dist.init_process_group("nccl", timeout=timedelta(minutes=5), device_id=device)
    try:
        if rank == 0:
            args.run_dir.mkdir(exist_ok=False)
        dist.barrier(device_ids=[local_rank])
        train(args, rank, world, device)
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
