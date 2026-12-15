#!/usr/bin/env python3
"""Benchmark native Megatron Core TP and PP on local Qwen2.5 weights."""

import argparse
from contextlib import ExitStack, nullcontext
import csv
from datetime import timedelta
from functools import partial
import json
import math
import os
from pathlib import Path
from statistics import mean, median
from time import perf_counter

import numpy as np
from safetensors import safe_open
import torch
import torch.distributed as dist
from torch import nn

from megatron.core import __version__ as mcore_version, parallel_state as ps
from megatron.core.distributed import DistributedDataParallel as DDP
from megatron.core.distributed import DistributedDataParallelConfig, finalize_model_grads
from megatron.core.models.gpt import GPTModel
from megatron.core.models.gpt.gpt_layer_specs import get_gpt_layer_local_spec
from megatron.core.optimizer import OptimizerConfig, get_megatron_optimizer
from megatron.core.pipeline_parallel import schedules
from megatron.core.pipeline_parallel.schedules import get_forward_backward_func
from megatron.core.tensor_parallel.random import model_parallel_cuda_manual_seed
from megatron.core.transformer.transformer_config import TransformerConfig

from communication_trace import CommunicationTrace


ROOT = Path(__file__).resolve().parents[1]


def arguments():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", choices=("1.5B", "7B"), required=True)
    p.add_argument("--tp", type=int, default=2)
    p.add_argument("--pp", type=int, default=1)
    p.add_argument("--run-dir", type=Path, required=True)
    p.add_argument("--global-batch", type=int, default=32)
    p.add_argument("--micro-batch", type=int, default=1)
    p.add_argument("--sequence-length", type=int, default=2048)
    p.add_argument("--warmup-steps", type=int, default=20)
    p.add_argument("--measured-steps", type=int, default=100)
    p.add_argument("--profile-steps", type=int, default=0)
    p.add_argument("--communication-trace", action="store_true", help="Record one measured step's process-group payload on all ranks")
    p.add_argument("--dense-bf16-tflops-per-gpu", type=float)
    p.add_argument("--overlap-comm", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--recompute-attention", action="store_true")
    args = p.parse_args()
    if min(args.tp, args.pp, args.global_batch, args.micro_batch, args.sequence_length,
           args.warmup_steps, args.measured_steps) < 1:
        p.error("parallel sizes, batch sizes, sequence length and steps must be positive")
    if not 0 <= args.profile_steps <= args.measured_steps:
        p.error("profile steps must fit inside measured steps")
    if args.communication_trace and (args.profile_steps or args.measured_steps != 1):
        p.error("communication tracing requires a separate run with one measured step")
    return args


class HfWeights:
    def __init__(self, directory, stack):
        index = directory / "model.safetensors.index.json"
        if index.is_file():
            self.mapping = json.loads(index.read_text())["weight_map"]
        else:
            with safe_open(directory / "model.safetensors", framework="pt") as source:
                self.mapping = dict.fromkeys(source.keys(), "model.safetensors")
        self.sources = {
            filename: stack.enter_context(safe_open(directory / filename, framework="pt"))
            for filename in set(self.mapping.values())
        }

    def __getitem__(self, name):
        return self.sources[self.mapping[name]].get_tensor(name)


@torch.no_grad()
def load_weights(model, directory, hf):
    tp = ps.get_tensor_model_parallel_world_size()
    rank = ps.get_tensor_model_parallel_rank()
    offset = ps.get_pipeline_model_parallel_rank() * (hf["num_hidden_layers"] // ps.get_pipeline_model_parallel_world_size())
    params = dict(model.named_parameters())

    def put(name, value):
        dst = params.pop(name)
        if dst.shape != value.shape:
            raise ValueError(f"{name}: expected {dst.shape}, got {value.shape}")
        dst.copy_(value)

    def shard(tensor, dim=0):
        return tensor.chunk(tp, dim=dim)[rank].contiguous()

    with ExitStack() as stack:
        source = HfWeights(directory, stack)
        if model.pre_process:
            put("embedding.word_embeddings.weight", shard(source["model.embed_tokens.weight"]))
        if model.post_process:
            put("decoder.final_layernorm.weight", source["model.norm.weight"])
            if "output_layer.weight" in params:
                key = "model.embed_tokens.weight" if hf["tie_word_embeddings"] else "lm_head.weight"
                put("output_layer.weight", shard(source[key]))

        groups = hf["num_key_value_heads"]
        heads_per_group = hf["num_attention_heads"] // groups
        for i in range(len(model.decoder.layers)):
            src = f"model.layers.{i + offset}"
            dst = f"decoder.layers.{i}"
            put(dst + ".input_layernorm.weight", source[src + ".input_layernorm.weight"])
            put(dst + ".pre_mlp_layernorm.weight", source[src + ".post_attention_layernorm.weight"])
            for field in ("weight", "bias"):
                q, k, v = (source[f"{src}.self_attn.{name}_proj.{field}"] for name in "qkv")
                tail = list(q.shape[1:])
                head_dim = q.shape[0] // hf["num_attention_heads"]
                q = q.reshape(groups, heads_per_group * head_dim, *tail)
                k = k.reshape(groups, head_dim, *tail)
                v = v.reshape(groups, head_dim, *tail)
                # Megatron stores Q, K and V together for each query group.
                qkv = torch.cat((q, k, v), dim=1).flatten(0, 1)
                put(f"{dst}.self_attention.linear_qkv.{field}", shard(qkv))
            put(dst + ".self_attention.linear_proj.weight", shard(source[src + ".self_attn.o_proj.weight"], 1))
            gate = shard(source[src + ".mlp.gate_proj.weight"])
            up = shard(source[src + ".mlp.up_proj.weight"])
            put(dst + ".mlp.linear_fc1.weight", torch.cat((gate, up)))
            put(dst + ".mlp.linear_fc2.weight", shard(source[src + ".mlp.down_proj.weight"], 1))
        if params:
            raise ValueError(f"Unmapped Megatron parameters: {sorted(params)}")

        seen = set()
        num_params = 0
        for filename, handle in source.sources.items():
            for key in handle.keys():
                if key not in seen and source.mapping.get(key) == filename:
                    seen.add(key)
                    num_params += math.prod(handle.get_slice(key).get_shape())
    return num_params


def create_model(args, directory, hf):
    config = TransformerConfig(
        num_layers=hf["num_hidden_layers"], hidden_size=hf["hidden_size"],
        ffn_hidden_size=hf["intermediate_size"], num_attention_heads=hf["num_attention_heads"],
        num_query_groups=hf["num_key_value_heads"], normalization="RMSNorm",
        layernorm_epsilon=hf["rms_norm_eps"], hidden_dropout=0.0, attention_dropout=0.0,
        gated_linear_unit=True, activation_func=torch.nn.functional.silu,
        add_bias_linear=False, add_qkv_bias=True, masked_softmax_fusion=False,
        attention_softmax_in_fp32=True, persist_layer_norm=False, apply_rope_fusion=False,
        bf16=True, params_dtype=torch.bfloat16, pipeline_dtype=torch.bfloat16,
        tensor_model_parallel_size=args.tp, pipeline_model_parallel_size=args.pp,
        recompute_granularity="selective" if args.recompute_attention else None,
        deallocate_pipeline_outputs=args.pp > 1,
    )
    model = GPTModel(
        config, get_gpt_layer_local_spec(normalization="RMSNorm"),
        vocab_size=hf["vocab_size"], max_sequence_length=args.sequence_length,
        pre_process=ps.is_pipeline_first_stage(), post_process=ps.is_pipeline_last_stage(),
        position_embedding_type="rope", rotary_base=hf["rope_theta"],
        share_embeddings_and_output_weights=hf["tie_word_embeddings"],
    ).cuda().bfloat16()
    num_params = load_weights(model, directory, hf)
    model.train()
    return config, model, num_params


def batches(tokens, step, args, dp, device):
    local_dp = ps.get_data_parallel_rank()
    for micro in range(args.global_batch // (dp * args.micro_batch)):
        start = step * args.global_batch + (micro * dp + local_dp) * args.micro_batch
        a = start * args.sequence_length
        b = (start + args.micro_batch) * args.sequence_length
        shape = (args.micro_batch, args.sequence_length)
        x = torch.from_numpy(np.asarray(tokens[a:b], dtype=np.int64).reshape(shape)).to(device)
        y = torch.from_numpy(np.asarray(tokens[a + 1:b + 1], dtype=np.int64).reshape(shape)).to(device)
        yield x, y


def loss_fn(output):
    loss = output.float().mean()
    return loss, loss.detach().clone()


def forward_step(position_ids, mask, iterator, model):
    x, y = next(iterator)
    return model(x, position_ids, mask, labels=y), loss_fn


def write_json(path, payload):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def run(args, rank, world, device):
    model_name = f"Qwen2.5-{args.model}"
    directory = ROOT / "assets" / "models" / model_name
    hf = json.loads((directory / "config.json").read_text())
    if hf["num_key_value_heads"] % args.tp or hf["num_hidden_layers"] % args.pp:
        raise ValueError("TP must divide KV heads and PP must divide the layer count")
    dp = world // (args.tp * args.pp)
    if args.global_batch % (dp * args.micro_batch):
        raise ValueError("Global batch must divide evenly across data ranks and microbatches")
    n_steps = args.warmup_steps + args.measured_steps
    tokens = np.load(ROOT / "data" / "wikitext103-qwen25-2048.npy", mmap_mode="r", allow_pickle=False)
    if n_steps * args.global_batch * args.sequence_length >= tokens.size:
        raise ValueError("Input does not cover the requested run")

    torch.manual_seed(20261129)
    model_parallel_cuda_manual_seed(20261129)
    config, model, num_params = create_model(args, directory, hf)
    network = DDP(config, DistributedDataParallelConfig(
        grad_reduce_in_fp32=True, overlap_grad_reduce=args.overlap_comm,
    ), model)
    config.no_sync_func = network.no_sync if args.overlap_comm else None
    config.finalize_model_grads_func = finalize_model_grads
    optimizer = get_megatron_optimizer(OptimizerConfig(
        optimizer="adam", lr=1e-5, weight_decay=0.01, bf16=True,
        params_dtype=torch.bfloat16, clip_grad=1.0,
    ), [network])

    n_micro = args.global_batch // (dp * args.micro_batch)
    positions = torch.arange(args.sequence_length, device=device).expand(args.micro_batch, -1)
    mask = torch.ones((args.sequence_length, args.sequence_length), device=device, dtype=torch.bool).triu(1)
    forward = partial(forward_step, positions, mask[None, None])
    schedule = get_forward_backward_func()
    loss_by_step = torch.zeros(n_steps, dtype=torch.float32, device=device)
    times = []
    collect_loss = ps.is_pipeline_last_stage() and ps.get_tensor_model_parallel_rank() == 0
    if rank == 0:
        write_json(args.run_dir / "config.json", {
            **{k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
            "model": model_name, "world_size": world, "dp": dp, "devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
            "attention_backend": "megatron-local", "rank_order": "tp-cp-ep-dp-pp",
        })
    communication = None
    if args.communication_trace:
        communication = CommunicationTrace(torch, args.run_dir, rank, {
            "dp": ps.get_data_parallel_rank(), "tp": ps.get_tensor_model_parallel_rank(),
            "pp": ps.get_pipeline_model_parallel_rank(),
        })
    for step in range(n_steps):
        if step == args.warmup_steps:
            dist.barrier(device_ids=[device.index])
            torch.cuda.synchronize(device)
            torch.cuda.reset_peak_memory_stats(device)
            if args.profile_steps:
                torch.cuda.profiler.start()
            if communication is not None:
                communication.instrument_schedule(schedules)
                communication.start()
        if args.profile_steps and step == args.warmup_steps + args.profile_steps:
            torch.cuda.profiler.stop()
        start = perf_counter()
        scope = torch.cuda.nvtx.range("optimizer_step") if args.profile_steps else nullcontext()
        with scope:
            optimizer.zero_grad()
            network.zero_grad_buffer()
            losses = schedule(
                forward_step_func=forward, data_iterator=batches(tokens, step, args, dp, device),
                model=network, num_microbatches=n_micro, seq_length=args.sequence_length,
                micro_batch_size=args.micro_batch,
            )
            updated, _, _ = optimizer.step()
            if not updated:
                raise RuntimeError(f"Optimizer skipped update {step + 1}")
            if collect_loss:
                loss_by_step[step] = torch.stack(losses).mean()
        torch.cuda.synchronize(device)
        elapsed = perf_counter() - start
        if step >= args.warmup_steps:
            times.append(elapsed)
        if rank == 0 and (step == 0 or (step + 1) % 10 == 0 or step + 1 == n_steps):
            print(f"step {step + 1}/{n_steps} seconds={elapsed:.4f}", flush=True)
    if args.profile_steps == args.measured_steps:
        torch.cuda.profiler.stop()
    if communication is not None:
        communication.stop()

    peaks = torch.tensor([torch.cuda.max_memory_allocated(), torch.cuda.max_memory_reserved()], device=device)
    elapsed_by_step = torch.tensor(times, dtype=torch.float64, device=device)
    dist.all_reduce(peaks, op=dist.ReduceOp.MAX)
    dist.all_reduce(elapsed_by_step, op=dist.ReduceOp.MAX)
    dist.all_reduce(loss_by_step)
    losses = (loss_by_step / dp).tolist()
    if not all(math.isfinite(loss) for loss in losses):
        raise RuntimeError("Non-finite loss")
    if rank == 0:
        times = elapsed_by_step.tolist()
        token_count = args.global_batch * args.sequence_length
        throughput = token_count / mean(times)
        peak = args.dense_bf16_tflops_per_gpu
        mfu = 6 * num_params * throughput / (world * peak * 1e12) if peak else None
        with (args.run_dir / "steps.csv").open("w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["optimizer_step", "step_seconds_rank_max", "loss_rank_mean"])
            writer.writerows(zip(range(args.warmup_steps + 1, n_steps + 1), times, losses[args.warmup_steps:]))
        write_json(args.run_dir / "summary.json", {
            "model": model_name, "framework": "megatron-core", "world_size": world,
            "dp": dp, "tp": args.tp, "pp": args.pp, "zero_stage": None,
            "micro_batch": args.micro_batch, "global_batch": args.global_batch,
            "sequence_length": args.sequence_length, "warmup_steps": args.warmup_steps,
            "measured_steps": args.measured_steps, "accumulation_steps": n_micro,
            "mean_step_seconds": mean(times), "median_step_seconds": median(times),
            "throughput_tokens_s": throughput, "peak_allocated_bytes": peaks[0].item(),
            "peak_reserved_bytes": peaks[1].item(), "mfu_estimate": mfu,
            "parameters": num_params, "tokens_per_step": token_count,
            "initial_loss": losses[0], "final_loss": losses[-1],
            "dense_bf16_tflops_per_gpu": peak, "overlap_comm": args.overlap_comm,
            "activation_checkpointing": args.recompute_attention, "profile_steps": args.profile_steps,
            "versions": {"torch": torch.__version__, "cuda": torch.version.cuda, "megatron_core": mcore_version},
        })
        print(f"Completed {n_steps} updates, {throughput:,.0f} tokens/s, initial loss {losses[0]:.6f}", flush=True)


def main():
    args = arguments()
    rank, local_rank, world = (int(os.environ[key]) for key in ("RANK", "LOCAL_RANK", "WORLD_SIZE"))
    if world % (args.tp * args.pp):
        raise ValueError("GPU count must be a multiple of TP × PP")
    device = torch.device("cuda", local_rank)
    torch.cuda.set_device(device)
    dist.init_process_group("nccl", device_id=device, timeout=timedelta(minutes=5))
    try:
        if rank == 0:
            args.run_dir.mkdir(parents=True, exist_ok=False)
        dist.barrier(device_ids=[local_rank])
        ps.initialize_model_parallel(args.tp, args.pp, distributed_timeout_minutes=5)
        run(args, rank, world, device)
    finally:
        ps.destroy_model_parallel()
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
