#!/usr/bin/env python3
"""Run full-parameter causal LM training with DDP or DeepSpeed ZeRO."""

import argparse
import csv
import hashlib
import json
import math
import os
import random
from contextlib import nullcontext
from datetime import timedelta
from pathlib import Path
from statistics import mean, median
from time import perf_counter

from communication_trace import CommunicationTrace


ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "wikitext103-qwen25-2048.npy"
MODELS = ROOT / "assets" / "models"


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=("1.5B", "7B"), required=True)
    parser.add_argument("--model-dir", type=Path, help="Use a local checkpoint in place of the default Qwen2.5 model")
    parser.add_argument("--zero-stage", type=int, choices=(0, 1, 2, 3), required=True)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--data", type=Path, default=DATA)
    parser.add_argument("--validation-data", type=Path, help="Evaluate held-out token NLL before and after training")
    parser.add_argument("--test-data", type=Path, help="Evaluate an independent test pack after timing ends")
    parser.add_argument("--validation-interval-tokens", type=int, help="Also evaluate at this many training tokens per interval")
    parser.add_argument("--warmup-steps", type=int, default=20)
    parser.add_argument("--measured-steps", type=int, default=100)
    parser.add_argument("--global-batch", type=int, default=32)
    parser.add_argument("--sequence-length", type=int, default=2048)
    parser.add_argument("--micro-batch", type=int, default=1)
    parser.add_argument("--seed", type=int, default=20261129)
    parser.add_argument("--learning-rate", type=float, default=1e-5)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--gradient-clip", type=float, default=1.0)
    parser.add_argument("--overlap-comm", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--activation-checkpointing", action="store_true")
    parser.add_argument("--native-causal-gqa", action="store_true")
    parser.add_argument("--liger-logits-ce", action="store_true")
    parser.add_argument("--reduce-bucket-size", type=int, default=25_000_000)
    parser.add_argument("--dense-bf16-tflops-per-gpu", type=float)
    parser.add_argument("--save-checkpoint", action="store_true")
    parser.add_argument("--resume-checkpoint", type=Path, help="Restore a checkpoint directory produced by --save-checkpoint")
    parser.add_argument("--profile-steps", type=int, default=0, help="Activate CUDA profiling during this many measured steps")
    parser.add_argument("--torch-profile", action="store_true", help="Save a separate torch.profiler trace on rank 0")
    parser.add_argument("--communication-trace", action="store_true", help="Record one measured step's process-group payload on all ranks")
    parser.add_argument("--allocator-fraction", type=float)
    parser.add_argument("--fault-lr-step", type=int, help="Inject one abnormal learning-rate update")
    parser.add_argument("--fault-lr", type=float, default=0.1)
    args = parser.parse_args()
    if min(args.measured_steps, args.global_batch, args.sequence_length, args.micro_batch) < 1:
        parser.error("steps, batch sizes, and sequence length must be positive")
    if args.warmup_steps < 1:
        parser.error("use at least one warmup step for optimizer state allocation")
    if not 0 <= args.profile_steps <= args.measured_steps:
        parser.error("profile steps must fit within measured steps")
    if args.torch_profile and (args.profile_steps or args.measured_steps > 5):
        parser.error("torch.profiler requires a separate run with at most five measured steps")
    if args.communication_trace and (args.profile_steps or args.torch_profile or args.measured_steps != 1):
        parser.error("communication tracing requires a separate run with one measured step")
    if args.allocator_fraction is not None and not 0 < args.allocator_fraction <= 1:
        parser.error("allocator fraction must be in (0, 1]")
    if args.fault_lr_step is not None and (
        not 1 <= args.fault_lr_step < args.warmup_steps + args.measured_steps
        or not math.isfinite(args.fault_lr) or args.fault_lr <= args.learning_rate
        or args.save_checkpoint or args.resume_checkpoint
    ):
        parser.error("LR injection requires a following step, a higher finite LR, and a fresh run")
    if args.learning_rate <= 0 or args.weight_decay < 0 or args.gradient_clip <= 0:
        parser.error("learning rate and gradient clip must be positive, and decay nonnegative")
    if args.dense_bf16_tflops_per_gpu is not None and args.dense_bf16_tflops_per_gpu <= 0:
        parser.error("dense BF16 peak must be positive")
    input_packs = [path.resolve() for path in (args.data, args.validation_data, args.test_data) if path is not None]
    if len(set(input_packs)) != len(input_packs):
        parser.error("Training, validation, and test input must be separate")
    if args.validation_interval_tokens is not None:
        tokens_per_step = args.global_batch * args.sequence_length
        if args.validation_data is None or args.validation_interval_tokens <= 0 or args.validation_interval_tokens % tokens_per_step:
            parser.error("Periodic validation requires validation data and a positive interval in whole optimizer steps")
    if args.reduce_bucket_size <= 0:
        parser.error("reduce bucket size must be positive")
    if args.liger_logits_ce and args.zero_stage != 1:
        parser.error("this Liger cross-entropy experiment requires ZeRO-1")
    if args.native_causal_gqa and args.model_dir is not None:
        parser.error("native causal GQA is configured for the standard Qwen2.5 checkpoint")
    if args.save_checkpoint or args.resume_checkpoint:
        parser.error("use the standard trainer for checkpoint experiments")
    return args


def ds_config(args, accumulation):
    zero = {
        "stage": args.zero_stage,
        "overlap_comm": args.overlap_comm,
        "contiguous_gradients": True,
        "reduce_bucket_size": args.reduce_bucket_size,
        "allgather_bucket_size": 25_000_000,
    }
    if args.zero_stage == 3:
        zero["stage3_prefetch_bucket_size"] = 23_000_000
    return {
        "train_batch_size": args.global_batch,
        "train_micro_batch_size_per_gpu": args.micro_batch,
        "gradient_accumulation_steps": accumulation,
        "gradient_clipping": args.gradient_clip,
        "bf16": {"enabled": True},
        "optimizer": {
            "type": "AdamW",
            "params": {
                "lr": args.learning_rate,
                "betas": [0.9, 0.999],
                "eps": 1e-8,
                "weight_decay": args.weight_decay,
                "torch_adam": True,
                "foreach": False,
            },
        },
        "zero_optimization": zero,
        "steps_per_print": 10000,
    }


def write_json(path, data):
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def checkpoint_workload(args, world):
    with args.data.open("rb") as stream:
        checksum = hashlib.file_digest(stream, "sha256").hexdigest()
    keys = (
        "model", "zero_stage", "global_batch", "sequence_length", "micro_batch",
        "seed", "learning_rate", "weight_decay", "gradient_clip", "overlap_comm",
        "activation_checkpointing",
    )
    workload = {**{key: getattr(args, key) for key in keys}, "world_size": world, "data_sha256": checksum}
    if args.model_dir is not None:
        workload["model_dir"] = str(args.model_dir.resolve())
    return workload


def sampled_state(model, optimizer, torch):
    """Sample model and AdamW tensors without gathering ZeRO partitions."""
    base_optimizer = optimizer
    while not isinstance(base_optimizer, torch.optim.Optimizer):
        base_optimizer = base_optimizer.optimizer
    states = [state for state in base_optimizer.state.values() if "exp_avg" in state]
    if not states:
        raise RuntimeError("No AdamW state was found after training")

    def sample(tensor):
        flat = tensor.detach().reshape(-1)
        if not flat.numel():
            return []
        indexes = sorted({0, flat.numel() // 4, flat.numel() // 2, flat.numel() - 1})
        return flat[indexes].float().cpu().tolist()

    parameters = list(model.named_parameters())
    selection = sorted({0, len(parameters) // 2, len(parameters) - 1})
    return {
        "model": {parameters[i][0]: sample(getattr(parameters[i][1], "ds_tensor", parameters[i][1])) for i in selection},
        "optimizer_state_count": len(states),
        "optimizer": [
            {key: sample(states[index][key]) for key in ("step", "exp_avg", "exp_avg_sq")}
            for index in sorted({0, len(states) // 2, len(states) - 1})
        ],
    }


def save_training_checkpoint(path, model, optimizer, engine, workload, step, rank, device, torch, dist, np):
    if rank == 0:
        path.mkdir(exist_ok=False)
    dist.barrier(device_ids=[device.index])
    cursor = {"step": step, "next_sequence": step * workload["global_batch"]}
    if engine is not None:
        if not engine.save_checkpoint(str(path), tag=f"step-{step}", client_state=cursor):
            raise RuntimeError(f"DeepSpeed failed to save {path}")
    elif rank == 0:
        torch.save({"model": model.state_dict(), "optimizer": optimizer.state_dict()}, path / "ddp.pt")

    local_state = {
        "torch_rng": torch.get_rng_state(),
        "cuda_rng": torch.cuda.get_rng_state(device),
        "python_rng": random.getstate(),
        "numpy_rng": np.random.get_state()[1].tolist(),
        "numpy_rng_settings": [np.random.get_state()[i] for i in (0, 2, 3, 4)],
        "fingerprint": sampled_state(model, optimizer, torch),
    }
    torch.save(local_state, path / f"rank-{rank}.pt")
    dist.barrier(device_ids=[device.index])
    if rank == 0:
        write_json(path / "resume.json", {"schema": 1, "workload": workload, **cursor})
    dist.barrier(device_ids=[device.index])


def restore_training_checkpoint(path, model, optimizer, engine, workload, rank, device, torch, np):
    metadata = json.loads((path / "resume.json").read_text())
    if metadata["schema"] != 1 or metadata["workload"] != workload:
        raise ValueError("Checkpoint workload differs from the requested training configuration")
    step = metadata["step"]
    if step < 1 or metadata["next_sequence"] != step * workload["global_batch"]:
        raise ValueError("Invalid checkpoint data cursor")
    if engine is not None:
        loaded_path, client = engine.load_checkpoint(str(path), tag=f"step-{step}", load_optimizer_states=True)
        if not loaded_path or not client or engine.global_steps != step:
            raise RuntimeError(f"DeepSpeed did not restore optimizer step {step}")
        if client.get("step") != step or client.get("next_sequence") != metadata["next_sequence"]:
            raise RuntimeError("DeepSpeed checkpoint cursor differs from resume metadata")
        # DeepSpeed restores global_steps but initializes micro_steps in the new engine.
        engine.micro_steps = step * engine.gradient_accumulation_steps()
    else:
        state = torch.load(path / "ddp.pt", map_location="cpu", weights_only=True)
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])

    local_state = torch.load(path / f"rank-{rank}.pt", map_location="cpu", weights_only=True)
    if sampled_state(model, optimizer, torch) != local_state["fingerprint"]:
        raise RuntimeError(f"Rank {rank} model or AdamW state differs from the saved checkpoint")
    torch.set_rng_state(local_state["torch_rng"])
    torch.cuda.set_rng_state(local_state["cuda_rng"], device)
    random.setstate(local_state["python_rng"])
    name, index, has_gauss, cached = local_state["numpy_rng_settings"]
    np.random.set_state((name, np.asarray(local_state["numpy_rng"], dtype=np.uint32), index, has_gauss, cached))
    return step


def read_batch(tokens, start, micro_batch, length, torch, np, device):
    begin = start * length
    end = (start + micro_batch) * length
    x = np.array(tokens[begin:end].reshape(micro_batch, length), dtype=np.int64)
    labels = np.array(tokens[begin + 1:end + 1].reshape(micro_batch, length), dtype=np.int64)
    return torch.from_numpy(x).to(device), torch.from_numpy(labels).to(device)


def evaluate(network, tokens, length, torch, dist, np, rank, world, device):
    """Reduce summed validation NLL and the exact number of evaluated targets."""
    sequence_count = (tokens.size - 1) // length
    if sequence_count < world or sequence_count % world:
        raise ValueError("Validation pack must contain a positive, equal number of sequences per rank")
    was_training = network.training
    network.eval()
    total_nll = torch.zeros((), device=device, dtype=torch.float64)
    try:
        with torch.no_grad():
            for sequence in range(rank, sequence_count, world):
                x, labels = read_batch(tokens, sequence, 1, length, torch, np, device)
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    logits = network(input_ids=x, use_cache=False).logits
                total_nll.add_(torch.nn.functional.cross_entropy(
                    logits.flatten(0, 1).float(), labels.flatten(), reduction="sum",
                ))
                del logits
    finally:
        network.train(was_training)
    dist.all_reduce(total_nll, op=dist.ReduceOp.SUM)
    target_count = sequence_count * length
    nll = total_nll.item() / target_count
    if not math.isfinite(nll):
        raise RuntimeError("Validation produced non-finite NLL")
    return {"tokens": target_count, "nll": nll, "perplexity": math.exp(nll)}


def train(args, torch, dist, np, rank, world, device, accumulation):
    from transformers import AutoModelForCausalLM, __version__ as transformers_version

    path = args.model_dir.resolve() if args.model_dir is not None else MODELS / f"Qwen2.5-{args.model}"
    model_name = path.name
    if not (path / "config.json").is_file():
        raise FileNotFoundError(f"Missing prepared model directory: {path}")
    tokens = np.load(args.data, mmap_mode="r", allow_pickle=False)
    steps = args.warmup_steps + args.measured_steps
    if tokens.ndim != 1 or tokens.dtype != np.dtype("<u4"):
        raise ValueError("Expected a flat uint32 array of token IDs")
    workload = checkpoint_workload(args, world) if args.save_checkpoint or args.resume_checkpoint else None

    torch.manual_seed(args.seed)
    engine = None
    ds_version = None
    config = None
    hf_deepspeed_config = None
    if args.zero_stage:
        import deepspeed

        ds_version = deepspeed.__version__
        config = ds_config(args, accumulation)
        if args.zero_stage == 3:
            deepspeed.init_distributed(dist_backend="nccl", auto_mpi_discovery=False)
            from transformers.integrations import HfDeepSpeedConfig

            # Transformers uses a weak reference during ZeRO-3 model construction.
            hf_deepspeed_config = HfDeepSpeedConfig(config)
            if not hf_deepspeed_config.is_zero3():
                raise ValueError("Transformers did not recognize the ZeRO-3 configuration")
    if args.zero_stage == 0 and args.model == "7B":
        available, _ = torch.cuda.mem_get_info(device)
        if available < 7_000_000_000 * 16:
            raise RuntimeError("7B DDP with FP32 AdamW states needs more than 112 GB free per GPU")

    model = AutoModelForCausalLM.from_pretrained(
        path,
        local_files_only=True,
        trust_remote_code=False,
        dtype=torch.bfloat16 if args.zero_stage else torch.float32,
        attn_implementation="sdpa",
    )
    model.config.use_cache = False
    if args.activation_checkpointing:
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    nparams = sum(getattr(p, "ds_numel", p.numel()) for p in model.parameters() if p.requires_grad)
    if args.zero_stage:
        engine, optimizer, _, _ = deepspeed.initialize(model=model, model_parameters=model.parameters(), config=config)
        network = engine
    else:
        model.to(device)
        network = torch.nn.parallel.DistributedDataParallel(model, device_ids=[device.index], gradient_as_bucket_view=True)
        optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate, weight_decay=args.weight_decay, foreach=False)
    network.train()
    first_step = 0
    if args.resume_checkpoint is not None:
        first_step = restore_training_checkpoint(args.resume_checkpoint, model, optimizer, engine, workload, rank, device, torch, np)
    last_step = first_step + steps
    needed = last_step * args.global_batch * args.sequence_length + 1
    if tokens.size < needed:
        raise ValueError(f"Expected at least {needed:,} token IDs in a flat uint32 array")
    if rank == 0:
        write_json(args.run_dir / "config.json", {
            "arguments": {key: str(value) if isinstance(value, Path) else value for key, value in vars(args).items()},
            "model": model_name,
            "world_size": world,
            "accumulation_steps": accumulation,
            "starting_optimizer_step": first_step,
            "deep_speed_config": config,
            "devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
        })
        print(f"Training {model_name}: {world} GPUs, ZeRO stage {args.zero_stage}, {accumulation} microsteps", flush=True)

    validation_tokens = None
    token_count = args.global_batch * args.sequence_length
    evaluation_interval = args.validation_interval_tokens
    if args.validation_data is not None:
        validation_tokens = np.load(args.validation_data, mmap_mode="r", allow_pickle=False)
        if validation_tokens.ndim != 1 or validation_tokens.dtype != np.dtype("<u4"):
            raise ValueError("Expected a flat uint32 validation array")
        validation = {
            "starting_optimizer_step": first_step,
            "starting_training_tokens": first_step * args.global_batch * args.sequence_length,
            "initial": evaluate(network, validation_tokens, args.sequence_length, torch, dist, np, rank, world, device),
        }
        if evaluation_interval is not None:
            validation["curve"] = [{
                "optimizer_step": first_step,
                "training_tokens": first_step * token_count,
                "training_seconds": 0.0,
                "wall_seconds": 0.0,
                **validation["initial"],
            }]
        if rank == 0:
            write_json(args.run_dir / "validation.json", validation)
            print(f"Initial validation NLL: {validation['initial']['nll']:.8f}", flush=True)

    attention = {"attention_mask": {"full_attention": None}} if args.native_causal_gqa else {}
    if args.liger_logits_ce:
        from liger_logits_ce import liger_logits_cross_entropy

    measured = []
    training_seconds = 0.0
    loss_buffer = torch.empty(steps, device=device, dtype=torch.float32)
    profiler = None
    if args.torch_profile and rank == 0:
        profiler = torch.profiler.profile(
            activities=[torch.profiler.ProfilerActivity.CPU, torch.profiler.ProfilerActivity.CUDA],
            record_shapes=True,
        )
    communication = CommunicationTrace(torch, args.run_dir, rank) if args.communication_trace else None
    if evaluation_interval is not None:
        dist.barrier(device_ids=[device.index])
        torch.cuda.synchronize(device)
        wall_start = perf_counter()
    for step in range(steps):
        if step == args.warmup_steps:
            dist.barrier(device_ids=[device.index])
            torch.cuda.synchronize(device)
            torch.cuda.reset_peak_memory_stats(device)
            if args.profile_steps:
                torch.cuda.profiler.start()
            if profiler is not None:
                profiler.start()
            if communication is not None:
                communication.start()
        enforce_profile_stop = args.profile_steps and step == args.warmup_steps + args.profile_steps
        if enforce_profile_stop:
            torch.cuda.profiler.stop()
        inject_lr = step + 1 == args.fault_lr_step
        if inject_lr:
            prior_rates = [group["lr"] for group in optimizer.param_groups]
            for group in optimizer.param_groups:
                group["lr"] = args.fault_lr
            if rank == 0:
                print(f"LR injection before optimizer step {step + 1}: {prior_rates} -> {args.fault_lr}", flush=True)
        start_time = perf_counter()
        loss_total = torch.zeros((), device=device, dtype=torch.float32)
        if engine is None:
            optimizer.zero_grad(set_to_none=True)
        for micro in range(accumulation):
            start = (first_step + step) * args.global_batch + (micro * world + rank) * args.micro_batch
            x, labels = read_batch(tokens, start, args.micro_batch, args.sequence_length, torch, np, device)
            last_micro = micro + 1 == accumulation
            sync_context = network.no_sync() if engine is None and not last_micro else nullcontext()
            with sync_context:
                with torch.autocast("cuda", dtype=torch.bfloat16, enabled=engine is None):
                    logits = network(input_ids=x, use_cache=False, **attention).logits
                    targets = labels.flatten()
                    if args.liger_logits_ce:
                        loss = liger_logits_cross_entropy(logits, targets)
                    else:
                        loss = torch.nn.functional.cross_entropy(logits.flatten(0, 1).float(), targets)
                del logits
                loss_total.add_(loss.detach())
                if engine is None:
                    (loss / accumulation).backward()
                else:
                    if engine.is_gradient_accumulation_boundary() != last_micro:
                        raise RuntimeError("DeepSpeed accumulation boundary did not match the experiment schedule")
                    engine.backward(loss)
                    engine.step()
        if engine is None:
            torch.nn.utils.clip_grad_norm_(model.parameters(), args.gradient_clip)
            optimizer.step()
        if inject_lr:
            for group, rate in zip(optimizer.param_groups, prior_rates, strict=True):
                group["lr"] = rate
        loss_buffer[step].copy_(loss_total / accumulation)
        torch.cuda.synchronize(device)
        duration = perf_counter() - start_time
        if step >= args.warmup_steps:
            measured.append(duration)
            if profiler is not None:
                profiler.step()
        if rank == 0 and (step == 0 or step + 1 == args.warmup_steps or (step + 1) % 10 == 0 or step + 1 == steps):
            print(f"step {step + 1}/{steps} local_loss={loss_buffer[step].item():.6f} seconds={duration:.4f}", flush=True)
        if evaluation_interval is not None:
            training_seconds += duration
            optimizer_step = first_step + step + 1
            training_tokens = optimizer_step * token_count
            if training_tokens % evaluation_interval == 0 or step + 1 == steps:
                scores = evaluate(network, validation_tokens, args.sequence_length, torch, dist, np, rank, world, device)
                timing = torch.tensor(
                    [training_seconds, perf_counter() - wall_start], dtype=torch.float64, device=device,
                )
                dist.all_reduce(timing, op=dist.ReduceOp.MAX)
                train_max, wall_max = timing.tolist()
                validation["curve"].append({
                    "optimizer_step": optimizer_step,
                    "training_tokens": training_tokens,
                    "training_seconds": train_max,
                    "wall_seconds": wall_max,
                    **scores,
                })
                if rank == 0:
                    write_json(args.run_dir / "validation.json", validation)
                    print(f"Validation at {training_tokens:,} training tokens: NLL={scores['nll']:.8f}, "
                          f"training={train_max:.2f}s, wall={wall_max:.2f}s", flush=True)
    if args.profile_steps == args.measured_steps:
        torch.cuda.profiler.stop()
    if profiler is not None:
        profiler.stop()
        profiler.export_chrome_trace(str(args.run_dir / "torch-profiler.json"))
    if communication is not None:
        communication.stop()

    peak = torch.tensor([torch.cuda.max_memory_allocated(device), torch.cuda.max_memory_reserved(device)], dtype=torch.int64, device=device)
    dist.all_reduce(peak, op=dist.ReduceOp.MAX)
    timestamps = torch.tensor(measured, dtype=torch.float64, device=device)
    dist.all_reduce(timestamps, op=dist.ReduceOp.MAX)
    dist.all_reduce(loss_buffer, op=dist.ReduceOp.SUM)
    losses = (loss_buffer / world).tolist()
    if not all(map(math.isfinite, losses)):
        raise RuntimeError("Training produced a non-finite loss")
    if engine is not None and engine.global_steps != last_step:
        raise RuntimeError(f"Expected optimizer step {last_step}, saw {engine.global_steps}")

    if validation_tokens is not None:
        if evaluation_interval is None:
            final = evaluate(network, validation_tokens, args.sequence_length, torch, dist, np, rank, world, device)
        else:
            final = {key: validation["curve"][-1][key] for key in ("tokens", "nll", "perplexity")}
        validation.update({
            "ending_optimizer_step": last_step,
            "ending_training_tokens": last_step * token_count,
            "final": final,
        })
        if rank == 0:
            write_json(args.run_dir / "validation.json", validation)
            print(f"Final validation NLL: {validation['final']['nll']:.8f}", flush=True)

    if args.test_data is not None:
        test_tokens = np.load(args.test_data, mmap_mode="r", allow_pickle=False)
        if test_tokens.ndim != 1 or test_tokens.dtype != np.dtype("<u4"):
            raise ValueError("Expected a flat uint32 test array")
        test = evaluate(network, test_tokens, args.sequence_length, torch, dist, np, rank, world, device)
        if rank == 0:
            write_json(args.run_dir / "test.json", {
                "ending_optimizer_step": last_step,
                "ending_training_tokens": last_step * token_count,
                **test,
            })
            print(f"Final test NLL: {test['nll']:.8f}", flush=True)

    if args.save_checkpoint:
        save_training_checkpoint(args.run_dir / "checkpoint", model, optimizer, engine, workload, last_step, rank, device, torch, dist, np)

    if rank == 0:
        times = timestamps.tolist()
        throughput = token_count / mean(times)
        mfu = None
        if args.dense_bf16_tflops_per_gpu is not None:
            mfu = 6 * nparams * throughput / (world * args.dense_bf16_tflops_per_gpu * 1e12)
        with (args.run_dir / "steps.csv").open("w", newline="") as output:
            writer = csv.writer(output)
            writer.writerow(("optimizer_step", "step_seconds_rank_max", "loss_rank_mean"))
            writer.writerows(zip(range(first_step + args.warmup_steps + 1, last_step + 1), times, losses[args.warmup_steps:]))
        summary = {
            "model": model_name,
            "framework": "deepspeed" if engine is not None else "ddp",
            "world_size": world,
            "dp": world,
            "tp": 1,
            "pp": 1,
            "zero_stage": args.zero_stage,
            "micro_batch": args.micro_batch,
            "global_batch": args.global_batch,
            "sequence_length": args.sequence_length,
            "accumulation_steps": accumulation,
            "warmup_steps": args.warmup_steps,
            "measured_steps": args.measured_steps,
            "starting_optimizer_step": first_step,
            "ending_optimizer_step": last_step,
            "resume_state_verified": args.resume_checkpoint is not None,
            "mean_step_seconds": mean(times),
            "median_step_seconds": median(times),
            "throughput_tokens_s": throughput,
            "peak_allocated_bytes": peak[0].item(),
            "peak_reserved_bytes": peak[1].item(),
            "mfu_estimate": mfu,
            "parameters": nparams,
            "tokens_per_step": token_count,
            "dense_bf16_tflops_per_gpu": args.dense_bf16_tflops_per_gpu,
            "mfu_formula": "6 * trainable parameters * tokens/s / aggregate dense BF16 peak FLOP/s",
            "timing_method": "per optimizer step wall duration, synchronized CUDA, maximum across ranks; throughput uses mean duration",
            "activation_checkpointing": args.activation_checkpointing,
            "overlap_comm": args.overlap_comm if engine is not None else None,
            "profile_steps": args.profile_steps,
            "torch_profile": args.torch_profile,
            "allocator_fraction": args.allocator_fraction,
            "fault_lr_step": args.fault_lr_step,
            "initial_loss": losses[0],
            "final_loss": losses[-1],
            "versions": {"torch": torch.__version__, "cuda": torch.version.cuda, "transformers": transformers_version, "deepspeed": ds_version},
        }
        write_json(args.run_dir / "summary.json", summary)
        print(f"Completed {steps} steps, measured {throughput:,.0f} tokens/s. Summary: {args.run_dir / 'summary.json'}", flush=True)


def main():
    args = parse_args()
    import numpy as np
    import torch
    import torch.distributed as dist

    rank = int(os.environ["RANK"])
    local_rank = int(os.environ["LOCAL_RANK"])
    world = int(os.environ["WORLD_SIZE"])
    if args.global_batch % (world * args.micro_batch):
        raise ValueError("Global batch must be divisible by world size times micro batch")
    accumulation = args.global_batch // (world * args.micro_batch)
    device = torch.device("cuda", local_rank)
    torch.cuda.set_device(device)
    if args.allocator_fraction is not None:
        torch.cuda.set_per_process_memory_fraction(args.allocator_fraction, device)
    dist.init_process_group("nccl", timeout=timedelta(minutes=10), device_id=device)
    try:
        if rank == 0:
            args.run_dir.mkdir(parents=True, exist_ok=False)
        dist.barrier(device_ids=[local_rank])
        train(args, torch, dist, np, rank, world, device, accumulation)
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
