#!/usr/bin/env python3
"""Exercise FSDP2 gradient accumulation, clipping, and AdamW with two Gloo ranks."""

import copy
import json
from datetime import timedelta

import torch
import torch.distributed as dist
import torch.nn.functional as F
from torch import nn
from torch.distributed.device_mesh import init_device_mesh
from torch.distributed.tensor import DTensor

from train_fsdp2_qwen import (
    accumulation_boundary, clip_sharded_gradients, make_optimizer,
    reshard_model, shard_model, verify_shards,
)


def batches(step, rank):
    rng = torch.Generator().manual_seed(521 + step * 10 + rank)
    for _ in range(3):
        yield torch.randn(4, 8, generator=rng).bfloat16(), torch.randint(4, (4,), generator=rng)


def backward(model, step, rank, sharded=False):
    for micro, (inputs, targets) in enumerate(batches(step, rank)):
        last = micro == 2
        if sharded and (micro == 0 or last):
            accumulation_boundary(model, last)
        logits = model(inputs)
        assert logits.dtype == torch.bfloat16
        (F.cross_entropy(logits.float(), targets) / 3).backward()
        if sharded and not last:
            assert all(
                not isinstance(param, DTensor) and param.dtype == param.grad.dtype == torch.bfloat16
                for param in model.parameters()
            )


def reference_gradients(master, step):
    by_rank = []
    for rank in range(2):
        replica = copy.deepcopy(master).bfloat16()
        backward(replica, step, rank)
        by_rank.append([param.grad for param in replica.parameters()])
    return [(a + b).mul_(0.5).float() for a, b in zip(*by_rank, strict=True)]


def max_delta(actual, expected):
    torch.testing.assert_close(actual, expected, rtol=1e-5, atol=1e-7)
    return (actual - expected).abs().max().item()


def main():
    torch.set_num_threads(1)
    torch.manual_seed(31)
    dist.init_process_group("gloo", timeout=timedelta(seconds=60))
    try:
        assert dist.get_world_size() == 2
        mesh = init_device_mesh("cpu", (2,))
        rank = dist.get_rank()
        master = nn.Sequential(nn.Linear(8, 8), nn.SiLU(), nn.Linear(8, 4)).bfloat16().float()
        model = copy.deepcopy(master)
        shard_model(model, (model[0],), mesh)
        optimizer = make_optimizer(model, lr=1e-3)
        reference_optimizer = make_optimizer(master, lr=1e-3)
        verify_shards(model, optimizer, mesh)
        evidence = []
        for step in range(2):
            model.eval()
            eager_eval = copy.deepcopy(master).bfloat16().eval()
            with torch.no_grad():
                for inputs, _ in batches(step, rank):
                    torch.testing.assert_close(model(inputs), eager_eval(inputs), rtol=0, atol=0)
            reshard_model(model)
            verify_shards(model, optimizer, mesh)
            model.train()
            optimizer.zero_grad(set_to_none=True)
            backward(model, step, rank, sharded=True)
            verify_shards(model, optimizer, mesh)
            expected = reference_gradients(master, step)
            grad_delta = max(max_delta(param.grad.full_tensor(), grad)
                             for param, grad in zip(model.parameters(), expected, strict=True))
            for param, grad in zip(master.parameters(), expected, strict=True):
                param.grad = grad
            clip_bound = 0.015
            reference_norm = torch.nn.utils.clip_grad_norm_(master.parameters(), clip_bound)
            actual_norm = clip_sharded_gradients(optimizer, mesh, max_norm=clip_bound)
            assert actual_norm.item() > clip_bound
            max_delta(actual_norm, reference_norm)
            optimizer.step()
            reference_optimizer.step()
            verify_shards(model, optimizer, mesh, check_states=True)
            param_delta = max(max_delta(a.full_tensor(), b)
                              for a, b in zip(model.parameters(), master.parameters(), strict=True))
            moment_delta = max(
                max_delta(optimizer.state[a][key].full_tensor(), reference_optimizer.state[b][key])
                for a, b in zip(model.parameters(), master.parameters(), strict=True)
                for key in ("exp_avg", "exp_avg_sq")
            )
            evidence.append({"gradient_norm": actual_norm.item(), "gradient_max_abs_delta": grad_delta,
                             "parameter_max_abs_delta": param_delta, "moment_max_abs_delta": moment_delta})
        if rank == 0:
            print(json.dumps({"torch": torch.__version__, "backend": "gloo", "updates": evidence}, indent=2))
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
