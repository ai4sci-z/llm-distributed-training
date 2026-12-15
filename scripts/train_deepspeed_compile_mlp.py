#!/usr/bin/env python3
"""Compare eager and compiled SwiGLU in the tuned Qwen2.5 ZeRO-1 trainer."""

import argparse
import sys
from types import MethodType


def swiglu(gate, up):
    from torch.nn.functional import silu

    return silu(gate) * up


def compile_swiglu(torch):
    return torch.compile(
        swiglu, backend="inductor", fullgraph=True, dynamic=False,
        options={"triton.cudagraphs": False, "emulate_precision_casts": True},
    )


def patch_mlp(mlp, core):
    eager_forward = mlp.forward

    def forward(layer, hidden):
        if not layer.training:
            return eager_forward(hidden)
        return layer.down_proj(core(layer.gate_proj(hidden), layer.up_proj(hidden)))

    mlp.forward = MethodType(forward, mlp)


def install(model, core):
    import torch
    from transformers.models.qwen2.modeling_qwen2 import Qwen2MLP

    layers = model.model.layers
    if len(layers) != 28 or model.config.hidden_act != "silu":
        raise ValueError("Expected the 28-layer SiLU Qwen2.5-7B decoder")
    projections = ("gate_proj", "up_proj", "down_proj")
    for layer in layers:
        mlp = layer.mlp
        if type(mlp) is not Qwen2MLP or not all(
            type(getattr(mlp, name)) is torch.nn.Linear for name in projections
        ):
            raise TypeError("Unexpected Qwen2MLP or projection implementation")
    parameters = [(name, id(param)) for name, param in model.named_parameters()]
    for layer in layers:
        patch_mlp(layer.mlp, core)
    if parameters != [(name, id(param)) for name, param in model.named_parameters()]:
        raise RuntimeError("SwiGLU patch changed model parameters")
    return len(layers)


def main():
    import train_deepspeed_tuned as trainer

    parser = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    parser.add_argument("--swiglu-backend", choices=("eager", "inductor"), default="eager")
    options, remaining = parser.parse_known_args()
    sys.argv[1:] = remaining
    parse = trainer.parse_args
    train = trainer.train

    def parse_args():
        args = parse()
        if args.model != "7B" or args.zero_stage != 1 or not args.native_causal_gqa:
            parser.error("requires standard Qwen2.5-7B, ZeRO-1 and native causal GQA")
        if args.activation_checkpointing or not args.overlap_comm:
            parser.error("requires overlap and no activation checkpointing")
        args.swiglu_backend = options.swiglu_backend
        return args

    def train_with_swiglu(args, torch, dist, np, rank, world, device, accumulation):
        import deepspeed

        initialize = deepspeed.initialize

        def initialize_with_swiglu(**kwargs):
            result = initialize(**kwargs)
            core = compile_swiglu(torch) if args.swiglu_backend == "inductor" else swiglu
            count = install(result[0].module, core)
            if rank == 0:
                trainer.write_json(args.run_dir / "swiglu.json", {
                    "layers": count,
                    "backend": args.swiglu_backend,
                    "boundary": "silu(gate) * up",
                    "fullgraph": args.swiglu_backend == "inductor",
                    "cuda_graphs": False,
                    "validation": "unmodified eager Qwen2MLP",
                })
            return result

        deepspeed.initialize = initialize_with_swiglu
        try:
            return train(args, torch, dist, np, rank, world, device, accumulation)
        finally:
            deepspeed.initialize = initialize

    trainer.parse_args = parse_args
    trainer.train = train_with_swiglu
    trainer.main()


if __name__ == "__main__":
    main()
