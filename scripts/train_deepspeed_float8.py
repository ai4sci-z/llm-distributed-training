#!/usr/bin/env python3
"""Screen Float8 linear training while keeping ZeRO-1 states and evaluation in BF16."""

import argparse
import sys

import train_deepspeed_attention as trainer


def install_float8(model, recipe, scope, *, emulate=False):
    import torch
    import torch.nn.functional as F
    from torchao.float8 import Float8LinearConfig, convert_to_float8_training
    from torchao.float8.float8_linear import Float8Linear

    class Float8TrainingLinear(Float8Linear):
        def forward(self, inputs):
            if self.training:
                return super().forward(inputs)
            return F.linear(inputs, self.weight, self.bias)

    config = Float8LinearConfig.from_recipe_name(recipe)
    if emulate:
        from dataclasses import replace

        config = replace(config, emulate=True)

    def select(module, name):
        return (
            isinstance(module, torch.nn.Linear)
            and name.startswith("model.layers.")
            and (scope == "decoder" or ".mlp." in name)
            and module.in_features % 16 == 0
            and module.out_features % 16 == 0
        )

    original_parameters = {name: id(weight) for name, weight in model.named_parameters()}
    convert_to_float8_training(model, module_filter_fn=select, config=config)
    expected = len(model.model.layers) * (3 if scope == "mlp" else 7)
    converted = []
    for name, layer in model.named_modules():
        if type(layer) is Float8Linear:
            layer.__class__ = Float8TrainingLinear
            layer.train(model.training)
            converted.append(name)
    if len(converted) != expected:
        raise RuntimeError(f"Converted {len(converted)} linear layers, expected {expected}")
    if {name: id(weight) for name, weight in model.named_parameters()} != original_parameters:
        raise RuntimeError("Float8 conversion replaced a model parameter")
    return converted


def main():
    parser = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    parser.add_argument("--float8", choices=("off", "tensorwise", "rowwise"), default="off")
    parser.add_argument("--float8-scope", choices=("mlp", "decoder"), default="decoder")
    parser.add_argument("--reduce-bucket-size", type=int, default=25_000_000)
    options, remaining = parser.parse_known_args()
    if options.reduce_bucket_size < 1:
        parser.error("--reduce-bucket-size must be positive")
    sys.argv[1:] = remaining
    parse_training_args = trainer.parse_args
    training_config = trainer.ds_config
    run_training = trainer.train

    def parse_args():
        args = parse_training_args()
        if args.zero_stage != 1 or args.save_checkpoint or args.resume_checkpoint:
            parser.error("this experiment requires a fresh ZeRO-1 run")
        for key, value in vars(options).items():
            setattr(args, key, value)
        return args

    def ds_config(args, accumulation):
        config = training_config(args, accumulation)
        config["zero_optimization"]["reduce_bucket_size"] = args.reduce_bucket_size
        return config

    def train(args, torch, dist, np, rank, world, device, accumulation):
        if args.float8 == "off":
            return run_training(args, torch, dist, np, rank, world, device, accumulation)
        import deepspeed

        initialize = deepspeed.initialize

        def initialize_float8(**kwargs):
            converted = install_float8(kwargs["model"], args.float8, args.float8_scope)
            if rank == 0:
                print(f"Float8 {args.float8}: converted {len(converted)} linear layers", flush=True)
                trainer.write_json(args.run_dir / "float8-layers.json", {
                    "recipe": args.float8, "scope": args.float8_scope, "layers": converted,
                })
            return initialize(**kwargs)

        deepspeed.initialize = initialize_float8
        try:
            return run_training(args, torch, dist, np, rank, world, device, accumulation)
        finally:
            deepspeed.initialize = initialize

    trainer.parse_args = parse_args
    trainer.ds_config = ds_config
    trainer.train = train
    trainer.main()


if __name__ == "__main__":
    main()
