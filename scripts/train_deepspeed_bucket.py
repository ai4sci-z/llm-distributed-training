#!/usr/bin/env python3
"""Use the existing Qwen trainer with a configurable ZeRO-1 reduce bucket."""

import argparse
import sys

import train_deepspeed_attention as trainer


def main():
    parser = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    parser.add_argument("--reduce-bucket-size", type=int, default=25_000_000)
    bucket, remaining = parser.parse_known_args()
    if bucket.reduce_bucket_size < 1:
        parser.error("--reduce-bucket-size must be positive")
    sys.argv[1:] = remaining
    parse_training_args = trainer.parse_args
    training_config = trainer.ds_config

    def parse_args():
        args = parse_training_args()
        if args.zero_stage != 1:
            parser.error("this experiment requires --zero-stage 1")
        args.reduce_bucket_size = bucket.reduce_bucket_size
        return args

    def ds_config(args, accumulation):
        config = training_config(args, accumulation)
        config["zero_optimization"]["reduce_bucket_size"] = args.reduce_bucket_size
        return config

    trainer.parse_args = parse_args
    trainer.ds_config = ds_config
    trainer.main()


if __name__ == "__main__":
    main()
