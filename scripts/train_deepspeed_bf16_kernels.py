#!/usr/bin/env python3
"""Keep the tuned trainer while selecting one optional BF16 kernel change."""

import argparse
import sys

import train_deepspeed_tuned as trainer


def main():
    parser = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    parser.add_argument("--blas-backend", choices=("default", "cublaslt"), default="default")
    parser.add_argument("--attention-backend", choices=("default", "cudnn"), default="default")
    parser.add_argument("--fused-adamw", action="store_true")
    options, remaining = parser.parse_known_args()
    sys.argv[1:] = remaining
    parse = trainer.parse_args
    config = trainer.ds_config
    train = trainer.train

    def parse_args():
        args = parse()
        if args.model != "7B" or args.zero_stage != 1 or not args.native_causal_gqa:
            parser.error("the kernel comparison requires Qwen2.5-7B, ZeRO-1 and native causal GQA")
        args.blas_backend = options.blas_backend
        args.attention_backend = options.attention_backend
        args.fused_adamw = options.fused_adamw
        return args

    def ds_config(args, accumulation):
        result = config(args, accumulation)
        if args.fused_adamw:
            optimizer = result["optimizer"]["params"]
            optimizer["fused"] = True
        return result

    def train_with_kernels(args, torch, dist, np, rank, world, device, accumulation):
        if args.blas_backend == "cublaslt":
            torch.backends.cuda.preferred_blas_library("cublaslt")
        backend = torch.backends.cuda.preferred_blas_library().name.lower()
        expected = "cublas" if args.blas_backend == "default" else "cublaslt"
        if backend != expected:
            raise RuntimeError(f"Expected BLAS backend {args.blas_backend}, got {backend}")
        if rank == 0:
            print(f"Preferred BLAS backend: {backend}, PyTorch fused AdamW: {args.fused_adamw}, "
                  f"attention backend: {args.attention_backend}", flush=True)
        if args.attention_backend == "default":
            return train(args, torch, dist, np, rank, world, device, accumulation)

        from torch.nn.attention import SDPBackend, sdpa_kernel
        from transformers.models.qwen2.modeling_qwen2 import ALL_ATTENTION_FUNCTIONS

        original = ALL_ATTENTION_FUNCTIONS["sdpa"]

        def cudnn_training_attention(module, query, key, value, attention_mask, **kwargs):
            if not module.training:
                return original(module, query, key, value, attention_mask, **kwargs)
            if attention_mask is not None or kwargs.get("sliding_window") is not None:
                raise ValueError("cuDNN comparison requires unpadded full causal attention")
            with sdpa_kernel(SDPBackend.CUDNN_ATTENTION):
                return original(module, query, key, value, attention_mask, **kwargs)

        ALL_ATTENTION_FUNCTIONS["sdpa"] = cudnn_training_attention
        try:
            return train(args, torch, dist, np, rank, world, device, accumulation)
        finally:
            del ALL_ATTENTION_FUNCTIONS["sdpa"]

    trainer.parse_args = parse_args
    trainer.ds_config = ds_config
    trainer.train = train_with_kernels
    trainer.main()


if __name__ == "__main__":
    main()
