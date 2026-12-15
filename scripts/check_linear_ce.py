#!/usr/bin/env python3
"""Compare loss and first-order gradients against explicit logits and FP32 CE."""

import argparse
import json

import torch
import torch.nn.functional as F
from transformers import Qwen2Config

from qwen_chunked_linear_ce import Qwen2WithChunkedLinearCE


def measure_difference(reference, result):
    reference = reference.float().flatten()
    result = result.float().flatten()
    return {
        "max_abs_difference": (result - reference).abs().max().item(),
        "relative_l2_difference": ((result - reference).norm() / reference.norm()).item(),
    }


def compare_head(device, rows, hidden_size, vocab, backend, chunk_size):
    config = Qwen2Config(hidden_size=hidden_size, vocab_size=vocab, num_hidden_layers=0,
                         num_attention_heads=4, num_key_value_heads=2)
    model = Qwen2WithChunkedLinearCE(config).to(device=device, dtype=torch.bfloat16)
    model.configure_linear_ce(chunk_size if backend == "pytorch" else None)
    hidden = torch.randn(rows, hidden_size, device=device, dtype=torch.bfloat16, requires_grad=True)
    targets = torch.randint(vocab, (rows,), device=device)

    reference = F.cross_entropy(model.lm_head(hidden).float(), targets)
    params = (hidden, model.lm_head.weight)
    gradients = torch.autograd.grad(reference * 0.125, params)
    actual = model.linear_ce(hidden, targets)
    actual_gradients = torch.autograd.grad(actual * 0.125, params)
    del model, hidden, targets, params

    result = {
        "backend": backend,
        "shape": [rows, hidden_size, vocab],
        "loss_fp32_reference": reference.item(),
        "loss_candidate": actual.item(),
        "loss_relative_difference": ((actual - reference).abs() / reference.abs()).item(),
        "activation_grad": measure_difference(gradients[0], actual_gradients[0]),
        "head_weight_grad": measure_difference(gradients[1], actual_gradients[1]),
    }
    assert result["loss_relative_difference"] < 0.01, result
    assert result["activation_grad"]["relative_l2_difference"] < 0.025, result
    assert result["head_weight_grad"]["relative_l2_difference"] < 0.025, result
    return result


def compare_model(device, backend, chunk_size):
    config = Qwen2Config(hidden_size=64, intermediate_size=128, vocab_size=1024, num_hidden_layers=2,
                         num_attention_heads=4, num_key_value_heads=2, tie_word_embeddings=False)
    config._attn_implementation = "sdpa"
    model = Qwen2WithChunkedLinearCE(config).to(device=device, dtype=torch.bfloat16)
    model.configure_linear_ce(chunk_size if backend == "pytorch" else None)
    stream = torch.randint(config.vocab_size, (257,), device=device)
    input_ids = stream[:-1].reshape(2, 128).contiguous()
    labels = stream[1:].reshape(2, 128).contiguous()
    logits = model(input_ids=input_ids, use_cache=False).logits
    reference = F.cross_entropy(logits.flatten(0, 1).float(), labels.flatten())
    params = (model.model.embed_tokens.weight, model.model.layers[0].mlp.down_proj.weight, model.lm_head.weight)
    gradients = torch.autograd.grad(reference * 0.125, params)
    actual = model(input_ids=input_ids, use_cache=False, next_token_targets=labels)
    actual_gradients = torch.autograd.grad(actual * 0.125, params)

    result = {
        "backend": backend,
        "loss_fp32_reference": reference.item(),
        "loss_candidate": actual.item(),
        "loss_relative_difference": ((actual - reference).abs() / reference.abs()).item(),
        "gradients": {name: measure_difference(before, after) for name, before, after in zip(
            ("token_embedding", "first_layer_mlp", "head_weight"), gradients, actual_gradients, strict=True,
        )},
    }
    assert result["loss_relative_difference"] < 0.01, result
    assert all(value["relative_l2_difference"] < 0.045 for value in result["gradients"].values()), result
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("cpu", "cuda"), required=True)
    parser.add_argument("--backend", choices=("pytorch", "liger"), required=True)
    parser.add_argument("--chunk-size", type=int, default=128)
    parser.add_argument("--full-head", action="store_true", help="Test the 7B run's actual projection dimensions")
    args = parser.parse_args()
    torch.manual_seed(20261129)
    torch.set_num_threads(2)
    model = compare_model(args.device, args.backend, min(args.chunk_size, 64))
    shape = (4096, 3584, 152064) if args.full_head else (256, 64, 4096)
    head = compare_head(args.device, *shape, args.backend, args.chunk_size)
    print(json.dumps({"torch": torch.__version__, "device": args.device, "head": head, "model": model}, indent=2))


if __name__ == "__main__":
    main()
