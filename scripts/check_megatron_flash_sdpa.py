#!/usr/bin/env python3
"""Check the Flash SDPA adapter against Megatron local attention on CPU."""

from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import patch

import torch
from torch.nn import functional as F

from megatron.core.transformer.dot_product_attention import DotProductAttention
from megatron.core.transformer.enums import AttnMaskType
from megatron.core.transformer.transformer_config import TransformerConfig

from train_megatron_flash_sdpa import CausalFlashSDPA, flash_layer_spec


def check(batch, dtype):
    seq, heads, groups, head_dim = 19, 14, 2, 128
    config = TransformerConfig(
        num_layers=2,
        hidden_size=3584,
        num_attention_heads=28,
        num_query_groups=4,
        tensor_model_parallel_size=2,
        layernorm_epsilon=1e-6,
        attention_dropout=0.0,
        masked_softmax_fusion=False,
        attention_softmax_in_fp32=True,
        bf16=dtype == torch.bfloat16,
        params_dtype=dtype,
        use_cpu_initialization=True,
    )
    fake_tp = SimpleNamespace(size=lambda: 2)
    kwargs = {
        "config": config,
        "layer_number": 1,
        "attention_type": "self",
        "attn_mask_type": AttnMaskType.causal,
        "pg_collection": SimpleNamespace(tp=fake_tp),
    }
    reference = DotProductAttention(**kwargs)
    adapted = CausalFlashSDPA(**kwargs)

    # Match the separate, non-contiguous tensors produced by a grouped QKV projection.
    packed = torch.randn(seq, batch, groups, (heads // groups + 2) * head_dim, dtype=dtype)
    q, k, v = packed.split(((heads // groups) * head_dim, head_dim, head_dim), dim=-1)
    original = (q.reshape(seq, batch, heads, head_dim), k, v)
    inputs = tuple(tensor.detach().requires_grad_() for tensor in original)
    adapted_inputs = tuple(tensor.detach().requires_grad_() for tensor in original)
    weight = torch.randn(heads * head_dim, 19) / (heads * head_dim) ** 0.5
    labels = torch.randint(19, (seq * batch,))
    mask = torch.ones(seq, seq, dtype=torch.bool).triu(1)[None, None]

    def loss(output):
        logits = output.float().flatten(0, 1) @ weight
        return F.cross_entropy(logits, labels)

    memory_buffer = SimpleNamespace(get_tensor=lambda shape, dtype, name: torch.empty(shape, dtype=dtype, device="cpu"))
    rng_tracker = SimpleNamespace(fork=nullcontext)
    with (
        patch("megatron.core.parallel_state.get_global_memory_buffer", return_value=memory_buffer),
        patch("megatron.core.tensor_parallel.get_cuda_rng_tracker", return_value=rng_tracker),
    ):
        expected = reference(*inputs, mask)
    actual = adapted(*adapted_inputs, None, attn_mask_type=AttnMaskType.causal)
    assert actual.shape == (seq, batch, heads * head_dim) and actual.is_contiguous()
    expected_loss, actual_loss = loss(expected), loss(actual)
    expected_grads = torch.autograd.grad(expected_loss, inputs)
    actual_grads = torch.autograd.grad(actual_loss, adapted_inputs)

    if dtype == torch.bfloat16:
        output_tol = {"rtol": 2e-2, "atol": 1.6e-2}
        loss_tol = {"rtol": 2e-3, "atol": 1e-4}
        grad_tol = {"rtol": 4e-2, "atol": 2e-5}
    else:
        output_tol = {"rtol": 1e-4, "atol": 1e-5}
        loss_tol = {"rtol": 1e-6, "atol": 1e-6}
        grad_tol = {"rtol": 1e-4, "atol": 1e-8}
    torch.testing.assert_close(actual, expected, **output_tol)
    torch.testing.assert_close(actual_loss, expected_loss, **loss_tol)
    for actual_grad, expected_grad in zip(actual_grads, expected_grads, strict=True):
        torch.testing.assert_close(actual_grad, expected_grad, **grad_tol)
    grad_max = [
        float((actual_grad.float() - expected_grad.float()).abs().max())
        for actual_grad, expected_grad in zip(actual_grads, expected_grads, strict=True)
    ]
    print(
        f"microbatch={batch} dtype={dtype} output_max_abs={(actual.float() - expected.float()).abs().max():.7g} "
        f"loss_abs={(actual_loss - expected_loss).abs():.7g} grad_max_abs={grad_max}"
    )

    try:
        adapted(*adapted_inputs, mask)
    except ValueError as error:
        assert "implicit causal" in str(error)
    else:
        raise AssertionError("Expected explicit mask rejection")


def main():
    torch.manual_seed(20261129)
    assert flash_layer_spec(normalization="RMSNorm").submodules.self_attention.submodules.core_attention is CausalFlashSDPA
    for batch in (2, 4, 8):
        for dtype in (torch.float32, torch.bfloat16):
            check(batch, dtype)


if __name__ == "__main__":
    main()
