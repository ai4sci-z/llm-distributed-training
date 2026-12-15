#!/usr/bin/env python3
"""Run the Megatron benchmark with PyTorch Flash SDPA for causal GQA."""

import math

import torch
from torch.nn import functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel

from megatron.core.models.gpt.gpt_layer_specs import get_gpt_layer_local_spec
from megatron.core.transformer.enums import AttnMaskType
from megatron.core.transformer.module import MegatronModule

import train_megatron as trainer


class CausalFlashSDPA(MegatronModule):
    """Run dense, unpadded causal self-attention within each TP shard."""

    def __init__(
        self,
        config,
        layer_number,
        attn_mask_type,
        attention_type,
        attention_dropout=None,
        softmax_scale=None,
        cp_comm_type=None,
        pg_collection=None,
    ):
        super().__init__(config=config)
        dropout = config.attention_dropout if attention_dropout is None else attention_dropout
        if (
            attn_mask_type != AttnMaskType.causal
            or attention_type != "self"
            or dropout != 0
            or config.context_parallel_size != 1
            or config.window_size is not None
            or config.apply_query_key_layer_scaling
            or config.attn_logit_softcapping is not None
            or config.softmax_type != "vanilla"
            or config.qk_clip
        ):
            raise ValueError(f"Unsupported causal Flash SDPA configuration in layer {layer_number}")
        self.softmax_scale = (
            softmax_scale if softmax_scale is not None else 1.0 / math.sqrt(config.kv_channels)
        )

    def forward(
        self,
        query,
        key,
        value,
        attention_mask,
        attn_mask_type=None,
        attention_bias=None,
        packed_seq_params=None,
    ):
        if (
            attention_mask is not None
            or attn_mask_type not in (None, AttnMaskType.causal)
            or attention_bias is not None
            or packed_seq_params is not None
        ):
            raise ValueError("Flash SDPA expects implicit causal attention without padding or bias")
        if (
            query.ndim != 4
            or key.ndim != 4
            or key.shape != value.shape
            or query.shape[:2] != key.shape[:2]
            or query.shape[-1] != key.shape[-1]
            or query.size(2) % key.size(2)
        ):
            raise ValueError("Expected [sequence, batch, heads, head_dim] with compatible Q/K/V")

        # [S,B,H,D] -> [B,H,S,D]. This permutation keeps the existing last-dimension stride.
        q, k, v = (tensor.permute(1, 2, 0, 3) for tensor in (query, key, value))
        # CUDA forces Flash so an unsupported configuration fails visibly. CPU is for parity tests.
        backend = SDPBackend.FLASH_ATTENTION if q.is_cuda else SDPBackend.MATH
        with sdpa_kernel(backend):
            out = F.scaled_dot_product_attention(
                q, k, v, is_causal=True, enable_gqa=True, dropout_p=0.0, scale=self.softmax_scale
            )
        # The downstream row-parallel projection expects [S,B,H*D].
        return out.permute(2, 0, 1, 3).contiguous().flatten(2)


def flash_layer_spec(*args, **kwargs):
    spec = get_gpt_layer_local_spec(*args, **kwargs)
    spec.submodules.self_attention.submodules.core_attention = CausalFlashSDPA
    return spec


def main():
    write_json = trainer.write_json
    forward_step = trainer.forward_step

    def write_flash_json(path, payload):
        if path.name in ("config.json", "summary.json"):
            payload = {
                **payload,
                "attention_backend": "pytorch-flash-sdpa",
                "attention_mask": "implicit-full-causal",
                "enable_gqa": True,
            }
        write_json(path, payload)

    def forward_flash_step(position_ids, mask, iterator, model):
        # The reused benchmark generates a strict upper triangle for every unpadded sequence.
        # F.scaled_dot_product_attention reproduces it through is_causal=True.
        return forward_step(position_ids, None, iterator, model)

    trainer.get_gpt_layer_local_spec = flash_layer_spec
    trainer.forward_step = forward_flash_step
    trainer.write_json = write_flash_json
    trainer.main()


if __name__ == "__main__":
    main()
