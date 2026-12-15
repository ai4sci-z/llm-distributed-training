"""Train Qwen2 with linear cross-entropy that bounds vocabulary-logit storage."""

import torch
from torch import nn
from torch.nn import functional as F
from transformers import Qwen2ForCausalLM


class Qwen2WithChunkedLinearCE(Qwen2ForCausalLM):
    def configure_linear_ce(self, chunk_size):
        self.linear_ce_options = None
        if chunk_size is None:
            from liger_kernel.transformers.fused_linear_cross_entropy import LigerFusedLinearCrossEntropyLoss

            self.liger_linear_ce = LigerFusedLinearCrossEntropyLoss(accum_dtype=torch.float32)
        else:
            self.linear_ce_options = nn.LinearCrossEntropyOptions(
                batch_chunk_size=chunk_size,
                chunking_method=None,
            )

    def linear_ce(self, hidden, targets):
        if self.linear_ce_options is None:
            return self.liger_linear_ce(self.lm_head.weight, hidden, targets, self.lm_head.bias)
        return F.linear_cross_entropy(
            hidden,
            self.lm_head.weight,
            targets,
            linear_bias=self.lm_head.bias,
            options=self.linear_ce_options,
        ).float()

    def forward(self, *args, next_token_targets=None, **kwargs):
        if next_token_targets is None:
            return super().forward(*args, **kwargs)

        hidden = self.model(*args, **kwargs).last_hidden_state
        # The token pack already shifts each target by one, including the last token.
        return self.linear_ce(hidden.flatten(0, 1), next_token_targets.flatten())
