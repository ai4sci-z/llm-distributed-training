"""Apply Liger's CUDA cross-entropy to disposable BF16 logits."""

import torch
import triton
from liger_kernel.ops.cross_entropy import liger_cross_entropy_kernel
from torch.autograd.function import once_differentiable


class LigerLogitsCrossEntropy(torch.autograd.Function):
    @staticmethod
    def forward(ctx, logits, targets):
        if logits.ndim not in (2, 3) or logits.dtype != torch.bfloat16 or not logits.is_cuda or not logits.is_contiguous():
            raise ValueError("Expected contiguous CUDA BF16 logits")
        vocabulary = logits.size(-1)
        rows = logits.numel() // vocabulary
        if targets.shape != (rows,) or targets.dtype != torch.long or not targets.is_contiguous():
            raise ValueError("Expected one contiguous int64 target per token")
        if targets.device != logits.device:
            raise ValueError("Targets and logits must be on the same CUDA device")
        losses = torch.zeros(rows, dtype=torch.float32, device=logits.device)
        ctx.mark_dirty(logits)
        liger_cross_entropy_kernel[(rows,)](
            X_ptr=logits,
            X_stride=vocabulary,
            Y_ptr=targets,
            Y_stride=1,
            weight_ptr=None,
            loss_ptr=losses,
            z_loss_ptr=None,
            loss_stride=1,
            token_accuracy_ptr=None,
            token_accuracy_stride=0,
            predicted_tokens_ptr=None,
            predicted_tokens_stride=0,
            n_cols=vocabulary,
            n_non_ignore=rows,
            sum_non_ignore_weight=rows,
            weight_sum=0.0,
            ignore_index=-100,
            lse_square_scale=0.0,
            label_smoothing=0.0,
            reduction="mean",
            softcap=None,
            RETURN_Z_LOSS=False,
            RETURN_TOKEN_ACCURACY=False,
            RETURN_PREDICTED_TOKENS=False,
            BLOCK_SIZE=min(32768, triton.next_power_of_2(vocabulary)),
            HAS_WEIGHT=False,
            HAS_SOFTCAPPING=False,
            HAS_GRADIENTS=True,
            num_warps=8,
        )
        # Liger overwrites logits with the BF16 derivative. The caller owns
        # the projection output exclusively and discards it after the loss.
        ctx.mark_non_differentiable(logits)
        ctx.set_materialize_grads(False)
        ctx.save_for_backward(logits)
        return losses.sum(), logits

    @staticmethod
    @once_differentiable
    def backward(ctx, loss_gradient, _logits_gradient):
        (logits_gradient,) = ctx.saved_tensors
        return logits_gradient.mul_(loss_gradient), None


def liger_logits_cross_entropy(logits, targets):
    """Consume logits and return a mean loss for validated, unmasked targets."""
    loss, _ = LigerLogitsCrossEntropy.apply(logits, targets)
    return loss
