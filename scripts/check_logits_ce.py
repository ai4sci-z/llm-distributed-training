#!/usr/bin/env python3
"""Compare Liger logits CE against FP32 CE on the 7B projection shape."""

import json

import torch
from torch import nn
from torch.nn import functional as F

from liger_logits_ce import liger_logits_cross_entropy


def compare(microbatch):
    sequence_length, hidden_size, vocabulary = 2048, 3584, 152064
    hidden = torch.randn(microbatch, sequence_length, hidden_size, device="cuda", dtype=torch.bfloat16)
    hidden.requires_grad_()
    head = nn.Linear(hidden_size, vocabulary, bias=False, device="cuda", dtype=torch.bfloat16)
    targets = torch.randint(vocabulary, (microbatch * sequence_length,), device="cuda")
    parameters = (hidden, head.weight)

    reference = F.cross_entropy(head(hidden).flatten(0, 1).float(), targets)
    reference_gradients = torch.autograd.grad(reference / 32, parameters)
    candidate = liger_logits_cross_entropy(head(hidden), targets)
    candidate_gradients = torch.autograd.grad(candidate / 32, parameters)
    del hidden, head, parameters

    differences = {
        "input_grad_relative_l2": relative_l2(reference_gradients[0], candidate_gradients[0]),
        "weight_grad_relative_l2": relative_l2(reference_gradients[1], candidate_gradients[1]),
    }
    result = {
        "logits_shape": [microbatch, sequence_length, vocabulary],
        "reference_loss": reference.item(),
        "candidate_loss": candidate.item(),
        "loss_abs_difference": (candidate - reference).abs().item(),
        **differences,
    }
    if not result["loss_abs_difference"] < 0.0005:
        raise AssertionError(result)
    if any(not value < 0.02 for value in differences.values()):
        raise AssertionError(result)
    return result


def relative_l2(reference, actual):
    reference = reference.float()
    actual = actual.float()
    return ((reference - actual).norm() / reference.norm()).item()


if __name__ == "__main__":
    torch.manual_seed(20261129)
    results = {"torch": torch.__version__, "runs": [compare(microbatch) for microbatch in (2, 4)]}
    print(json.dumps(results, indent=2, allow_nan=False))
