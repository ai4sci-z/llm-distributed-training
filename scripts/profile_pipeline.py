#!/usr/bin/env python3
"""Run the standard Megatron workload with NVTX schedule and P2P ranges."""

from functools import wraps

import torch

import train_megatron
from megatron.core import parallel_state as ps
from megatron.core.pipeline_parallel import schedules
from megatron.core.pipeline_parallel.p2p_communication import P2PCommunicator


def annotate(function, operation):
    @wraps(function)
    def traced(*args, **kwargs):
        name = (
            f"project3/{operation}/dp{ps.get_data_parallel_rank()}"
            f"/tp{ps.get_tensor_model_parallel_rank()}/pp{ps.get_pipeline_model_parallel_rank()}"
        )
        with torch.cuda.nvtx.range(name):
            return function(*args, **kwargs)

    return traced


if __name__ == "__main__":
    for name in ("forward_step", "backward_step"):
        setattr(schedules, name, annotate(getattr(schedules, name), name))
    for name in (
        "recv_forward",
        "recv_backward",
        "send_forward",
        "send_backward",
        "send_forward_recv_backward",
        "send_backward_recv_forward",
    ):
        setattr(P2PCommunicator, name, annotate(getattr(P2PCommunicator, name), name))
    train_megatron.main()
