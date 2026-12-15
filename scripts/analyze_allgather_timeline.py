#!/usr/bin/env python3
"""Measure AllGather overlap and dominant kernel families in a Nsight capture."""

import argparse
import json
import sqlite3
from collections import defaultdict
from pathlib import Path
from statistics import mean

from analyze_profiles import classify, intersection, merge


def kernel_category(name):
    lowered = name.lower()
    if classify(name) != "compute":
        return "NCCL"
    if "gemm" in lowered or "gemv" in lowered:
        return "GEMM/GEMV"
    if "pytorch_flash" in lowered or "scaled_dot_product" in lowered:
        return "Flash attention"
    if "softmax" in lowered:
        return "Non-Flash softmax kernels"
    if "silu" in lowered:
        return "SiLU"
    return "Other CUDA kernels"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path, help="directory containing trace.sqlite and timeline.json")
    args = parser.parse_args()
    timeline = json.loads((args.run / "timeline.json").read_text())
    steps = timeline["steps"]
    expected_devices = {row["gpu"] for row in timeline["per_device_capture_totals"]}
    trace = args.run / "trace.sqlite"
    gpu_intervals = defaultdict(lambda: {"allgather": [], "compute": []})
    names = {}
    elapsed_by_kernel = defaultdict(int)
    counts_by_kernel = defaultdict(int)
    with sqlite3.connect(trace.resolve().as_uri() + "?mode=ro", uri=True) as db:
        rows = db.execute(
            """SELECT k.deviceId, k.start, k.end, k.streamId, k.demangledName, s.value
               FROM CUPTI_ACTIVITY_KIND_KERNEL k JOIN StringIds s ON s.id=k.demangledName"""
        )
        for gpu, start, end, stream, kernel_id, name in rows:
            family = names.get(kernel_id)
            if family is None:
                family = names[kernel_id] = classify(name)
            if family == "allgather":
                gpu_intervals[gpu]["allgather"].append((start, end, stream))
            elif family == "compute":
                gpu_intervals[gpu]["compute"].append((start, end))
            elapsed_by_kernel[name] += end - start
            counts_by_kernel[name] += 1

    if set(gpu_intervals) != expected_devices:
        raise ValueError(f"Trace devices did not match timeline: {sorted(gpu_intervals)}")
    allgathers = []
    for gpu, intervals in sorted(gpu_intervals.items()):
        compute = merge(intervals["compute"])
        if len(intervals["allgather"]) != steps:
            raise ValueError(f"GPU {gpu} did not record one AllGather per captured step")
        for index, (start, end, stream) in enumerate(sorted(intervals["allgather"]), 1):
            allgathers.append({
                "gpu": gpu,
                "capture_step": index,
                "stream_id": stream,
                "duration_ms": (end - start) / 1e6,
                "other_cuda_kernel_overlap_ms": intersection(compute, [(start, end)]) / 1e6,
            })

    measured = steps * len(expected_devices)
    top_kernels = [
        {"name": name, "summed_ms_per_gpu_step": elapsed / (measured * 1e6)}
        for name, elapsed in sorted(elapsed_by_kernel.items(), key=lambda pair: pair[1], reverse=True)[:15]
    ]
    elapsed_by_category = defaultdict(int)
    counts_by_category = defaultdict(int)
    for name, elapsed in elapsed_by_kernel.items():
        category = kernel_category(name)
        elapsed_by_category[category] += elapsed
        counts_by_category[category] += counts_by_kernel[name]
    kernel_categories = {
        category: {
            "summed_ms_per_gpu_step": elapsed / (measured * 1e6),
            "launches_per_gpu_step": counts_by_category[category] / measured,
        }
        for category, elapsed in sorted(elapsed_by_category.items(), key=lambda pair: pair[1], reverse=True)
    }
    result = {
        "configuration": timeline["configuration"],
        "profiled_steps": steps,
        "gpus": sorted(expected_devices),
        "mean_allgather_duration_ms": mean(row["duration_ms"] for row in allgathers),
        "mean_allgather_overlap_ms": mean(row["other_cuda_kernel_overlap_ms"] for row in allgathers),
        "allgather_events": allgathers,
        "dominant_kernels": top_kernels,
        "kernel_categories_by_name": kernel_categories,
        "kernel_category_timing": "Sum of CUDA kernel durations, including concurrent execution.",
    }
    out = args.run / "allgather-timeline.json"
    temporary = out.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    temporary.replace(out)
    print(out)


if __name__ == "__main__":
    main()
