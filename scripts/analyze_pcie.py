#!/usr/bin/env python3
"""Estimate link traffic from DCGM rate samples over logged training steps."""

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path
from statistics import mean, median


FIELD_NAMES = {1009: "tx", 1010: "rx"}
GIB = 1024**3


def read_samples(path):
    channels = defaultdict(dict)
    with path.open(newline="") as stream:
        for row in csv.DictReader(stream):
            field = FIELD_NAMES[int(row["field_id"])]
            channel = channels[(int(row["gpu"]), field)]
            timestamp = int(row["sample_unix_us"])
            rate = row["bytes_per_second"]
            channel[timestamp] = float(rate) if rate else None
    return channels


def measure(samples, start, end, interval):
    ordered = sorted(samples.items())
    coverage = total = 0.0
    gaps = []
    for (previous, _), (current, rate) in zip(ordered, ordered[1:]):
        if rate is None or current - previous > 2.5 * interval:
            continue
        elapsed = (min(end, current) - max(start, previous)) / 1e6
        if elapsed > 0:
            gaps.append((current - previous) / 1e6)
            coverage += elapsed
            total += elapsed * rate
    duration = (end - start) / 1e6
    if coverage < 0.90 * duration:
        raise ValueError(f"Valid sample coverage {coverage / duration:.1%} is below 90%")
    return total / coverage, coverage / duration, median(gaps)


def summarize(run, warmup):
    window = json.loads((run / "window.json").read_text())
    if window["returncode"] != 0:
        raise ValueError(f"Training did not complete in {run}")
    markers = {entry["step"]: entry["unix_us"] for entry in window["step_markers"]}
    final = max(markers)
    if final != window["step_markers"][-1]["total"] or warmup not in markers or final <= warmup:
        raise ValueError(f"Missing matching warmup/end step markers in {run}")
    start, end = markers[warmup], markers[final]
    if end <= start:
        raise ValueError(f"The end step must follow warmup in {run}")
    duration = (end - start) / 1e6
    channels = read_samples(run / "pcie_samples.csv")
    result = []
    for gpu in window["gpu_ids"]:
        for direction in FIELD_NAMES.values():
            rate, coverage, gap = measure(channels[(gpu, direction)], start, end, window["interval_us"])
            result.append({
                "run": run.name, "gpu": gpu, "direction": direction, "steps": final - warmup,
                "window_s": duration, "sample_coverage": coverage, "median_sample_gap_s": gap,
                "mean_GiB_s": rate / GIB, "estimated_GiB_step": rate / GIB * duration / (final - warmup),
            })
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", type=Path, nargs="+")
    parser.add_argument("--warmup-steps", type=int, default=10)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    results = [row for run in args.runs for row in summarize(run, args.warmup_steps)]
    with args.output.open("x", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=results[0].keys())
        writer.writeheader()
        writer.writerows(results)
    for run in args.runs:
        print(run.name)
        for direction in FIELD_NAMES.values():
            rows = [row for row in results if row["run"] == run.name and row["direction"] == direction]
            rate = mean(row["mean_GiB_s"] for row in rows)
            traffic = mean(row["estimated_GiB_step"] for row in rows)
            coverage = min(row["sample_coverage"] for row in rows)
            print(f"{direction}: mean {rate:.3f} GiB/s/GPU, {traffic:.3f} estimated GiB/step/GPU, coverage >= {coverage:.1%}")


if __name__ == "__main__":
    main()
