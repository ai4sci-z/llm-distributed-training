#!/usr/bin/env python3
"""Summarize completed, unprofiled benchmark runs."""

import argparse
import csv
import json
import math
from pathlib import Path
from statistics import mean, stdev


GIB = 1024**3
FIELDS = ("run", "model", "framework", "world_size", "dp", "tp", "pp", "zero_stage",
          "micro_batch", "global_batch", "sequence_length", "warmup_steps", "measured_steps",
          "throughput_tokens_s", "mean_step_seconds", "median_step_seconds", "step_cv_pct",
          "allocated_gib", "reserved_gib", "mfu_pct", "initial_loss", "final_loss",
          "overlap_comm", "activation_checkpointing")


def load(path, peak):
    raw = json.loads(path.read_text())
    if any(raw.get(key) for key in ("profile_steps", "torch_profile", "communication_trace")):
        return None
    with path.with_name("steps.csv").open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    steps = [float(row["step_seconds_rank_max"]) for row in rows]
    losses = [float(row["loss_rank_mean"]) for row in rows]
    if (not steps or len(steps) != raw["measured_steps"]
            or any(t <= 0 or not math.isfinite(t) for t in steps)
            or not all(map(math.isfinite, losses))):
        raise ValueError(f"Incomplete or invalid steps: {path}")
    throughput = raw["global_batch"] * raw["sequence_length"] / mean(steps)
    if not math.isclose(throughput, raw["throughput_tokens_s"], rel_tol=1e-8):
        raise ValueError(f"Throughput does not match step times: {path}")
    mfu = raw.get("mfu_estimate")
    if peak is not None:
        mfu = 6 * raw["parameters"] * throughput / (raw["world_size"] * peak * 1e12)
    return {
        **raw, "run": path.parent.name,
        "step_cv_pct": 100 * stdev(steps) / mean(steps) if len(steps) > 1 else None,
        "allocated_gib": raw["peak_allocated_bytes"] / GIB,
        "reserved_gib": raw["peak_reserved_bytes"] / GIB,
        "mfu_pct": 100 * mfu if mfu is not None else None,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=Path, default=Path("evidence/runs"))
    parser.add_argument("--output", type=Path, default=Path("evidence/report"))
    parser.add_argument("--dense-bf16-tflops-per-gpu", type=float)
    args = parser.parse_args()
    peak = args.dense_bf16_tflops_per_gpu
    if peak is not None and (not math.isfinite(peak) or peak <= 0):
        parser.error("Dense BF16 peak must be positive and finite")
    records = []
    for path in sorted(args.runs.rglob("summary.json")):
        row = load(path, peak)
        if row is not None:
            records.append(row)
    if not records:
        parser.error(f"No completed benchmark summaries in {args.runs}")

    args.output.mkdir(parents=True, exist_ok=True)
    with (args.output / "comparison.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, FIELDS, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(records)

    lines = [
        "# Training benchmark measurements", "",
        "Each row is one completed run. Timings use the maximum duration across ranks",
        "for each optimizer step, after warmup. Memory is the maximum across ranks",
        "over the measured interval, in GiB. Step CV describes variation within a run.",
        "Inspect the CSV for batch sizes, communication overlap and recomputation.", "",
    ]
    if peak is not None:
        lines.extend([f"Estimated MFU uses 6N FLOPs/token and {peak} dense BF16 TFLOP/s per GPU.", ""])
    else:
        lines.extend(["MFU is shown only when a run recorded an explicit dense BF16 peak.", ""])
    lines.extend([
        "| Run | DP/TP/PP | Batch × Seq | Timed steps | Tokens/s | Step s | CV % | Allocated / Reserved GiB | MFU % |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ])
    for row in records:
        cv = "-" if row["step_cv_pct"] is None else f"{row['step_cv_pct']:.2f}"
        mfu = "-" if row["mfu_pct"] is None else f"{row['mfu_pct']:.2f}"
        lines.append(
            f"| {row['run']} | {row['dp']}/{row['tp']}/{row['pp']} | "
            f"{row['global_batch']} × {row['sequence_length']} | {row['measured_steps']} | "
            f"{row['throughput_tokens_s']:,.0f} | {row['mean_step_seconds']:.3f} | "
            f"{cv} | {row['allocated_gib']:.2f} / {row['reserved_gib']:.2f} | {mfu} |"
        )
    (args.output / "comparison.md").write_text("\n".join(lines) + "\n")
    print(f"Reported {len(records)} completed runs in {args.output}")


if __name__ == "__main__":
    main()
