#!/usr/bin/env python3
"""Summarize measured runs and identify allocator, watchdog, and launcher failures."""

import argparse
import csv
import json
from pathlib import Path
import re

from summarize import load


ALLOCATOR_WARNING = re.compile(r"memory (?:allocation|mapping) failed with OOM on device", re.I)
ALLOCATOR_UNSUPPORTED = re.compile(
    r"expandable_segments.*(?:not supported|unsupported|not available|disabled)", re.I,
)
OOM_EXCEPTION = re.compile(r"(?:torch\.(?:cuda\.)?OutOfMemoryError:|CUDA out of memory\.)", re.I)
WATCHDOG = re.compile(
    r"(?:Watchdog caught collective operation timeout|watchdog.*timed out|failure detected by watchdog)",
    re.I,
)
STEP = re.compile(r"^step (\d+)/\d+ seconds=")


def diagnostics(path):
    events = {
        "allocator_warning": {"count": 0, "first_line": None, "first_message": None},
        "expandable_segments_unavailable": {"count": 0, "first_line": None, "first_message": None},
        "oom_exception": {"count": 0, "first_line": None, "first_message": None},
        "nccl_watchdog": {"count": 0, "first_line": None, "first_message": None},
    }
    patterns = (ALLOCATOR_WARNING, ALLOCATOR_UNSUPPORTED, OOM_EXCEPTION, WATCHDOG)
    last_step = 0
    with path.open(errors="replace") as stream:
        for number, line in enumerate(stream, 1):
            match = STEP.match(line)
            if match:
                last_step = int(match.group(1))
            for pattern, event in zip(patterns, events.values(), strict=True):
                if pattern.search(line):
                    event["count"] += 1
                    if event["first_line"] is None:
                        event["first_line"] = number
                        event["first_message"] = line.strip()
    warning = events["allocator_warning"]["first_line"]
    watchdog = events["nccl_watchdog"]["first_line"]
    return {
        "last_reported_step": last_step,
        "events": events,
        "allocator_warning_precedes_watchdog_in_log": (
            warning < watchdog if warning is not None and watchdog is not None else None
        ),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--warmup", type=int, required=True)
    parser.add_argument("--measured", type=int, required=True)
    args = parser.parse_args()
    runs = {}
    steps_by_label = {}
    expected = {
        "model": "Qwen2.5-7B", "framework": "megatron-core",
        "world_size": 8, "dp": 2, "tp": 2, "pp": 2, "global_batch": 32,
        "sequence_length": 2048, "warmup_steps": args.warmup, "measured_steps": args.measured,
        "dense_bf16_tflops_per_gpu": 467.80416,
    }
    with (args.output / "arms.tsv").open(newline="") as stream:
        statuses = list(csv.DictReader(stream, delimiter="\t"))
    for status in statuses:
        label = status.pop("label")
        status["micro_batch"] = int(status["micro_batch"])
        status["recompute"] = status["recompute"] == "on"
        status["exit_code"] = int(status["exit_code"])
        runs[label] = status
        if status["started"] != "yes":
            status["outcome"] = "skipped_deadline"
            continue
        status.update(diagnostics(args.output / f"{label}.log"))
        summary = args.output / label / "summary.json"
        if status["exit_code"] == 0 and summary.is_file():
            record = load(summary, expected["dense_bf16_tflops_per_gpu"])
            if record is None or any(record[key] != value for key, value in expected.items()):
                raise ValueError(f"Unexpected workload in {summary}")
            if (record["micro_batch"], record["activation_checkpointing"]) != (
                status["micro_batch"], status["recompute"],
            ):
                raise ValueError(f"Unexpected microbatch or recomputation in {summary}")
            with summary.with_name("steps.csv").open(newline="") as stream:
                rows = list(csv.DictReader(stream))
            if [int(row["optimizer_step"]) for row in rows] != list(
                range(args.warmup + 1, args.warmup + args.measured + 1),
            ):
                raise ValueError(f"Invalid measured step sequence in {summary}")
            steps_by_label[label] = [float(row["loss_rank_mean"]) for row in rows]
            status["outcome"] = "completed"
            for key in (
                "throughput_tokens_s", "mfu_pct", "allocated_gib", "reserved_gib",
                "step_cv_pct", "initial_loss", "final_loss",
            ):
                status[key] = record[key]
        elif status["events"]["nccl_watchdog"]["count"]:
            status["outcome"] = "nccl_watchdog"
        elif status["events"]["oom_exception"]["count"]:
            status["outcome"] = "oom_exception"
        elif status["exit_code"] in (124, 137):
            status["outcome"] = "launcher_timeout_or_kill"
        elif status["exit_code"] == 0:
            status["outcome"] = "missing_summary"
        else:
            status["outcome"] = "error"
        status["allocator_setting_unavailable"] = bool(
            status["events"]["expandable_segments_unavailable"]["count"]
        )

    allocator_pairs = {}
    for control, row in runs.items():
        if row["allocator"] != "default":
            continue
        trial = control.removesuffix("-default") + "-expandable"
        candidate = runs[trial]
        pair = {
            "default_outcome": row["outcome"],
            "expandable_outcome": candidate["outcome"],
        }
        if (
            control in steps_by_label
            and trial in steps_by_label
            and not candidate["allocator_setting_unavailable"]
        ):
            pair.update(
                throughput_change_pct=100 * (candidate["throughput_tokens_s"] / row["throughput_tokens_s"] - 1),
                allocated_change_gib=candidate["allocated_gib"] - row["allocated_gib"],
                reserved_change_gib=candidate["reserved_gib"] - row["reserved_gib"],
                max_loss_abs_delta=max(abs(a - b) for a, b in zip(
                    steps_by_label[control], steps_by_label[trial], strict=True,
                )),
            )
        allocator_pairs[control.removesuffix("-default")] = pair

    result = {"configuration": expected, "runs": runs, "allocator_pairs": allocator_pairs}
    temporary = args.output / "comparison.json.tmp"
    temporary.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    temporary.replace(args.output / "comparison.json")
    for label, record in runs.items():
        print(f"{label}: {record['outcome']}")


if __name__ == "__main__":
    main()
