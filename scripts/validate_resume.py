#!/usr/bin/env python3
"""Verify a split training run against the corresponding uninterrupted run."""

import argparse
import csv
import json
import math
from pathlib import Path


def read_summary(run):
    return json.loads((run / "summary.json").read_text())


def read_losses(run, summary):
    with (run / "steps.csv").open(newline="") as stream:
        losses = {int(row["optimizer_step"]): float(row["loss_rank_mean"]) for row in csv.DictReader(stream)}
    losses[summary["starting_optimizer_step"] + 1] = summary["initial_loss"]
    return losses


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("continuous", type=Path)
    parser.add_argument("interrupted", type=Path)
    parser.add_argument("resumed", type=Path)
    parser.add_argument("--atol", type=float, default=1e-5)
    args = parser.parse_args()
    if not math.isfinite(args.atol) or args.atol < 0:
        parser.error("--atol must be finite and nonnegative")

    continuous, interrupted, resumed = (read_summary(run) for run in (args.continuous, args.interrupted, args.resumed))
    workload = json.loads((args.interrupted / "checkpoint" / "resume.json").read_text())
    keys = ("model", "framework", "world_size", "zero_stage", "global_batch", "sequence_length", "micro_batch", "accumulation_steps", "activation_checkpointing", "overlap_comm", "versions")
    if any(continuous[key] != interrupted[key] or continuous[key] != resumed[key] for key in keys):
        raise ValueError("Workload differs across the three runs")
    if continuous["starting_optimizer_step"] != 0 or interrupted["starting_optimizer_step"] != 0:
        raise ValueError("The continuous and interrupted runs must start from the base model")
    if workload["step"] != interrupted["ending_optimizer_step"] or workload["step"] != resumed["starting_optimizer_step"]:
        raise ValueError("Checkpoint step does not match the split point")
    if resumed["ending_optimizer_step"] != continuous["ending_optimizer_step"]:
        raise ValueError("The resumed and continuous runs must end at the same step")
    if not resumed["resume_state_verified"]:
        raise ValueError("The resumed run did not verify the restored state")

    reference = read_losses(args.continuous, continuous)
    split = read_losses(args.interrupted, interrupted) | read_losses(args.resumed, resumed)
    steps = set(range(1, continuous["ending_optimizer_step"] + 1))
    if reference.keys() != steps or split.keys() != steps:
        raise ValueError("Every optimizer step needs a loss record. Use one warmup step in each validation run.")
    differences = {step: abs(reference[step] - split[step]) for step in sorted(steps)}
    if not all(math.isfinite(value) and value <= args.atol for value in differences.values()):
        raise RuntimeError(f"Continuous and split losses exceeded tolerance: {differences}")
    print(json.dumps({
        "status": "pass",
        "checkpoint_step": workload["step"],
        "ending_optimizer_step": resumed["ending_optimizer_step"],
        "steps_compared": len(steps),
        "atol": args.atol,
        "max_absolute_loss_difference": max(differences.values()),
        "absolute_loss_difference_by_step": differences,
    }, indent=2))


if __name__ == "__main__":
    main()
