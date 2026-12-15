#!/usr/bin/env python3
"""Validate the finished arms and summarize the first observed target crossing."""

import csv
import json
import math
import sys
from pathlib import Path


def read_json(path):
    return json.loads(path.read_text())


def inspect_run(path, batch, learning_rate, expected_tokens, target_nll):
    config = read_json(path / "config.json")
    summary = read_json(path / "summary.json")
    validation = read_json(path / "validation.json")
    test = read_json(path / "test.json")
    curve = validation["curve"]
    wanted_steps = expected_tokens[-1] // summary["tokens_per_step"]
    if summary["global_batch"] != batch or config["arguments"]["learning_rate"] != learning_rate:
        raise ValueError(f"{path}: batch or learning rate differs from plan")
    if summary["starting_optimizer_step"] != 0 or validation["starting_training_tokens"] != 0:
        raise ValueError(f"{path}: expected a fresh start from base weights")
    if (
        [point["training_tokens"] for point in curve] != expected_tokens
        or validation["ending_training_tokens"] != expected_tokens[-1]
        or test["ending_training_tokens"] != expected_tokens[-1]
        or {summary["ending_optimizer_step"], validation["ending_optimizer_step"], test["ending_optimizer_step"]}
        != {wanted_steps}
    ):
        raise ValueError(f"{path}: training length or common evaluation cadence differs")
    if (
        {point["tokens"] for point in curve} != {196608}
        or test["tokens"] != 196608
        or not all(math.isfinite(point["nll"]) for point in curve)
        or not math.isfinite(test["nll"])
    ):
        raise ValueError(f"{path}: invalid validation or test samples")
    for earlier, later in zip(curve, curve[1:]):
        if not (
            earlier["training_seconds"] < later["training_seconds"] <= later["wall_seconds"]
            and earlier["wall_seconds"] < later["wall_seconds"]
        ):
            raise ValueError(f"{path}: invalid cumulative training and wall times")
    return {
        "global_batch": batch,
        "learning_rate": learning_rate,
        "optimizer_updates": wanted_steps,
        "initial_validation": validation["initial"],
        "final_validation": validation["final"],
        "final_test": test,
        "first_sample_at_or_below_target_nll": next((point for point in curve if point["nll"] <= target_nll), None),
        "throughput_tokens_s": summary["throughput_tokens_s"],
        "mfu_estimate": summary["mfu_estimate"],
        "curve": curve,
    }


def main():
    root = Path(sys.argv[1])
    interval, budget = map(int, sys.argv[2:4])
    target = float(sys.argv[4])
    expected = list(range(0, budget + 1, interval))
    with (root / "plan.tsv").open() as stream:
        plan = list(csv.DictReader(stream, delimiter="\t"))
    runs = {}
    for arm in plan:
        label = arm["label"]
        path = root / label
        if (path / "summary.json").is_file():
            runs[label] = inspect_run(path, int(arm["global_batch"]), float(arm["learning_rate"]), expected, target)
    initial = next(iter(runs.values()), {}).get("initial_validation", {}).get("nll")
    if initial is not None and not all(
        math.isclose(run["initial_validation"]["nll"], initial, rel_tol=0, abs_tol=1e-5) for run in runs.values()
    ):
        raise ValueError("Initial held-out losses differ across configurations")
    ranked = sorted(
        (name for name, run in runs.items() if run["first_sample_at_or_below_target_nll"] is not None),
        key=lambda name: runs[name]["first_sample_at_or_below_target_nll"]["wall_seconds"],
    )
    result = {
        "training_tokens_per_arm": budget,
        "validation_interval_training_tokens": interval,
        "target_validation_nll": target,
        "wall_seconds_method": "maximum across ranks from after initial validation through each recorded validation",
        "training_seconds_method": "maximum across ranks of summed CUDA-synchronized training-step time",
        "test_evaluation": "official WikiText-103 test split evaluated once after the final validation and timed interval",
        "pending_or_failed_arms": [arm["label"] for arm in plan if arm["label"] not in runs],
        "finished_target_time_order": ranked,
        "runs": runs,
    }
    temporary = root / "comparison.json.tmp"
    temporary.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    temporary.replace(root / "comparison.json")
    print(f"Compared {len(runs)} of {len(plan)} arms in {root / 'comparison.json'}", flush=True)


if __name__ == "__main__":
    main()
