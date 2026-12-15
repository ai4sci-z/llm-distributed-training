#!/usr/bin/env python3
"""Prepare and summarize the paired OLMo 2 weight-stage benchmark."""

import argparse
import csv
import fcntl
import json
import math
from pathlib import Path
from statistics import mean, stdev

from prepare import CONFIG, ROOT, checksum, prepare


MODELS = ROOT / "assets" / "models"
PACK = ROOT / "data" / "wikitext103-olmo2-2048.npy"
STAGES = {"2T": "fdb68daa06eab54f8e31443385d9512cf411bdfe",
          "3.9T": "c0371f4281bf2376207646c6b62ddc6c442c7577"}
TOKENIZER = ["tokenizer.json", 7137177,
             "sha256:73fd5254624f39a88e3faac6a8e11300fc3c735ed37880d4f4f08db898eaecca"]
WARMUP_STEPS = 5
MEASURED_STEPS = 15
GLOBAL_BATCH = 128
MICRO_BATCH = 2
SEQUENCE_LENGTH = 2048
WORLD_SIZE = 8
DENSE_BF16_TFLOPS = 467.80416


def model_dir(stage):
    return MODELS / f"OLMo-2-1124-7B-stage1-{stage}"


def check_models():
    configs = []
    for stage, revision in STAGES.items():
        model = model_dir(stage)
        if (model / ".verified-revision").read_text().strip() != revision:
            raise ValueError(f"Checkpoint revision did not match for {stage}")
        index = json.loads((model / "model.safetensors.index.json").read_text())
        manifest = dict(reversed(line.split()) for line in (model / "weights.sha256").read_text().splitlines())
        shards = {filename for filename in manifest if filename.endswith(".safetensors")}
        if shards != set(index["weight_map"].values()) or not all((model / shard).is_file() for shard in shards):
            raise ValueError(f"Checkpoint shard manifest does not match for {stage}")
        for filename in ("config.json", "model.safetensors.index.json"):
            path = model / filename
            if not checksum(path, f"sha256:{manifest[filename]}", path.stat().st_size):
                raise ValueError(f"Checkpoint {filename} did not match for {stage}")
        if not checksum(model / TOKENIZER[0], TOKENIZER[2], TOKENIZER[1]):
            raise ValueError(f"Checkpoint tokenizer did not match for {stage}")
        configs.append(json.loads((model / "config.json").read_text()))
    early, late = configs
    if early != late or early["model_type"] != "olmo2" or early["max_position_embeddings"] < SEQUENCE_LENGTH:
        raise ValueError("The checkpoint configurations differ or do not support the requested shape")


def workload():
    return {
        "sequence_length": SEQUENCE_LENGTH,
        "sequences": (WARMUP_STEPS + MEASURED_STEPS) * GLOBAL_BATCH,
        "global_batch_sequences": GLOBAL_BATCH,
        "warmup_steps": WARMUP_STEPS,
        "measured_steps": MEASURED_STEPS,
    }


def prepare_pack():
    check_models()
    config = json.loads(CONFIG.read_text())
    config["models"] = [
        {"id": model_dir(stage).name, "revision": revision, "files": [TOKENIZER]}
        for stage, revision in STAGES.items()
    ]
    config["workload"] = workload()
    PACK.parent.mkdir(exist_ok=True)
    with (PACK.parent / ".prepare.lock").open("a") as handle:
        fcntl.flock(handle, fcntl.LOCK_EX)
        prepare(config, PACK)
        metadata_path = PACK.with_suffix(".json")
        metadata = json.loads(metadata_path.read_text())
        del metadata["tokenizer_git_blob"]
        metadata["tokenizer_sha256"] = TOKENIZER[2].split(":", 1)[1]
        temp = metadata_path.with_suffix(".tmp")
        temp.write_text(json.dumps(metadata, ensure_ascii=False, indent=2) + "\n")
        temp.replace(metadata_path)


def check_pack():
    check_models()
    metadata = json.loads(PACK.with_suffix(".json").read_text())
    if (metadata["workload"] != workload()
            or metadata["tokenizer_sha256"] != TOKENIZER[2].split(":", 1)[1]
            or not checksum(PACK, f"sha256:{metadata['sha256']}", PACK.stat().st_size)):
        raise ValueError("OLMo token pack does not match the benchmark workload")


def compare(out):
    results = {}
    parameter_counts = set()
    for stage, revision in STAGES.items():
        run = out / stage
        summary = json.loads((run / "summary.json").read_text())
        config = json.loads((run / "config.json").read_text())
        expected = {
            "world_size": WORLD_SIZE, "zero_stage": 1, "global_batch": GLOBAL_BATCH,
            "micro_batch": MICRO_BATCH, "sequence_length": SEQUENCE_LENGTH,
            "warmup_steps": WARMUP_STEPS, "measured_steps": MEASURED_STEPS,
            "starting_optimizer_step": 0, "ending_optimizer_step": WARMUP_STEPS + MEASURED_STEPS,
            "dense_bf16_tflops_per_gpu": DENSE_BF16_TFLOPS,
        }
        if any(summary[key] != value for key, value in expected.items()):
            raise ValueError(f"Unexpected benchmark settings under {run}")
        if config["arguments"]["model_dir"] != str(model_dir(stage).relative_to(ROOT)):
            raise ValueError(f"Unexpected model input under {run}")
        with (run / "steps.csv").open() as stream:
            rows = list(csv.DictReader(stream))
        times = [float(row["step_seconds_rank_max"]) for row in rows]
        losses = [float(row["loss_rank_mean"]) for row in rows]
        if ([int(row["optimizer_step"]) for row in rows] != list(range(WARMUP_STEPS + 1, WARMUP_STEPS + MEASURED_STEPS + 1))
                or not all(math.isfinite(value) and value > 0 for value in times)
                or not all(map(math.isfinite, losses))):
            raise ValueError(f"Invalid timed steps under {run}")
        throughput = GLOBAL_BATCH * SEQUENCE_LENGTH / mean(times)
        mfu = 6 * summary["parameters"] * throughput / (WORLD_SIZE * DENSE_BF16_TFLOPS * 1e12)
        if (not math.isclose(throughput, summary["throughput_tokens_s"], rel_tol=1e-9)
                or not math.isclose(mfu, summary["mfu_estimate"], rel_tol=1e-9)):
            raise ValueError(f"Could not reproduce throughput and MFU under {run}")
        parameter_counts.add(summary["parameters"])
        results[stage] = {
            "revision": revision,
            "timed_steps": len(times),
            "mean_step_seconds": mean(times),
            "step_cv_pct": 100 * stdev(times) / mean(times),
            "throughput_tokens_s": throughput,
            "mfu": mfu,
            "allocated_gib": summary["peak_allocated_bytes"] / 2**30,
            "reserved_gib": summary["peak_reserved_bytes"] / 2**30,
            "initial_train_loss": summary["initial_loss"],
            "final_train_loss": summary["final_loss"],
        }
    if len(parameter_counts) != 1:
        raise ValueError("Checkpoint parameter counts differ")
    early, late = results.values()
    comparison = {
        "runs": results,
        "throughput_change_pct": 100 * (late["throughput_tokens_s"] / early["throughput_tokens_s"] - 1),
        "mfu_change_percentage_points": 100 * (late["mfu"] - early["mfu"]),
        "parameters": parameter_counts.pop(),
        "optimizer_state": "Fresh AdamW for both arms",
        "training_input": "Identical ordered WikiText-103 tokens, same OLMo 2 tokenizer for both arms",
    }
    body = json.dumps(comparison, indent=2, allow_nan=False) + "\n"
    temp = out / "comparison.json.tmp"
    temp.write_text(body)
    temp.replace(out / "comparison.json")
    print(body, end="")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="action", required=True)
    commands.add_parser("prepare")
    commands.add_parser("check")
    summary = commands.add_parser("compare")
    summary.add_argument("out", type=Path)
    args = parser.parse_args()
    if args.action == "prepare":
        prepare_pack()
    elif args.action == "check":
        check_pack()
    else:
        compare(args.out)


if __name__ == "__main__":
    main()
