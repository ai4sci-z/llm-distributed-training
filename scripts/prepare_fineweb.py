#!/usr/bin/env python3
"""Prepare a contiguous Qwen benchmark pack from a pinned FineWeb shard."""

import argparse
import fcntl
import json

from prepare import CONFIG, ROOT, fetch, prepare, verify


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--steps", type=int, choices=(120, 420), default=120)
    args = parser.parse_args()
    config = json.loads(CONFIG.read_text())
    config["dataset"] = {
        "id": "HuggingFaceFW/fineweb",
        "revision": "9bb295ddab0e05d785b879661af7260fed5140fc",
        "license": "odc-by",
        "config": "sample-10BT",
        "split": "train",
        "files": [[
            "sample/10BT/000_00000.parquet",
            2147292183,
            "sha256:6b552ea48424648dc86d00df276f93fdfc55e9ad342ce3e4affc23a3a370792b",
        ]],
    }
    config["workload"] = {
        "sequence_length": 2048,
        "sequences": 512 * args.steps,
        "global_batch_sequences": 512,
        "warmup_steps": 20,
        "measured_steps": args.steps - 20,
    }
    pack = ROOT / "data" / f"fineweb-10bt-qwen25-2048-b512-s{args.steps}.npy"
    with pack.with_suffix(".lock").open("a") as handle:
        fcntl.flock(handle, fcntl.LOCK_EX)
        fetch("datasets", config["dataset"], config["dataset"]["files"][0])
        if not (pack.is_file() and pack.with_suffix(".json").is_file()):
            prepare(config, pack)
        verify(config, "data", pack)
        if args.steps == 420:
            import numpy as np

            short_pack = pack.with_name("fineweb-10bt-qwen25-2048-b512-s120.npy")
            short = np.load(short_pack, mmap_mode="r", allow_pickle=False)
            long = np.load(pack, mmap_mode="r", allow_pickle=False)
            if short.shape != (120 * 512 * 2048 + 1,) or not np.array_equal(short, long[:short.size]):
                raise ValueError("The long pack does not match the 120-step prefix")
            print(f"Verified identical {short.size:,}-ID prefix", flush=True)


if __name__ == "__main__":
    main()
