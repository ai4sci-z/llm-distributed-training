#!/usr/bin/env python3
"""Build a pinned WikiText-103 test pack with the project tokenizer."""
import fcntl
import json

from prepare import CONFIG, ROOT, fetch, prepare

TEST = [
    "wikitext-103-raw-v1/test-00000-of-00001.parquet",
    732610,
    "sha256:5f1bea067869d04849c0f975a2b29c4ff47d867f484f5010ea5e861eab246d91",
]


def main():
    config = json.loads(CONFIG.read_text())
    test = {**config["dataset"], "split": "test", "files": [TEST]}
    config["dataset"] = test
    data = ROOT / "data"
    data.mkdir(parents=True, exist_ok=True)
    with (data / ".prepare.lock").open("a") as handle:
        fcntl.flock(handle, fcntl.LOCK_EX)
        fetch("datasets", test, TEST)
        prepare(config, data / "wikitext103-qwen25-2048-test.npy", sequence_count=96)


if __name__ == "__main__":
    main()
