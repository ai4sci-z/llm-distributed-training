#!/usr/bin/env python3
"""Build a pinned WikiText-103 validation pack with the project tokenizer."""
import fcntl
import json

from prepare import CONFIG, ROOT, fetch, prepare

VALIDATION = [
    "wikitext-103-raw-v1/validation-00000-of-00001.parquet",
    657209,
    "sha256:204929b7ff9d6184953f867dedb860e40aa69c078fc1e54b3baaa8fb28511c4c",
]


def main():
    config = json.loads(CONFIG.read_text())
    validation = {**config["dataset"], "split": "validation", "files": [VALIDATION]}
    config["dataset"] = validation
    data = ROOT / "data"
    data.mkdir(parents=True, exist_ok=True)
    with (data / ".prepare.lock").open("a") as handle:
        fcntl.flock(handle, fcntl.LOCK_EX)
        fetch("datasets", validation, VALIDATION)
        prepare(config, data / "wikitext103-qwen25-2048-validation.npy", sequence_count=96)


if __name__ == "__main__":
    main()
