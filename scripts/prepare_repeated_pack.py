#!/usr/bin/env python3
"""Build the repeated WikiText-103 pack used in the 120-step throughput runs."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("target", type=Path)
parser.add_argument("--source", type=Path, default=Path("data/wikitext103-qwen25-2048-large.npy"))
args = parser.parse_args()
source, target = args.source, args.target
target.parent.mkdir(parents=True, exist_ok=True)
metadata = json.loads(source.with_suffix(".json").read_text())
with source.open("rb") as stream:
    if hashlib.file_digest(stream, "sha256").hexdigest() != metadata["sha256"]:
        raise ValueError("Training source checksum mismatch")
tokens = np.load(source, mmap_mode="r", allow_pickle=False)
sequence_length = 2048
epoch_tokens = 16_384 * sequence_length
requested_tokens = 61_440 * sequence_length
if tokens.shape != (epoch_tokens + 1,) or tokens.dtype != np.dtype("<u4"):
    raise ValueError("Invalid input tokens")
out = np.lib.format.open_memmap(target, mode="w+", dtype=tokens.dtype, shape=(requested_tokens + 1,))
starts = list(range(0, requested_tokens + 1, epoch_tokens))
for start in starts:
    count = min(epoch_tokens, requested_tokens + 1 - start)
    out[start:start + count] = tokens[:count]
out.flush()
for start in starts:
    count = min(epoch_tokens, requested_tokens + 1 - start)
    if not np.array_equal(out[start:start + count], tokens[:count]):
        raise ValueError(f"Repeated training pack differs at token {start}")
with target.open("rb") as stream:
    digest = hashlib.file_digest(stream, "sha256").hexdigest()
target.with_suffix(".json").write_text(json.dumps({
    "source": str(source),
    "source_sha256": metadata["sha256"],
    "training_tokens": requested_tokens,
    "sequences": requested_tokens // sequence_length,
    "repeat_offsets_tokens": starts,
    "packing": "Repeat the input-token prefix in sequence order. Labels crossing repetition boundaries follow the repeated stream.",
    "purpose": "throughput benchmark",
    "sha256": digest,
}, indent=2) + "\n")
