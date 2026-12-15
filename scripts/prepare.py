#!/usr/bin/env python3
"""Fetch fixed Hugging Face assets and build a CPU-only training input."""
import argparse
import fcntl
import hashlib
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import subprocess

ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "config" / "sources.json"
PACK = ROOT / "data" / "wikitext103-qwen25-2048.npy"


def asset_location(source, filename, kind):
    directory = ROOT / "assets" / kind / source["id"].split("/")[-1]
    return directory / filename


def checksum(path, spec, size):
    algorithm, expected = spec.split(":", 1)
    if not path.is_file() or path.stat().st_size != size:
        return False
    digest = hashlib.new("sha1" if algorithm == "git" else algorithm)
    if algorithm == "git":
        digest.update(f"blob {size}\0".encode())
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest() == expected


def fetch(kind, source, entry):
    filename, size, signature = entry
    target = asset_location(source, filename, kind)
    target.parent.mkdir(parents=True, exist_ok=True)
    if checksum(target, signature, size):
        print(f"Verified {target.relative_to(ROOT)}", flush=True)
        return
    if target.exists():
        raise ValueError(f"Existing file failed integrity check: {target}")
    part = target.with_name(target.name + ".part")
    namespace = "datasets/" if kind == "datasets" else ""
    url = f"https://huggingface.co/{namespace}{source['id']}/resolve/{source['revision']}/{filename}?download=true"
    if not part.is_file() or part.stat().st_size < size:
        print(f"Downloading {target.relative_to(ROOT)}", flush=True)
        subprocess.run([
            "curl", "--fail", "--location", "--silent", "--show-error",
            "--retry", "3", "--retry-delay", "2", "--connect-timeout", "20",
            "--speed-limit", "1024", "--speed-time", "90",
            "--continue-at", "-", "--output", str(part), url,
        ], check=True)
    if not checksum(part, signature, size):
        raise ValueError(f"Download failed integrity check: {part}")
    part.replace(target)
    print(f"Verified {target.relative_to(ROOT)}", flush=True)


def fetch_assets(config, group, workers):
    jobs = []
    for model in config["models"]:
        for entry in model["files"]:
            is_weight = entry[0].endswith(".safetensors")
            if group == "all" or (group == "weights" and is_weight) or (group == "data" and not is_weight):
                jobs.append(("models", model, entry))
    if group != "weights":
        jobs.extend(("datasets", config["dataset"], entry) for entry in config["dataset"]["files"])
    with ThreadPoolExecutor(max_workers=workers) as executor:
        for future in [executor.submit(fetch, *job) for job in jobs]:
            future.result()


def prepare(config, pack=PACK, sequence_count=None):
    import numpy as np
    import pyarrow.parquet as pq
    from tokenizers import Tokenizer

    dataset = config["dataset"]
    tokenizer_entry = next(entry for entry in config["models"][0]["files"] if entry[0] == "tokenizer.json")
    tokenizer_paths = [asset_location(model, tokenizer_entry[0], "models") for model in config["models"]]
    if not all(checksum(path, tokenizer_entry[2], tokenizer_entry[1]) for path in tokenizer_paths):
        raise ValueError("Both models must have the identical, verified tokenizer")
    tokenizer = Tokenizer.from_file(str(tokenizer_paths[0]))
    lengths = config["workload"]
    sequence_length = lengths["sequence_length"]
    n_sequences = sequence_count or lengths["sequences"]
    n_tokens = n_sequences * sequence_length + 1
    tokens = np.empty(n_tokens, dtype="<u4")
    rows = used = 0

    for entry in dataset["files"]:
        shard = asset_location(dataset, entry[0], "datasets")
        if not checksum(shard, entry[2], entry[1]):
            raise ValueError(f"Missing or invalid dataset shard: {shard}")
        for batch in pq.ParquetFile(shard).iter_batches(batch_size=256, columns=["text"], use_threads=False):
            texts = batch.column(0).to_pylist()
            lines = [text if text.endswith("\n") else text + "\n" for text in texts]
            for encoding in tokenizer.encode_batch(lines, add_special_tokens=False):
                rows += 1
                ids = encoding.ids[:n_tokens - used]
                tokens[used:used + len(ids)] = ids
                used += len(ids)
                if used == n_tokens:
                    break
            if used == n_tokens:
                break
        if used == n_tokens:
            break
    if used != n_tokens:
        raise ValueError(f"Source yielded {used:,} tokens, need {n_tokens:,}")

    model_configs = [json.loads(asset_location(model, "config.json", "models").read_text()) for model in config["models"]]
    if int(tokens.max()) >= min(model["vocab_size"] for model in model_configs):
        raise ValueError("A token ID exceeds the model vocabulary")
    pack.parent.mkdir(parents=True, exist_ok=True)
    temporary = pack.with_name(pack.name + ".part")
    with temporary.open("wb") as output:
        np.save(output, tokens, allow_pickle=False)
    os_digest = hashlib.sha256()
    with temporary.open("rb") as stream:
        for chunk in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            os_digest.update(chunk)
    metadata = {
        "source": dataset,
        "tokenizer_models": {model["id"]: model["revision"] for model in config["models"]},
        "tokenizer_git_blob": tokenizer_entry[2].split(":", 1)[1],
        "packing": f"Parquet {dataset['split']} row order, tokenize each line with a trailing newline, no special tokens, fixed contiguous windows with one-token overlap for shifted targets",
        "rows_consumed": rows,
        "workload": {**lengths, "sequences": n_sequences},
        "stored_token_ids": n_tokens,
        "training_tokens": n_sequences * sequence_length,
        "dtype": "uint32",
        "sha256": os_digest.hexdigest(),
    }
    metadata_path = pack.with_suffix(".json")
    meta_temp = metadata_path.with_name(metadata_path.name + ".part")
    meta_temp.write_text(json.dumps(metadata, ensure_ascii=False, indent=2) + "\n")
    temporary.replace(pack)
    meta_temp.replace(metadata_path)
    print(f"Prepared {n_sequences:,} sequences, {n_sequences * sequence_length:,} training tokens", flush=True)


def verify(config, group, pack=PACK, sequence_count=None):
    sources = [("models", model) for model in config["models"]] + [("datasets", config["dataset"])]
    checked = 0
    for kind, source in sources:
        for entry in source["files"]:
            filename, size, signature = entry
            if group == "data" and filename.endswith(".safetensors"):
                continue
            path = asset_location(source, filename, kind)
            if not checksum(path, signature, size):
                raise ValueError(f"Missing or invalid asset: {path}")
            checked += 1
    import numpy as np

    metadata = json.loads(pack.with_suffix(".json").read_text())
    if not checksum(pack, f"sha256:{metadata['sha256']}", pack.stat().st_size):
        raise ValueError("Packed data checksum mismatch")
    tokens = np.load(pack, mmap_mode="r", allow_pickle=False)
    cfg = config["workload"]
    packed_sequences = metadata["workload"]["sequences"]
    expected_count = cfg["sequence_length"] * packed_sequences + 1
    expected_sequences = sequence_count or cfg["sequences"]
    required = cfg["global_batch_sequences"] * (cfg["warmup_steps"] + cfg["measured_steps"])
    if (tokens.shape != (expected_count,) or tokens.dtype != np.dtype("<u4")
            or packed_sequences < expected_sequences or required > packed_sequences):
        raise ValueError("Packed data is incompatible with the workload profile")
    print(f"Verified {checked} source files and {expected_count - 1:,} training tokens", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("fetch", "prepare", "verify"))
    parser.add_argument("--group", choices=("all", "data", "weights"), default="all")
    parser.add_argument("--workers", type=int, choices=(1, 2, 3), default=2)
    parser.add_argument("--output", type=Path, default=PACK)
    parser.add_argument("--sequences", type=int, help="Override the prepared sequence count")
    args = parser.parse_args()
    config = json.loads(CONFIG.read_text())
    if args.action == "fetch":
        lock = ROOT / "assets" / f".fetch-{args.group}.lock"
    else:
        lock = ROOT / "data" / ".prepare.lock"
    lock.parent.mkdir(parents=True, exist_ok=True)
    with lock.open("a") as handle:
        fcntl.flock(handle, fcntl.LOCK_EX)
        if args.action == "fetch":
            fetch_assets(config, args.group, args.workers)
        elif args.action == "prepare":
            prepare(config, args.output, args.sequences)
        else:
            verify(config, args.group, args.output, args.sequences)


if __name__ == "__main__":
    main()
