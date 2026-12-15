#!/usr/bin/env python3
"""Run one benchmark command and collect timestamped DCGM PCIe link rates."""

import argparse
import csv
import json
import os
import re
import subprocess
import sys
import time
from contextlib import ExitStack
from pathlib import Path


BINDINGS = "/usr/share/datacenter-gpu-manager-4/bindings/python3"
FIELDS = (1009, 1010)
STEP = re.compile(r"\bstep (\d+)/(\d+)\b", re.IGNORECASE)


def run(args):
    sys.path.insert(0, BINDINGS)
    from pydcgm import DcgmFieldGroup, DcgmHandle

    args.output.mkdir(parents=True)
    name = f"project3_pcie_{os.getpid()}"
    markers = {}
    interval_us = args.interval_ms * 1000
    with ExitStack() as cleanup:
        handle = DcgmHandle(ipAddress="127.0.0.1", timeoutMs=3000)
        cleanup.callback(handle.Shutdown)
        group = handle.GetSystem().GetGroupWithGpuIds(name, args.gpus)
        cleanup.callback(group.Delete)
        field_group = DcgmFieldGroup(handle, name, list(FIELDS))
        cleanup.callback(field_group.Delete)
        group.samples.WatchFields(field_group, interval_us, 1800, 0)
        cleanup.callback(group.samples.UnwatchFields, field_group)
        values = group.samples.GetLatest(field_group)
        watch_start = time.time_ns() // 1000
        time.sleep(args.preroll_seconds)
        launched = time.time_ns() // 1000
        with (args.output / "training.log").open("x", buffering=1) as log:
            with subprocess.Popen(args.command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                  text=True, errors="replace", bufsize=1) as job:
                for line in job.stdout:
                    observed = time.time_ns() // 1000
                    match = STEP.search(line)
                    if match:
                        step, total = (int(part) for part in match.groups())
                        markers[step] = {"step": step, "total": total, "unix_us": observed}
                    log.write(line)
                code = job.wait()
        finished = time.time_ns() // 1000
        time.sleep(max(1, 2 * args.interval_ms / 1000))
        values.EmptyValues()
        values.GetAllSinceLastCall(field_group)
        rows = []
        for gpu, fields in values.values.items():
            for field_id, series in fields.items():
                for value in series:
                    if value.ts >= watch_start:
                        rows.append((gpu, field_id, value.ts, None if value.isBlank else value.value))
        with (args.output / "pcie_samples.csv").open("x", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(("gpu", "field_id", "sample_unix_us", "bytes_per_second"))
            writer.writerows(sorted(set(rows), key=lambda row: row[:3]))
        (args.output / "window.json").write_text(json.dumps({
            "gpu_ids": args.gpus, "interval_us": interval_us, "command": args.command,
            "watch_start_unix_us": watch_start, "launch_unix_us": launched,
            "finish_unix_us": finished, "returncode": code,
            "step_markers": list(markers.values()),
        }, indent=2) + "\n")
        if code:
            raise SystemExit(code)
        if not rows:
            raise RuntimeError("No DCGM PCIe samples were captured")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--gpus", type=lambda text: [int(gpu) for gpu in text.split(",")], required=True)
    parser.add_argument("--interval-ms", type=int, default=250)
    parser.add_argument("--preroll-seconds", type=float, default=3)
    parser.add_argument("command", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    if args.command and args.command[0] == "--":
        args.command.pop(0)
    if not args.command or len(args.gpus) != len(set(args.gpus)) or args.interval_ms < 100 or args.preroll_seconds < 2:
        parser.error("Provide a command, unique DCGM GPU IDs, and a ≥100 ms interval with ≥2 seconds of preroll")
    run(args)


if __name__ == "__main__":
    main()
