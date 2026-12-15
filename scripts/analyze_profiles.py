#!/usr/bin/env python3
"""Compute per-device activity intervals and API message sizes from traces."""

import argparse
from collections import Counter, defaultdict
import csv
import json
from pathlib import Path
import sqlite3
from statistics import mean


def duration(intervals):
    return sum(end - start for start, end in intervals)


def merge(intervals):
    merged = []
    for start, end in sorted(intervals):
        if merged and start <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(end, merged[-1][1]))
        else:
            merged.append((start, end))
    return merged


def intersection(a, b):
    i = j = total = 0
    while i < len(a) and j < len(b):
        start, end = a[i]
        other_start, other_end = b[j]
        total += max(0, min(end, other_end) - max(start, other_start))
        if end <= other_end:
            i += 1
        else:
            j += 1
    return total


def classify(name):
    name = name.lower()
    if "nccl" not in name:
        return "compute"
    for family in ("allreduce", "reducescatter", "allgather", "sendrecv", "broadcast"):
        if family in name:
            return family
    return "other_nccl"


def ranges(connection):
    by_pid = defaultdict(list)
    for pid, start, end in connection.execute(
        """SELECT globalTid >> 24, start, end FROM NVTX_EVENTS
        WHERE text='optimizer_step' AND end > start ORDER BY start"""
    ):
        by_pid[pid].append((start, end))
    return by_pid


def capture(path):
    connection = sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True)
    with connection:
        by_pid = ranges(connection)
        devices = {}
        names = {}
        for device, pid, start, end, name_id, name in connection.execute(
            """SELECT k.deviceId, k.globalPid >> 24, k.start, k.end, k.demangledName, s.value
            FROM CUPTI_ACTIVITY_KIND_KERNEL k JOIN StringIds s ON s.id=k.demangledName
            ORDER BY k.start"""
        ):
            family = names.get(name_id)
            if family is None:
                family = names[name_id] = classify(name)
            devices.setdefault((device, pid), defaultdict(list))[family].append((start, end))
    connection.close()
    if not devices:
        raise ValueError(f"No CUDA kernel activity in {path}")

    output = []
    for (device, pid), operations in sorted(devices.items()):
        groups = {name: merge(events) for name, events in operations.items()}
        compute = groups.pop("compute", [])
        communication = merge(item for spans in groups.values() for item in spans)
        compute_ns, comm_ns = duration(compute), duration(communication)
        overlap_ns = intersection(compute, communication)
        step_windows = by_pid.get(pid, [])
        step_ns = duration(step_windows)
        busy_in_steps = intersection(step_windows, merge(compute + communication))
        row = {
            "run": path.parent.name,
            "gpu": device,
            "process": pid,
            "steps_with_nvtx": len(step_windows),
            "step_window_ms": step_ns / 1e6 if step_windows else None,
            "no_kernel_pct_in_steps": 100 * (step_ns - busy_in_steps) / step_ns if step_windows else None,
            "compute_union_ms": compute_ns / 1e6,
            "nccl_union_ms": comm_ns / 1e6,
            "nccl_compute_overlap_ms": overlap_ns / 1e6,
            "nccl_without_compute_ms": (comm_ns - overlap_ns) / 1e6,
        }
        for family in ("allreduce", "reducescatter", "allgather", "sendrecv", "broadcast", "other_nccl"):
            events = operations.get(family, [])
            row[family + "_calls"] = len(events)
            row[family + "_sum_ms"] = duration(events) / 1e6
        output.append(row)
    return output


def messages(path):
    dtype_bytes = {
        "BFloat16": 2, "Half": 2, "Float": 4, "Double": 8, "Long": 8,
        "Int": 4, "Byte": 1, "Bool": 1, "Char": 1,
    }
    counts = defaultdict(Counter)
    for event in json.loads(path.read_text())["traceEvents"]:
        if event.get("name") != "record_param_comms":
            continue
        args = event["args"]
        dtype = args["dtype"]
        operation = args["Collective name"]
        count = counts[(operation, dtype, args.get("Group size"), args.get("Rank"))]
        count["calls"] += 1
        if dtype in dtype_bytes:
            width = dtype_bytes[dtype]
            count["input_bytes"] += width * args["In msg nelems"]
            count["output_bytes"] += width * args["Out msg nelems"]
    if not counts:
        raise ValueError(f"No process group message records in {path}")
    return [
        {"trace": str(path), "operation": operation, "dtype": dtype, "group": group,
         "rank": rank, "calls": count["calls"], "input_bytes": count.get("input_bytes"),
         "output_bytes": count.get("output_bytes")}
        for (operation, dtype, group, rank), count in sorted(counts.items())
    ]


def write_csv(path, rows):
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, rows[0])
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("profiles", type=Path)
    parser.add_argument("--output", type=Path, default=Path("evidence/report"))
    parser.add_argument("--torch-trace", type=Path, action="append", default=[])
    args = parser.parse_args()
    rows = [row for path in sorted(args.profiles.glob("*/trace.sqlite")) for row in capture(path)]
    if not rows:
        parser.error(f"No Nsight SQLite files in {args.profiles}")
    args.output.mkdir(parents=True, exist_ok=True)
    write_csv(args.output / "communication_by_gpu.csv", rows)
    message_rows = [row for path in args.torch_trace for row in messages(path)]
    if message_rows:
        write_csv(args.output / "communication_payload.csv", message_rows)

    lines = [
        "# Communication traces", "",
        f"Source: `{args.profiles}`", "",
        "Nsight intervals use the union of CUDA kernel activity on each GPU. NCCL time",
        "without concurrent compute is a timeline observation, not a critical-path estimate.",
        "Gaps within Megatron NVTX optimizer steps include host launch, scheduling and GPU",
        "waits. SendRecv is a separate observation of pipeline traffic. GPU memcpy intervals",
        "are excluded from these kernel statistics. Torch profiler records the logical input",
        "and output payload sizes, which differ from PCIe wire bytes.", "",
        "| Run | GPUs | Avg NCCL ms/GPU | Avg NCCL with compute ms/GPU | Avg all-reduce calls/GPU | Avg SendRecv calls/GPU | Avg step time without kernels |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for tag in sorted({row["run"] for row in rows}):
        group = [row for row in rows if row["run"] == tag]
        idle = [row["no_kernel_pct_in_steps"] for row in group if row["no_kernel_pct_in_steps"] is not None]
        idle_str = f"{mean(idle):.2f}%" if idle else "—"
        lines.append(
            f"| {tag} | {len(group)} | {mean(r['nccl_union_ms'] for r in group):.1f} | "
            f"{mean(r['nccl_compute_overlap_ms'] for r in group):.1f} | "
            f"{mean(r['allreduce_calls'] for r in group):.1f} | "
            f"{mean(r['sendrecv_calls'] for r in group):.1f} | {idle_str} |"
        )
    (args.output / "communication.md").write_text("\n".join(lines) + "\n")
    print(f"Analyzed {len(rows)} device traces and {len(message_rows)} payload groups")


if __name__ == "__main__":
    main()
