#!/usr/bin/env python3
"""Measure pipeline fill and drain using correlated Nsight GPU timestamps."""

import argparse
from bisect import bisect_right
from collections import defaultdict
from contextlib import closing
import csv
import json
from os.path import relpath
import re
import sqlite3
from pathlib import Path
from statistics import mean

from analyze_profiles import duration, intersection, merge


MARK = re.compile(r"project3/([a-z_]+)/dp(\d+)/tp(\d+)/pp(\d+)")
MODEL = {"forward_step", "backward_step"}
NS_PER_MS = 1_000_000


def collect(path):
    """Read ranges and CUDA activities from the same global Nsight timeline."""
    marks = defaultdict(list)
    start_times = {}
    placement = {}
    steps = defaultdict(list)
    computations = defaultdict(lambda: defaultdict(list))
    p2p_launches = defaultdict(list)
    devices = defaultdict(set)
    activity = defaultdict(list)
    sendrecv = defaultdict(list)

    with closing(sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True)) as db:
        for pid, start, end, label in db.execute(
            """SELECT globalTid >> 24, start, end, text FROM NVTX_EVENTS
            WHERE end > start AND (text='optimizer_step' OR text LIKE 'project3/%')
            ORDER BY start"""
        ):
            if label == "optimizer_step":
                steps[pid].append((start, end))
                continue
            match = MARK.fullmatch(label)
            if not match:
                raise ValueError(f"Unexpected pipeline range {label!r} in {path}")
            operation, *coords = match.groups()
            rank_coords = tuple(map(int, coords))
            if placement.setdefault(pid, rank_coords) != rank_coords:
                raise ValueError(f"Mixed rank coordinates for process {pid} in {path}")
            marks[pid].append((start, end, operation))
        if len(placement) != 8 or placement.keys() != steps.keys():
            raise ValueError(f"Expected eight profiled ranks in {path}")

        for pid, ranges in marks.items():
            if any(a[1] > b[0] for a, b in zip(ranges, ranges[1:])):
                raise ValueError(f"Overlapping schedule ranges for process {pid} in {path}")
            start_times[pid] = [start for start, _, _ in ranges]

        launches = {}
        for pid, correlation, start in db.execute(
            """SELECT r.globalTid >> 24, r.correlationId, MIN(r.start)
            FROM CUPTI_ACTIVITY_KIND_RUNTIME r JOIN StringIds s ON s.id=r.nameId
            WHERE s.value LIKE '%Launch%Kernel%'
            GROUP BY r.globalTid >> 24, r.correlationId"""
        ):
            launches[pid, correlation] = start

        for pid, gpu, begin, end, correlation, name in db.execute(
            """SELECT k.globalPid >> 24, k.deviceId, k.start, k.end, k.correlationId, s.value
            FROM CUPTI_ACTIVITY_KIND_KERNEL k JOIN StringIds s ON s.id=k.demangledName
            WHERE k.end > k.start"""
        ):
            if pid not in placement:
                continue
            devices[pid].add(gpu)
            activity[pid, gpu].append((begin, end))
            family = name.lower()
            if "nccl" in family and "sendrecv" in family:
                sendrecv[pid, gpu].append((begin, end))
            at = launches.get((pid, correlation))
            if at is None:
                continue
            index = bisect_right(start_times[pid], at) - 1
            if index < 0:
                continue
            mark_start, mark_end, operation = marks[pid][index]
            if at >= mark_end:
                continue
            if operation in MODEL and "nccl" not in family:
                computations[pid][mark_start].append((begin, end))
            if operation not in MODEL and "nccl" in family and "sendrecv" in family:
                p2p_launches[pid].append((mark_start, operation, begin, end))

        tables = {name for (name,) in db.execute("SELECT name FROM sqlite_master WHERE type='table'")}
        for operation in ("MEMCPY", "MEMSET"):
            table = f"CUPTI_ACTIVITY_KIND_{operation}"
            if table in tables:
                for pid, gpu, start, end in db.execute(
                    f"SELECT globalPid >> 24, deviceId, start, end FROM {table} WHERE end > start"
                ):
                    if pid in placement:
                        activity[pid, gpu].append((start, end))

    return marks, placement, steps, computations, p2p_launches, devices, activity, sendrecv


def analyze(path):
    marks, placement, steps, computations, p2p, devices, activity, sendrecv = collect(path)
    summary = json.loads((path.parent / "train/summary.json").read_text())
    expected_steps = summary["measured_steps"]
    expected_micro = summary["accumulation_steps"]
    timing = {}
    for pid, coordinates in sorted(placement.items()):
        if len(steps[pid]) != expected_steps or len(devices[pid]) != 1:
            raise ValueError(f"Expected {expected_steps} steps and one GPU for process {pid} in {path}")
        gpu, = devices[pid]
        for index, (step_start, step_end) in enumerate(steps[pid]):
            schedule = [(t, op) for t, end, op in marks[pid]
                        if step_start <= t < end <= step_end and op in MODEL]
            for operation in MODEL:
                matching = [t for t, op in schedule if op == operation]
                if len(matching) != expected_micro or any(len(computations[pid][t]) < 10 for t in matching):
                    raise ValueError(f"Missing microbatch markers or correlated kernels in {path}, GPU {gpu}")
            first_forward = next(t for t, op in schedule if op == "forward_step")
            last_backward = next(t for t, op in reversed(schedule) if op == "backward_step")
            all_model = merge(span for t, _ in schedule for span in computations[pid][t])
            timing[*coordinates, index] = {
                "pid": pid, "gpu": gpu, "step": (step_start, step_end),
                "first_forward": min(start for start, _ in computations[pid][first_forward]),
                "last_backward": max(end for _, end in computations[pid][last_backward]),
                "model": all_model,
                "p2p": [item for item in p2p[pid] if step_start <= item[0] < step_end],
            }

    activity = {key: merge(value) for key, value in activity.items()}
    sendrecv = {key: merge(value) for key, value in sendrecv.items()}
    rows = []
    for (dp, tp, pp, index), layer in sorted(timing.items()):
        group = [timing[dp, tp, stage, index] for stage in range(summary["pp"])]
        group_start = min(t["first_forward"] for t in group)
        group_end = max(t["last_backward"] for t in group)
        phases = {
            "fill": (group_start, layer["first_forward"]),
            "drain": (layer["last_backward"], group_end),
        }
        peer_wait_ns = 0
        if pp > 0:
            recv = min((begin, end) for _, op, begin, end in layer["p2p"] if op == "recv_forward")
            first_send = min(begin for _, op, begin, _ in group[pp-1]["p2p"] if op == "send_forward")
            wait_start = max(recv[0], phases["fill"][0])
            wait_end = min(recv[1], first_send, phases["fill"][1])
            peer_wait_ns = max(0, wait_end - wait_start)
        for phase, (start, end) in phases.items():
            key = layer["pid"], layer["gpu"]
            has_transfer = [(start_ns, end_ns) for _, op, start_ns, end_ns in layer["p2p"]
                            if op == ("recv_forward" if phase == "fill" else "send_backward")]
            window = [(start, end)]
            busy = intersection(window, activity[key])
            p2p_ns = intersection(window, sendrecv.get(key, []))
            boundary_p2p_ns = intersection(window, merge(has_transfer))
            model = intersection(window, layer["model"])
            if model or not 0 <= boundary_p2p_ns <= p2p_ns <= busy <= end-start:
                raise ValueError(f"Unexpected activity inside {phase} window in {path}, GPU {layer['gpu']}")
            wait_ns = peer_wait_ns if phase == "fill" else 0
            if wait_ns > boundary_p2p_ns:
                raise ValueError(f"Peer wait outside inbound P2P interval in {path}, GPU {layer['gpu']}")
            rows.append({
                "run": path.parent.name, "optimizer_step": summary["warmup_steps"] + index + 1,
                "gpu": layer["gpu"], "dp_rank": dp, "tp_rank": tp, "pp_stage": pp,
                "phase": phase, "start_ns": start, "end_ns": end,
                "window_ms": (end-start) / NS_PER_MS,
                "boundary_p2p_ms": boundary_p2p_ns / NS_PER_MS,
                "initial_recv_before_peer_send_ms": wait_ns / NS_PER_MS,
                "all_sendrecv_ms": p2p_ns / NS_PER_MS,
                "other_device_activity_ms": (busy-p2p_ns) / NS_PER_MS,
                "no_observed_device_activity_ms": (end-start-busy) / NS_PER_MS,
                "group_model_span_ms": (group_end-group_start) / NS_PER_MS,
                "window_pct_of_group_model_span": 100 * (end-start) / (group_end-group_start),
                "optimizer_host_window_ms": duration([layer["step"]]) / NS_PER_MS,
            })
    return rows


def write_report(directory, rows, output):
    with (output / "pipeline_gpu_windows.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)

    source = relpath(directory.resolve(), output.resolve())
    lines = [
        "# Nsight 流水线填充与排空",
        "",
        f"[原始 Nsight trace、启动命令与日志]({source}/) · [逐卡逐步数据](pipeline_gpu_windows.csv)",
        "",
        "单节点 8 卡。Qwen2.5 1.5B 和 7B 分别运行 TP2/PP1 和 TP2/PP2，",
        "全局 batch 32、microbatch 1、序列长度 2,048。每组预热 3 步，采集第 4–6 个优化器步。",
        "",
        "以进程 ID 和 correlation ID 对齐 CPU launch 与 GPU kernel，再用 launch 时间匹配",
        "每个前向、反向和 P2P NVTX 范围。反向 launch 包括同进程的 autograd worker 线程。",
        "每个 GPU 的首个前向起点与最后一个反向终点取对应范围内非 NCCL kernel 的 GPU 时间。",
        "",
        "对同一 DP 副本和 TP rank 的各 PP stage，填充窗口从组内最早的首前向 kernel",
        "起点到本 stage 的首前向 kernel 起点。排空窗口从本 stage 的最后反向 kernel",
        "终点到组内最晚的最后反向 kernel 终点。",
        "两个窗口内均检查本 stage 没有前向或反向计算 kernel。以 CUDA kernel、",
        "memcpy、memset 的时间并集统计设备活动，再用 NCCL SendRecv kernel 的区间并集",
        "计算其中点对点通信活动。首入站和末出站 P2P 指与相应 NVTX 调用匹配的区间，覆盖",
        "协议执行和 kernel 内可能的等待。空档还包括 host 发射、上下游 stage 执行和库调度。",
        "初次接收等待下界取接收 kernel 时间与对端发送 kernel 启动前的重合区间。",
        "这段时间接收已启动且对端尚未开始发送，设备视角能观察到对上游数据的等待。",
        "这些窗口量化了实际启动与收尾时差。PP1 单 stage 组的定义窗长为零。",
        "稳态依赖等待及流水排空同时发生的 DP 归约另外体现在完整 trace 中。",
        "",
        "| 运行 | PP stage | 阶段 | 窗口 ms | 窗口占组内前后向跨度 | 首入站/末出站 P2P ms | 初次接收等待下界 ms | 其他设备活动 ms | 未观察到设备活动 ms |",
        "|---|---:|---|---:|---:|---:|---:|---:|---:|",
    ]
    groups = sorted({(row["run"], row["pp_stage"], row["phase"]) for row in rows})
    for run, stage, phase in groups:
        matching = [row for row in rows if (row["run"], row["pp_stage"], row["phase"]) == (run, stage, phase)]
        keys = (
            "window_ms", "window_pct_of_group_model_span", "boundary_p2p_ms",
            "initial_recv_before_peer_send_ms", "other_device_activity_ms", "no_observed_device_activity_ms",
        )
        values = [mean(row[key] for row in matching) for key in keys]
        fields = [f"{value:.3f}%" if "pct" in key else f"{value:.3f}"
                  for key, value in zip(keys, values, strict=True)]
        lines.append(f"| {run} | {stage} | {phase} | " + " | ".join(fields) + " |")
    lines.extend([
        "", "表中各时长为该 stage 所有 GPU 和采集步的均值。实测窗口与依据 1F1B 理想模型",
        "计算的 5.88% 采用不同定义，完整测量窗口也包括本节点的实际阶段不均衡与通信开销。",
        "[理想调度气泡与通信张量大小](communication_and_pipeline.md)",
        "", "## 复现", "", "```bash", "bash scripts/run_pipeline_profiles.sh",
        f"python3 -B scripts/analyze_pipeline_profiles.py {directory}", "```", "",
    ])
    (output / "pipeline_gpu_timeline.md").write_text("\n".join(lines))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--output", type=Path, default=Path("evidence/report"))
    args = parser.parse_args()
    traces = sorted(args.directory.glob("*/trace.sqlite"))
    if len(traces) != 4:
        parser.error("Expected the four pipeline profiles produced by run_pipeline_profiles.sh")
    rows = [row for trace in traces for row in analyze(trace)]
    args.output.mkdir(parents=True, exist_ok=True)
    write_report(args.directory, rows, args.output)
    print(f"Measured {len(rows)} GPU-step boundary windows across {len(traces)} profiles")


if __name__ == "__main__":
    main()
