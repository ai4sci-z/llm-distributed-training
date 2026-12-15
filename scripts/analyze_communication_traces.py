#!/usr/bin/env python3
"""Summarize logical process-group payloads and observed pipeline schedules."""

import argparse
from collections import Counter, defaultdict
import csv
import json
from pathlib import Path
from statistics import mean


DTYPE_BYTES = {
    "BFloat16": 2, "Half": 2, "Float": 4, "Double": 8, "Long": 8,
    "Int": 4, "Short": 2, "Byte": 1, "Bool": 1, "Char": 1,
}
COORDINATES = ("tp", "dp", "pp")


def read_json(path):
    return json.loads(path.read_text())


def ranks_from_args(args):
    ranks = args.get("Process Group Ranks", [])
    return json.loads(ranks) if isinstance(ranks, str) else ranks


def axis_for(ranks, placements):
    if not placements:
        return "dp"
    if len(ranks) < 2 or any(rank not in placements for rank in ranks):
        return "unknown"
    varying = [axis for axis in COORDINATES if len({placements[rank][axis] for rank in ranks}) > 1]
    return "+".join(varying) if varying else "unknown"


def payload_rows(run, traces):
    placements = {doc["rank"]: doc["placement"] for doc in traces if doc["placement"] is not None}
    for doc in traces:
        counter = defaultdict(Counter)
        for event in doc["events"]:
            if event["name"] != "record_param_comms":
                continue
            args = event["args"]
            operation = args["Collective name"]
            if operation == "wait":
                continue
            ranks = ranks_from_args(args)
            dtype = args["dtype"]
            width = DTYPE_BYTES[dtype]
            key = (operation, dtype, args["Group size"], tuple(ranks), args["Process Group Name"],
                   args.get("Process Group Description", ""))
            count = counter[key]
            count["calls"] += 1
            count["input_bytes"] += width * args["In msg nelems"]
            count["output_bytes"] += width * args["Out msg nelems"]
        if not counter:
            raise ValueError(f"No payload rows for rank {doc['rank']} in {run}")
        for (op, dtype, size, ranks, group, description), count in sorted(counter.items()):
            yield {"run": run, "rank": doc["rank"], "axis": axis_for(ranks, placements),
                   "operation": op, "dtype": dtype, "group_size": size, "group_id": group,
                   "group_description": description, "group_ranks": json.dumps(ranks), **count}


def schedule_rows(run, config, summary, traces):
    if summary["framework"] != "megatron-core":
        return []
    nr_stages = config["pp"]
    nr_micro = summary["accumulation_steps"]
    expected_ideal_bubble = (nr_stages - 1) / (nr_micro + nr_stages - 1)
    rows = []
    for doc in traces:
        placement = doc["placement"]
        stage = placement["pp"]
        trace = sorted((event for event in doc["events"] if event["name"].startswith("pipeline/")),
                       key=lambda event: event["ts"])
        sequence = "".join({"pipeline/forward": "F", "pipeline/backward": "B"}[event["name"]]
                           for event in trace)
        warmup = min(nr_stages - stage - 1, nr_micro)
        expected = "F" * warmup + "FB" * (nr_micro - warmup) + "B" * warmup
        if sequence != expected:
            raise ValueError(f"{run} rank {doc['rank']} schedule {sequence!r}, expected {expected!r}")
        rows.append({
            "run": run, "rank": doc["rank"], **placement, "microbatches": nr_micro,
            "warmup_forwards": warmup, "steady_fb_pairs": nr_micro - warmup,
            "cooldown_backwards": warmup, "observed_order": sequence,
            "first_compute_launch_us": trace[0]["ts"],
            "last_compute_return_us": trace[-1]["ts"] + trace[-1]["dur"],
            "ideal_fill_drain_bubble_pct": 100 * expected_ideal_bubble,
        })
    return rows


def write_csv(path, rows):
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, rows[0])
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("--output", type=Path, default=Path("evidence/report"))
    args = parser.parse_args()
    payload, schedule = [], []
    for path in sorted(args.source.glob("*/summary.json")):
        run_dir = path.parent
        summary = read_json(path)
        config = read_json(run_dir / "config.json")
        traces = [read_json(trace) for trace in sorted(run_dir.glob("comm-rank-*.json"))]
        if sorted(doc["rank"] for doc in traces) != list(range(summary["world_size"])):
            raise ValueError(f"{run_dir} does not have exactly one trace for each rank")
        if summary["measured_steps"] != 1:
            raise ValueError(f"{run_dir} must contain exactly one measured step")
        payload.extend(payload_rows(run_dir.name, traces))
        schedule.extend(schedule_rows(run_dir.name, config, summary, traces))
    if not payload or not schedule:
        parser.error(f"No complete payload or pipeline schedule under {args.source}")
    args.output.mkdir(parents=True, exist_ok=True)
    write_csv(args.output / "communication_logical_bytes.csv", payload)
    write_csv(args.output / "pipeline_schedule.csv", schedule)

    by_run = defaultdict(lambda: defaultdict(Counter))
    for row in payload:
        key = (row["axis"], row["operation"])
        rank_bytes = by_run[row["run"]][(row["rank"], key)]
        rank_bytes.update({col: row[col] for col in ("calls", "input_bytes", "output_bytes")})
    lines = [
        "# 通信张量字节数与流水线调度", "",
        f"[原始记录、逐组命令、训练日志和拓扑](../communication/{args.source.name}/)。每组用 8 张卡，对 2 个训练 step 预热后记录 1 个 optimizer step。",
        "预训练 checkpoint、序列长度 2,048、global batch 32、microbatch 1 与主矩阵一致。",
        "此表使用跟踪运行验证通信行为，吞吐与显存比较使用主矩阵。", "",
        "第一条命令采集新记录并打印产物目录。第二条复算当前批次，汇总新批次时填入实际产物目录。", "",
        "```bash", "bash scripts/run_communication_traces.sh",
        f"python3 scripts/analyze_communication_traces.py {args.source}", "```", "",
        "## 通信张量大小", "",
        "输入与输出字节数由 PyTorch `record_param_comms` 的元素数乘 dtype 宽度得到。",
        "每个通信 API 分别报告输入和输出张量，表内两列分别可加总。",
        "物理 PCIe 链路流量、NCCL 分块及链路重传要用链路计数器验证。",
        "`wait` 是同步事件，已从 payload 汇总里排除。各轴通过通信组里的 rank 坐标判断。",
        "例如，PP 轴可包含流水线点对点操作以及跨首尾 stage 的共享权重梯度归约。", "",
        "| 运行 | 通信轴 | API | 参与 rank 数 | 调用数/rank | 输入 GiB/rank | 输出 GiB/rank |",
        "|---|---|---|---:|---:|---:|---:|",
    ]
    for run, per_rank in sorted(by_run.items()):
        keys = sorted({key for _, key in per_rank})
        for axis, op in keys:
            group = [value for (_, key), value in per_rank.items() if key == (axis, op)]
            calls = mean(row["calls"] for row in group)
            input_gib = mean(row["input_bytes"] for row in group) / (2**30)
            output_gib = mean(row["output_bytes"] for row in group) / (2**30)
            lines.append(f"| {run} | {axis} | `{op}` | {len(group)} | {calls:.1f} | {input_gib:.6f} | {output_gib:.6f} |")
    lines.extend([
        "", "每个 rank 的原始组 ID、实际 dtype 和整数字节数见 [communication_logical_bytes.csv](communication_logical_bytes.csv)。",
        "7B ZeRO-2 每步 AllReduce 逻辑输入约为 ZeRO-1 的四倍，符合当前配置的四次梯度累积。",
        "DeepSpeed 0.20.1 的 `stage_1_and_2.py` 在该配置下经 `allreduce_and_scatter` 发起 AllReduce，",
        "再把归约结果复制到本 rank 拥有的梯度分区。7B ZeRO-3 的跟踪则直接记录到 `_reduce_scatter_base`。",
        "TP2/PP2 每条流水线激活或梯度消息为 `2,048 × 1 × 1,536 × 2` 字节，即 6 MiB。",
        "每个 rank 在一个 optimizer step 分别发送和接收 16 条，单向各 96 MiB。PyTorch 把相同张量大小写入 P2P 事件的输入和输出字段。",
        "GPU kernel 活动区间和时间重叠见 [Nsight 分析](communication.md)。", "",
        "## 流水线预热与排空", "",
        "`F`/`B` 来自 Megatron 对每个 microbatch 执行的前向/反向 Python 调度范围。",
        "各 stage 在进入和离开 1F1B 稳态时实际执行的顺序如下。", "",
        "| 运行 | PP stage | 每 stage microbatch 数 | 预热 F | 稳态 FB | 排空 B | 观察顺序 | 理想调度气泡 |",
        "|---|---:|---:|---:|---:|---:|---|---:|",
    ])
    for run, stage in sorted({(row["run"], row["pp"]) for row in schedule}):
        row = next(row for row in schedule if row["run"] == run and row["pp"] == stage)
        lines.append(f"| {run} | {stage} | {row['microbatches']} | {row['warmup_forwards']} | "
                     f"{row['steady_fb_pairs']} | {row['cooldown_backwards']} | `{row['observed_order']}` | "
                     f"{row['ideal_fill_drain_bubble_pct']:.2f}% |")
    lines.extend([
        "", "均衡 stage、无通信开销模型下，令流水线 stage 数为 `p`，每个 DP 副本的 microbatch 数为 `m`。",
        "前向和反向的填充与排空合计需要等效 `p−1` 对计算时隙，因此理想调度气泡比例为 `(p−1)/(m+p−1)`。",
        "该比例采用经记录验证的调度结构。实际 GPU 等待时间还受到各 stage 计算差异、P2P、TP/DP 集合通信和 host 发射影响。",
        "[pipeline_schedule.csv](pipeline_schedule.csv) 记录各 rank 的顺序和 CPU 端范围时间戳。",
    ])
    (args.output / "communication_and_pipeline.md").write_text("\n".join(lines) + "\n")
    print(f"Analyzed {len(payload)} payload groups across {len(by_run)} configurations and {len(schedule)} pipeline rank schedules")


if __name__ == "__main__":
    main()
