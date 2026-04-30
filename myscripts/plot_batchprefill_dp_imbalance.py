"""
Plot DP imbalance for flashinfer BatchPrefill kernels from PyTorch trace files.

Usage:
    python3 myscripts/plot_batchprefill_dp_imbalance.py --trace-dir tmp/profiles/total_requests
"""

import argparse
import gzip
import json
import re
import statistics
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


KERNEL_KEY = "BatchPrefillWithPagedKVCacheKernel"


def load_kernel_events(trace_path: Path):
    with gzip.open(trace_path, "rt", errors="replace") as f:
        data = json.load(f)

    events = data if isinstance(data, list) else data.get("traceEvents", [])
    matched = [
        event
        for event in events
        if event.get("ph") == "X"
        and "dur" in event
        and KERNEL_KEY in event.get("name", "")
    ]
    matched.sort(key=lambda event: float(event.get("ts", 0)))
    return matched


def group_kernel_durations(events, group_size: int):
    groups = []
    aligned_count = len(events) - len(events) % group_size
    for index in range(0, aligned_count, group_size):
        chunk = events[index : index + group_size]
        groups.append(sum(float(event["dur"]) for event in chunk))
    return groups


def rolling_average(values, window: int):
    result = []
    total = 0.0
    queue = []
    for value in values:
        queue.append(value)
        total += value
        if len(queue) > window:
            total -= queue.pop(0)
        result.append(total / len(queue))
    return result


def percentile(values, pct: float):
    if not values:
        return 0.0
    sorted_values = sorted(values)
    index = int((pct / 100.0) * (len(sorted_values) - 1))
    return sorted_values[index]


def parse_traces(trace_dir: Path, group_size: int):
    files = sorted(trace_dir.glob("*.trace.json.gz"))
    by_dp = {}

    for trace_path in files:
        match = re.search(r"TP-(\d+)-DP-(\d+)-EP-(\d+)", trace_path.name)
        if not match:
            continue

        dp = int(match.group(2))
        events = load_kernel_events(trace_path)
        groups = group_kernel_durations(events, group_size)
        by_dp[dp] = {
            "file": trace_path.name,
            "event_count": len(events),
            "group_count": len(groups),
            "leftover": len(events) % group_size,
            "groups": groups,
        }

    if not by_dp:
        raise RuntimeError(f"No DP trace files found in {trace_dir}")

    missing = [dp for dp in range(4) if dp not in by_dp]
    if missing:
        raise RuntimeError(f"Expected DP0-DP3 traces, missing: {missing}")

    min_groups = min(info["group_count"] for info in by_dp.values())
    if min_groups == 0:
        raise RuntimeError(f"No {KERNEL_KEY} events found in {trace_dir}")

    return by_dp, min_groups


def compute_imbalance_rows(by_dp, min_groups: int):
    rows = []
    for group_index in range(min_groups):
        values = [by_dp[dp]["groups"][group_index] for dp in sorted(by_dp)]
        mean = sum(values) / len(values)
        max_value = max(values)
        min_value = min(values)
        std = statistics.pstdev(values)
        rows.append(
            {
                "group": group_index,
                "mean_us": mean,
                "max_us": max_value,
                "min_us": min_value,
                "std_us": std,
                "max_over_mean_minus_1": max_value / mean - 1 if mean else 0.0,
                "max_minus_min_over_mean": (max_value - min_value) / mean if mean else 0.0,
                "cv": std / mean if mean else 0.0,
            }
        )
    return rows


def write_summary(summary_path: Path, trace_dir: Path, group_size: int, by_dp, rows):
    with summary_path.open("w") as f:
        f.write(f"trace_dir: {trace_dir}\n")
        f.write(f"kernel: {KERNEL_KEY}\n")
        f.write(f"group_size: {group_size} kernel events per point\n")
        f.write(f"aligned_groups: {len(rows)}\n")

        for dp in sorted(by_dp):
            info = by_dp[dp]
            groups = info["groups"]
            total_ms = sum(groups) / 1e3
            avg_group_us = statistics.mean(groups) if groups else 0.0
            f.write(
                f"DP{dp}: file={info['file']}, hits={info['event_count']}, "
                f"groups={info['group_count']}, leftover={info['leftover']}, "
                f"total_ms={total_ms:.3f}, avg_group_us={avg_group_us:.3f}\n"
            )

        for key in ["max_over_mean_minus_1", "max_minus_min_over_mean", "cv"]:
            values = [row[key] for row in rows]
            f.write(
                f"{key}: mean={statistics.mean(values):.6f}, "
                f"p50={statistics.median(values):.6f}, "
                f"p95={percentile(values, 95):.6f}, "
                f"max={max(values):.6f}\n"
            )


def plot_imbalance(curve_path: Path, rows, group_size: int, rolling_window: int):
    x_values = [row["group"] for row in rows]
    imbalance_pct = [row["max_over_mean_minus_1"] * 100 for row in rows]

    fig, axis = plt.subplots(figsize=(12, 5.5))
    axis.plot(
        x_values,
        imbalance_pct,
        label="max/mean - 1 (%)",
        linewidth=1.0,
        alpha=0.55,
    )
    axis.plot(
        x_values,
        rolling_average(imbalance_pct, rolling_window),
        label=f"rolling {rolling_window} groups",
        linewidth=2.0,
    )
    axis.set_xlabel(f"Prefill group index ({group_size} kernel events per point)")
    axis.set_ylabel("Imbalance (%)")
    axis.set_title("DP imbalance for flashinfer BatchPrefillWithPagedKVCacheKernel")
    axis.grid(True, alpha=0.25)
    axis.legend()
    fig.tight_layout()
    fig.savefig(curve_path, dpi=180)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--trace-dir", required=True, help="Directory containing *.trace.json.gz files")
    parser.add_argument("--group-size", type=int, default=48, help="Kernel events per plotted point")
    parser.add_argument("--rolling-window", type=int, default=25, help="Rolling window for the trend line")
    args = parser.parse_args()

    trace_dir = Path(args.trace_dir).expanduser().resolve()
    by_dp, min_groups = parse_traces(trace_dir, args.group_size)
    rows = compute_imbalance_rows(by_dp, min_groups)

    curve_path = trace_dir / "batchprefill_dp_imbalance_curve.png"
    summary_path = trace_dir / "batchprefill_dp_imbalance_summary.txt"

    plot_imbalance(curve_path, rows, args.group_size, args.rolling_window)
    write_summary(summary_path, trace_dir, args.group_size, by_dp, rows)

    print(curve_path)
    print(summary_path)


if __name__ == "__main__":
    main()
