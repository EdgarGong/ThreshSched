#!/usr/bin/env python3
"""
Plot DP imbalance and running request concurrency from PyTorch trace files.

The default alignment is time-window based. This avoids the old fragile behavior
of grouping every 48 kernels per rank and then comparing group k across ranks.

Usage:
    python3 myscripts/plot_batchprefill_dp_imbalance.py \
        --trace-dir tmp/20260518/mooncake/total_tokens_20000
"""

import argparse
import gzip
import math
import re
import statistics
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


KERNEL_KEY = "BatchPrefillWithPagedKVCacheKernel"
DP_RE = re.compile(r"TP-(\d+)-DP-(\d+)-EP-(\d+)")
TS_RE = re.compile(r'"ts"\s*:\s*([0-9.]+)')
DUR_RE = re.compile(r'"dur"\s*:\s*([0-9.]+)')


def load_kernel_events(trace_path: Path):
    """Return sorted (ts_us, dur_us) for BatchPrefill kernel events.

    PyTorch traces are huge, so this intentionally avoids json.load().
    For kernel events in these traces, the line containing the kernel name is
    followed shortly by the line containing ts/dur.
    """
    events = []
    with gzip.open(trace_path, "rt", errors="replace") as f:
        for line in f:
            if KERNEL_KEY not in line or '"ph": "X"' not in line:
                continue

            event_text = line
            ts_match = TS_RE.search(event_text)
            dur_match = DUR_RE.search(event_text)

            # In PyTorch pretty traces, ts/dur are usually on the next line.
            # Read a small event-local tail instead of loading the whole JSON.
            for _ in range(8):
                if ts_match and dur_match:
                    break
                try:
                    next_line = next(f)
                except StopIteration:
                    break
                event_text += next_line
                ts_match = ts_match or TS_RE.search(next_line)
                dur_match = dur_match or DUR_RE.search(next_line)
                if next_line.strip() in {"}", "},"}:
                    break

            if ts_match and dur_match:
                events.append((float(ts_match.group(1)), float(dur_match.group(1))))

    events.sort(key=lambda item: item[0])
    return events


def rolling_average(values, window: int):
    values = [float(value) for value in values]
    result = []
    total = 0.0
    queue = []
    for value in values:
        queue.append(value)
        if math.isfinite(value):
            total += value
        if len(queue) > window:
            old = queue.pop(0)
            if math.isfinite(old):
                total -= old
        valid_count = sum(math.isfinite(item) for item in queue)
        result.append(total / valid_count if valid_count else math.nan)
    return result


def percentile(values, pct: float):
    if not values:
        return 0.0
    sorted_values = sorted(values)
    index = int((pct / 100.0) * (len(sorted_values) - 1))
    return sorted_values[index]


def discover_rank_traces(trace_dir: Path):
    by_dp = {}
    for trace_path in sorted(trace_dir.glob("*.trace.json.gz")):
        if trace_path.name.startswith("merged-"):
            continue
        match = DP_RE.search(trace_path.name)
        if not match:
            continue
        dp = int(match.group(2))
        by_dp[dp] = {"file": trace_path.name, "path": trace_path}

    if not by_dp:
        raise RuntimeError(f"No DP trace files found in {trace_dir}")

    missing = [dp for dp in range(4) if dp not in by_dp]
    if missing:
        raise RuntimeError(f"Expected DP0-DP3 traces, missing: {missing}")

    return by_dp


def build_time_aligned_buckets(by_dp, window_us: float, trim_windows: int):
    for dp, info in by_dp.items():
        events = load_kernel_events(info["path"])
        if not events:
            raise RuntimeError(f"No {KERNEL_KEY} events found in {info['file']}")

        info["events"] = events
        info["event_count"] = len(events)
        info["first_ts"] = events[0][0]
        info["last_end_ts"] = max(ts + dur for ts, dur in events)

    # Use only the common wall-clock overlap. This avoids profiler start/stop
    # boundary mismatch and prevents rank-kernel-index alignment errors.
    overlap_start = max(info["first_ts"] for info in by_dp.values())
    overlap_end = min(info["last_end_ts"] for info in by_dp.values())
    overlap_start += trim_windows * window_us
    overlap_end -= trim_windows * window_us

    if overlap_end <= overlap_start:
        raise RuntimeError(
            "No common trace overlap after trimming. Try a smaller --trim-windows."
        )

    bucket_count = int((overlap_end - overlap_start) // window_us)
    if bucket_count <= 0:
        raise RuntimeError("No complete time buckets. Try a smaller --window-ms.")

    for dp, info in by_dp.items():
        buckets = [0.0] * bucket_count
        hit_count = 0
        for ts, dur in info["events"]:
            end = ts + dur
            if end <= overlap_start or ts >= overlap_end:
                continue

            # Attribute the kernel to the bucket containing its start. The
            # kernel duration is much smaller than the default bucket width, so
            # splitting across bucket boundaries would not change the curve much.
            index = int((ts - overlap_start) // window_us)
            if 0 <= index < bucket_count:
                buckets[index] += dur
                hit_count += 1

        info["buckets"] = buckets
        info["overlap_event_count"] = hit_count
        info["bucket_count"] = bucket_count

    return overlap_start, overlap_end, bucket_count


def group_events_into_steps(events, layers_per_step: int):
    steps = []
    aligned_count = len(events) - len(events) % layers_per_step
    for index in range(0, aligned_count, layers_per_step):
        chunk = events[index : index + layers_per_step]
        start_ts = chunk[0][0]
        end_ts = max(ts + dur for ts, dur in chunk)
        steps.append(
            {
                "start_ts": start_ts,
                "end_ts": end_ts,
                "mid_ts": (start_ts + end_ts) / 2.0,
                "total_us": sum(dur for _, dur in chunk),
                "avg_kernel_us": sum(dur for _, dur in chunk) / len(chunk),
                "min_kernel_us": min(dur for _, dur in chunk),
            }
        )
    return steps


def build_step_midpoint_rows(
    by_dp,
    layers_per_step: int,
    max_match_gap_us: float,
    short_attention_us: float | None,
):
    """Build per-step rows by matching 48-layer step midpoints across ranks.

    We still use 48 BatchPrefill kernels to represent one model forward step,
    but the cross-rank alignment is based on timestamp, not group index.
    This avoids comparing DP0 group k with DP1 group k after profiler start/stop
    has shifted one rank by a few layers or steps.
    """
    for dp, info in by_dp.items():
        events = load_kernel_events(info["path"])
        if not events:
            raise RuntimeError(f"No {KERNEL_KEY} events found in {info['file']}")
        steps = group_events_into_steps(events, layers_per_step)
        if not steps:
            raise RuntimeError(
                f"Not enough {KERNEL_KEY} events for one step in {info['file']}"
            )
        info["events"] = events
        info["steps"] = steps
        info["event_count"] = len(events)
        info["step_count"] = len(steps)

    overlap_start = max(info["steps"][0]["mid_ts"] for info in by_dp.values())
    overlap_end = min(info["steps"][-1]["mid_ts"] for info in by_dp.values())
    if overlap_end <= overlap_start:
        raise RuntimeError("No common step-midpoint overlap across ranks.")

    # Use the rank with the fewest steps as anchor to avoid extrapolating rows
    # that another rank never captured.
    anchor_dp = min(by_dp, key=lambda dp: by_dp[dp]["step_count"])
    anchor_steps = [
        step
        for step in by_dp[anchor_dp]["steps"]
        if overlap_start <= step["mid_ts"] <= overlap_end
    ]

    cursors = {dp: 0 for dp in by_dp}
    rows = []
    dropped = 0
    for anchor_index, anchor_step in enumerate(anchor_steps):
        target_ts = anchor_step["mid_ts"]
        values = []
        avg_kernel_values = []
        min_kernel_values = []
        matched_indices = {}
        ok = True

        for dp in sorted(by_dp):
            steps = by_dp[dp]["steps"]
            cursor = cursors[dp]
            while (
                cursor + 1 < len(steps)
                and abs(steps[cursor + 1]["mid_ts"] - target_ts)
                <= abs(steps[cursor]["mid_ts"] - target_ts)
            ):
                cursor += 1

            gap = abs(steps[cursor]["mid_ts"] - target_ts)
            if gap > max_match_gap_us:
                ok = False
                break

            cursors[dp] = cursor
            matched_indices[dp] = cursor
            step = steps[cursor]
            values.append(step["total_us"])
            avg_kernel_values.append(step["avg_kernel_us"])
            min_kernel_values.append(step["min_kernel_us"])

        if not ok:
            dropped += 1
            continue

        mean = sum(values) / len(values)
        max_value = max(values)
        min_value = min(values)
        std = statistics.pstdev(values)
        short_attention = (
            short_attention_us is not None
            and any(value < short_attention_us for value in avg_kernel_values)
        )
        rows.append(
            {
                "bucket": len(rows),
                "anchor_step": anchor_index,
                "anchor_dp": anchor_dp,
                "matched_indices": matched_indices,
                "active_ranks": len(values),
                "mean_us": mean,
                "max_us": max_value,
                "min_us": min_value,
                "std_us": std,
                "short_attention": short_attention,
                "min_avg_kernel_us": min(avg_kernel_values),
                "min_kernel_us": min(min_kernel_values),
                "max_over_mean_minus_1": (
                    math.nan if short_attention else max_value / mean - 1 if mean else 0.0
                ),
                "max_minus_min_over_mean": (
                    math.nan
                    if short_attention
                    else (max_value - min_value) / mean if mean else 0.0
                ),
                "cv": math.nan if short_attention else std / mean if mean else 0.0,
            }
        )

    if not rows:
        raise RuntimeError(
            "No timestamp-matched steps found. Try a larger --max-match-gap-ms."
        )

    return rows, anchor_dp, dropped, overlap_start, overlap_end


def compute_imbalance_rows(
    by_dp,
    bucket_count: int,
    drop_empty: bool,
    short_attention_us: float | None,
):
    rows = []
    for bucket_index in range(bucket_count):
        values = [by_dp[dp]["buckets"][bucket_index] for dp in sorted(by_dp)]
        active_count = sum(value > 0 for value in values)
        if drop_empty and active_count < len(values):
            continue

        mean = sum(values) / len(values)
        max_value = max(values)
        min_value = min(values)
        std = statistics.pstdev(values)
        short_attention = (
            short_attention_us is not None
            and any(0 < value < short_attention_us for value in values)
        )
        rows.append(
            {
                "bucket": bucket_index,
                "active_ranks": active_count,
                "mean_us": mean,
                "max_us": max_value,
                "min_us": min_value,
                "std_us": std,
                "short_attention": short_attention,
                "max_over_mean_minus_1": (
                    math.nan if short_attention else max_value / mean - 1 if mean else 0.0
                ),
                "max_minus_min_over_mean": (
                    math.nan
                    if short_attention
                    else (max_value - min_value) / mean if mean else 0.0
                ),
                "cv": math.nan if short_attention else std / mean if mean else 0.0,
            }
        )
    return rows


def finite_values(rows, key: str):
    return [row[key] for row in rows if math.isfinite(row[key])]


def write_summary(
    summary_path: Path,
    trace_dir: Path,
    align_by: str,
    window_us: float,
    trim_windows: int,
    drop_empty: bool,
    overlap_start: float,
    overlap_end: float,
    by_dp,
    rows,
    layers_per_step: int | None = None,
    max_match_gap_us: float | None = None,
    anchor_dp: int | None = None,
    dropped_steps: int | None = None,
    short_attention_us: float | None = None,
):
    with summary_path.open("w") as f:
        f.write(f"trace_dir: {trace_dir}\n")
        f.write(f"kernel: {KERNEL_KEY}\n")
        f.write(f"align_by: {align_by}\n")
        if align_by == "time_window":
            f.write(f"window_ms: {window_us / 1000.0:.3f}\n")
            f.write(f"trim_windows_each_side: {trim_windows}\n")
            f.write(f"drop_empty_windows: {drop_empty}\n")
        else:
            f.write(f"layers_per_step: {layers_per_step}\n")
            f.write(f"max_match_gap_ms: {max_match_gap_us / 1000.0:.3f}\n")
            f.write(f"anchor_dp: DP{anchor_dp}\n")
            f.write(f"dropped_anchor_steps: {dropped_steps}\n")
        f.write(f"common_overlap_ms: {(overlap_end - overlap_start) / 1000.0:.3f}\n")
        f.write(f"aligned_points: {len(rows)}\n")
        skipped_rows = [row for row in rows if row.get("short_attention")]
        f.write(f"short_attention_filter_us: {short_attention_us}\n")
        f.write(
            f"short_attention_skipped_points: {len(skipped_rows)} "
            f"({len(skipped_rows) / len(rows) * 100.0 if rows else 0.0:.2f}%)\n"
        )

        for dp in sorted(by_dp):
            info = by_dp[dp]
            if align_by == "time_window":
                total_ms = sum(info["buckets"]) / 1e3
                avg_value_us = (
                    statistics.mean(info["buckets"]) if info["buckets"] else 0.0
                )
                extra = (
                    f"overlap_hits={info['overlap_event_count']}, "
                    f"windows={info['bucket_count']}, total_ms={total_ms:.3f}, "
                    f"avg_window_us={avg_value_us:.3f}"
                )
            else:
                totals = [step["total_us"] for step in info["steps"]]
                total_ms = sum(totals) / 1e3
                avg_value_us = statistics.mean(totals) if totals else 0.0
                extra = (
                    f"steps={info['step_count']}, total_ms={total_ms:.3f}, "
                    f"avg_step_us={avg_value_us:.3f}"
                )
            f.write(
                f"DP{dp}: file={info['file']}, hits={info['event_count']}, "
                f"{extra}\n"
            )

        for key in ["max_over_mean_minus_1", "max_minus_min_over_mean", "cv"]:
            values = finite_values(rows, key)
            if values:
                f.write(
                    f"{key}: mean={statistics.mean(values):.6f}, "
                    f"p50={statistics.median(values):.6f}, "
                    f"p95={percentile(values, 95):.6f}, "
                    f"max={max(values):.6f}\n"
                )
            else:
                f.write(f"{key}: no valid points after filtering\n")

        f.write("\nconcurrency_markers:\n")
        if not all_concurrency_markers(by_dp):
            f.write(f"  no {CONCURRENCY_PREFIX} markers found\n")
            return

        for dp in sorted(by_dp):
            markers = by_dp[dp]["concurrency_markers"]
            running_reqs = [marker["running_reqs"] for marker in markers]
            batch_reqs = [marker["batch_reqs"] for marker in markers]
            if not markers:
                f.write(f"  DP{dp}: count=0\n")
                continue
            f.write(
                f"  DP{dp}: count={len(markers)}, "
                f"running_mean={statistics.mean(running_reqs):.3f}, "
                f"running_p50={statistics.median(running_reqs):.3f}, "
                f"running_p95={percentile(running_reqs, 95):.3f}, "
                f"running_max={max(running_reqs)}, "
                f"batch_mean={statistics.mean(batch_reqs):.3f}, "
                f"batch_max={max(batch_reqs)}\n"
            )


def plot_imbalance(
    curve_path: Path, rows, align_by: str, window_ms: float, rolling_window: int
):
    if align_by == "time_window":
        x_values = [row["bucket"] * window_ms for row in rows]
        xlabel = f"Time in common overlap (ms), window={window_ms:g} ms"
    else:
        x_values = [row["bucket"] for row in rows]
        xlabel = "Timestamp-matched decode step index"
    imbalance_pct = [row["max_over_mean_minus_1"] * 100 for row in rows]
    skipped = [bool(row.get("short_attention")) for row in rows]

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
        label=f"rolling {rolling_window} windows",
        linewidth=2.0,
    )
    if any(skipped):
        finite_y = [value for value in imbalance_pct if math.isfinite(value)]
        marker_y = min(finite_y) if finite_y else 0.0
        axis.scatter(
            [x for x, skip in zip(x_values, skipped) if skip],
            [marker_y] * sum(skipped),
            s=3,
            alpha=0.25,
            color="gray",
            label="skipped short attention",
        )
    axis.set_xlabel(xlabel)
    axis.set_ylabel("Imbalance (%)")
    axis.set_title("DP imbalance for flashinfer BatchPrefillWithPagedKVCacheKernel")
    axis.grid(True, alpha=0.25)
    axis.legend()
    fig.tight_layout()
    fig.savefig(curve_path, dpi=180)
    plt.close(fig)


def plot_concurrency(curve_path: Path, by_dp):
    markers = all_concurrency_markers(by_dp)
    if not markers:
        return False

    base_ts = min(marker["ts"] for marker in markers)
    fig, axis = plt.subplots(figsize=(12, 5.5))
    for dp in sorted(by_dp):
        dp_markers = by_dp[dp]["concurrency_markers"]
        if not dp_markers:
            continue
        x_values = [(marker["ts"] - base_ts) / 1e6 for marker in dp_markers]
        y_values = [marker["running_reqs"] for marker in dp_markers]
        axis.step(x_values, y_values, where="post", label=f"DP{dp}", linewidth=1.4)

    axis.set_xlabel("Trace time (s)")
    axis.set_ylabel("Running requests")
    axis.set_title("SGLang running request concurrency from profiler markers")
    axis.grid(True, alpha=0.25)
    axis.legend(ncol=4)
    fig.tight_layout()
    fig.savefig(curve_path, dpi=180)
    plt.close(fig)
    return True


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--trace-dir", required=True, help="Directory containing *.trace.json.gz files"
    )
    parser.add_argument(
        "--align-by",
        choices=["step_midpoint", "time_window"],
        default="step_midpoint",
        help=(
            "step_midpoint: group one step by 48 BatchPrefill kernels per rank "
            "and align steps by timestamp midpoint; time_window: sum kernels in "
            "common wall-clock windows. Default: step_midpoint"
        ),
    )
    parser.add_argument(
        "--window-ms",
        type=float,
        default=50.0,
        help="Wall-clock window for --align-by time_window. Default: 50ms",
    )
    parser.add_argument(
        "--layers-per-step",
        type=int,
        default=48,
        help="BatchPrefill kernels per model forward step. Default: 48",
    )
    parser.add_argument(
        "--max-match-gap-ms",
        type=float,
        default=25.0,
        help="Max timestamp gap when matching per-step groups. Default: 25ms",
    )
    parser.add_argument(
        "--trim-windows",
        type=int,
        default=1,
        help="Drop this many windows at each side of the common overlap. Default: 1",
    )
    parser.add_argument(
        "--keep-empty-windows",
        action="store_true",
        help="Keep windows where at least one rank has no BatchPrefill event.",
    )
    parser.add_argument(
        "--rolling-window",
        type=int,
        default=25,
        help="Rolling window for the trend line. Default: 25 windows",
    )
    parser.add_argument(
        "--short-attention-us",
        type=float,
        default=30.0,
        help=(
            "Skip imbalance for aligned points where any rank's average "
            "per-layer BatchPrefill duration is below this threshold. The "
            "point stays on the x-axis as a gap. Use <=0 to disable. "
            "Default: 30us"
        ),
    )
    args = parser.parse_args()

    trace_dir = Path(args.trace_dir).expanduser().resolve()
    window_us = args.window_ms * 1000.0
    short_attention_us = (
        args.short_attention_us if args.short_attention_us > 0 else None
    )
    by_dp = discover_rank_traces(trace_dir)
    if args.align_by == "time_window":
        overlap_start, overlap_end, bucket_count = build_time_aligned_buckets(
            by_dp, window_us, args.trim_windows
        )
        rows = compute_imbalance_rows(
            by_dp,
            bucket_count,
            drop_empty=not args.keep_empty_windows,
            short_attention_us=short_attention_us,
        )
        anchor_dp = None
        dropped_steps = None
    else:
        rows, anchor_dp, dropped_steps, overlap_start, overlap_end = (
            build_step_midpoint_rows(
                by_dp,
                args.layers_per_step,
                args.max_match_gap_ms * 1000.0,
                short_attention_us,
            )
        )
    if not rows:
        raise RuntimeError("No aligned non-empty windows found.")

    curve_path = trace_dir / "batchprefill_dp_imbalance_curve.png"
    concurrency_curve_path = trace_dir / "batchprefill_running_req_curve.png"
    summary_path = trace_dir / "batchprefill_dp_imbalance_summary.txt"

    plot_imbalance(curve_path, rows, args.align_by, args.window_ms, args.rolling_window)
    write_summary(
        summary_path,
        trace_dir,
        args.align_by,
        window_us,
        args.trim_windows,
        not args.keep_empty_windows,
        overlap_start,
        overlap_end,
        by_dp,
        rows,
        args.layers_per_step,
        args.max_match_gap_ms * 1000.0,
        anchor_dp,
        dropped_steps,
        short_attention_us,
    )

    print(curve_path)
    if has_concurrency:
        print(concurrency_curve_path)
    print(summary_path)


if __name__ == "__main__":
    main()
