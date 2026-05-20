#!/usr/bin/env python3
"""
Plot per-DP-rank decode metrics from an SGLang server log.

Example:
    python3 myscripts/plot_decode_rank_metrics.py \
        tmp/profiles_gpy_0507/shareGPT/total_tokens/5.7-15:11

By default the x-axis is step, i.e. the number in "Decode batch [step]".
"""

import argparse
import math
import re
from collections import defaultdict
from datetime import datetime
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


DECODE_RE = re.compile(
    r"\[(?P<time>\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2})"
    r"(?:\s+DP(?P<dp_rank>\d+))?"
    r"(?:\s+TP(?P<tp_rank>\d+))?"
    r"(?:\s+EP(?P<ep_rank>\d+))?"
    r"(?:\s+PP(?P<pp_rank>\d+))?"
    r"\]\s+"
    r"Decode batch(?: \[(?P<batch_id>\d+)\])?,\s+"
    r"#running-req:\s*(?P<bs>\d+),\s+"
    r"(?:(?:#token:\s*(?P<tokens>\d+))|(?:#full token:\s*(?P<full_tokens>\d+)))"
)


COLORS = ["#4c72b0", "#dd8452", "#55a868", "#c44e52"]
STOP_PROFILING_RE = re.compile(r"\bStop profiling\b", re.IGNORECASE)
MAX_SEQ_LEN_RE = re.compile(r"\bmax_seq_len:\s*(\d+)")
AVG_SEQ_LEN_RE = re.compile(r"\bavg_seq_len:\s*(\d+)")


def parse_log(log_path: Path, stop_at_profile_end: bool):
    rows = []
    stop_line_no = None
    with log_path.open("r", errors="replace") as f:
        for line_no, line in enumerate(f, start=1):
            if stop_at_profile_end and STOP_PROFILING_RE.search(line):
                stop_line_no = line_no
                break

            match = DECODE_RE.search(line)
            if not match:
                continue

            info = match.groupdict()
            dp_rank = info["dp_rank"]
            if dp_rank is None:
                continue

            bs = int(info["bs"])
            tokens = info["tokens"] or info["full_tokens"]
            max_seq_len_match = MAX_SEQ_LEN_RE.search(line)
            avg_seq_len_match = AVG_SEQ_LEN_RE.search(line)
            row = {
                "line_no": line_no,
                "time": datetime.strptime(info["time"], "%Y-%m-%d %H:%M:%S"),
                "dp_rank": int(dp_rank),
                "batch_id": int(info["batch_id"]) if info["batch_id"] else None,
                "bs": bs,
                "total_tokens": int(tokens),
                "max_seq_len": int(max_seq_len_match.group(1))
                if max_seq_len_match
                else None,
                "avg_seq_len": int(avg_seq_len_match.group(1))
                if avg_seq_len_match
                else None,
            }
            rows.append(row)
    return rows, stop_line_no


def fill_seq_len_fallback(rows):
    has_real_max = any(row["max_seq_len"] is not None for row in rows)
    if has_real_max:
        return "max_seq_len", "Max Seq Len", False

    for row in rows:
        if row["avg_seq_len"] is not None:
            row["max_seq_len"] = row["avg_seq_len"]
        elif row["bs"] > 0:
            row["max_seq_len"] = math.ceil(row["total_tokens"] / row["bs"])
        else:
            row["max_seq_len"] = 0
    return "max_seq_len", "Seq Len (avg estimate)", True


def group_by_rank(rows, ranks):
    rank_rows = defaultdict(list)
    for row in rows:
        if row["dp_rank"] in ranks:
            rank_rows[row["dp_rank"]].append(row)

    for rank in rank_rows:
        rank_rows[rank].sort(key=lambda item: (item["time"], item["line_no"]))
    return rank_rows


def plot_metric(rank_rows, ranks, metric, ylabel, title, out_path, x_axis):
    fig, ax = plt.subplots(figsize=(12, 5.5))
    first_time = min(row["time"] for rows in rank_rows.values() for row in rows)

    for color_index, rank in enumerate(ranks):
        rows = rank_rows.get(rank, [])
        if not rows:
            continue

        if x_axis == "sample":
            x_values = list(range(len(rows)))
            xlabel = "Sample"
        elif x_axis == "step":
            x_values = [
                row["batch_id"] if row["batch_id"] is not None else index
                for index, row in enumerate(rows)
            ]
            xlabel = "Step"
        elif x_axis == "batch":
            x_values = [
                row["batch_id"] if row["batch_id"] is not None else index
                for index, row in enumerate(rows)
            ]
            xlabel = "Decode batch id"
        else:
            x_values = [(row["time"] - first_time).total_seconds() for row in rows]
            xlabel = "Time since first decode log (s)"

        y_values = [row[metric] for row in rows]
        ax.plot(
            x_values,
            y_values,
            label=f"DP{rank}",
            color=COLORS[color_index % len(COLORS)],
            linewidth=1.2,
            alpha=0.9,
        )

    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.grid(True, alpha=0.25)
    ax.legend(ncol=min(len(ranks), 4))
    fig.tight_layout()
    fig.savefig(out_path, dpi=180)
    plt.close(fig)


def write_summary(summary_path: Path, rank_rows, ranks, seq_len_fallback_used, stop_line_no):
    with summary_path.open("w") as f:
        f.write(f"seq_len_fallback_used: {seq_len_fallback_used}\n")
        f.write(f"stop_at_first_stop_profiling_line: {stop_line_no or 'not found'}\n")
        for rank in ranks:
            rows = rank_rows.get(rank, [])
            if not rows:
                f.write(f"DP{rank}: no decode rows\n")
                continue
            f.write(
                f"DP{rank}: points={len(rows)}, "
                f"tokens_min={min(row['total_tokens'] for row in rows)}, "
                f"tokens_max={max(row['total_tokens'] for row in rows)}, "
                f"bs_min={min(row['bs'] for row in rows)}, "
                f"bs_max={max(row['bs'] for row in rows)}, "
                f"seq_len_min={min(row['max_seq_len'] for row in rows)}, "
                f"seq_len_max={max(row['max_seq_len'] for row in rows)}\n"
            )


def main():
    parser = argparse.ArgumentParser(
        description="Plot total tokens, max seq len, and BS curves for DP ranks."
    )
    parser.add_argument("log", help="SGLang server log path")
    parser.add_argument(
        "--out-dir",
        help="Output directory. Defaults to a plot_decode_rank_metrics directory next to the log.",
    )
    parser.add_argument(
        "--ranks",
        default="0,1,2,3",
        help="Comma-separated DP ranks to plot. Default: 0,1,2,3",
    )
    parser.add_argument(
        "--x-axis",
        choices=["step", "sample", "time", "batch"],
        default="step",
        help="Use Decode batch [step], sample index, elapsed time, or decode batch id as x-axis. Default: step",
    )
    parser.add_argument(
        "--include-after-stop-profiling",
        action="store_true",
        help="Do not stop parsing at the first 'Stop profiling' log line.",
    )
    args = parser.parse_args()

    log_path = Path(args.log).expanduser().resolve()
    out_dir = (
        Path(args.out_dir).expanduser().resolve()
        if args.out_dir
        else log_path.parent / "decode_rank_metrics"
    )
    out_dir.mkdir(parents=True, exist_ok=True)
    ranks = [int(item) for item in args.ranks.split(",") if item.strip()]

    rows, stop_line_no = parse_log(
        log_path, stop_at_profile_end=not args.include_after_stop_profiling
    )
    if not rows:
        raise RuntimeError(f"No decode metric rows found in {log_path}")

    _, seq_len_label, seq_len_fallback_used = fill_seq_len_fallback(rows)
    rank_rows = group_by_rank(rows, ranks)
    if not any(rank_rows.values()):
        raise RuntimeError(f"No rows found for ranks {ranks} in {log_path}")

    plots = [
        (
            "total_tokens",
            "Total Tokens",
            "Total tokens per DP rank",
            out_dir / "total_tokens.png",
        ),
        (
            "max_seq_len",
            seq_len_label,
            f"{seq_len_label} per DP rank",
            out_dir / "max_seq_len.png",
        ),
        ("bs", "BS", "Batch size per DP rank", out_dir / "bs.png"),
    ]

    for metric, ylabel, title, out_path in plots:
        plot_metric(rank_rows, ranks, metric, ylabel, title, out_path, args.x_axis)
        print(out_path)

    summary_path = out_dir / "summary.txt"
    write_summary(summary_path, rank_rows, ranks, seq_len_fallback_used, stop_line_no)
    print(summary_path)

    if seq_len_fallback_used:
        print(
            "Warning: max_seq_len was not present in the log; "
            "max_seq_len.png uses avg_seq_len when available, otherwise ceil(total_tokens / BS)."
        )


if __name__ == "__main__":
    main()
