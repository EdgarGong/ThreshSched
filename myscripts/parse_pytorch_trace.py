"""
Parse sglang PyTorch profiling traces and report attention kernel stats per DP rank.

Usage:
    python3 myscripts/parse_pytorch_trace.py --trace-dir /tmp/profiles --prefix ares_fig2
    python3 myscripts/parse_pytorch_trace.py --trace-dir /tmp/profiles --prefix ares_fig2 --gap-threshold-ms 500
"""

import argparse
import glob
import gzip
import json
import re

ATTN_KEY = "BatchPrefillWithPagedKVCacheKernel"


def parse_trace(fpath: str):
    with gzip.open(fpath) as f:
        data = json.load(f)
    events = data if isinstance(data, list) else data.get("traceEvents", [])
    return [e for e in events if e.get("ph") == "X" and "dur" in e]


def report(trace_dir: str, prefix: str, gap_threshold_ms: float):
    pattern = f"{trace_dir}/{prefix}*.trace.json.gz"
    files = sorted(glob.glob(pattern))
    if not files:
        print(f"No trace files found matching: {pattern}")
        return

    gap_threshold_us = gap_threshold_ms * 1000

    print(f"## {prefix}  (gap threshold: {gap_threshold_ms:.0f} ms)")
    for fpath in files:
        m = re.search(r"TP-(\d+)-DP-(\d+)-EP-(\d+)", fpath)
        if not m:
            continue
        tp, dp, ep = m.group(1), m.group(2), m.group(3)

        events = parse_trace(fpath)
        matched = [e for e in events if ATTN_KEY in e.get("name", "")]
        if not matched:
            print(f"  - DP{dp} / TP{tp} / EP{ep}: no attention kernels found")
            continue

        matched_sorted = sorted(matched, key=lambda e: e["ts"])

        # Find the first inter-kernel gap larger than threshold (cascade-blocking idle).
        # Use all kernels before that gap; their span is the true active decode time.
        cutoff = len(matched_sorted)
        for i in range(1, len(matched_sorted)):
            gap = matched_sorted[i]["ts"] - (matched_sorted[i-1]["ts"] + matched_sorted[i-1]["dur"])
            if gap > gap_threshold_us:
                cutoff = i
                break

        kernels = matched_sorted[:cutoff]
        durs = [e["dur"] for e in kernels]
        total_us = sum(durs)
        count = len(durs)
        avg_us = total_us / count
        ts_start = kernels[0]["ts"]
        ts_end = kernels[-1]["ts"] + kernels[-1]["dur"]
        span_us = ts_end - ts_start

        note = f"truncated at {cutoff}/{len(matched_sorted)}" if cutoff < len(matched_sorted) else "full"
        print(f"  - DP{dp} / TP{tp} / EP{ep}  ({note})")
        print(f"      - total: {total_us / 1e3:.3f} ms")
        print(f"      - count: {count}")
        print(f"      - avg: {avg_us:.3f} µs")
        print(f"      - span: {span_us / 1e3:.3f} ms")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--trace-dir", default="/tmp/profiles", help="Directory containing trace files")
    parser.add_argument("--prefix", default="", help="Trace file prefix (e.g. ares_fig2)")
    parser.add_argument("--gap-threshold-ms", type=float, default=500,
                        help="Truncate span at the first inter-kernel gap larger than this (ms). "
                             "Removes cascade-blocking idle periods. Default: 500ms")
    args = parser.parse_args()
    report(args.trace_dir, args.prefix, args.gap_threshold_ms)
