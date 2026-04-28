"""
Parse sglang PyTorch profiling traces and report attention kernel stats per DP rank.

Usage:
    python3 myscripts/parse_pytorch_trace.py --trace-dir /tmp/profiles --prefix ares_fig2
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


def report(trace_dir: str, prefix: str):
    pattern = f"{trace_dir}/{prefix}*.trace.json.gz"
    files = sorted(glob.glob(pattern))
    if not files:
        print(f"No trace files found matching: {pattern}")
        return

    print(f"## {prefix}")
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

        durs = [e["dur"] for e in matched]
        total_us = sum(durs)
        count = len(durs)
        avg_us = total_us / count
        ts_start = min(e["ts"] for e in matched)
        ts_end = max(e["ts"] + e["dur"] for e in matched)
        span_us = ts_end - ts_start

        print(f"  - DP{dp} / TP{tp} / EP{ep}")
        print(f"      - total: {total_us / 1e3:.3f} ms")
        print(f"      - count: {count}")
        print(f"      - avg: {avg_us:.3f} µs")
        print(f"      - span: {span_us / 1e3:.3f} ms")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--trace-dir", default="/tmp/profiles", help="Directory containing trace files")
    parser.add_argument("--prefix", default="", help="Trace file prefix (e.g. ares_fig2)")
    args = parser.parse_args()
    report(args.trace_dir, args.prefix)
