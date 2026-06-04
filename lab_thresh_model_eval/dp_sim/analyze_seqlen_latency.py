"""
Analyze whether max_seq_len predicts per-rank attention latency.

Two independent analyses:
  Part 1 (seq_lens.log): compare max_seq_len / IF / total_tokens as bottleneck predictors
  Part 2 (trace):        extract per-step attention latency from BatchPrefill kernel events

Usage:
    python analyze_seqlen_latency.py \
        --log  <path/to/seq_lens.log> \
        --trace-dir <path/to/profiles/> \
        --out  <output_dir>
"""

import argparse
import gzip
import json
import re
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


NUM_DP          = 4
LAYERS          = 48          # BatchPrefill events per forward step
ALPHA_POST      = 1.4229e-6   # analytical latency coefficient
EPSILON         = 1e-9
SMOOTH_WINDOW   = 50


# ─────────────────────────────────────────────────────────────────────────────
# Part 1: seq_lens.log
# ─────────────────────────────────────────────────────────────────────────────

_LOG_RE = re.compile(
    r"\[(?P<ts>\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2}) DP(?P<dp>\d+).*?\]"
    r".*?#seq: (?P<b>\d+), min: \d+, max: (?P<mx>\d+), mean: (?P<mn>[\d.]+), "
    r"sum: (?P<sm>\d+), seq_lens: \[(?P<lens>[^\]]+)\]"
)


def parse_log(path: Path):
    """Returns list of dicts: ts, dp, B, sum_tokens, max_sl, mean_sl, IF.
    Uses pre-computed stats from the log line (handles truncated seq_lens arrays).
    """
    rows = []
    with open(path) as f:
        for line in f:
            m = _LOG_RE.search(line)
            if not m:
                continue
            b  = int(m.group("b"))
            mx = int(m.group("mx"))
            mn = float(m.group("mn"))
            sm = int(m.group("sm"))
            IF = max(mx / mn - 1, 0.0) if mn > 0 else 0.0
            rows.append({
                "ts":         m.group("ts"),
                "dp":         int(m.group("dp")),
                "B":          b,
                "sum_tokens": sm,
                "max_sl":     mx,
                "mean_sl":    mn,
                "IF":         IF,
            })
    return rows


def align_steps(rows):
    """
    Align by per-rank entry index (k-th log entry of each rank ↔ k-th of other ranks).
    Returns list of aligned steps, each a dict {dp_rank: row}.
    """
    by_rank = defaultdict(list)
    for r in rows:
        by_rank[r["dp"]].append(r)
    # Sort each rank's entries by timestamp
    for dp in by_rank:
        by_rank[dp].sort(key=lambda r: r["ts"])
    min_len = min(len(v) for v in by_rank.values()) if by_rank else 0
    steps = []
    for k in range(min_len):
        step = {dp: by_rank[dp][k] for dp in by_rank}
        if len(step) == NUM_DP:
            steps.append(step)
    return steps


def analyze_log(log_path: Path):
    rows  = parse_log(log_path)
    steps = align_steps(rows)
    print(f"\n{'='*60}")
    print(f"Part 1: seq_lens.log analysis")
    print(f"  Total log entries : {len(rows)}")
    print(f"  Aligned steps     : {len(steps)}")

    if not steps:
        print("  No aligned steps found.")
        return [], steps

    # Per-step per-rank stats
    records = []  # list of (step_idx, dp_rank, sum_tokens, max_sl, IF, pred_lat)
    for si, step in enumerate(steps):
        for dp, r in step.items():
            pred_lat = ALPHA_POST * r["sum_tokens"] * 1e6
            records.append((si, dp, r["sum_tokens"], r["max_sl"], r["IF"], pred_lat))

    # Agreement analysis
    agree_maxsl_vs_tt = 0   # max_seq_len winner == total_tokens winner?
    agree_IF_vs_tt    = 0   # IF winner == total_tokens winner?
    for step in steps:
        best_tt    = max(step, key=lambda d: step[d]["sum_tokens"])
        best_maxsl = max(step, key=lambda d: step[d]["max_sl"])
        best_IF    = max(step, key=lambda d: step[d]["IF"])
        if best_maxsl == best_tt:
            agree_maxsl_vs_tt += 1
        if best_IF == best_tt:
            agree_IF_vs_tt += 1

    n = len(steps)
    print(f"\n  Bottleneck rank agreement (compared to total_tokens winner):")
    print(f"    max_seq_len agrees : {agree_maxsl_vs_tt}/{n} = {agree_maxsl_vs_tt/n*100:.1f}%")
    print(f"    IF agrees          : {agree_IF_vs_tt}/{n} = {agree_IF_vs_tt/n*100:.1f}%")

    # Per-step table
    print(f"\n  Per-step detail (top bottleneck rank by total_tokens marked with ★):")
    header = f"  {'step':>4}  {'DP':>2}  {'B':>3}  {'sum_tok':>7}  {'max_sl':>6}  {'IF':>5}  {'pred_lat':>8}"
    print(header)
    print("  " + "-" * (len(header) - 2))
    for si, step in enumerate(steps):
        best_tt = max(step, key=lambda d: step[d]["sum_tokens"])
        for dp in sorted(step):
            r    = step[dp]
            mark = "★" if dp == best_tt else " "
            pred = ALPHA_POST * r["sum_tokens"] * 1e6
            print(f"  {si:>4}  {dp:>2}{mark} {r['B']:>3}  {r['sum_tokens']:>7}  "
                  f"{r['max_sl']:>6}  {r['IF']:>5.2f}  {pred:>8.1f}")

    return records, steps


# ─────────────────────────────────────────────────────────────────────────────
# Part 2: trace
# ─────────────────────────────────────────────────────────────────────────────

def load_prefill_events(trace_path: Path):
    """Returns sorted list of (ts, dur) for BatchPrefill kernel events."""
    with gzip.open(trace_path) as f:
        data = json.load(f)
    events = [
        (e["ts"], e["dur"])
        for e in data["traceEvents"]
        if "BatchPrefillWithPagedKVCacheKernel" in e.get("name", "")
        and e.get("cat") == "kernel"
    ]
    return sorted(events)


def group_into_steps(events, layers=LAYERS):
    """
    Split sorted (ts, dur) events into groups of `layers`.
    Each group = one forward step.
    Returns array of shape (n_steps,) with total attention time per step (us).
    """
    n_steps = len(events) // layers
    lats = np.zeros(n_steps)
    for i in range(n_steps):
        chunk = events[i * layers : (i + 1) * layers]
        lats[i] = sum(dur for _, dur in chunk)
    return lats


def analyze_trace(trace_dir: Path):
    trace_files = {
        dp: next(trace_dir.glob(f"*-TP-{dp}-DP-{dp}-EP-{dp}.trace.json.gz"), None)
        for dp in range(NUM_DP)
    }
    missing = [dp for dp, p in trace_files.items() if p is None]
    if missing:
        print(f"  WARNING: trace files missing for DP ranks {missing}")

    print(f"\n{'='*60}")
    print(f"Part 2: trace analysis (BatchPrefill, {LAYERS} layers/step)")

    rank_lats = {}
    for dp, path in trace_files.items():
        if path is None:
            continue
        events = load_prefill_events(path)
        lats   = group_into_steps(events)
        rank_lats[dp] = lats
        print(f"  DP{dp}: {len(events)} events → {len(lats)} steps, "
              f"mean={lats.mean():.1f} us, p95={np.percentile(lats,95):.1f} us")

    # Align to shortest rank
    min_steps = min(len(v) for v in rank_lats.values())
    aligned   = {dp: v[:min_steps] for dp, v in rank_lats.items()}
    lat_mat   = np.stack([aligned[dp] for dp in sorted(aligned)], axis=1)  # (steps, 4)

    # Per-step bottleneck rank
    bottleneck = np.argmax(lat_mat, axis=1)
    counts     = np.bincount(bottleneck, minlength=NUM_DP)
    print(f"\n  Aligned steps: {min_steps}")
    print(f"  Bottleneck rank frequency (how often each rank is slowest):")
    for dp in range(NUM_DP):
        pct = counts[dp] / min_steps * 100
        bar = "█" * int(pct / 2)
        print(f"    DP{dp}: {counts[dp]:4d}/{min_steps} = {pct:5.1f}%  {bar}")

    # Imbalance stats
    lat_max  = lat_mat.max(axis=1)
    lat_mean = lat_mat.mean(axis=1)
    imbal    = lat_max / (lat_mean + EPSILON) - 1.0
    print(f"\n  Imbalance (lat_max/lat_mean - 1):")
    print(f"    mean={imbal.mean():.3f}  p50={np.median(imbal):.3f}  p95={np.percentile(imbal,95):.3f}")

    return aligned, lat_mat, imbal


# ─────────────────────────────────────────────────────────────────────────────
# Plots
# ─────────────────────────────────────────────────────────────────────────────

def make_plots(records, steps, aligned_lats, lat_mat, imbal, out_dir: Path):
    palette = plt.cm.tab10.colors
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))

    # ── Plot 1: max_seq_len vs total_tokens (seq_lens.log) ──────────────────
    ax = axes[0]
    for dp in range(NUM_DP):
        xs = [r[3] for r in records if r[1] == dp]   # max_sl
        ys = [r[2] for r in records if r[1] == dp]   # sum_tokens
        ax.scatter(xs, ys, color=palette[dp], label=f"DP{dp}", alpha=0.8, s=60)
    ax.set_xlabel("max_seq_len")
    ax.set_ylabel("total_tokens")
    ax.set_title("max_seq_len vs total_tokens\n(seq_lens.log, sampled steps)")
    ax.legend()
    ax.grid(True, linestyle="--", alpha=0.4)

    # ── Plot 2: per-step attention latency time series (trace) ───────────────
    ax = axes[1]
    win = SMOOTH_WINDOW
    n_steps = lat_mat.shape[0]
    xs = np.arange(n_steps)
    for dp in range(NUM_DP):
        ys = np.convolve(lat_mat[:, dp], np.ones(win)/win, mode="valid")
        ax.plot(np.arange(len(ys)), ys, color=palette[dp], label=f"DP{dp}", linewidth=1.2, alpha=0.85)
    ax.set_xlabel("Step")
    ax.set_ylabel("Attention latency (us, smoothed)")
    ax.set_title(f"Per-rank attention latency\n(BatchPrefill, smoothed w={win})")
    ax.legend()
    ax.grid(True, linestyle="--", alpha=0.4)

    # ── Plot 3: imbalance histogram ───────────────────────────────────────────
    ax = axes[2]
    ax.hist(imbal, bins=60, color="steelblue", edgecolor="white", linewidth=0.3)
    ax.axvline(imbal.mean(), color="red",    linestyle="--", label=f"mean={imbal.mean():.3f}")
    ax.axvline(np.median(imbal), color="orange", linestyle="--", label=f"p50={np.median(imbal):.3f}")
    ax.axvline(np.percentile(imbal, 95), color="purple", linestyle="--",
               label=f"p95={np.percentile(imbal,95):.3f}")
    ax.set_xlabel("Imbalance (lat_max/lat_mean − 1)")
    ax.set_ylabel("Steps")
    ax.set_title("Per-step DP imbalance distribution\n(trace, all steps)")
    ax.legend(fontsize=8)
    ax.grid(True, linestyle="--", alpha=0.4)

    plt.tight_layout()
    out_path = out_dir / "seqlen_latency_analysis.png"
    fig.savefig(out_path, dpi=160)
    plt.close(fig)
    print(f"\nPlot saved → {out_path}")

    # ── Plot 4: per-rank total_tokens vs actual latency (seq_lens.log × analytical) ──
    fig2, ax2 = plt.subplots(figsize=(7, 5))
    for dp in range(NUM_DP):
        xs = [r[2] for r in records if r[1] == dp]   # sum_tokens
        ys = [r[4] for r in records if r[1] == dp]   # IF
        sc = ax2.scatter(xs, ys, color=palette[dp], label=f"DP{dp}", alpha=0.8, s=60)
    ax2.set_xlabel("total_tokens")
    ax2.set_ylabel("IF = max_sl/mean_sl − 1")
    ax2.set_title("total_tokens vs IF\n(seq_lens.log)")
    ax2.legend()
    ax2.grid(True, linestyle="--", alpha=0.4)
    out2 = out_dir / "total_tokens_vs_IF.png"
    fig2.savefig(out2, dpi=160)
    plt.close(fig2)
    print(f"Plot saved → {out2}")


# ─────────────────────────────────────────────────────────────────────────────
# Conclusion summary
# ─────────────────────────────────────────────────────────────────────────────

def print_conclusion(records, steps, lat_mat, imbal):
    print(f"\n{'='*60}")
    print("=== Conclusion ===")

    if steps:
        n = len(steps)
        agree_maxsl = sum(
            1 for step in steps
            if max(step, key=lambda d: step[d]["max_sl"]) ==
               max(step, key=lambda d: step[d]["sum_tokens"])
        )
        agree_IF = sum(
            1 for step in steps
            if max(step, key=lambda d: step[d]["IF"]) ==
               max(step, key=lambda d: step[d]["sum_tokens"])
        )
        print(f"\n  [seq_lens.log, {n} aligned steps]")
        print(f" max_seq_len highest rank = total_tokens highest rank proportion: {agree_maxsl/n*100:.1f}%")
        print(f" IF highest rank     = total_tokens highest rank proportion: {agree_IF/n*100:.1f}%")
        if agree_maxsl / n < 0.7:
            print(" → max_seq_len and total_tokens often point to different ranks and are inconsistent metrics")
        else:
            print(" → max_seq_len and total_tokens are basically consistent")

    if lat_mat is not None:
        n_steps = lat_mat.shape[0]
        bottleneck = np.argmax(lat_mat, axis=1)
        counts = np.bincount(bottleneck, minlength=NUM_DP)
        dominant = np.argmax(counts)
        print(f"\n  [trace, {n_steps} steps]")
        print(f" Rank most frequently becoming the bottleneck: DP{dominant} ({counts[dominant]/n_steps*100:.1f}% of steps)")
        print(f" Average latency imbalance imbalance: {imbal.mean():.3f} (p95={np.percentile(imbal,95):.3f})")
        if imbal.mean() > 0.3:
            print(" → Significant DP imbalance exists, with about 30%+ excess waiting on max-rank")
        else:
            print(" → Imbalance is low")

        # Check: does the rank with most total_tokens tend to be slowest?
        # We don't have per-step total_tokens in trace, so just note the limitation
        print(f"\n Note: the trace has no seq_lens information, so max_seq_len cannot be directly compared with actual latency")
        print(f" Use the sampled data from Part 1 for reference inference")


# ─────────────────────────────────────────────────────────────────────────────
# Entry point
# ─────────────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        description="Analyze whether max_seq_len predicts DP rank attention latency",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--log",       required=True, help="Path to seq_lens.log")
    parser.add_argument("--trace-dir", required=True, help="Directory containing *.trace.json.gz")
    parser.add_argument("--out",       default=".",   help="Output directory for plots")
    args = parser.parse_args()

    log_path   = Path(args.log)
    trace_dir  = Path(args.trace_dir)
    out_dir    = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    # Part 1
    records, steps = analyze_log(log_path)

    # Part 2
    aligned_lats, lat_mat, imbal = analyze_trace(trace_dir)

    # Plots
    make_plots(records, steps, aligned_lats, lat_mat, imbal, out_dir)

    # Conclusion
    print_conclusion(records, steps, lat_mat, imbal)


if __name__ == "__main__":
    main()
