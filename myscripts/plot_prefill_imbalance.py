#!/usr/bin/env python3
import gzip
import json
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
import os
from pathlib import Path

TRACE_DIR = Path("/tmp/profiles")
PREFIX = "ares_fig2-1777286788.925332"
FILES = [TRACE_DIR / f"{PREFIX}-TP-{i}-DP-{i}-EP-{i}.trace.json.gz" for i in range(4)]

# If any rank's attention duration in a matched iteration is below this
# threshold, treat that iteration as an idle/padded CUDA graph replay and do
# not include it in imbalance statistics. Keep its x-position as NaN so later
# iterations keep their original index/time alignment.
SHORT_ATTENTION_US = float(os.environ.get("SHORT_ATTENTION_US", "30"))
SMOOTH_WINDOW = int(os.environ.get("SMOOTH_WINDOW", "50"))


def rolling_nanmean(values, window):
    values = np.asarray(values, dtype=float)
    out = np.full_like(values, np.nan, dtype=float)
    half = window // 2
    for i in range(len(values)):
        lo = max(0, i - half)
        hi = min(len(values), i + half + 1)
        chunk = values[lo:hi]
        if np.any(~np.isnan(chunk)):
            out[i] = np.nanmean(chunk)
    return out

# ── 加载各 rank 的 BatchPrefillWithPagedKVCache kernel 事件 ──
rank_events = []
for i, f in enumerate(FILES):
    with gzip.open(f) as fp:
        data = json.load(fp)
    events = data["traceEvents"]
    hits = [
        e for e in events
        if "BatchPrefillWithPagedKVCache" in e.get("name", "")
        and e.get("ph") == "X"
    ]
    hits.sort(key=lambda e: e["ts"])
    rank_events.append(hits)
    print(f"DP-{i}: {len(hits)} BatchPrefill events")

n = min(len(r) for r in rank_events)
print(f"Using {n} matched iterations")

# ── 提取每次迭代各 rank 的 duration (us) ──
durs = np.array([[rank_events[r][i]["dur"] for r in range(4)] for i in range(n)])
# durs shape: (n_iters, 4)

# ── 不均衡度指标：(max - min) / mean ──
d_max = durs.max(axis=1)
d_min = durs.min(axis=1)
d_mean = durs.mean(axis=1)
raw_imbalance = (d_max - d_min) / d_mean  # 归一化范围

# 过滤 idle / padded cuda graph replay。注意这里不删除行，只把对应
# imbalance 置为 NaN，从而保留原始横坐标和后续 iteration 编号。
short_attention_mask = (durs < SHORT_ATTENTION_US).any(axis=1)
valid_mask = ~short_attention_mask
imbalance = raw_imbalance.astype(float)
imbalance[short_attention_mask] = np.nan

# 用 DP-0 的时间戳作为时间轴（ms，从0开始）
t0 = rank_events[0][0]["ts"]
timestamps_ms = np.array([rank_events[0][i]["ts"] - t0 for i in range(n)]) / 1e3

valid_imbalance = imbalance[valid_mask]
print(f"\nShort-attention filter:")
print(f"  Threshold: {SHORT_ATTENTION_US:.1f} us")
print(f"  Filtered:  {short_attention_mask.sum()} / {n} iterations "
      f"({short_attention_mask.mean()*100:.1f}%)")

print(f"\nImbalance statistics (valid iterations only):")
if valid_imbalance.size:
    print(f"  Mean:   {np.nanmean(valid_imbalance)*100:.1f}%")
    print(f"  Median: {np.nanmedian(valid_imbalance)*100:.1f}%")
    print(f"  P95:    {np.nanpercentile(valid_imbalance, 95)*100:.1f}%")
    print(f"  Max:    {np.nanmax(valid_imbalance)*100:.1f}%")
else:
    print("  No valid iterations after filtering.")

# ── 绘图 ──
fig, axes = plt.subplots(2, 1, figsize=(12, 7), sharex=True)

# 上图：各 rank 的 duration
ax1 = axes[0]
colors = ["#4c72b0", "#dd8452", "#55a868", "#c44e52"]
for r in range(4):
    ax1.plot(timestamps_ms, durs[:, r], linewidth=0.6, alpha=0.8,
             color=colors[r], label=f"DP-{r}")
ax1.set_ylabel("Duration (µs)", fontsize=11)
ax1.legend(loc="upper right", fontsize=9, ncol=4)
ax1.grid(axis="y", color="lightgray", linewidth=0.5)
ax1.spines["top"].set_visible(False)
ax1.spines["right"].set_visible(False)

# 下图：不均衡度
ax2 = axes[1]
# 平滑曲线（滑动窗口）
window = SMOOTH_WINDOW
smooth = rolling_nanmean(imbalance, window)

ax2.fill_between(timestamps_ms, imbalance * 100, alpha=0.25, color="#6aab9c")
ax2.plot(timestamps_ms, smooth * 100, linewidth=1.2, color="#2a6b5e",
         label=f"smoothed (w={window})")
if valid_imbalance.size:
    ax2.axhline(np.nanmean(imbalance) * 100, color="red", linewidth=0.8, linestyle="--",
                label=f"mean={np.nanmean(imbalance)*100:.1f}%")

if short_attention_mask.any():
    # Mark skipped iterations along the bottom without changing the x axis.
    ymin, ymax = ax2.get_ylim()
    marker_y = ymin + 0.02 * (ymax - ymin)
    ax2.scatter(
        timestamps_ms[short_attention_mask],
        np.full(short_attention_mask.sum(), marker_y),
        s=3,
        alpha=0.25,
        color="gray",
        label=f"skipped < {SHORT_ATTENTION_US:g}us",
    )

ax2.set_xlabel("Time (ms)", fontsize=11)
ax2.set_ylabel("Imbalance\n(max−min)/mean (%)", fontsize=11)
ax2.legend(loc="upper right", fontsize=9)
ax2.grid(axis="y", color="lightgray", linewidth=0.5)
ax2.spines["top"].set_visible(False)
ax2.spines["right"].set_visible(False)

fig.suptitle("BatchPrefillWithPagedKVCache — DP Imbalance over Time", fontsize=12)
plt.tight_layout()

out = Path("/home/gpy/sglang058/sglang/myscripts")
plt.savefig(out / "prefill_imbalance.png", dpi=200, bbox_inches="tight")
plt.savefig(out / "prefill_imbalance.pdf", bbox_inches="tight")
print(f"\nSaved to {out}/prefill_imbalance.png")
