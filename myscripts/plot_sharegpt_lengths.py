#!/usr/bin/env python3
import json
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
from pathlib import Path

# Load data
json_file = Path("/Your_Path_To/ShareGPT_V3_unfiltered_cleaned_split.json")
print(f"Loading data from {json_file}...")

with open(json_file, 'r') as f:
    data = json.load(f)

print(f"Total records: {len(data)}")

# Keep consistent with SGLang bench_serving.py:
# Filter out conversations with fewer than 2 turns, keep only the first two turns, and set output to conversations[1] (the first GPT reply)
lengths = []

for record in data:
    conversations = record.get("conversations", record.get("conversation", []))
    if len(conversations) < 2:
        continue
    output_text = conversations[1].get("value", "")
    lengths.append(len(output_text.split()))

lengths = np.array(lengths)

print(f"Length statistics:")
print(f"  Total requests: {len(lengths)}")
print(f"  Mean: {lengths.mean():.1f}")
print(f"  Median: {np.median(lengths):.1f}")
print(f"  Min: {lengths.min()}")
print(f"  Max: {lengths.max()}")
print(f"  Std: {lengths.std():.1f}")

# Plotting
fig, ax = plt.subplots(figsize=(7, 3.5))

# Automatically adjust bin width according to the data range
bin_width = 50 # For this data range, 50 is more suitable
max_length = lengths.max()
bins = np.arange(0, max_length + bin_width, bin_width)

ax.hist(lengths, bins=bins, color="#6aab9c", edgecolor="white", linewidth=0.2)

ax.set_xlabel("Generation Length (tokens)", fontsize=11)
ax.set_ylabel("Number of Requests", fontsize=11)
ax.set_xlim(-50, max_length + 100)

ax.xaxis.set_major_locator(ticker.MultipleLocator(200))
ax.yaxis.set_major_locator(ticker.MaxNLocator(nbins=6, integer=True))
ax.grid(axis="y", color="lightgray", linewidth=0.5, zorder=0)

info = (f"Total: {len(lengths)}\n"
        f"Mean: {lengths.mean():.1f}\n"
        f"Max: {lengths.max()}")
ax.text(0.68, 0.97, info, transform=ax.transAxes,
        fontsize=9, va="top", ha="left",
        bbox=dict(boxstyle="square,pad=0.4", fc="white", ec="#999", linewidth=0.8))

ax.spines["top"].set_visible(False)
ax.spines["right"].set_visible(False)
plt.tight_layout()

# Save image
output_dir = Path("/Your_Work_Path/myscripts")
plt.savefig(output_dir / "sharegpt_lengths.png", dpi=200, bbox_inches="tight")
plt.savefig(output_dir / "sharegpt_lengths.pdf", bbox_inches="tight")
print(f"\nSaved to:")
print(f"  {output_dir / 'sharegpt_lengths.png'}")
print(f"  {output_dir / 'sharegpt_lengths.pdf'}")
plt.show()
