import numpy as np
import torch
import flashinfer
from flashinfer.testing.utils import bench_gpu_time
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
import seaborn as sns
import matplotlib.font_manager as fm
# fm.fontManager.addfont()   # Font loading code here, if needed
# fm.fontManager.addfont()
# Font constants
FONT_SIMSUN = 'SimSun'   # SimSun (for CJK text)
FONT_TIMES = 'Times New Roman' # Times (for English/math)



# --- Global configuration ---
PAGE_BLOCK_SIZE = 16
NUM_KV_HEADS = 8
NUM_QO_HEADS = 40
HEAD_DIM = 128
DTYPE = torch.bfloat16

def set_academic_style():
    sns.set_theme(style="whitegrid")
    plt.rcParams.update({
        'font.family': 'Times New Roman',
        'mathtext.fontset': 'stix',
        'axes.labelsize': 20,
        'xtick.labelsize': 20,
        'ytick.labelsize': 20,
        'legend.fontsize': 20,
        'figure.titlesize': 18,
        'figure.dpi': 600,
        'lines.linewidth': 2.0,
        'lines.markersize': 10,
        'axes.grid': True,
        'grid.linestyle': '--',
        'grid.alpha': 0.6
    })

def run_decode_kernel(batch_size, seq_lens_tensor):
    seq_lens = seq_lens_tensor.to("cpu").int()
    seq_lens_blocks = torch.ceil(seq_lens / PAGE_BLOCK_SIZE).int()
    kv_indptr = torch.cat([torch.tensor([0]), torch.cumsum(seq_lens_blocks, 0)], dim=0).int()
    last_page_len = (seq_lens - (seq_lens_blocks - 1) * PAGE_BLOCK_SIZE).int()
    num_blocks = kv_indptr[-1].item()

    q = torch.rand(batch_size, NUM_QO_HEADS, HEAD_DIM, dtype=DTYPE, device="cuda:0")
    # kv_data size changes with num_blocks
    kv_data = torch.randn(
        num_blocks, 2, PAGE_BLOCK_SIZE, NUM_KV_HEADS, HEAD_DIM, device="cuda:0"
    ).to(DTYPE)
    workspace_buffer = torch.empty(256 * 1024 * 1024, dtype=torch.uint8, device="cuda:0")

    wrapper = flashinfer.BatchDecodeWithPagedKVCacheWrapper(
        workspace_buffer, kv_layout="NHD", use_tensor_cores=True
    )
    wrapper.plan(
        kv_indptr.to(0), torch.arange(num_blocks).int().to(0), last_page_len.to(0),
        NUM_QO_HEADS, NUM_KV_HEADS, HEAD_DIM, PAGE_BLOCK_SIZE,
        data_type=DTYPE, q_data_type=DTYPE,
    )

    for _ in range(5): wrapper.run(q, kv_data) # Warmup
    measurements = bench_gpu_time(lambda: wrapper.run(q, kv_data))
    return np.median(measurements)

def run_experiment_lab3():
    # --- experiment configuration ---
    TOKEN_SCALES = [100000, 150000, 200000] # Three different total-token groups
    LONG_REQ_RATIO = 0.35      # Skewed head ratio
    batch_sizes = list(range(12, 49, 2))

    results = []

    for total_tokens in TOKEN_SCALES:
        print(f"\n>>> Starting Group: Total Tokens = {total_tokens}")

        for bs in batch_sizes:
            print(f"Testing Batch Size = {bs}...", end='\r')

            # --- Skewed distribution construction (One req takes 35%) ---
            long_len = int(total_tokens * LONG_REQ_RATIO)
            remaining = total_tokens - long_len
            num_short = bs - 1

            seq_lens = torch.zeros(bs, dtype=torch.long)
            seq_lens[0] = long_len
            if num_short > 0:
                base_short = remaining // num_short
                seq_lens[1:] = base_short
                seq_lens[1:1+(remaining % num_short)] += 1

            # Run test
            latency = run_decode_kernel(bs, seq_lens)

            results.append({
                "Batch Size": bs,
                "Total Tokens": total_tokens,
                "Latency": latency
            })

    df = pd.DataFrame(results)
    df.to_csv("Lab3_llam4.csv", index=False)
    print("\n\nData saved to Lab3_llam4.csv")
    return df

def plot_lab3(df):
    set_academic_style()
    fig, ax = plt.subplots(figsize=(8, 6))

    # --- Define color constants (following drawfig.py) ---
    C_BLUE = '#69a8d8'    # Light Blue - 100k
    C_SALMON = '#ea8279'  # Salmon - 150k
    C_TEAL = '#289c8e'    # Teal - 200k

    # --- Extract data ---
    d100 = df[df["Total Tokens"] == 100000]
    d150 = df[df["Total Tokens"] == 150000]
    d200 = df[df["Total Tokens"] == 200000]

    # --- Plot three data groups with solid lines and filled markers ---
    ax.plot(d100["Batch Size"], d100["Latency"],
            color=C_BLUE, marker='o', linestyle='-',
            linewidth=2.0, markersize=10, alpha=0.9,
            label='Total sequence length=100k')

    ax.plot(d150["Batch Size"], d150["Latency"],
            color=C_SALMON, marker='s', linestyle='-',
            linewidth=2.0, markersize=10, alpha=0.9,
            label='Total sequence length=150k')

    ax.plot(d200["Batch Size"], d200["Latency"],
            color=C_TEAL, marker='^', linestyle='-',
            linewidth=2.0, markersize=10, alpha=0.9,
            label='Total sequence length=200k')

    # --- Axes and details ---
    ax.set_xlabel("Concurrency", fontfamily=FONT_SIMSUN, fontsize=20)
    ax.set_ylabel("Attention operation time (ms)", fontfamily=FONT_SIMSUN, fontsize=20)

    # X-axis ticks:show every fourth tick
    ax.set_xticks(list(range(12, 49, 4)))
    ax.set_ylim(0, 1.6)
    ax.yaxis.set_major_formatter(ticker.FormatStrFormatter('%.2f'))

    # Legendlayout
    ax.legend(loc='upper left', frameon=True, fancybox=False, edgecolor='black',
              fontsize=20, prop={'family': FONT_SIMSUN}, markerscale=1.5)

    sns.despine()
    plt.tight_layout()

    plt.savefig('Lab3_llam4.png', dpi=600, bbox_inches='tight')
    plt.savefig('Lab3_llam4.svg', bbox_inches='tight')
    print("Plot saved as Lab3_llam4.png")

if __name__ == "__main__":
    df = run_experiment_lab3()
    plot_lab3(df)
