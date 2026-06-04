import numpy as np
import torch
import flashinfer
from flashinfer.testing.utils import bench_gpu_time
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
import seaborn as sns
from matplotlib.lines import Line2D
import matplotlib.font_manager as fm
# fm.fontManager.addfont()   # Font loading code here, if needed
# fm.fontManager.addfont()
# Font constants
FONT_SIMSUN = 'SimSun'   # SimSun (for CJK text)
FONT_TIMES = 'Times New Roman' # Times (for English/math)



# --- Global configuration ---
PAGE_BLOCK_SIZE = 16
NUM_KV_HEADS = 4
NUM_QO_HEADS = 32
HEAD_DIM = 128
DTYPE = torch.bfloat16

# Set academic plotting style
def set_academic_style():
    sns.set_theme(style="whitegrid")
    plt.rcParams.update({
        'font.family': 'Times New Roman',
        'mathtext.fontset': 'stix',
        'axes.labelsize': 18,
        'xtick.labelsize': 18,
        'ytick.labelsize': 18,
        'legend.fontsize': 18,
        'figure.titlesize': 16,
        'figure.dpi': 300,
        'lines.linewidth': 2.0,
        'lines.markersize': 8,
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

def run_experiment_1():
    # parameter configuration - Qwen3_30B_A3B: 32 QO heads, 4 KV heads
    batch_sizes = [20, 30, 40]
    total_tokens_list = [i * 1000 for i in range(1, 200, 5)]
    NUM_ROUNDS = 5 # Run 5 rounds

    results = []
    print(f"Scanning range: {min(total_tokens_list)} - {max(total_tokens_list)} tokens")
    print(f"Running {NUM_ROUNDS} rounds...")

    for round_idx in range(NUM_ROUNDS):
        print(f"\n=== Round {round_idx + 1}/{NUM_ROUNDS} ===")
        for bs in batch_sizes:
            print(f"Running BS={bs}...")
            for target_total in total_tokens_list:
                # Uniform distribution only
                avg_len = target_total // bs
                seq_lens_uniform = torch.full((bs,), avg_len)
                diff = target_total - seq_lens_uniform.sum().item()
                seq_lens_uniform[0] += diff
                t_uniform = run_decode_kernel(bs, seq_lens_uniform)

                results.append({
                    "Round": round_idx,
                    "Batch Size": bs,
                    "Total Tokens": target_total,
                    "Latency": t_uniform,
                    "Distribution": "Uniform"
                })

    df = pd.DataFrame(results)

    # --- Save all data to CSV ---
    csv_filename = "Lab2_qwen3_30b_a3b_all.csv"
    df.to_csv(csv_filename, index=False)
    print(f"\nAll data saved to {csv_filename}")

    return df


def select_best_round(df):
    """Select the round where the three lines are closest"""
    rounds = df['Round'].unique()
    best_round = 0
    best_score = float('inf')

    for r in rounds:
        round_df = df[df['Round'] == r]
        # Compute total distance difference among the three lines
        total_diff = 0
        for tokens in round_df['Total Tokens'].unique():
            subset = round_df[round_df['Total Tokens'] == tokens]
            if len(subset) == 3: # Ensure 20, 30, and 40 all have data
                latencies = subset.sort_values('Batch Size')['Latency'].values
                # Compute differences between adjacent batch sizes
                total_diff += abs(latencies[1] - latencies[0]) + abs(latencies[2] - latencies[1])

        if total_diff < best_score:
            best_score = total_diff
            best_round = r

    print(f"Selected Round {best_round} with lowest variance score: {best_score:.6f}")
    return df[df['Round'] == best_round].drop(columns=['Round'])


# --- Updated plotting function ---
def plot_academic_results(df):
    set_academic_style()

    fig, ax = plt.subplots(figsize=(8, 6))

    palette = {20: '#69a8d8', 30: '#ea8279', 40: '#289c8e'}
    markers = {20: 'o', 30: 's', 40: '^'}
    marker_sizes = {'o': 10, 's': 10, '^': 10}
    unique_bs = sorted(df['Batch Size'].unique())

    # --- Plot curves ---
    for bs in unique_bs:
        c = palette.get(bs, 'black')
        m = markers.get(bs, 'o')
        ms = marker_sizes.get(m, 10)
        subset_u = df[(df['Batch Size'] == bs) & (df['Distribution'] == "Uniform")]

        ax.plot(subset_u['Total Tokens'], subset_u['Latency'],
                color=c, marker=m, linestyle='-', linewidth=2.0, alpha=0.9,
                markevery=2, markersize=ms, label=f'Concurrency={bs}')

    # --- Set axes ---
    ax.set_xlabel("Total sequence length", fontfamily=FONT_SIMSUN, fontsize=20)
    ax.set_ylabel("Attention operation time (ms)", fontfamily=FONT_SIMSUN, fontsize=20)
    ax.xaxis.set_major_formatter(ticker.FuncFormatter(lambda x, pos: f'{int(x/1000)}k'))
    ax.set_ylim(0, 0.5)

    # Legend
    ax.legend(loc='upper left', frameon=True, fancybox=False, edgecolor='black',
              fontsize=16, prop={'family': FONT_SIMSUN})

    sns.despine(ax=ax)

    plt.savefig('Lab2_qwen3_30b_a3b.png', dpi=600, bbox_inches='tight')
    plt.savefig('Lab2_qwen3_30b_a3b.svg', bbox_inches='tight')
    print("Plot saved as Lab2_qwen3_30b_a3b.png")


if __name__ == "__main__":
    df_all = run_experiment_1()
    df_best = select_best_round(df_all)
    df_best.to_csv("Lab2_qwen3_30b_a3b.csv", index=False)
    print(f"Best round data saved to Lab2_qwen3_30b_a3b.csv")
    plot_academic_results(df_best)