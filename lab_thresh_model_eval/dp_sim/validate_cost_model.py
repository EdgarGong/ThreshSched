"""
Validate the TADS cost model T = α_post × L_sum × (1 + β × IF) structure and parameters

Experiment 1:fix IF, sweep L_sum → validation T ∝ L_sum
Experiment 2:fix L_sum and sweep IF -> validate T/L_sum proportional to (1+beta*IF), and fit beta
Experiment 3: random sampling -> compute MAPE with paper parameters
"""

import argparse
import os

import numpy as np
import pandas as pd
import torch
import flashinfer
from flashinfer.testing.utils import bench_gpu_time
import matplotlib.pyplot as plt

# --- model configuration (Qwen3-30B-A3B) ---
PAGE_BLOCK_SIZE = 16
NUM_KV_HEADS = 4
NUM_QO_HEADS = 32
HEAD_DIM = 128
DTYPE = torch.bfloat16

# --- paper formula parameters to validate ---
ALPHA_POST = 1.4229e-6
BETA = 0.1234
TAU = 52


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

    for _ in range(5):
        wrapper.run(q, kv_data)
    measurements = bench_gpu_time(lambda: wrapper.run(q, kv_data))
    return float(np.median(measurements))


def generate_seq_lens_from_IF(batch_size, total_tokens, IF):
    """one long plus (N-1) short; simple structure to avoid randomness contamination"""
    if IF == 0:
        avg_len = total_tokens // batch_size
        seq_lens = torch.full((batch_size,), avg_len, dtype=torch.long)
        diff = total_tokens - seq_lens.sum().item()
        seq_lens[0] += diff
        return seq_lens

    L_mean = total_tokens / batch_size
    L_max = int(L_mean * (1 + IF))
    n_short = batch_size - 1
    remaining = total_tokens - L_max
    if remaining < n_short:
        L_max = total_tokens - n_short
        remaining = n_short
    L_short = max(1, remaining // n_short)

    seq_lens = torch.zeros(batch_size, dtype=torch.long)
    seq_lens[0] = L_max
    seq_lens[1:] = L_short
    diff = total_tokens - seq_lens.sum().item()
    if diff != 0:
        seq_lens[-1] += diff
    return seq_lens


def actual_IF(seq_lens):
    L_max = seq_lens.max().item()
    L_mean = seq_lens.float().mean().item()
    return L_max / L_mean - 1


# ==================== experiment 1:fix IF, sweep L_sum ====================

def experiment_1(out_dir):
    BATCH_SIZE = 80 # > τ=52, post-threshold region
    IF_LIST = [0, 2, 5]
    L_SUM_LIST = list(range(100_000, 301_000, 20_000))

    rows = []
    print(f"\n{'='*60}\nExperiment 1: fix IF sweep L_sum (BS={BATCH_SIZE})\n{'='*60}")
    for IF in IF_LIST:
        for L_sum in L_SUM_LIST:
            seq_lens = generate_seq_lens_from_IF(BATCH_SIZE, L_sum, IF)
            lat = run_decode_kernel(BATCH_SIZE, seq_lens)
            ai = actual_IF(seq_lens)
            rows.append(dict(IF=IF, L_sum=L_sum, actual_IF=ai, Latency=lat))
            print(f"  IF={IF}, L_sum={L_sum:>7}, actual_IF={ai:.2f}, T={lat:.4f} ms")

    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(out_dir, "exp1_sweep_Lsum.csv"), index=False)

    # --- Fit each line slope through the origin ---
    print(f"\n --- experiment 1 Analysis:slope of each IF curve ---")
    print(f"  {'IF':>4} | {'slope (T/L_sum)':>18} | {'theory α_post×(1+β·IF)':>25}")
    fit_info = []
    for IF in IF_LIST:
        sub = df[df["IF"] == IF]
        L = sub["L_sum"].values.astype(float)
        T = sub["Latency"].values
        slope = np.sum(T * L) / np.sum(L ** 2)
        theory = ALPHA_POST * (1 + BETA * IF)
        print(f"  {IF:>4} | {slope:>18.6e} | {theory:>25.6e}")
        fit_info.append(dict(IF=IF, slope=slope, theory=theory))
    pd.DataFrame(fit_info).to_csv(os.path.join(out_dir, "exp1_slopes.csv"), index=False)

    # --- Plotting ---
    fig, ax = plt.subplots(figsize=(8, 6))
    colors = ['#69a8d8', '#ea8279', '#289c8e']
    markers = ['o', 's', '^']
    for IF, c, m in zip(IF_LIST, colors, markers):
        sub = df[df["IF"] == IF]
        ax.plot(sub["L_sum"], sub["Latency"], color=c, marker=m, linestyle='-',
                linewidth=2.0, markersize=8, label=f'IF={IF}')
        # theoretical prediction line
        L_grid = np.linspace(0, max(L_SUM_LIST), 100)
        T_pred = ALPHA_POST * L_grid * (1 + BETA * IF)
        ax.plot(L_grid, T_pred, color=c, linestyle='--', linewidth=1.5, alpha=0.6)
    ax.set_xlabel("L_sum (total tokens)")
    ax.set_ylabel("Latency (ms)")
    ax.set_title("Exp 1: T vs L_sum (solid=measured, dashed=paper formula)")
    ax.legend()
    ax.grid(True, linestyle='--', alpha=0.5)
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "exp1_sweep_Lsum.png"), dpi=200)
    plt.close()
    print(f" Saved to {out_dir}/exp1_*")


# ==================== experiment 2:fix L_sum, sweep IF ====================

def experiment_2(out_dir):
    BATCH_SIZE = 80
    L_SUM = 200_000
    IF_LIST = [0, 1, 2, 3, 4, 5, 6, 8]

    rows = []
    print(f"\n{'='*60}\nExperiment 2: fix L_sum={L_SUM} sweep IF (BS={BATCH_SIZE})\n{'='*60}")
    for IF in IF_LIST:
        seq_lens = generate_seq_lens_from_IF(BATCH_SIZE, L_SUM, IF)
        lat = run_decode_kernel(BATCH_SIZE, seq_lens)
        ai = actual_IF(seq_lens)
        rows.append(dict(target_IF=IF, actual_IF=ai, L_sum=L_SUM, Latency=lat,
                         T_over_Lsum=lat / L_SUM))
        print(f"  target_IF={IF}, actual_IF={ai:.2f}, T={lat:.4f} ms, T/L_sum={lat/L_SUM:.4e}")

    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(out_dir, "exp2_sweep_IF.csv"), index=False)

    # --- Linear regression: y = T/L_sum, x = actual_IF
    # y = α_post + (α_post × β) × IF
    x = df["actual_IF"].values
    y = df["T_over_Lsum"].values
    slope, intercept = np.polyfit(x, y, 1)
    fitted_alpha_post = intercept
    fitted_beta = slope / intercept
    r2 = 1 - np.sum((y - (slope * x + intercept)) ** 2) / np.sum((y - y.mean()) ** 2)

    print(f"\n --- experiment 2 Analysis:fit y = alpha_post + (alpha_post*beta)*IF ---")
    print(f"  Fitted α_post   = {fitted_alpha_post:.6e}  (paper: {ALPHA_POST:.6e})")
    print(f"  Fitted β        = {fitted_beta:.4f}        (paper: {BETA:.4f})")
    print(f"  R²              = {r2:.4f}")

    summary = dict(fitted_alpha_post=fitted_alpha_post, fitted_beta=fitted_beta,
                   paper_alpha_post=ALPHA_POST, paper_beta=BETA, R2=r2)
    pd.DataFrame([summary]).to_csv(os.path.join(out_dir, "exp2_fit.csv"), index=False)

    # --- Plotting ---
    fig, ax = plt.subplots(figsize=(8, 6))
    ax.scatter(x, y, color='#ea8279', s=80, edgecolors='black', label='measured')
    x_grid = np.linspace(0, max(x) * 1.05, 100)
    ax.plot(x_grid, slope * x_grid + intercept, 'b-', linewidth=2,
            label=f'fitted: α={fitted_alpha_post:.3e}, β={fitted_beta:.3f}')
    ax.plot(x_grid, ALPHA_POST * (1 + BETA * x_grid), 'g--', linewidth=2,
            label=f'paper: α={ALPHA_POST:.3e}, β={BETA:.3f}')
    ax.set_xlabel("IF")
    ax.set_ylabel("T / L_sum")
    ax.set_title(f"Exp 2: T/L_sum vs IF (BS={BATCH_SIZE}, L_sum={L_SUM})")
    ax.legend()
    ax.grid(True, linestyle='--', alpha=0.5)
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "exp2_sweep_IF.png"), dpi=200)
    plt.close()
    print(f" Saved to {out_dir}/exp2_*")


# ==================== experiment 3:random sampling MAPE ====================

def experiment_3(out_dir, n_samples=120):
    np.random.seed(2026)
    rows = []
    print(f"\n{'='*60}\nExperiment 3: random sampling MAPE (n={n_samples})\n{'='*60}")
    for i in range(n_samples):
        bs = int(np.random.randint(56, 81))
        L_sum = int(np.random.randint(100_000, 260_001))
        target_IF = float(np.random.choice([0, 1, 2, 3, 4, 5, 6, 8, 10]))

        seq_lens = generate_seq_lens_from_IF(bs, L_sum, target_IF)
        lat = run_decode_kernel(bs, seq_lens)
        ai = actual_IF(seq_lens)

        T_pred_paper = ALPHA_POST * L_sum * (1 + BETA * ai)
        T_pred_linear = ALPHA_POST * L_sum # baseline without beta term

        rows.append(dict(BS=bs, L_sum=L_sum, target_IF=target_IF, actual_IF=ai,
                         T_actual=lat, T_pred_paper=T_pred_paper,
                         T_pred_linear=T_pred_linear))
        if (i + 1) % 10 == 0:
            print(f"  [{i+1}/{n_samples}] BS={bs}, L_sum={L_sum//1000}k, IF={ai:.2f}, T={lat:.4f}")

    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(out_dir, "exp3_random_mape.csv"), index=False)

    def mape(actual, pred):
        return np.mean(np.abs((actual - pred) / actual)) * 100

    mape_paper = mape(df["T_actual"], df["T_pred_paper"])
    mape_linear = mape(df["T_actual"], df["T_pred_linear"])

    # Residualand IF / L_sum correlation (detect systematic bias)
    res = (df["T_actual"] - df["T_pred_paper"]).values
    corr_IF = np.corrcoef(res, df["actual_IF"].values)[0, 1]
    corr_Lsum = np.corrcoef(res, df["L_sum"].values)[0, 1]

    print(f"\n --- experiment 3 Analysis ---")
    print(f"  MAPE (paper formula)  = {mape_paper:.2f}%")
    print(f"  MAPE (linear no β)    = {mape_linear:.2f}%")
    print(f" Residual corr w/ IF  = {corr_IF:+.3f}  (large means beta is wrong)")
    print(f" Residual corr w/ L_sum= {corr_Lsum:+.3f} (large means alpha_post is wrong)")

    summary = dict(MAPE_paper=mape_paper, MAPE_linear=mape_linear,
                   resid_corr_IF=corr_IF, resid_corr_Lsum=corr_Lsum)
    pd.DataFrame([summary]).to_csv(os.path.join(out_dir, "exp3_summary.csv"), index=False)

    # Scatter plot: predicted vs actual
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    for ax, col, title in [(axes[0], "T_pred_paper", "Paper formula"),
                            (axes[1], "T_pred_linear", "Linear (no β)")]:
        ax.scatter(df["T_actual"], df[col], alpha=0.6, s=40,
                   c=df["actual_IF"], cmap='viridis')
        m = max(df["T_actual"].max(), df[col].max()) * 1.05
        ax.plot([0, m], [0, m], 'k--', linewidth=1)
        ax.set_xlabel("T_actual (ms)")
        ax.set_ylabel("T_pred (ms)")
        ax.set_title(f"{title}\nMAPE = {mape(df['T_actual'], df[col]):.2f}%")
        ax.grid(True, linestyle='--', alpha=0.5)
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "exp3_random_mape.png"), dpi=200)
    plt.close()
    print(f" Saved to {out_dir}/exp3_*")


# ==================== Main ====================

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--exp", choices=["1", "2", "3", "all"], default="all")
    parser.add_argument("--out-dir", default="validate_results")
    parser.add_argument("--n-samples", type=int, default=120, help="sample count for experiment 3")
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)

    if args.exp in ("2", "all"):
        experiment_2(args.out_dir) # fastest and most important, run first
    if args.exp in ("1", "all"):
        experiment_1(args.out_dir)
    if args.exp in ("3", "all"):
        experiment_3(args.out_dir, n_samples=args.n_samples)

    print("\nDone.")
