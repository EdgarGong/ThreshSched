"""
Recalibrate the cost model and introduce a BS correction:
    T = α(BS) × L_sum × (1 + β_eff(IF) × min(IF, IF_CAP))

Two phases:
  Phase 1: fix IF=0, sweep (BS, L_sum) → Fit α(BS)
  Phase 2: fix L_sum, sweep (BS, IF) → Fit β(check whether beta depends on BS)

Usage:
  python3 calibrate_model.py
  python3 calibrate_model.py --exp 1
  python3 calibrate_model.py --exp 2
"""

import argparse
import os

import numpy as np
import pandas as pd
import torch
import flashinfer
from flashinfer.testing.utils import bench_gpu_time
import matplotlib.pyplot as plt
from scipy.optimize import curve_fit

# --- model configuration (Qwen3-30B-A3B) ---
PAGE_BLOCK_SIZE = 16
NUM_KV_HEADS = 4
NUM_QO_HEADS = 32
HEAD_DIM = 128
DTYPE = torch.bfloat16

# --- Old parameters (for comparison)---
ALPHA_POST_PAPER = 1.4229e-6
BETA_PAPER = 0.1234
IF_CAP = 12 # IF above this value is treated as saturated and clamped


# ==================== Kernel ====================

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
    return float(np.median(bench_gpu_time(lambda: wrapper.run(q, kv_data))))


def make_seq_lens_uniform(batch_size, total_tokens):
    """Uniform distribution(IF=0)"""
    base = total_tokens // batch_size
    seq_lens = torch.full((batch_size,), base, dtype=torch.long)
    seq_lens[0] += total_tokens - seq_lens.sum().item()
    return seq_lens


def make_seq_lens_from_IF(batch_size, total_tokens, IF):
    """one long plus (N-1) short"""
    if IF == 0:
        return make_seq_lens_uniform(batch_size, total_tokens)
    L_mean = total_tokens / batch_size
    L_max = int(L_mean * (1 + IF))
    n_short = batch_size - 1
    remaining = max(n_short, total_tokens - L_max)
    L_max = total_tokens - remaining
    L_short = max(1, remaining // n_short)
    seq_lens = torch.zeros(batch_size, dtype=torch.long)
    seq_lens[0] = L_max
    seq_lens[1:] = L_short
    diff = total_tokens - seq_lens.sum().item()
    if diff != 0:
        seq_lens[-1] = max(1, seq_lens[-1].item() + diff)
    return seq_lens


# ==================== Phase 1: Fit α(BS) ====================

def phase1_fit_alpha(out_dir):
    """
    fix IF=0(uniform), sweep (BS, L_sum)
    For each BS, use multiple L_sum values for linear regression to obtain the slope alpha(BS)=T/L_sum
    """
    BS_LIST   = [52, 60, 70, 80, 90, 100, 110, 120, 140, 160]
    LSUM_LIST = [20_000, 30_000, 40_000, 60_000, 80_000, 100_000, 120_000, 150_000]

    rows = []
    print(f"\n{'='*60}\nPhase 1: fix IF=0, sweep (BS, L_sum)\n{'='*60}")
    for bs in BS_LIST:
        for L_sum in LSUM_LIST:
            seq_lens = make_seq_lens_uniform(bs, L_sum)
            lat = run_decode_kernel(bs, seq_lens)
            rows.append(dict(BS=bs, L_sum=L_sum, Latency=lat, alpha_sample=lat/L_sum))
            print(f"  BS={bs:>3}, L_sum={L_sum:>7}, T={lat:.4f} ms, α={lat/L_sum:.4e}")

    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(out_dir, "phase1_raw.csv"), index=False)

    # For each BS, fit the slope by least squares through the origin
    alpha_by_bs = {}
    for bs in BS_LIST:
        sub = df[df["BS"] == bs]
        L = sub["L_sum"].values.astype(float)
        T = sub["Latency"].values
        alpha = np.sum(T * L) / np.sum(L ** 2)
        alpha_by_bs[bs] = alpha

    bs_arr   = np.array(sorted(alpha_by_bs.keys()), dtype=float)
    alpha_arr = np.array([alpha_by_bs[b] for b in bs_arr])

    print(f"\n --- α(BS) fit results ---")
    print(f"  {'BS':>4} | {'α_fitted':>12} | {'vs paper':>10}")
    for b, a in zip(bs_arr, alpha_arr):
        print(f"  {int(b):>4} | {a:.6e} | {(a-ALPHA_POST_PAPER)/ALPHA_POST_PAPER*100:+.1f}%")

    # Fit function form:α(BS) = a + b/BS (larger overhead at low BS, approaching a constant at high BS)
    def alpha_func(bs, a, b):
        return a + b / bs

    try:
        popt, _ = curve_fit(alpha_func, bs_arr, alpha_arr,
                            p0=[1.2e-6, 1e-4], maxfev=10000)
        a_fit, b_fit = popt
        print(f"\n Fit α(BS) = {a_fit:.4e} + {b_fit:.4e}/BS")
        print(f" validation (BS=80): α(80) = {alpha_func(80, *popt):.4e} (measured: {alpha_by_bs.get(80,'N/A')})")
    except Exception as e:
        print(f" curve_fit failed: {e}")
        a_fit, b_fit = ALPHA_POST_PAPER, 0.0

    # Save parameters
    fit_result = dict(a=a_fit, b=b_fit, alpha_paper=ALPHA_POST_PAPER)
    pd.DataFrame([fit_result]).to_csv(os.path.join(out_dir, "phase1_alpha_fit.csv"), index=False)
    pd.DataFrame([{"BS": b, "alpha": alpha_by_bs[b]} for b in sorted(alpha_by_bs)]).to_csv(
        os.path.join(out_dir, "phase1_alpha_by_bs.csv"), index=False)

    # Plotting
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.scatter(bs_arr, alpha_arr * 1e6, color='#69a8d8', s=80, edgecolors='black',
               linewidth=0.5, zorder=3, label='measured α(BS)')
    bs_grid = np.linspace(50, 170, 200)
    ax.plot(bs_grid, alpha_func(bs_grid, a_fit, b_fit) * 1e6, 'b-', linewidth=2,
            label=f'fit: {a_fit:.2e} + {b_fit:.2e}/BS')
    ax.axhline(ALPHA_POST_PAPER * 1e6, color='red', linestyle='--', linewidth=1.5,
               label=f'paper α={ALPHA_POST_PAPER:.2e}')
    ax.set_xlabel("BS (#running-req)")
    ax.set_ylabel("α(BS)  [×10⁻⁶]")
    ax.set_title("Phase 1: α(BS) calibration (IF=0)")
    ax.legend()
    ax.grid(True, linestyle='--', alpha=0.5)
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "phase1_alpha_bs.png"), dpi=200)
    plt.close()

    print(f" Figure saved to {out_dir}/phase1_alpha_bs.png")
    return a_fit, b_fit, alpha_by_bs


# ==================== Phase 2: Fit β(BS, IF) ====================

def phase2_fit_beta(a_fit, b_fit, out_dir):
    """
    For several BS values, sweep IF=[0..20], normalize with alpha(BS) from Phase 1, then fit beta
    Observe whether beta changes with BS
    """
    BS_LIST  = [60, 80, 100, 120, 160]
    IF_LIST  = [0, 1, 2, 3, 4, 5, 6, 8, 10, 12, 15, 20]
    L_SUM    = 80_000

    def alpha_func(bs):
        return a_fit + b_fit / bs

    rows = []
    print(f"\n{'='*60}\nPhase 2: sweep (BS, IF), fix L_sum={L_SUM}\n{'='*60}")
    for bs in BS_LIST:
        alpha_bs = alpha_func(bs)
        for IF in IF_LIST:
            seq_lens = make_seq_lens_from_IF(bs, L_SUM, IF)
            actual_IF = (seq_lens.max().item() / seq_lens.float().mean().item()) - 1
            lat = run_decode_kernel(bs, seq_lens)
            normalized = lat / (alpha_bs * L_SUM) # = 1 + β * IF(if the formula is correct)
            rows.append(dict(BS=bs, target_IF=IF, actual_IF=actual_IF,
                             L_sum=L_SUM, Latency=lat, normalized=normalized))
            print(f"  BS={bs:>3}, IF={IF:>2} (actual={actual_IF:.2f}), "
                  f"T={lat:.4f} ms, norm={normalized:.4f}")

    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(out_dir, "phase2_raw.csv"), index=False)

    # Fit beta for each BS:norm = 1 + β * IF(IF=0 point forced through 1)
    print(f"\n --- β(BS) fit results ---")
    print(f"  {'BS':>4} | {'β_fitted':>10} | {'vs paper':>10} | R²")
    beta_by_bs = {}
    for bs in BS_LIST:
        sub = df[(df["BS"] == bs) & (df["actual_IF"] > 0)]
        IF_vals = sub["actual_IF"].values
        norm_vals = sub["normalized"].values - 1  # = β * IF
        beta = np.sum(norm_vals * IF_vals) / np.sum(IF_vals ** 2)
        # R²
        pred = beta * IF_vals
        ss_res = np.sum((norm_vals - pred) ** 2)
        ss_tot = np.sum((norm_vals - norm_vals.mean()) ** 2)
        r2 = 1 - ss_res / ss_tot if ss_tot > 0 else 1.0
        beta_by_bs[bs] = beta
        print(f"  {bs:>4} | {beta:>10.4f} | {(beta-BETA_PAPER)/BETA_PAPER*100:+.1f}% | {r2:.4f}")

    pd.DataFrame([{"BS": b, "beta": beta_by_bs[b]} for b in sorted(beta_by_bs)]).to_csv(
        os.path.join(out_dir, "phase2_beta_by_bs.csv"), index=False)

    # Plotting 1:norm vs IF(one line per BS)
    fig, ax = plt.subplots(figsize=(8, 5))
    colors = ['#69a8d8', '#ea8279', '#289c8e', '#f0a500', '#9b59b6']
    IF_grid = np.linspace(0, 20, 100)
    for bs, c in zip(BS_LIST, colors):
        sub = df[df["BS"] == bs]
        ax.scatter(sub["actual_IF"], sub["normalized"], color=c, s=50, alpha=0.8,
                   edgecolors='black', linewidth=0.3, label=f'BS={bs}')
        beta = beta_by_bs[bs]
        ax.plot(IF_grid, 1 + beta * IF_grid, color=c, linestyle='-', linewidth=1.5)
    # Reference:paper Parameter
    ax.plot(IF_grid, 1 + BETA_PAPER * IF_grid, 'k--', linewidth=1.5, label='paper β=0.1234')
    ax.set_xlabel("IF")
    ax.set_ylabel("T / (α(BS) × L_sum)")
    ax.set_title("Phase 2: normalized latency vs IF (by BS)")
    ax.legend(fontsize=9)
    ax.grid(True, linestyle='--', alpha=0.5)
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "phase2_beta_by_bs.png"), dpi=200)
    plt.close()

    # Plotting 2:β vs BS
    bs_arr  = np.array(sorted(beta_by_bs.keys()), dtype=float)
    beta_arr = np.array([beta_by_bs[b] for b in bs_arr])
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.scatter(bs_arr, beta_arr, color='#ea8279', s=80, edgecolors='black',
               linewidth=0.5, zorder=3)
    ax.axhline(BETA_PAPER, color='red', linestyle='--', linewidth=1.5,
               label=f'paper β={BETA_PAPER}')
    ax.set_xlabel("BS")
    ax.set_ylabel("β")
    ax.set_title("Phase 2: β vs BS")
    ax.legend()
    ax.grid(True, linestyle='--', alpha=0.5)
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "phase2_beta_trend.png"), dpi=200)
    plt.close()

    print(f" Figure saved to {out_dir}/phase2_*.png")
    return beta_by_bs


# ==================== Phase 3: validate MAPE with new parameters ====================

def phase3_validate(a_fit, b_fit, beta_by_bs, out_dir):
    """
    Use random sampling to compare MAPE of old parameters vs new alpha(BS) parameters
    """
    np.random.seed(42)

    BS_LIST = list(beta_by_bs.keys())
    beta_arr = np.array([beta_by_bs[b] for b in BS_LIST])
    beta_mean = float(np.mean(beta_arr)) # If beta is independent of BS, use the mean value

    def alpha_func(bs):
        return a_fit + b_fit / bs

    rows = []
    N = 120
    print(f"\n{'='*60}\nPhase 3: random samplingvalidation (n={N})\n{'='*60}")
    for i in range(N):
        bs = int(np.random.choice([52, 60, 70, 80, 90, 100, 110, 120, 140, 160]))
        L_sum = int(np.random.randint(40_000, 150_001))
        target_IF = float(np.random.choice([0, 1, 2, 3, 4, 5, 6, 8, 10, 12, 15]))

        seq_lens = make_seq_lens_from_IF(bs, L_sum, target_IF)
        lat = run_decode_kernel(bs, seq_lens)
        actual_IF = (seq_lens.max().item() / seq_lens.float().mean().item()) - 1
        IF_capped = min(actual_IF, IF_CAP)

        alpha_new = alpha_func(bs)
        T_pred_new   = alpha_new         * L_sum * (1 + beta_mean  * IF_capped)
        T_pred_paper = ALPHA_POST_PAPER  * L_sum * (1 + BETA_PAPER * actual_IF)
        T_pred_paper_capped = ALPHA_POST_PAPER * L_sum * (1 + BETA_PAPER * IF_capped)

        rows.append(dict(BS=bs, L_sum=L_sum, actual_IF=actual_IF,
                         T_actual=lat,
                         T_pred_new=T_pred_new,
                         T_pred_paper=T_pred_paper,
                         T_pred_paper_capped=T_pred_paper_capped))
        if (i + 1) % 20 == 0:
            print(f"  [{i+1}/{N}] BS={bs}, L_sum={L_sum//1000}k, IF={actual_IF:.2f}, T={lat:.4f}")

    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(out_dir, "phase3_validation.csv"), index=False)

    def mape(actual, pred):
        return np.mean(np.abs((actual - pred) / actual)) * 100

    print(f"\n --- Phase 3 MAPE comparison ---")
    configs = [
        ("T_pred_paper",    "old paper parameters(no cap)"),
        ("T_pred_paper_capped", f"old paper parameters(IF cap={IF_CAP})"),
        ("T_pred_new",     f"new alpha(BS) + β_mean={beta_mean:.4f}(IF cap={IF_CAP})"),
    ]
    for col, label in configs:
        m = mape(df["T_actual"], df[col])
        print(f"  {label:45s}: MAPE = {m:.2f}%")

    # Residual diagnostics(new parameters)
    res = df["T_actual"].values - df["T_pred_new"].values
    print(f"\n New-parameter residual correlations:")
    print(f"  and IF : {np.corrcoef(res, df['actual_IF'])[0,1]:+.3f}")
    print(f"  and L_sum: {np.corrcoef(res, df['L_sum'])[0,1]:+.3f}")
    print(f"  and BS : {np.corrcoef(res, df['BS'])[0,1]:+.3f}")

    # Plotting
    fig, axes = plt.subplots(1, 3, figsize=(14, 5))
    for ax, (col, label) in zip(axes, configs):
        m = mape(df["T_actual"], df[col])
        sc = ax.scatter(df["T_actual"], df[col], c=df["BS"],
                        cmap="viridis", s=40, alpha=0.7,
                        edgecolors="black", linewidth=0.3)
        plt.colorbar(sc, ax=ax, label="BS")
        top = max(df["T_actual"].max(), df[col].max()) * 1.05
        ax.plot([0, top], [0, top], "k--", linewidth=1)
        ax.set_xlabel("T_actual (ms)")
        ax.set_ylabel("T_pred (ms)")
        ax.set_title(f"{label}\nMAPE={m:.2f}%")
        ax.grid(True, linestyle="--", alpha=0.4)
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "phase3_mape.png"), dpi=200, bbox_inches="tight")
    plt.close()
    print(f" Figure saved to {out_dir}/phase3_mape.png")


# ==================== Main ====================

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--exp", choices=["1", "2", "3", "all"], default="all")
    parser.add_argument("--out-dir", default="calibrate_results")
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)

    if args.exp in ("1", "all"):
        a_fit, b_fit, alpha_by_bs = phase1_fit_alpha(args.out_dir)
    else:
        # Load from existing results
        p = pd.read_csv(os.path.join(args.out_dir, "phase1_alpha_fit.csv"))
        a_fit, b_fit = float(p["a"]), float(p["b"])
        print(f"Load Phase 1 results: α(BS) = {a_fit:.4e} + {b_fit:.4e}/BS")
        alpha_by_bs = {}

    if args.exp in ("2", "all"):
        beta_by_bs = phase2_fit_beta(a_fit, b_fit, args.out_dir)
    else:
        p = pd.read_csv(os.path.join(args.out_dir, "phase2_beta_by_bs.csv"))
        beta_by_bs = dict(zip(p["BS"].astype(int), p["beta"]))
        print(f"Load Phase 2 results: β_by_BS = {beta_by_bs}")

    if args.exp in ("3", "all"):
        phase3_validate(a_fit, b_fit, beta_by_bs, args.out_dir)

    print("\nDone.")
