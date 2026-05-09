"""
用真实 server.log 的 Decode batch 快照验证代价模型
T_pred = α_post × L_sum × (1 + β × IF)

日志每行格式（示例）：
[2026-05-08 20:52:10 DP1 TP1 EP1] Decode batch [441],
  #running-req: 52, #token: 20187, ..., max_seq_len: 5404, avg_seq_len: 386, ...

用法：
  python3 validate_real_log.py --log /path/to/server.log
  python3 validate_real_log.py --log /path/to/server.log --min-bs 52 --max-samples 100
"""

import argparse
import os
import re

import numpy as np
import pandas as pd
import torch
import flashinfer
from flashinfer.testing.utils import bench_gpu_time
import matplotlib.pyplot as plt

# --- 模型配置 (Qwen3-30B-A3B) ---
PAGE_BLOCK_SIZE = 16
NUM_KV_HEADS = 4
NUM_QO_HEADS = 32
HEAD_DIM = 128
DTYPE = torch.bfloat16

# --- 待验证的论文参数 ---
ALPHA_POST = 1.4229e-6
BETA = 0.1234
TAU = 52

# --- 实测拟合参数（来自 validate_cost_model.py 实验 2）---
ALPHA_POST_FITTED = 1.383382e-6
BETA_FITTED = 0.1161


# ==================== 日志解析 ====================

LOG_PATTERN = re.compile(
    r"Decode batch \[\d+\].*?"
    r"#running-req:\s*(\d+).*?"
    r"#token:\s*(\d+).*?"
    r"max_seq_len:\s*(\d+).*?"
    r"avg_seq_len:\s*(\d+)"
)

def parse_log(log_path, min_bs=TAU, max_bs=None, max_samples=None):
    """
    从 server.log 提取 Decode batch 快照
    只取 min_bs <= #running-req <= max_bs 的行
    返回 list of dict: {BS, L_sum, L_max, L_mean, IF}
    """
    samples = []
    with open(log_path) as f:
        for line in f:
            m = LOG_PATTERN.search(line)
            if not m:
                continue
            bs = int(m.group(1))
            L_sum = int(m.group(2))
            L_max = int(m.group(3))
            L_mean = int(m.group(4))
            if bs < min_bs or L_sum == 0 or L_mean == 0:
                continue
            if max_bs is not None and bs > max_bs:
                continue
            IF = L_max / L_mean - 1
            samples.append(dict(BS=bs, L_sum=L_sum, L_max=L_max, L_mean=L_mean, IF=IF))

    bs_desc = f"BS >= {min_bs}" + (f" 且 BS <= {max_bs}" if max_bs else "")
    print(f"  解析到 {len(samples)} 条 {bs_desc} 的快照")
    if max_samples and len(samples) > max_samples:
        # 均匀采样，保留多样性
        idx = np.linspace(0, len(samples) - 1, max_samples, dtype=int)
        samples = [samples[i] for i in idx]
        print(f"  均匀采样至 {len(samples)} 条")
    return samples


# ==================== 序列构造 ====================

def make_seq_lens(BS, L_sum, L_max):
    """
    从 (BS, L_sum, L_max) 构造序列长度：
    1 个长序列 = L_max，其余均分剩余 tokens
    """
    seq_lens = torch.zeros(BS, dtype=torch.long)
    seq_lens[0] = L_max
    remaining = L_sum - L_max
    n_short = BS - 1
    if n_short <= 0:
        return seq_lens
    if remaining < 0:
        # 极端情况：L_max > L_sum，全部设为 L_max/BS
        seq_lens[:] = max(1, L_sum // BS)
        return seq_lens
    short_base = max(1, remaining // n_short)
    seq_lens[1:] = short_base
    diff = L_sum - seq_lens.sum().item()
    if diff != 0:
        seq_lens[-1] = max(1, seq_lens[-1].item() + diff)
    return seq_lens


# ==================== FlashInfer kernel ====================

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


# ==================== 主实验 ====================

def run(log_path, min_bs, max_bs, max_samples, out_dir):
    os.makedirs(out_dir, exist_ok=True)

    print(f"\n解析日志: {log_path}")
    snapshots = parse_log(log_path, min_bs=min_bs, max_bs=max_bs, max_samples=max_samples)
    if not snapshots:
        print("没有符合条件的快照，退出")
        return

    rows = []
    print(f"\n开始测量（共 {len(snapshots)} 个快照）...")
    for i, s in enumerate(snapshots):
        BS, L_sum, L_max, L_mean_log = (
            s["BS"], s["L_sum"], s["L_max"], s["L_mean"]
        )
        seq_lens = make_seq_lens(BS, L_sum, L_max)

        # 实际统计（构造后可能和 log 轻微不同）
        actual_L_max = seq_lens.max().item()
        actual_L_mean = seq_lens.float().mean().item()
        actual_IF = actual_L_max / actual_L_mean - 1

        T_actual = run_decode_kernel(BS, seq_lens)
        T_pred_paper   = ALPHA_POST        * L_sum * (1 + BETA        * actual_IF)
        T_pred_fitted  = ALPHA_POST_FITTED * L_sum * (1 + BETA_FITTED * actual_IF)
        T_pred_linear  = ALPHA_POST        * L_sum  # 无 β 项 baseline

        rows.append(dict(
            BS=BS, L_sum=L_sum, L_max=L_max,
            L_mean_log=L_mean_log, actual_IF=actual_IF,
            T_actual=T_actual,
            T_pred_paper=T_pred_paper,
            T_pred_fitted=T_pred_fitted,
            T_pred_linear=T_pred_linear,
        ))
        print(f"  [{i+1:>3}/{len(snapshots)}] BS={BS:>3}, L_sum={L_sum:>7}, "
              f"IF={actual_IF:.2f}, T={T_actual:.4f} ms  "
              f"| paper={T_pred_paper:.4f}  fitted={T_pred_fitted:.4f}")

    df = pd.DataFrame(rows)
    csv_path = os.path.join(out_dir, "real_log_results.csv")
    df.to_csv(csv_path, index=False)

    # ==================== 分析 ====================
    def mape(actual, pred):
        return np.mean(np.abs((actual - pred) / actual)) * 100

    mape_paper  = mape(df["T_actual"], df["T_pred_paper"])
    mape_fitted = mape(df["T_actual"], df["T_pred_fitted"])
    mape_linear = mape(df["T_actual"], df["T_pred_linear"])

    res_paper = df["T_actual"].values - df["T_pred_paper"].values
    corr_IF   = np.corrcoef(res_paper, df["actual_IF"].values)[0, 1]
    corr_Lsum = np.corrcoef(res_paper, df["L_sum"].values)[0, 1]
    corr_BS   = np.corrcoef(res_paper, df["BS"].values)[0, 1]

    print(f"\n{'='*60}")
    print("分析结果")
    print(f"{'='*60}")
    print(f"  样本数:                  {len(df)}")
    print(f"  BS 范围:                 {df['BS'].min()} ~ {df['BS'].max()}")
    print(f"  L_sum 范围:              {df['L_sum'].min()} ~ {df['L_sum'].max()}")
    print(f"  IF 范围:                 {df['actual_IF'].min():.2f} ~ {df['actual_IF'].max():.2f}")
    print()
    print(f"  MAPE (paper  α,β):       {mape_paper:.2f}%")
    print(f"  MAPE (fitted α,β):       {mape_fitted:.2f}%")
    print(f"  MAPE (linear, no β):     {mape_linear:.2f}%")
    print()
    print(f"  残差(paper)与 IF   相关: {corr_IF:+.3f}  (大→β不准)")
    print(f"  残差(paper)与 L_sum相关: {corr_Lsum:+.3f}  (大→α_post不准)")
    print(f"  残差(paper)与 BS   相关: {corr_BS:+.3f}  (大→公式缺 BS 项)")

    summary = dict(
        n=len(df),
        MAPE_paper=mape_paper, MAPE_fitted=mape_fitted, MAPE_linear=mape_linear,
        corr_IF=corr_IF, corr_Lsum=corr_Lsum, corr_BS=corr_BS,
    )
    pd.DataFrame([summary]).to_csv(os.path.join(out_dir, "real_log_summary.csv"), index=False)

    # ==================== 绘图 ====================
    _, axes = plt.subplots(1, 3, figsize=(15, 5))
    configs = [
        ("T_pred_paper",  f"Paper (α,β)\nMAPE={mape_paper:.2f}%"),
        ("T_pred_fitted", f"Fitted (α,β)\nMAPE={mape_fitted:.2f}%"),
        ("T_pred_linear", f"Linear (no β)\nMAPE={mape_linear:.2f}%"),
    ]
    for ax, (col, title) in zip(axes, configs):
        ax.scatter(df["T_actual"], df[col], c=df["actual_IF"],
                   cmap="viridis", s=40, alpha=0.7, edgecolors="black", linewidth=0.3)
        m = max(df["T_actual"].max(), df[col].max()) * 1.05
        ax.plot([0, m], [0, m], "k--", linewidth=1)
        ax.set_xlabel("T_actual (ms)")
        ax.set_ylabel("T_pred (ms)")
        ax.set_title(title)
        ax.grid(True, linestyle="--", alpha=0.4)

    plt.suptitle("Real-log validation (color=IF)", y=1.01)
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "real_log_results.png"), dpi=200, bbox_inches="tight")
    plt.close()
    print(f"\n结果保存到 {out_dir}/")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--log", required=True, help="server.log 路径")
    parser.add_argument("--min-bs", type=int, default=TAU,
                        help=f"只取 #running-req >= 此值的行（默认 τ={TAU}）")
    parser.add_argument("--max-bs", type=int, default=None,
                        help="只取 #running-req <= 此值的行（默认不限）")
    parser.add_argument("--max-samples", type=int, default=150,
                        help="最多使用多少个快照（均匀采样，默认 150）")
    parser.add_argument("--out-dir", default="validate_results_real")
    args = parser.parse_args()

    run(args.log, args.min_bs, args.max_bs, args.max_samples, args.out_dir)
