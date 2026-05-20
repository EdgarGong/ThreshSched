"""
Graham-bound 代价模型一体化标定 + 验证脚本

公式：
  T = α₁·L_sum + α₂·L_max + α₃·BS + c₀

标定方法：
  A）合成网格（默认）：直接在 (BS, L_sum, L_max) 三个模型变量上做独立网格扫描。
     不经过 IF，因为 L_max=(1+IF)×L_sum/BS 会使 L_max 与 L_sum 强相关。
  B）真实 log 数据（推荐）：用 measure_real_seqlens.py 测出的 CSV 作为训练集，
     随机划分 train/test，训练用真实批次分布，避免"1长n短"人造偏差。

可选验证：
  若提供 --holdout-csv，用标定系数在该数据上计算 holdout MAPE（外部测试集）。

用法：
  # A：合成网格标定 + 外部 holdout 验证
  python3 graham_calibrate.py --holdout-csv wave_sim_results_seq_lens_log_actual/wave_sim_data.csv

  # B：用真实 log 数据训练，内部 80/20 随机划分做验证
  python3 graham_calibrate.py --train-csv real_seqlens_measured/measured_data.csv --min-bs 52

  # B + 外部 holdout（train-csv 全部用于训练，holdout-csv 作为独立测试集）
  python3 graham_calibrate.py --train-csv real_seqlens_measured/measured_data.csv \\
      --holdout-csv wave_sim_results_seq_lens_log_actual/wave_sim_data.csv

  # 跳过 GPU，加载已有合成标定数据
  python3 graham_calibrate.py --skip-gpu --holdout-csv wave_sim_results_seq_lens_log_actual/wave_sim_data.csv
"""

import argparse
import os

import numpy as np
import pandas as pd
import torch
import flashinfer
from flashinfer.testing.utils import bench_gpu_time

# ─── 模型配置 (Qwen3-30B-A3B, A800) ───────────────────────────────────────────
PAGE_BLOCK_SIZE = 16
NUM_KV_HEADS    = 4
NUM_QO_HEADS    = 32
HEAD_DIM        = 128
DTYPE           = torch.bfloat16

# 对比基线（论文参数）
ALPHA_POST_PAPER = 1.4229e-6
BETA_PAPER       = 0.1234

# ─── 标定网格：直接扫 (BS, L_sum, L_max) ──────────────────────────────────────
#
# 三个变量来自独立网格，corr(L_sum, L_max) ≈ 0.12（vs IF 参数化的 0.43）。
# 过滤条件：L_max ≥ L_sum/BS（不能小于均值）且 L_max ≤ L_sum-(BS-1)（剩余可分配）。
# 有效点约 155 个，约 10-15 分钟。
#
# 覆盖范围：
#   BS    : [52, 160]，含 post-threshold 全区间
#   L_sum : [20k, 120k]，含真实负载下限 22k
#   L_max : [500, 16000]，绝对值，不依赖 L_sum

BS_GRID    = [52, 60, 70, 80, 90, 100, 110, 120, 140, 160]
LSUM_GRID  = [20_000, 40_000, 60_000, 80_000, 120_000]
LMAX_GRID  = [500, 1000, 2000, 4000, 8000, 16000]


def _valid_points():
    """返回所有合法的 (BS, L_sum, L_max) 组合。"""
    pts = []
    for bs in BS_GRID:
        for l_sum in LSUM_GRID:
            l_mean = l_sum / bs
            for l_max in LMAX_GRID:
                if l_max < l_mean:
                    continue
                if l_max > l_sum - (bs - 1):
                    continue
                pts.append((bs, l_sum, l_max))
    return pts


# ─── FlashInfer kernel ─────────────────────────────────────────────────────────

def run_decode_kernel(batch_size: int, seq_lens: np.ndarray) -> float:
    """测量一次 BatchDecode 延迟（毫秒），返回多次测量的中位数。"""
    sl = torch.tensor(seq_lens, dtype=torch.int32)
    sl_blocks = torch.ceil(sl / PAGE_BLOCK_SIZE).int()
    kv_indptr = torch.cat([torch.tensor([0]), torch.cumsum(sl_blocks, 0)]).int()
    last_page_len = (sl - (sl_blocks - 1) * PAGE_BLOCK_SIZE).int()
    num_blocks = int(kv_indptr[-1].item())

    q       = torch.rand(batch_size, NUM_QO_HEADS, HEAD_DIM, dtype=DTYPE, device="cuda:0")
    kv_data = torch.randn(num_blocks, 2, PAGE_BLOCK_SIZE, NUM_KV_HEADS, HEAD_DIM,
                          dtype=DTYPE, device="cuda:0")
    workspace = torch.empty(256 * 1024 * 1024, dtype=torch.uint8, device="cuda:0")

    wrapper = flashinfer.BatchDecodeWithPagedKVCacheWrapper(
        workspace, kv_layout="NHD", use_tensor_cores=True
    )
    wrapper.plan(
        kv_indptr.cuda(), torch.arange(num_blocks, dtype=torch.int32).cuda(),
        last_page_len.cuda(),
        NUM_QO_HEADS, NUM_KV_HEADS, HEAD_DIM, PAGE_BLOCK_SIZE,
        data_type=DTYPE, q_data_type=DTYPE,
    )
    for _ in range(5):
        wrapper.run(q, kv_data)
    return float(np.median(bench_gpu_time(lambda: wrapper.run(q, kv_data))))


def make_seq_lens(batch_size: int, total_tokens: int, l_max: int) -> np.ndarray:
    """构造序列长度：1 个长请求（l_max）+ (BS-1) 个均等短请求。"""
    sl = np.zeros(batch_size, dtype=np.int64)
    sl[0] = l_max
    remaining = total_tokens - l_max
    n_short = batch_size - 1
    if n_short > 0 and remaining > 0:
        base = remaining // n_short
        sl[1:] = max(1, base)
        diff = total_tokens - int(sl.sum())
        sl[-1] = max(1, sl[-1] + diff)
    return sl


# ─── 标定 ──────────────────────────────────────────────────────────────────────

def run_calibration(out_dir: str) -> pd.DataFrame:
    """GPU 网格扫描，返回包含所有测量点的 DataFrame。"""
    pts = _valid_points()
    total = len(pts)
    print(f"\n标定网格扫描（共 {total} 个有效测量点）")
    print(f"  BS:    {BS_GRID}")
    print(f"  L_sum: {LSUM_GRID}")
    print(f"  L_max: {LMAX_GRID}")
    print(f"  过滤条件: L_max ∈ [L_sum/BS, L_sum-(BS-1)]\n")

    rows = []
    for idx, (bs, l_sum, l_max) in enumerate(pts, 1):
        sl = make_seq_lens(bs, l_sum, l_max)
        actual_lmax = int(sl.max())
        actual_if   = actual_lmax / sl.mean() - 1
        lat = run_decode_kernel(bs, sl)
        rows.append(dict(BS=bs, L_sum=l_sum, L_max=actual_lmax,
                         actual_IF=actual_if, T=lat))
        print(f"  [{idx:>3}/{total}] BS={bs:>3}  L_sum={l_sum:>7}  "
              f"L_max={actual_lmax:>6}  IF={actual_if:>5.2f}  T={lat:.4f} ms")

    df = pd.DataFrame(rows)
    os.makedirs(out_dir, exist_ok=True)
    df.to_csv(os.path.join(out_dir, "calibration_data.csv"), index=False)
    return df


# ─── 拟合 ──────────────────────────────────────────────────────────────────────

def fit_graham_linear(df: pd.DataFrame):
    """T = α₁·L_sum + α₂·L_max + α₃·BS + c₀"""
    X = np.column_stack([df["L_sum"], df["L_max"], df["BS"], np.ones(len(df))])
    y = df["T"].values
    params, *_ = np.linalg.lstsq(X, y, rcond=None)
    return params


def fit_graham_plus(df: pd.DataFrame):
    """T = α₁·L_sum + α₂·L_max + α₃·BS + α₄·BS·L_max + c₀"""
    X = np.column_stack([df["L_sum"], df["L_max"], df["BS"],
                         df["BS"] * df["L_max"], np.ones(len(df))])
    y = df["T"].values
    params, *_ = np.linalg.lstsq(X, y, rcond=None)
    return params


def mape(actual: np.ndarray, pred: np.ndarray) -> float:
    return float(np.mean(np.abs((actual - pred) / actual)) * 100)


def residual_corrs(df: pd.DataFrame, residual: np.ndarray):
    result = {}
    for col in ["BS", "L_sum", "L_max", "actual_IF"]:
        v = df[col].values.astype(float)
        if np.std(v) > 0 and np.std(residual) > 0:
            result[col] = float(np.corrcoef(residual, v)[0, 1])
        else:
            result[col] = float("nan")
    return result


def filter_min_bs(df: pd.DataFrame, min_bs: int, dataset_name: str) -> pd.DataFrame:
    """过滤低 batch-size 样本；min_bs <= 0 时关闭过滤。"""
    if min_bs <= 0:
        return df
    if "BS" not in df.columns:
        raise ValueError(f"{dataset_name} csv missing required column: BS")

    before = len(df)
    filtered = df[df["BS"] >= min_bs].reset_index(drop=True)
    after = len(filtered)
    print(f"  {dataset_name} BS 过滤: BS >= {min_bs}，保留 {after}/{before} 条")
    if after == 0:
        raise ValueError(
            f"{dataset_name} has no rows after applying BS >= {min_bs}; "
            "lower --min-bs or check the input CSV"
        )
    return filtered


# ─── 报告 ──────────────────────────────────────────────────────────────────────

def print_fit_report(params_gl, params_gp, df_train: pd.DataFrame) -> None:
    X_gl = np.column_stack([df_train["L_sum"], df_train["L_max"],
                             df_train["BS"], np.ones(len(df_train))])
    pred_gl = X_gl @ params_gl
    res_gl  = df_train["T"].values - pred_gl

    X_gp = np.column_stack([df_train["L_sum"], df_train["L_max"], df_train["BS"],
                             df_train["BS"] * df_train["L_max"], np.ones(len(df_train))])
    pred_gp = X_gp @ params_gp

    # 设计矩阵健康度
    cond = np.linalg.cond(X_gl)
    r_lsum_lmax = np.corrcoef(df_train["L_sum"], df_train["L_max"])[0, 1]

    print("\n" + "=" * 60)
    print("标定数据 & 拟合结果")
    print("=" * 60)
    print(f"  样本数: {len(df_train)}  "
          f"BS [{int(df_train['BS'].min())}, {int(df_train['BS'].max())}]  "
          f"L_sum [{int(df_train['L_sum'].min())}, {int(df_train['L_sum'].max())}]  "
          f"L_max [{int(df_train['L_max'].min())}, {int(df_train['L_max'].max())}]")
    print(f"  设计矩阵条件数: {cond:.2e}  corr(L_sum,L_max): {r_lsum_lmax:.4f}")

    print(f"\n📌 graham_linear  T = α₁·L_sum + α₂·L_max + α₃·BS + c₀")
    print(f"   α₁ = {params_gl[0]:.6e}  ms/token  （内存带宽项）")
    print(f"   α₂ = {params_gl[1]:.6e}  ms/token  （关键路径项）")
    print(f"   α₃ = {params_gl[2]:.6e}  ms/req    （per-batch 开销）")
    print(f"   c₀ = {params_gl[3]:.6e}  ms        （固定开销）")
    print(f"\n   In-sample MAPE: {mape(df_train['T'].values, pred_gl):.3f}%")
    corrs = residual_corrs(df_train, res_gl)
    print(f"   残差相关: BS={corrs['BS']:+.3f}  IF={corrs['actual_IF']:+.3f}  "
          f"Lmax={corrs['L_max']:+.3f}  Lsum={corrs['L_sum']:+.3f}")

    print(f"\n📌 graham_plus  T = α₁·L_sum + α₂·L_max + α₃·BS + α₄·BS·L_max + c₀")
    print(f"   α₁={params_gp[0]:.4e}  α₂={params_gp[1]:.4e}  "
          f"α₃={params_gp[2]:.4e}  α₄={params_gp[3]:.4e}  c₀={params_gp[4]:.4e}")
    print(f"   In-sample MAPE: {mape(df_train['T'].values, pred_gp):.3f}%")


def print_holdout_report(params_gl, params_gp, df_train: pd.DataFrame,
                         df_test: pd.DataFrame) -> None:
    y_test = df_test["T"].values

    X_gl_tr = np.column_stack([df_train["L_sum"], df_train["L_max"],
                                df_train["BS"], np.ones(len(df_train))])
    X_gp_tr = np.column_stack([df_train["L_sum"], df_train["L_max"], df_train["BS"],
                                df_train["BS"] * df_train["L_max"], np.ones(len(df_train))])
    in_gl = mape(df_train["T"].values, X_gl_tr @ params_gl)
    in_gp = mape(df_train["T"].values, X_gp_tr @ params_gp)

    X_gl = np.column_stack([df_test["L_sum"], df_test["L_max"],
                             df_test["BS"], np.ones(len(df_test))])
    pred_gl  = X_gl @ params_gl
    res_gl   = y_test - pred_gl
    mape_gl  = mape(y_test, pred_gl)
    corrs_gl = residual_corrs(df_test, res_gl)

    X_gp = np.column_stack([df_test["L_sum"], df_test["L_max"], df_test["BS"],
                             df_test["BS"] * df_test["L_max"], np.ones(len(df_test))])
    pred_gp = X_gp @ params_gp
    mape_gp = mape(y_test, pred_gp)

    if_vals    = df_test["actual_IF"].values
    pred_paper = ALPHA_POST_PAPER * df_test["L_sum"].values * (1 + BETA_PAPER * if_vals)
    mape_paper = mape(y_test, pred_paper)

    print("\n" + "=" * 70)
    print("Holdout 验证（标定系数固定，在真实 log 数据上预测）")
    print(f"  训练: {len(df_train)} 点  "
          f"L_sum [{int(df_train['L_sum'].min())}, {int(df_train['L_sum'].max())}]  "
          f"L_max [{int(df_train['L_max'].min())}, {int(df_train['L_max'].max())}]")
    print(f"  测试: {len(df_test)} 点  "
          f"L_sum [{int(df_test['L_sum'].min())}, {int(df_test['L_sum'].max())}]  "
          f"L_max [{int(df_test['L_max'].min())}, {int(df_test['L_max'].max())}]")
    print("=" * 70)
    print(f"{'模型':<24} {'标定误差':>10}  {'holdout':>10}  {'Δ':>8}")
    print("-" * 70)
    print(f"{'论文公式':<24} {'—':>10}  {mape_paper:9.3f}%  {'—':>8}")
    print(f"{'graham_linear':<24} {in_gl:9.3f}%  {mape_gl:9.3f}%  {mape_gl-in_gl:+7.2f}%")
    print(f"{'graham_plus (BS·Lmax)':<24} {in_gp:9.3f}%  {mape_gp:9.3f}%  {mape_gp-in_gp:+7.2f}%")
    print("=" * 70)
    print(f"\ngraham_linear holdout 残差相关:")
    print(f"  BS={corrs_gl['BS']:+.3f}  IF={corrs_gl['actual_IF']:+.3f}  "
          f"Lmax={corrs_gl['L_max']:+.3f}  Lsum={corrs_gl['L_sum']:+.3f}")

    diff = abs(mape_gl - mape_gp)
    best = "graham_linear" if (mape_gl <= mape_gp or diff < 0.5) else "graham_plus"
    print(f"\n推荐: {best}  （Δ={diff:.2f}%，{'差别不显著取简单版' if diff < 0.5 else '差别显著'}）")


def save_params(params_gl, params_gp, out_dir: str) -> None:
    os.makedirs(out_dir, exist_ok=True)
    α1, α2, α3, c0 = params_gl
    pd.DataFrame([{
        "model": "graham_linear",
        "alpha1_L_sum": α1, "alpha2_L_max": α2, "alpha3_BS": α3, "c0": c0,
        "formula": "T = alpha1*L_sum + alpha2*L_max + alpha3*BS + c0",
    }]).to_csv(os.path.join(out_dir, "graham_params.csv"), index=False)

    print(f"\n参数已保存至 {out_dir}/graham_params.csv")
    print("\n可直接粘贴到调度器的常量定义：")
    print(f"  ALPHA1_LSUM = {α1:.6e}   # ms / token")
    print(f"  ALPHA2_LMAX = {α2:.6e}   # ms / token")
    print(f"  ALPHA3_BS   = {α3:.6e}   # ms / request")
    print(f"  C0          = {c0:.6e}   # ms")
    print(f"\n  T_pred = ALPHA1_LSUM * L_sum + ALPHA2_LMAX * L_max + ALPHA3_BS * BS + C0")


# ─── Main ──────────────────────────────────────────────────────────────────────

def parse_args():
    here = os.path.dirname(os.path.abspath(__file__))
    p = argparse.ArgumentParser()
    p.add_argument("--out-dir", default=os.path.join(here, "graham_calibrate_results"))
    p.add_argument("--train-csv", default=None,
                   help="用真实 log 测量数据作为训练集（来自 measure_real_seqlens.py）；"
                        "若同时未指定 --holdout-csv，则内部随机划分 train/test")
    p.add_argument("--holdout-csv", default=None,
                   help="外部 holdout 测试集 CSV；指定后该 CSV 仅用于评估，不参与拟合")
    p.add_argument("--test-split", type=float, default=0.2,
                   help="当使用 --train-csv 且无 --holdout-csv 时，内部划分的测试集比例（默认 0.2）")
    p.add_argument("--min-bs", type=int, default=0,
                   help="真实 log CSV 中参与拟合/验证的最小 BS，<=0 表示不过滤（默认 40）")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--skip-gpu", action="store_true",
                   help="跳过 GPU 测量，加载已有 calibration_data.csv（仅合成模式有效）")
    return p.parse_args()


def main():
    args = parse_args()
    np.random.seed(args.seed)

    df_test_internal = None   # 内部划分的测试集（仅 train-csv 模式下使用）

    if args.train_csv:
        # ── 模式 B：用真实 log 数据 ────────────────────────────────────────────
        print(f"加载真实 log 训练数据: {args.train_csv}")
        df_all = pd.read_csv(args.train_csv)
        print(f"  共 {len(df_all)} 条记录")
        df_all = filter_min_bs(df_all, args.min_bs, "train")

        if args.holdout_csv:
            # 外部 holdout 指定时，全量用于训练
            df_train = df_all
            print(f"  全量 {len(df_train)} 条用于训练，外部 holdout 用于评估")
        else:
            # 内部随机划分 train / test
            idx = np.random.permutation(len(df_all))
            n_test  = max(1, int(len(df_all) * args.test_split))
            n_train = len(df_all) - n_test
            df_train        = df_all.iloc[idx[:n_train]].reset_index(drop=True)
            df_test_internal = df_all.iloc[idx[n_train:]].reset_index(drop=True)
            print(f"  随机划分: train={n_train}  test={n_test}  (test_split={args.test_split})")
    else:
        # ── 模式 A：合成网格标定（原有逻辑）─────────────────────────────────────
        calib_csv = os.path.join(args.out_dir, "calibration_data.csv")
        if args.skip_gpu and os.path.exists(calib_csv):
            print(f"加载已有标定数据: {calib_csv}")
            df_train = pd.read_csv(calib_csv)
            print(f"  {len(df_train)} 个测量点")
        else:
            df_train = run_calibration(args.out_dir)

    params_gl = fit_graham_linear(df_train)
    params_gp = fit_graham_plus(df_train)
    print_fit_report(params_gl, params_gp, df_train)

    # ── 内部划分的测试集（模式 B，无外部 holdout）───────────────────────────────
    if df_test_internal is not None:
        print("\n" + "=" * 70)
        print(f"内部测试集（{len(df_test_internal)} 条真实 log 数据）")
        print_holdout_report(params_gl, params_gp, df_train, df_test_internal)

    # ── 外部 holdout 测试集 ─────────────────────────────────────────────────────
    if args.holdout_csv:
        if not os.path.exists(args.holdout_csv):
            print(f"\n警告: holdout CSV 不存在: {args.holdout_csv}，跳过验证")
        else:
            df_test_ext = pd.read_csv(args.holdout_csv)
            df_test_ext = filter_min_bs(df_test_ext, args.min_bs, "holdout")
            print("\n" + "=" * 70)
            print(f"外部 holdout 测试集（{len(df_test_ext)} 条）: {args.holdout_csv}")
            print_holdout_report(params_gl, params_gp, df_train, df_test_ext)

    save_params(params_gl, params_gp, args.out_dir)


if __name__ == "__main__":
    main()
