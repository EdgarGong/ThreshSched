"""
Graham-bound cost-model integrated calibration and validation script

formula:
  T = α₁·L_sum + α₂·L_max + α₃·BS + c₀

Calibration method:
  A)synthetic grid(default):directly sweep independent grids over (BS, L_sum, L_max) three model variables.
     Do not go through IF because L_max=(1+IF)*L_sum/BS would make L_max and L_sum strongly correlated.
  B) Real log data (recommended): use the CSV measured by measure_real_seqlens.py as the train set,
     randomly split train/test, and train on real batch distributions to avoid artificial one-long-n-short bias.

Optional validation:
  If --holdout-csv is provided, compute holdout MAPE on that external test set using calibration coefficients.

Usage:
  # A: synthetic-grid calibration plus external holdout validation
  python3 graham_calibrate.py --holdout-csv wave_sim_results_seq_lens_log_actual/wave_sim_data.csv

  # B: train with real log data and validate with an internal 80/20 random split
  python3 graham_calibrate.py --train-csv real_seqlens_measured/measured_data.csv --min-bs 52

  # B plus external holdout (all train-csv rows train; holdout-csv is an independent test set)
  python3 graham_calibrate.py --train-csv real_seqlens_measured/measured_data.csv \\
      --holdout-csv wave_sim_results_seq_lens_log_actual/wave_sim_data.csv

  # Skip GPU and load existing synthetic calibration data
  python3 graham_calibrate.py --skip-gpu --holdout-csv wave_sim_results_seq_lens_log_actual/wave_sim_data.csv
"""

import argparse
import os

import numpy as np
import pandas as pd
import torch
import flashinfer
from flashinfer.testing.utils import bench_gpu_time

# ─── model configuration (Qwen3-30B-A3B, A800) ───────────────────────────────────────────
PAGE_BLOCK_SIZE = 16
NUM_KV_HEADS    = 4
NUM_QO_HEADS    = 32
HEAD_DIM        = 128
DTYPE           = torch.bfloat16

# Comparison baseline(paper parameters)
ALPHA_POST_PAPER = 1.4229e-6
BETA_PAPER       = 0.1234

# ─── Calibration grid: directly sweep (BS, L_sum, L_max) ──────────────────────────────────────
#
# The three variables come from independent grids, corr(L_sum, L_max) ≈ 0.12(vs IF parameterization value 0.43).
# Filter condition: L_max >= L_sum/BS (not less than the mean) and L_max <= L_sum-(BS-1) (remaining tokens allocatable).
# approximately 155 valid points, about 10-15 minutes.
#
# Coverage range:
#  BS  : [52, 160], includes the full post-threshold range
#  L_sum: [20k, 120k], includes real-load lower bound 22k
#  L_max: [500, 16000], absolute value, independent of L_sum

BS_GRID    = [52, 60, 70, 80, 90, 100, 110, 120, 140, 160]
LSUM_GRID  = [20_000, 40_000, 60_000, 80_000, 120_000]
LMAX_GRID  = [500, 1000, 2000, 4000, 8000, 16000]


def _valid_points():
    """Return all valid (BS, L_sum, L_max) combinations."""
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
    """Measure one BatchDecode latency in milliseconds and return the median of multiple measurements."""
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
    """Construct sequence lengths: one long request(l_max)+ (BS-1) equal short requests."""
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


# ─── Calibration ──────────────────────────────────────────────────────────────────────

def run_calibration(out_dir: str) -> pd.DataFrame:
    """GPU grid sweep; return a DataFrame containing all measurement points."""
    pts = _valid_points()
    total = len(pts)
    print(f"\nCalibration grid sweep(Total {total} valid measurement points)")
    print(f"  BS:    {BS_GRID}")
    print(f"  L_sum: {LSUM_GRID}")
    print(f"  L_max: {LMAX_GRID}")
    print(f" Filter condition: L_max ∈ [L_sum/BS, L_sum-(BS-1)]\n")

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


# ─── Fit ──────────────────────────────────────────────────────────────────────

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
    """Filter low batch-size samples; min_bs <= 0 disables filtering."""
    if min_bs <= 0:
        return df
    if "BS" not in df.columns:
        raise ValueError(f"{dataset_name} csv missing required column: BS")

    before = len(df)
    filtered = df[df["BS"] >= min_bs].reset_index(drop=True)
    after = len(filtered)
    print(f" {dataset_name} BS filter: BS >= {min_bs}, kept {after}/{before} rows")
    if after == 0:
        raise ValueError(
            f"{dataset_name} has no rows after applying BS >= {min_bs}; "
            "lower --min-bs or check the input CSV"
        )
    return filtered


# ─── Report ──────────────────────────────────────────────────────────────────────

def print_fit_report(params_gl, params_gp, df_train: pd.DataFrame) -> None:
    X_gl = np.column_stack([df_train["L_sum"], df_train["L_max"],
                             df_train["BS"], np.ones(len(df_train))])
    pred_gl = X_gl @ params_gl
    res_gl  = df_train["T"].values - pred_gl

    X_gp = np.column_stack([df_train["L_sum"], df_train["L_max"], df_train["BS"],
                             df_train["BS"] * df_train["L_max"], np.ones(len(df_train))])
    pred_gp = X_gp @ params_gp

    # Design-matrix health
    cond = np.linalg.cond(X_gl)
    r_lsum_lmax = np.corrcoef(df_train["L_sum"], df_train["L_max"])[0, 1]

    print("\n" + "=" * 60)
    print("Calibration data and fit results")
    print("=" * 60)
    print(f" Sample count: {len(df_train)} "
          f"BS [{int(df_train['BS'].min())}, {int(df_train['BS'].max())}]  "
          f"L_sum [{int(df_train['L_sum'].min())}, {int(df_train['L_sum'].max())}]  "
          f"L_max [{int(df_train['L_max'].min())}, {int(df_train['L_max'].max())}]")
    print(f" Design-matrix condition number: {cond:.2e} corr(L_sum,L_max): {r_lsum_lmax:.4f}")

    print(f"\n📌 graham_linear  T = α₁·L_sum + α₂·L_max + α₃·BS + c₀")
    print(f"  α₁ = {params_gl[0]:.6e} ms/token (memory-bandwidth term)")
    print(f"  α₂ = {params_gl[1]:.6e} ms/token (critical-path term)")
    print(f"  α₃ = {params_gl[2]:.6e} ms/req  (per-batch overhead)")
    print(f"  c₀ = {params_gl[3]:.6e} ms    (fixed overhead)")
    print(f"\n   In-sample MAPE: {mape(df_train['T'].values, pred_gl):.3f}%")
    corrs = residual_corrs(df_train, res_gl)
    print(f"  Residual correlation: BS={corrs['BS']:+.3f} IF={corrs['actual_IF']:+.3f} "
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
    print("Holdout validation (fixed calibration coefficients, predict real log data)")
    print(f" train: {len(df_train)} points "
          f"L_sum [{int(df_train['L_sum'].min())}, {int(df_train['L_sum'].max())}]  "
          f"L_max [{int(df_train['L_max'].min())}, {int(df_train['L_max'].max())}]")
    print(f" test: {len(df_test)} points "
          f"L_sum [{int(df_test['L_sum'].min())}, {int(df_test['L_sum'].max())}]  "
          f"L_max [{int(df_test['L_max'].min())}, {int(df_test['L_max'].max())}]")
    print("=" * 70)
    print(f"{'Model':<24} {'calibration error':>10} {'holdout':>10} {'Δ':>8}")
    print("-" * 70)
    print(f"{'paper formula':<24} {'—':>10} {mape_paper:9.3f}% {'—':>8}")
    print(f"{'graham_linear':<24} {in_gl:9.3f}%  {mape_gl:9.3f}%  {mape_gl-in_gl:+7.2f}%")
    print(f"{'graham_plus (BS·Lmax)':<24} {in_gp:9.3f}%  {mape_gp:9.3f}%  {mape_gp-in_gp:+7.2f}%")
    print("=" * 70)
    print(f"\ngraham_linear holdout Residual correlation:")
    print(f"  BS={corrs_gl['BS']:+.3f}  IF={corrs_gl['actual_IF']:+.3f}  "
          f"Lmax={corrs_gl['L_max']:+.3f}  Lsum={corrs_gl['L_sum']:+.3f}")

    diff = abs(mape_gl - mape_gp)
    best = "graham_linear" if (mape_gl <= mape_gp or diff < 0.5) else "graham_plus"
    print(f"\nRecommended: {best} (Δ={diff:.2f}%, {'difference is insignificant; choose the simple version' if diff < 0.5 else 'difference is significant'})")


def save_params(params_gl, params_gp, out_dir: str) -> None:
    os.makedirs(out_dir, exist_ok=True)
    α1, α2, α3, c0 = params_gl
    pd.DataFrame([{
        "model": "graham_linear",
        "alpha1_L_sum": α1, "alpha2_L_max": α2, "alpha3_BS": α3, "c0": c0,
        "formula": "T = alpha1*L_sum + alpha2*L_max + alpha3*BS + c0",
    }]).to_csv(os.path.join(out_dir, "graham_params.csv"), index=False)

    print(f"\nParameters saved to {out_dir}/graham_params.csv")
    print("\nConstants that can be pasted directly into the scheduler:")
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
                   help="Use real log measurement data as the train set (from measure_real_seqlens.py);"
                        "If --holdout-csv is also not specified, randomly split train/test internally")
    p.add_argument("--holdout-csv", default=None,
                   help="External holdout test-set CSV; once specified, this CSV is used only for evaluation and not fitting")
    p.add_argument("--test-split", type=float, default=0.2,
                   help="Internal test-set split ratio when using --train-csv without --holdout-csv (default 0.2)")
    p.add_argument("--min-bs", type=int, default=0,
                   help="Minimum BS from the real log CSV used for fitting/validation; <=0 means no filtering (default 40)")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--skip-gpu", action="store_true",
                   help="Skip GPU measurement and load existing calibration_data.csv (synthetic mode only)")
    return p.parse_args()


def main():
    args = parse_args()
    np.random.seed(args.seed)

    df_test_internal = None  # Internally split test set(used only in train-csv mode)

    if args.train_csv:
        # ── Mode B: use real log data ────────────────────────────────────────────
        print(f"Load real log training data: {args.train_csv}")
        df_all = pd.read_csv(args.train_csv)
        print(f" Total {len(df_all)} rows")
        df_all = filter_min_bs(df_all, args.min_bs, "train")

        if args.holdout_csv:
            # When external holdout is specified, use the full data for training
            df_train = df_all
            print(f" Full {len(df_train)} rows used for training; external holdout used for evaluation")
        else:
            # Internal random split train / test
            idx = np.random.permutation(len(df_all))
            n_test  = max(1, int(len(df_all) * args.test_split))
            n_train = len(df_all) - n_test
            df_train        = df_all.iloc[idx[:n_train]].reset_index(drop=True)
            df_test_internal = df_all.iloc[idx[n_train:]].reset_index(drop=True)
            print(f" random split: train={n_train} test={n_test} (test_split={args.test_split})")
    else:
        # ── Mode A: synthetic-grid calibration (existing logic)─────────────────────────────────────
        calib_csv = os.path.join(args.out_dir, "calibration_data.csv")
        if args.skip_gpu and os.path.exists(calib_csv):
            print(f"Load existing calibration data: {calib_csv}")
            df_train = pd.read_csv(calib_csv)
            print(f" {len(df_train)} measurement points")
        else:
            df_train = run_calibration(args.out_dir)

    params_gl = fit_graham_linear(df_train)
    params_gp = fit_graham_plus(df_train)
    print_fit_report(params_gl, params_gp, df_train)

    # ── Internally split test set(mode B, no external holdout)───────────────────────────────
    if df_test_internal is not None:
        print("\n" + "=" * 70)
        print(f"Internal test set({len(df_test_internal)} rows of real log data)")
        print_holdout_report(params_gl, params_gp, df_train, df_test_internal)

    # ── External holdout test set ─────────────────────────────────────────────────────
    if args.holdout_csv:
        if not os.path.exists(args.holdout_csv):
            print(f"\nWarning: holdout CSV does not exist: {args.holdout_csv}, skipping validation")
        else:
            df_test_ext = pd.read_csv(args.holdout_csv)
            df_test_ext = filter_min_bs(df_test_ext, args.min_bs, "holdout")
            print("\n" + "=" * 70)
            print(f"External holdout test set({len(df_test_ext)} rows): {args.holdout_csv}")
            print_holdout_report(params_gl, params_gp, df_train, df_test_ext)

    save_params(params_gl, params_gp, args.out_dir)


if __name__ == "__main__":
    main()
