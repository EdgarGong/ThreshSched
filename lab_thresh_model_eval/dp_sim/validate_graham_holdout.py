"""
Holdout generalization validation: fit coefficients offline with calibration data and predict real samples from seq_lens.log.

Previous MAPE reports from sim_flashinfer_waves.py are all in-sample (the same DataFrame is used for fitting and evaluation),
For multi-feature models, low MAPE and residual-feature correlation near zero are mathematically natural results.

This script explicitly separates:
  train = calibrate_results of phase1 + phase2 (~120 synthetic measurement points)
  test = real samples from seq_lens.log (~86 samples)

Report in-sample and holdout MAPE for several candidate models to test cross-distribution generalization.

Usage:
  python3 validate_graham_holdout.py \
      --calibrate-dir calibrate_results \
      --test-csv wave_sim_results_seq_lens_log_actual/wave_sim_data.csv \
      --out-dir validate_holdout_results
"""

import argparse
import os
from dataclasses import dataclass
from typing import Dict, List

import numpy as np
import pandas as pd

from sim_flashinfer_waves import load_calibrate_rows


# model set to validate: consistent with sim_flashinfer_waves.evaluate_models
MODELS: List[tuple] = [
    ("paper_expanded",     ["L_sum", "paper_feat"]),
    ("old_waves_nsm_lmax", ["L_sum", "waves_nsm_Lmax"]),
    ("occ_waves_lmax",     ["L_sum", "waves_occ_Lmax"]),
    ("wave_cost_occ",      ["L_sum", "wave_cost"]),
    ("wave_cost_nsm",      ["L_sum", "wave_cost_nsm"]),
    ("graham_occ_bound",   ["graham_occ"]),
    ("graham_nsm_bound",   ["graham_nsm"]),
    ("graham_linear",      ["L_sum", "L_max", "BS"]),
    ("graham_plus_bslmax", ["L_sum", "L_max", "BS", "BS_Lmax"]),
]

CORR_COLS = ["BS", "L_sum", "L_max", "actual_IF", "num_ctas", "waves_occ", "wave_cost"]


@dataclass
class HoldoutResult:
    name: str
    features: List[str]
    params: np.ndarray
    mape_train: float
    mape_test: float
    residual_corr_test: Dict[str, float]


def design_matrix(df: pd.DataFrame, features: List[str]) -> np.ndarray:
    cols = [df[c].values.astype(float) for c in features]
    cols.append(np.ones(len(df)))
    return np.column_stack(cols)


def mape(actual: np.ndarray, pred: np.ndarray) -> float:
    return float(np.mean(np.abs((actual - pred) / actual)) * 100)


def fit_and_evaluate(
    train: pd.DataFrame, test: pd.DataFrame, name: str, features: List[str]
) -> HoldoutResult:
    X_train = design_matrix(train, features)
    y_train = train["T"].values.astype(float)
    params, *_ = np.linalg.lstsq(X_train, y_train, rcond=None)
    pred_train = X_train @ params

    X_test = design_matrix(test, features)
    y_test = test["T"].values.astype(float)
    pred_test = X_test @ params
    residual_test = y_test - pred_test

    corr = {}
    for col in CORR_COLS:
        if col not in test.columns:
            corr[col] = float("nan")
            continue
        values = test[col].values.astype(float)
        if np.std(values) == 0 or np.std(residual_test) == 0:
            corr[col] = float("nan")
        else:
            corr[col] = float(np.corrcoef(residual_test, values)[0, 1])

    return HoldoutResult(
        name=name,
        features=features,
        params=params,
        mape_train=mape(y_train, pred_train),
        mape_test=mape(y_test, pred_test),
        residual_corr_test=corr,
    )


def print_summary(results: List[HoldoutResult], train: pd.DataFrame, test: pd.DataFrame) -> None:
    print()
    print("=" * 96)
    print(f"Train: {len(train)} samples  "
          f"BS [{int(train['BS'].min())}, {int(train['BS'].max())}]  "
          f"L_sum [{int(train['L_sum'].min())}, {int(train['L_sum'].max())}]  "
          f"IF [{train['actual_IF'].min():.2f}, {train['actual_IF'].max():.2f}]")
    print(f"Test:  {len(test)} samples  "
          f"BS [{int(test['BS'].min())}, {int(test['BS'].max())}]  "
          f"L_sum [{int(test['L_sum'].min())}, {int(test['L_sum'].max())}]  "
          f"IF [{test['actual_IF'].min():.2f}, {test['actual_IF'].max():.2f}]")
    print("=" * 96)
    print(f"{'model':<22} {'in-sample':>10} {'holdout':>10} {'Δ':>8}   "
          f"{'corr_BS':>9} {'corr_IF':>9} {'corr_Lmax':>11} {'corr_Lsum':>11}")
    print("-" * 96)
    for r in results:
        delta = r.mape_test - r.mape_train
        print(
            f"{r.name:<22} "
            f"{r.mape_train:9.3f}% "
            f"{r.mape_test:9.3f}% "
            f"{delta:+7.2f}%   "
            f"{r.residual_corr_test['BS']:>+9.3f} "
            f"{r.residual_corr_test['actual_IF']:>+9.3f} "
            f"{r.residual_corr_test['L_max']:>+11.3f} "
            f"{r.residual_corr_test['L_sum']:>+11.3f}"
        )
    print("=" * 96)
    print("Description:")
    print(" in-sample = training error on train (calibrate)")
    print(" holdout  = error from predicting test (real log) with fixed coefficients from train")
    print(" Δ     = holdout - in-sample, smaller means better generalization")
    print(" corr_*  = residual-feature correlation on test; for multi-feature OLS, corr~=0 on train is an identity,")
    print("       but corr is no longer guaranteed to be 0 on test, so it is diagnostic here")


def save_results(results: List[HoldoutResult], out_dir: str) -> None:
    os.makedirs(out_dir, exist_ok=True)
    rows = []
    for r in results:
        row = {
            "model": r.name,
            "features": ",".join(r.features),
            "mape_train": r.mape_train,
            "mape_test": r.mape_test,
            "delta_mape": r.mape_test - r.mape_train,
        }
        for i, v in enumerate(r.params):
            row[f"param_{i}"] = float(v)
        for col, v in r.residual_corr_test.items():
            row[f"corr_test_{col}"] = v
        rows.append(row)
    pd.DataFrame(rows).to_csv(os.path.join(out_dir, "holdout_summary.csv"), index=False)


def parse_args() -> argparse.Namespace:
    here = os.path.dirname(os.path.abspath(__file__))
    parser = argparse.ArgumentParser()
    parser.add_argument("--calibrate-dir", default=os.path.join(here, "calibrate_results"))
    parser.add_argument(
        "--test-csv",
        default=os.path.join(
            here, "wave_sim_results_seq_lens_log_actual", "wave_sim_data.csv"
        ),
    )
    parser.add_argument("--out-dir", default=os.path.join(here, "validate_holdout_results"))
    # The CTA/order/distribution used to construct calibrate seq_lens on train should match the previous
    # sim_flashinfer_waves.py run on calibrate
    parser.add_argument("--cta-order", choices=["request_outer", "kv_head_outer"], default="request_outer")
    parser.add_argument("--ctas-per-sm", type=int, default=2)
    parser.add_argument("--length-dist", choices=["one_long", "random"], default="one_long")
    parser.add_argument("--request-order", choices=["original", "shuffle", "sort_asc", "sort_desc"], default="original")
    parser.add_argument("--num-random-trials", type=int, default=1)
    parser.add_argument("--seed", type=int, default=2026)
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    print(f"Loading train (calibrate) from {args.calibrate_dir}")
    train = load_calibrate_rows(
        data_dir=args.calibrate_dir,
        cta_order=args.cta_order,
        ctas_per_sm=args.ctas_per_sm,
        length_dist=args.length_dist,
        request_order=args.request_order,
        num_random_trials=args.num_random_trials,
        seed=args.seed,
    )
    print(f"  -> {len(train)} samples")

    print(f"Loading test (seq_lens.log) from {args.test_csv}")
    test = pd.read_csv(args.test_csv)
    print(f"  -> {len(test)} samples")

    # Ensure test has all required feature columns
    needed = {"T", "BS", "L_sum", "L_max", "actual_IF",
              "paper_feat", "waves_nsm_Lmax", "waves_occ_Lmax",
              "wave_cost", "wave_cost_nsm", "graham_occ", "graham_nsm", "BS_Lmax"}
    missing = needed - set(test.columns)
    if missing:
        raise ValueError(f"test csv missing columns: {missing}")

    results = [fit_and_evaluate(train, test, name, feats) for name, feats in MODELS]
    print_summary(results, train, test)
    save_results(results, args.out_dir)
    print(f"\nSaved to {args.out_dir}/holdout_summary.csv")


if __name__ == "__main__":
    main()
