"""
Fit a physicalized three-parameter model with existing calibration data

  T = α₁·L_sum + α₂·waves(BS)·L_max + c₀

where:
  waves(BS) = ceil(BS × N_kvhead / N_SM) = ceil(BS × 4 / 108)
  L_max     = (L_sum / BS) × (1 + actual_IF)

Data sources:
  phase1_raw.csv -- IF=0, sweep BS × L_sum
  phase2_raw.csv -- L_sum=80k fix, sweep BS × IF

Usage:
  python3 fit_physical_model.py
  python3 fit_physical_model.py --data-dir calibrate_results --out-dir fit_results
"""

import argparse
import math
import os

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# --- GPU config (Qwen3-30B-A3B on A800) ---
N_KV_HEAD = 4
N_SM = 108

# --- Baseline paper params ---
ALPHA_POST = 1.4229e-6
BETA = 0.1234


def waves(bs):
    return math.ceil(bs * N_KV_HEAD / N_SM)


def load_data(data_dir):
    p1 = pd.read_csv(os.path.join(data_dir, "phase1_raw.csv"))
    p2 = pd.read_csv(os.path.join(data_dir, "phase2_raw.csv"))

    rows = []

    # Phase 1: IF=0 → L_max = L_sum / BS (uniform sequences)
    for _, r in p1.iterrows():
        bs = int(r["BS"])
        L_sum = float(r["L_sum"])
        T = float(r["Latency"])
        L_max = L_sum / bs          # actual_IF ≈ 0
        actual_IF = 0.0
        rows.append(dict(BS=bs, L_sum=L_sum, L_max=L_max, actual_IF=actual_IF, T=T, src="p1"))

    # Phase 2: varying IF → L_max = (L_sum/BS) × (1 + actual_IF)
    for _, r in p2.iterrows():
        bs = int(r["BS"])
        L_sum = float(r["L_sum"])
        T = float(r["Latency"])
        actual_IF = float(r["actual_IF"])
        L_max = (L_sum / bs) * (1 + actual_IF)
        rows.append(dict(BS=bs, L_sum=L_sum, L_max=L_max, actual_IF=actual_IF, T=T, src="p2"))

    df = pd.DataFrame(rows)
    df["waves"] = df["BS"].apply(waves)
    return df


def fit(df):
    """OLS: T = α₁·L_sum + α₂·(waves·L_max) + c₀"""
    X = np.column_stack([
        df["L_sum"].values,
        (df["waves"] * df["L_max"]).values,
        np.ones(len(df)),
    ])
    y = df["T"].values
    params, _, _, _ = np.linalg.lstsq(X, y, rcond=None)
    alpha1, alpha2, c0 = params
    return alpha1, alpha2, c0


def mape(actual, pred):
    return float(np.mean(np.abs((actual - pred) / actual)) * 100)


def evaluate(df, alpha1, alpha2, c0, label="new"):
    T_new = alpha1 * df["L_sum"] + alpha2 * (df["waves"] * df["L_max"]) + c0
    T_paper = ALPHA_POST * df["L_sum"] * (1 + BETA * df["actual_IF"])

    res_new = df["T"].values - T_new.values
    res_paper = df["T"].values - T_paper.values

    print(f"\n{'─'*55}")
    print(f" Sample count: {len(df)}")
    print(f" {'metric':<28} {'physical model':>12} {'paper formula':>12}")
    print(f"  {'MAPE':<28} {mape(df['T'], T_new):>11.2f}%  {mape(df['T'], T_paper):>11.2f}%")

    for name, col in [("IF", "actual_IF"), ("L_sum", "L_sum"), ("BS", "BS")]:
        c_new = float(np.corrcoef(res_new, df[col].values)[0, 1])
        c_pap = float(np.corrcoef(res_paper, df[col].values)[0, 1])
        print(f" Residual corr w/ {name:<15} {c_new:>+12.3f}  {c_pap:>+12.3f}")
    print(f"{'─'*55}")

    df = df.copy()
    df["T_new"] = T_new
    df["T_paper"] = T_paper
    return df


def plot(df, out_dir):
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    for ax, col, title in [
        (axes[0], "T_new",  f"physical model T = α₁·Lsum + α₂·waves·Lmax + c₀"),
        (axes[1], "T_paper", f"paper formula T = αpost·Lsum·(1+β·IF)"),
    ]:
        mp = mape(df["T"], df[col])
        sc = ax.scatter(df["T"], df[col], c=df["actual_IF"],
                        cmap="viridis", s=30, alpha=0.7,
                        edgecolors="black", linewidth=0.3)
        m = max(df["T"].max(), df[col].max()) * 1.05
        ax.plot([0, m], [0, m], "k--", linewidth=1)
        ax.set_xlabel("T_actual (ms)")
        ax.set_ylabel("T_pred (ms)")
        ax.set_title(f"{title}\nMAPE={mp:.2f}%")
        ax.grid(True, linestyle="--", alpha=0.4)
        plt.colorbar(sc, ax=ax, label="actual_IF")

    plt.suptitle("Physical model vs Paper formula (color=IF)", y=1.01)
    plt.tight_layout()
    os.makedirs(out_dir, exist_ok=True)
    plt.savefig(os.path.join(out_dir, "fit_physical_model.png"), dpi=200, bbox_inches="tight")
    plt.close()


def main(data_dir, out_dir):
    print(f"Load data: {data_dir}")
    df = load_data(data_dir)
    print(f" Total sample count: {len(df)} (phase1={len(df[df.src=='p1'])}, phase2={len(df[df.src=='p2'])})")
    print(f" BS range: {df['BS'].min()} ~ {df['BS'].max()}")
    print(f" L_sum range: {df['L_sum'].min():.0f} ~ {df['L_sum'].max():.0f}")
    print(f" IF range: {df['actual_IF'].min():.2f} ~ {df['actual_IF'].max():.2f}")

    alpha1, alpha2, c0 = fit(df)
    print(f"\nfit results T = α₁·L_sum + α₂·waves(BS)·L_max + c₀")
    print(f" α₁ = {alpha1:.6e}  (≈ memory-bound coefficient)")
    print(f" α₂ = {alpha2:.6e}  (≈ compute-bound / SM-wave coefficient)")
    print(f" c₀ = {c0:.6e}  (fixed overhead, ms)")
    print(f"\nComparison reference:")
    print(f" paper α_post = {ALPHA_POST:.6e}, β = {BETA:.4f}")

    df_eval = evaluate(df, alpha1, alpha2, c0)

    # Review again grouped by source
    for src, label in [("p1", "Phase1 (IF=0)"), ("p2", "Phase2 (var-IF)")]:
        sub = df_eval[df_eval.src == src]
        print(f"\n  [{label}]  MAPE_new={mape(sub['T'],sub['T_new']):.2f}%"
              f"  MAPE_paper={mape(sub['T'],sub['T_paper']):.2f}%")

    plot(df_eval, out_dir)

    # Save results
    os.makedirs(out_dir, exist_ok=True)
    params_df = pd.DataFrame([dict(alpha1=alpha1, alpha2=alpha2, c0=c0,
                                   paper_alpha_post=ALPHA_POST, paper_beta=BETA)])
    params_df.to_csv(os.path.join(out_dir, "fit_params.csv"), index=False)
    df_eval.to_csv(os.path.join(out_dir, "fit_data.csv"), index=False)
    print(f"\nResults saved to {out_dir}/")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", default="calibrate_results")
    parser.add_argument("--out-dir", default="fit_results")
    args = parser.parse_args()
    main(args.data_dir, args.out_dir)
