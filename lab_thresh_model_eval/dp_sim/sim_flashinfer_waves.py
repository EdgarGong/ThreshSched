"""
Validate FlashInfer-like CTA wave cost models.

This script compares several latency features for batch decode:

  1. paper-style expanded feature: L_sum + L_sum * IF
  2. old coarse wave feature: L_sum + ceil(num_ctas / N_SM) * L_max
  3. occupancy-aware coarse wave feature:
       L_sum + ceil(num_ctas / (CTAS_PER_SM * N_SM)) * L_max
  4. FlashInfer-like CTA wave feature:
       L_sum + sum_over_waves(max CTA work in that wave)

For the tensor-core FlashInfer path used by BatchDecodeWithPagedKVCacheWrapper
with decode q_len=1 and split-kv disabled, each logical CTA is approximated as
one (request, kv_head) work item. There are two scheduling approximations:

  request_outer:
      for request in request order:
          for kv_head in 0..num_kv_heads-1:
              CTA(request, kv_head)

  kv_head_outer:
      FlashInfer/CUDA-grid-linearized extreme:
      for kv_head in 0..num_kv_heads-1:
          for request in request order:
              CTA(request, kv_head)

CUDA is free to schedule blocks dynamically, so neither order is a guaranteed
SM trace. The default is request_outer because it tests the request-wave mental
model: each wave pays for the longest request actually present in that wave,
not the global L_max.

Usage:
  python3 sim_flashinfer_waves.py
  python3 sim_flashinfer_waves.py --data-dir calibrate_results --out-dir wave_sim_results
  python3 sim_flashinfer_waves.py --cta-order kv_head_outer
  python3 sim_flashinfer_waves.py --source gpu --disable-split-kv
"""

import argparse
import math
import os
from dataclasses import dataclass
from typing import Dict, Iterable, List

import numpy as np
import pandas as pd


PAGE_BLOCK_SIZE = 16
NUM_KV_HEADS = 4
NUM_QO_HEADS = 32
HEAD_DIM = 128
N_SM = 108
CTAS_PER_SM = 2
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))


@dataclass
class FitResult:
    name: str
    features: List[str]
    params: np.ndarray
    mape: float
    residual_corr: Dict[str, float]


def ceil_div(a: int, b: int) -> int:
    return (a + b - 1) // b


def make_seq_lens_uniform(batch_size: int, total_tokens: int) -> np.ndarray:
    base = total_tokens // batch_size
    seq_lens = np.full(batch_size, base, dtype=np.int64)
    seq_lens[0] += total_tokens - int(seq_lens.sum())
    return seq_lens


def make_seq_lens_from_if(batch_size: int, total_tokens: int, if_value: float) -> np.ndarray:
    """Match calibrate_model.py: one long request plus short requests."""
    if if_value == 0:
        return make_seq_lens_uniform(batch_size, total_tokens)

    l_mean = total_tokens / batch_size
    l_max = int(l_mean * (1 + if_value))
    n_short = batch_size - 1
    remaining = max(n_short, total_tokens - l_max)
    l_max = total_tokens - remaining
    l_short = max(1, remaining // n_short)

    seq_lens = np.zeros(batch_size, dtype=np.int64)
    seq_lens[0] = l_max
    seq_lens[1:] = l_short
    diff = total_tokens - int(seq_lens.sum())
    if diff:
        seq_lens[-1] = max(1, seq_lens[-1] + diff)
    return seq_lens


def make_seq_lens_random(batch_size: int, total_tokens: int, if_value: float, seed: int) -> np.ndarray:
    """Random long-tail-ish distribution with the same approximate L_sum and L_max."""
    rng = np.random.default_rng(seed)
    l_mean = total_tokens / batch_size
    l_max = max(1, int(l_mean * (1 + if_value)))
    l_max = min(l_max, total_tokens - (batch_size - 1))

    rest_total = total_tokens - l_max
    weights = rng.lognormal(mean=0.0, sigma=1.0, size=batch_size - 1)
    rest = np.maximum(1, np.floor(weights / weights.sum() * rest_total).astype(np.int64))
    diff = rest_total - int(rest.sum())
    while diff != 0:
        idx = int(rng.integers(0, len(rest)))
        if diff > 0:
            rest[idx] += 1
            diff -= 1
        elif rest[idx] > 1:
            rest[idx] -= 1
            diff += 1

    seq_lens = np.concatenate([[l_max], rest])
    rng.shuffle(seq_lens)
    return seq_lens.astype(np.int64)


def build_cta_work(
    seq_lens: np.ndarray,
    num_kv_heads: int,
    cta_order: str,
    split_kv: bool = False,
    kv_chunk_tokens: int = 0,
) -> np.ndarray:
    """
    Return a CTA cost list.

    split_kv=False:
      CTA cost is full seq_len for each (request, kv_head).

    split_kv=True:
      CTA cost is the chunk length for each (request, kv_tile, kv_head).
    """
    request_chunks: List[List[int]] = []
    if split_kv:
        if kv_chunk_tokens <= 0:
            raise ValueError("kv_chunk_tokens must be > 0 when split_kv=True")
        for length in seq_lens.tolist():
            chunks = []
            for start in range(0, int(length), kv_chunk_tokens):
                chunks.append(min(kv_chunk_tokens, int(length) - start))
            request_chunks.append(chunks or [1])
    else:
        request_chunks = [[int(length)] for length in seq_lens.tolist()]

    work: List[int] = []
    if cta_order == "kv_head_outer":
        for _kv_head in range(num_kv_heads):
            for chunks in request_chunks:
                work.extend(chunks)
    elif cta_order == "request_outer":
        for chunks in request_chunks:
            for _kv_head in range(num_kv_heads):
                work.extend(chunks)
    else:
        raise ValueError(f"unknown cta_order: {cta_order}")
    return np.array(work, dtype=np.int64)


def sum_wave_max(cta_work: np.ndarray, wave_capacity: int) -> int:
    if len(cta_work) == 0:
        return 0
    total = 0
    for start in range(0, len(cta_work), wave_capacity):
        total += int(cta_work[start : start + wave_capacity].max())
    return total


def row_from_seq_lens(
    seq_lens: np.ndarray,
    latency: float,
    src: str,
    cta_order: str,
    ctas_per_sm: int,
    split_kv: bool = False,
    kv_chunk_tokens: int = 0,
) -> Dict[str, float]:
    batch_size = int(len(seq_lens))
    l_sum = int(seq_lens.sum())
    l_max = int(seq_lens.max())
    l_mean = l_sum / batch_size if batch_size > 0 else 0.0
    actual_if = l_max / l_mean - 1 if l_mean > 0 else 0.0

    cta_work = build_cta_work(
        seq_lens,
        num_kv_heads=NUM_KV_HEADS,
        cta_order=cta_order,
        split_kv=split_kv,
        kv_chunk_tokens=kv_chunk_tokens,
    )
    num_ctas = int(len(cta_work))
    wave_capacity = ctas_per_sm * N_SM
    waves_nsm = ceil_div(num_ctas, N_SM)
    waves_occ = ceil_div(num_ctas, wave_capacity)

    return {
        "src": src,
        "BS": batch_size,
        "L_sum": l_sum,
        "L_max": l_max,
        "L_mean": l_mean,
        "actual_IF": actual_if,
        "T": float(latency),
        "num_ctas": num_ctas,
        "wave_capacity": wave_capacity,
        "waves_nsm": waves_nsm,
        "waves_occ": waves_occ,
        "paper_feat": l_sum * actual_if,
        "waves_nsm_Lmax": waves_nsm * l_max,
        "waves_occ_Lmax": waves_occ * l_max,
        "wave_cost": sum_wave_max(cta_work, wave_capacity),
        "wave_cost_nsm": sum_wave_max(cta_work, N_SM),
    }


def load_calibrate_rows(data_dir: str, cta_order: str, ctas_per_sm: int) -> pd.DataFrame:
    p1 = pd.read_csv(os.path.join(data_dir, "phase1_raw.csv"))
    p2 = pd.read_csv(os.path.join(data_dir, "phase2_raw.csv"))

    rows = []
    for _, r in p1.iterrows():
        seq_lens = make_seq_lens_uniform(int(r["BS"]), int(r["L_sum"]))
        rows.append(
            row_from_seq_lens(
                seq_lens,
                latency=float(r["Latency"]),
                src="phase1_uniform",
                cta_order=cta_order,
                ctas_per_sm=ctas_per_sm,
            )
        )

    for _, r in p2.iterrows():
        if_value = float(r["target_IF"]) if "target_IF" in r else float(r["actual_IF"])
        seq_lens = make_seq_lens_from_if(int(r["BS"]), int(r["L_sum"]), if_value)
        rows.append(
            row_from_seq_lens(
                seq_lens,
                latency=float(r["Latency"]),
                src="phase2_one_long",
                cta_order=cta_order,
                ctas_per_sm=ctas_per_sm,
            )
        )

    return pd.DataFrame(rows)


def run_decode_kernel(seq_lens: np.ndarray, disable_split_kv: bool) -> float:
    import torch
    import flashinfer
    from flashinfer.testing.utils import bench_gpu_time

    dtype = torch.bfloat16
    seq_lens_t = torch.tensor(seq_lens, dtype=torch.int32, device="cpu")
    seq_lens_blocks = torch.ceil(seq_lens_t / PAGE_BLOCK_SIZE).int()
    kv_indptr = torch.cat([torch.tensor([0]), torch.cumsum(seq_lens_blocks, 0)], dim=0).int()
    last_page_len = (seq_lens_t - (seq_lens_blocks - 1) * PAGE_BLOCK_SIZE).int()
    num_blocks = int(kv_indptr[-1].item())
    batch_size = len(seq_lens)

    q = torch.rand(batch_size, NUM_QO_HEADS, HEAD_DIM, dtype=dtype, device="cuda:0")
    kv_data = torch.randn(
        num_blocks,
        2,
        PAGE_BLOCK_SIZE,
        NUM_KV_HEADS,
        HEAD_DIM,
        dtype=dtype,
        device="cuda:0",
    )
    workspace = torch.empty(256 * 1024 * 1024, dtype=torch.uint8, device="cuda:0")

    wrapper = flashinfer.BatchDecodeWithPagedKVCacheWrapper(
        workspace, kv_layout="NHD", use_tensor_cores=True
    )
    wrapper.plan(
        kv_indptr.to(0),
        torch.arange(num_blocks, dtype=torch.int32, device="cuda:0"),
        last_page_len.to(0),
        NUM_QO_HEADS,
        NUM_KV_HEADS,
        HEAD_DIM,
        PAGE_BLOCK_SIZE,
        data_type=dtype,
        q_data_type=dtype,
        disable_split_kv=disable_split_kv,
    )

    for _ in range(5):
        wrapper.run(q, kv_data)
    return float(np.median(bench_gpu_time(lambda: wrapper.run(q, kv_data))))


def run_gpu_sweep(args: argparse.Namespace) -> pd.DataFrame:
    rows = []
    bs_list = [52, 60, 80, 100, 120, 160]
    if_list = [0, 1, 2, 4, 8, 12, 20]
    l_sum = args.gpu_l_sum

    for bs in bs_list:
        for if_value in if_list:
            seq_lens = make_seq_lens_from_if(bs, l_sum, if_value)
            latency = run_decode_kernel(seq_lens, disable_split_kv=args.disable_split_kv)
            rows.append(
                row_from_seq_lens(
                    seq_lens,
                    latency=latency,
                    src="gpu_one_long",
                    cta_order=args.cta_order,
                    ctas_per_sm=args.ctas_per_sm,
                    split_kv=not args.disable_split_kv,
                    kv_chunk_tokens=args.kv_chunk_tokens,
                )
            )
            print(
                f"BS={bs:3d} IF={if_value:5.1f} "
                f"Lmax={int(seq_lens.max()):7d} T={latency:.6f} ms"
            )
    return pd.DataFrame(rows)


def mape(actual: np.ndarray, pred: np.ndarray) -> float:
    return float(np.mean(np.abs((actual - pred) / actual)) * 100)


def fit_model(df: pd.DataFrame, name: str, features: List[str]) -> FitResult:
    x = np.column_stack([df[col].values.astype(float) for col in features] + [np.ones(len(df))])
    y = df["T"].values.astype(float)
    params, *_ = np.linalg.lstsq(x, y, rcond=None)
    pred = x @ params
    residual = y - pred

    corr_cols = ["BS", "L_sum", "L_max", "actual_IF", "num_ctas", "waves_occ", "wave_cost"]
    residual_corr = {}
    for col in corr_cols:
        values = df[col].values.astype(float)
        if np.std(values) == 0 or np.std(residual) == 0:
            residual_corr[col] = float("nan")
        else:
            residual_corr[col] = float(np.corrcoef(residual, values)[0, 1])

    return FitResult(
        name=name,
        features=features,
        params=params,
        mape=mape(y, pred),
        residual_corr=residual_corr,
    )


def evaluate_models(df: pd.DataFrame) -> List[FitResult]:
    models = [
        ("paper_expanded", ["L_sum", "paper_feat"]),
        ("old_waves_nsm_lmax", ["L_sum", "waves_nsm_Lmax"]),
        ("occ_waves_lmax", ["L_sum", "waves_occ_Lmax"]),
        ("wave_cost_occ", ["L_sum", "wave_cost"]),
        ("wave_cost_nsm", ["L_sum", "wave_cost_nsm"]),
    ]
    return [fit_model(df, name, features) for name, features in models]


def print_results(results: Iterable[FitResult]) -> None:
    print("\nModel comparison")
    print("=" * 92)
    print(f"{'model':<22} {'features':<34} {'MAPE':>8} {'corr_BS':>9} {'corr_IF':>9} {'corr_Lmax':>11}")
    print("-" * 92)
    for res in results:
        print(
            f"{res.name:<22} {','.join(res.features):<34} "
            f"{res.mape:7.3f}% "
            f"{res.residual_corr['BS']:>+9.3f} "
            f"{res.residual_corr['actual_IF']:>+9.3f} "
            f"{res.residual_corr['L_max']:>+11.3f}"
        )
    print("=" * 92)


def save_outputs(df: pd.DataFrame, results: List[FitResult], out_dir: str) -> None:
    os.makedirs(out_dir, exist_ok=True)
    df.to_csv(os.path.join(out_dir, "wave_sim_data.csv"), index=False)

    rows = []
    for res in results:
        row = {
            "model": res.name,
            "features": ",".join(res.features),
            "mape": res.mape,
        }
        for i, value in enumerate(res.params):
            row[f"param_{i}"] = value
        for key, value in res.residual_corr.items():
            row[f"corr_{key}"] = value
        rows.append(row)
    pd.DataFrame(rows).to_csv(os.path.join(out_dir, "wave_sim_model_summary.csv"), index=False)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", choices=["calibrate", "gpu"], default="calibrate")
    parser.add_argument("--data-dir", default=os.path.join(SCRIPT_DIR, "calibrate_results"))
    parser.add_argument("--out-dir", default=os.path.join(SCRIPT_DIR, "wave_sim_results"))
    parser.add_argument("--cta-order", choices=["request_outer", "kv_head_outer"], default="request_outer")
    parser.add_argument("--ctas-per-sm", type=int, default=CTAS_PER_SM)
    parser.add_argument("--gpu-l-sum", type=int, default=80_000)
    parser.add_argument("--disable-split-kv", action="store_true", default=True)
    parser.add_argument("--enable-split-kv", dest="disable_split_kv", action="store_false")
    parser.add_argument(
        "--kv-chunk-tokens",
        type=int,
        default=2048,
        help="Only used in the simulator when split-kv is enabled.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.source == "calibrate":
        df = load_calibrate_rows(args.data_dir, args.cta_order, args.ctas_per_sm)
    else:
        df = run_gpu_sweep(args)

    print(
        f"\nLoaded {len(df)} samples. "
        f"cta_order={args.cta_order}, wave_capacity={args.ctas_per_sm * N_SM}"
    )
    print(
        f"BS range={df['BS'].min()}..{df['BS'].max()}, "
        f"L_sum range={df['L_sum'].min()}..{df['L_sum'].max()}, "
        f"IF range={df['actual_IF'].min():.3f}..{df['actual_IF'].max():.3f}"
    )

    results = evaluate_models(df)
    print_results(results)
    save_outputs(df, results, args.out_dir)
    print(f"\nSaved results to {args.out_dir}/")


if __name__ == "__main__":
    main()
