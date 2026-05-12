"""
Validate FlashInfer-like CTA wave cost models.

This script compares several latency features for batch decode:

  1. paper-style expanded feature: L_sum + L_sum * IF
  2. old coarse wave feature: L_sum + ceil(num_ctas / N_SM) * L_max
  3. occupancy-aware coarse wave feature:
       L_sum + ceil(num_ctas / (CTAS_PER_SM * N_SM)) * L_max
  4. FlashInfer-like CTA wave feature:
       L_sum + sum_over_waves(max CTA work in that wave)
  5. Graham-bound-inspired dynamic scheduling feature:
       total_CTA_work / m + (1 - 1/m) * max_CTA_work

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
  python3 sim_flashinfer_waves.py --request-order shuffle --num-random-trials 50
  python3 sim_flashinfer_waves.py --length-dist random --request-order shuffle
  python3 sim_flashinfer_waves.py --source gpu --length-dist random --request-order shuffle
  python3 sim_flashinfer_waves.py --source gpu --gpu-bs-list 80,120 --gpu-if-list 0,4,12
  python3 sim_flashinfer_waves.py --source real-log --log /path/to/server.log
  python3 sim_flashinfer_waves.py --source seq-lens-log --seq-lens-log /path/to/seq_lens.log
"""

import argparse
import math
import os
import re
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

LOG_PATTERN = re.compile(
    r"Decode batch \[\d+\].*?"
    r"#running-req:\s*([\d,]+).*?"
    r"#token:\s*([\d,]+).*?"
    r"max_seq_len:\s*([\d,]+).*?"
    r"avg_seq_len:\s*([\d,]+)"
)

SEQ_LENS_PATTERN = re.compile(
    r"^\[(?P<timestamp>[^\]]+)\s+DP(?P<dp>\d+)\s+TP(?P<tp>\d+)\s+EP(?P<ep>\d+)\].*?"
    r"gpu:\s*(?P<gpu>\d+).*?"
    r"dp:\s*(?P<dp_field>\d+).*?"
    r"tp:\s*(?P<tp_field>\d+).*?"
    r"#seq:\s*(?P<count>[\d,]+).*?"
    r"min:\s*(?P<min>[\d,]+).*?"
    r"max:\s*(?P<max>[\d,]+).*?"
    r"mean:\s*(?P<mean>[\d.]+).*?"
    r"sum:\s*(?P<sum>[\d,]+).*?"
    r"seq_lens:\s*\[(?P<seq_lens>.*)\]\s*$"
)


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


def make_seq_lens_random(
    batch_size: int,
    total_tokens: int,
    if_value: float,
    rng: np.random.Generator,
) -> np.ndarray:
    """Random long-tail-ish distribution with the same L_sum and target L_max."""
    if if_value == 0:
        return make_seq_lens_uniform(batch_size, total_tokens)

    l_mean = total_tokens / batch_size
    l_max = max(1, int(l_mean * (1 + if_value)))
    l_max = min(l_max, total_tokens - (batch_size - 1))

    # Allocate the remaining tokens randomly while keeping every short request
    # no longer than the target L_max. This keeps actual_IF tied to target_IF.
    rest_total = total_tokens - l_max
    n_short = batch_size - 1
    rest = np.ones(n_short, dtype=np.int64)
    remaining = rest_total - n_short

    while remaining > 0:
        active = np.flatnonzero(rest < l_max)
        if len(active) == 0:
            raise ValueError("cannot construct random lengths under L_max cap")

        weights = rng.lognormal(mean=0.0, sigma=1.0, size=len(active))
        proposed = np.floor(weights / weights.sum() * remaining).astype(np.int64)
        if proposed.sum() == 0:
            proposed[int(rng.integers(0, len(proposed)))] = 1

        caps = l_max - rest[active]
        proposed = np.minimum(proposed, caps)
        rest[active] += proposed
        remaining -= int(proposed.sum())

    seq_lens = np.concatenate([[l_max], rest])
    rng.shuffle(seq_lens)
    return seq_lens.astype(np.int64)


def make_seq_lens_random_with_max(
    batch_size: int,
    total_tokens: int,
    max_seq_len: int,
    rng: np.random.Generator,
) -> np.ndarray:
    """Random distribution matching real-log BS, L_sum, and L_max exactly."""
    if batch_size <= 0:
        raise ValueError("batch_size must be positive")
    if batch_size == 1:
        return np.array([total_tokens], dtype=np.int64)
    if total_tokens < batch_size:
        raise ValueError("total_tokens must be at least batch_size")

    l_max = int(max_seq_len)
    if l_max < 1:
        raise ValueError("max_seq_len must be positive")

    n_short = batch_size - 1
    remaining = int(total_tokens) - l_max
    if remaining < n_short:
        raise ValueError(
            f"infeasible real-log lengths: L_sum={total_tokens}, "
            f"L_max={l_max}, BS={batch_size}"
        )
    if remaining > n_short * l_max:
        raise ValueError(
            f"infeasible real-log lengths: L_sum={total_tokens} exceeds "
            f"BS * L_max={batch_size * l_max}"
        )

    rest = np.ones(n_short, dtype=np.int64)
    caps = np.full(n_short, l_max - 1, dtype=np.int64)
    extra = remaining - n_short

    while extra > 0:
        active = np.flatnonzero(caps > 0)
        if len(active) == 0:
            raise ValueError("cannot allocate remaining tokens under L_max cap")

        weights = rng.lognormal(mean=0.0, sigma=1.0, size=len(active))
        probs = weights / weights.sum()
        proposed = rng.multinomial(int(extra), probs).astype(np.int64)
        proposed = np.minimum(proposed, caps[active])
        if proposed.sum() == 0:
            chosen = int(rng.choice(active))
            proposed = np.zeros(len(active), dtype=np.int64)
            proposed[np.where(active == chosen)[0][0]] = 1

        rest[active] += proposed
        caps[active] -= proposed
        extra -= int(proposed.sum())

    seq_lens = np.concatenate([[l_max], rest])
    rng.shuffle(seq_lens)
    return seq_lens.astype(np.int64)


def apply_request_order(
    seq_lens: np.ndarray,
    request_order: str,
    rng: np.random.Generator,
) -> np.ndarray:
    if request_order == "original":
        return seq_lens.copy()
    if request_order == "shuffle":
        return rng.permutation(seq_lens)
    if request_order == "sort_asc":
        return np.sort(seq_lens)
    if request_order == "sort_desc":
        return np.sort(seq_lens)[::-1]
    raise ValueError(f"unknown request_order: {request_order}")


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
    cta_total_work = int(cta_work.sum())
    cta_max_work = int(cta_work.max()) if num_ctas > 0 else 0
    graham_nsm = cta_total_work / N_SM + (1 - 1 / N_SM) * cta_max_work
    graham_occ = cta_total_work / wave_capacity + (1 - 1 / wave_capacity) * cta_max_work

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
        "cta_total_work": cta_total_work,
        "cta_max_work": cta_max_work,
        "graham_nsm": graham_nsm,
        "graham_occ": graham_occ,
        "BS_Lmax": batch_size * l_max,
    }


def average_trial_rows(rows: List[Dict[str, float]], src: str) -> Dict[str, float]:
    if len(rows) == 1:
        rows[0]["trials"] = 1
        return rows[0]

    df = pd.DataFrame(rows)
    averaged = {}
    for col in df.columns:
        if col == "src":
            averaged[col] = src
        elif pd.api.types.is_numeric_dtype(df[col]):
            averaged[col] = float(df[col].mean())
        else:
            averaged[col] = df[col].iloc[0]
    averaged["trials"] = len(rows)
    return averaged


def reconstruct_seq_lens(
    batch_size: int,
    total_tokens: int,
    if_value: float,
    length_dist: str,
    request_order: str,
    rng: np.random.Generator,
) -> np.ndarray:
    if length_dist == "one_long":
        seq_lens = make_seq_lens_from_if(batch_size, total_tokens, if_value)
    elif length_dist == "random":
        seq_lens = make_seq_lens_random(batch_size, total_tokens, if_value, rng)
    else:
        raise ValueError(f"unknown length_dist: {length_dist}")
    return apply_request_order(seq_lens, request_order, rng)


def load_calibrate_rows(
    data_dir: str,
    cta_order: str,
    ctas_per_sm: int,
    length_dist: str,
    request_order: str,
    num_random_trials: int,
    seed: int,
) -> pd.DataFrame:
    p1 = pd.read_csv(os.path.join(data_dir, "phase1_raw.csv"))
    p2 = pd.read_csv(os.path.join(data_dir, "phase2_raw.csv"))

    rows = []
    for row_idx, r in p1.iterrows():
        seq_lens = make_seq_lens_uniform(int(r["BS"]), int(r["L_sum"]))
        rng = np.random.default_rng(seed + 10_000 * row_idx)
        seq_lens = apply_request_order(seq_lens, request_order, rng)
        rows.append(
            row_from_seq_lens(
                seq_lens,
                latency=float(r["Latency"]),
                src="phase1_uniform",
                cta_order=cta_order,
                ctas_per_sm=ctas_per_sm,
            )
        )

    for row_idx, r in p2.iterrows():
        if_value = float(r["target_IF"]) if "target_IF" in r else float(r["actual_IF"])
        trials = max(1, num_random_trials)
        trial_rows = []
        for trial in range(trials):
            rng = np.random.default_rng(seed + 1_000_000 + 10_000 * row_idx + trial)
            seq_lens = reconstruct_seq_lens(
                int(r["BS"]),
                int(r["L_sum"]),
                if_value,
                length_dist,
                request_order,
                rng,
            )
            trial_rows.append(
                row_from_seq_lens(
                    seq_lens,
                    latency=float(r["Latency"]),
                    src=f"phase2_{length_dist}_{request_order}",
                    cta_order=cta_order,
                    ctas_per_sm=ctas_per_sm,
                )
            )
        rows.append(average_trial_rows(trial_rows, src=f"phase2_{length_dist}_{request_order}"))

    return pd.DataFrame(rows)


def parse_real_log(
    log_path: str,
    min_bs: int,
    max_bs: int | None,
    max_samples: int | None,
) -> List[Dict[str, float]]:
    samples = []
    with open(log_path) as f:
        for line_no, line in enumerate(f, start=1):
            m = LOG_PATTERN.search(line)
            if not m:
                continue

            bs = int(m.group(1).replace(",", ""))
            l_sum = int(m.group(2).replace(",", ""))
            l_max = int(m.group(3).replace(",", ""))
            l_mean = int(m.group(4).replace(",", ""))
            if bs < min_bs or l_sum <= 0 or l_max <= 0 or l_mean <= 0:
                continue
            if max_bs is not None and bs > max_bs:
                continue

            samples.append(
                {
                    "line_no": line_no,
                    "BS": bs,
                    "L_sum": l_sum,
                    "L_max": l_max,
                    "L_mean_log": l_mean,
                    "IF_log": l_max / l_mean - 1,
                }
            )

    bs_desc = f"BS >= {min_bs}" + (f" and BS <= {max_bs}" if max_bs else "")
    print(f"Parsed {len(samples)} decode snapshots from {log_path} ({bs_desc})")
    if max_samples and len(samples) > max_samples:
        idx = np.linspace(0, len(samples) - 1, max_samples, dtype=int)
        samples = [samples[i] for i in idx]
        print(f"Uniformly sampled down to {len(samples)} snapshots")
    return samples


def parse_seq_lens_log(
    log_path: str,
    min_bs: int,
    max_bs: int | None,
    max_samples: int | None,
) -> List[Dict[str, object]]:
    samples: List[Dict[str, object]] = []
    skipped_truncated = 0
    skipped_mismatch = 0
    with open(log_path) as f:
        for line_no, line in enumerate(f, start=1):
            m = SEQ_LENS_PATTERN.search(line.strip())
            if not m:
                continue
            raw_lens = m.group("seq_lens")
            if "..." in raw_lens:
                skipped_truncated += 1
                continue

            try:
                seq_lens = np.array(
                    [int(item.strip()) for item in raw_lens.split(",") if item.strip()],
                    dtype=np.int64,
                )
            except ValueError:
                skipped_mismatch += 1
                continue

            count = int(m.group("count").replace(",", ""))
            if len(seq_lens) != count:
                skipped_mismatch += 1
                continue
            if count < min_bs:
                continue
            if max_bs is not None and count > max_bs:
                continue

            samples.append(
                {
                    "line_no": line_no,
                    "timestamp": m.group("timestamp"),
                    "gpu": int(m.group("gpu")),
                    "dp": int(m.group("dp_field")),
                    "tp": int(m.group("tp_field")),
                    "seq_lens": seq_lens,
                    "log_min": int(m.group("min").replace(",", "")),
                    "log_max": int(m.group("max").replace(",", "")),
                    "log_mean": float(m.group("mean")),
                    "log_sum": int(m.group("sum").replace(",", "")),
                }
            )

    bs_desc = f"BS >= {min_bs}" + (f" and BS <= {max_bs}" if max_bs else "")
    print(f"Parsed {len(samples)} full seq-lens snapshots from {log_path} ({bs_desc})")
    if skipped_truncated:
        print(f"Skipped {skipped_truncated} truncated rows without full seq_lens")
    if skipped_mismatch:
        print(f"Skipped {skipped_mismatch} malformed/count-mismatch rows")

    if max_samples and len(samples) > max_samples:
        idx = np.linspace(0, len(samples) - 1, max_samples, dtype=int)
        samples = [samples[i] for i in idx]
        print(f"Uniformly sampled down to {len(samples)} snapshots")
    return samples


def calibration_coverage(data_dir: str) -> Dict[str, tuple[float, float]]:
    p1 = pd.read_csv(os.path.join(data_dir, "phase1_raw.csv"))
    p2 = pd.read_csv(os.path.join(data_dir, "phase2_raw.csv"))

    rows = []
    for _, r in p1.iterrows():
        seq_lens = make_seq_lens_uniform(int(r["BS"]), int(r["L_sum"]))
        rows.append(row_from_seq_lens(seq_lens, 0.0, "coverage", "request_outer", CTAS_PER_SM))
    for _, r in p2.iterrows():
        if_value = float(r["target_IF"]) if "target_IF" in r else float(r["actual_IF"])
        seq_lens = make_seq_lens_from_if(int(r["BS"]), int(r["L_sum"]), if_value)
        rows.append(row_from_seq_lens(seq_lens, 0.0, "coverage", "request_outer", CTAS_PER_SM))

    cov_df = pd.DataFrame(rows)
    return {
        col: (float(cov_df[col].min()), float(cov_df[col].max()))
        for col in ["BS", "L_sum", "L_max", "actual_IF"]
    }


def print_coverage_report(df: pd.DataFrame, data_dir: str) -> None:
    if not os.path.exists(os.path.join(data_dir, "phase1_raw.csv")):
        return
    try:
        cov = calibration_coverage(data_dir)
    except Exception as exc:
        print(f"\nCoverage check skipped: {exc}")
        return

    print("\nCalibration coverage check")
    print("-" * 92)
    outside = False
    for col in ["BS", "L_sum", "L_max", "actual_IF"]:
        data_min = float(df[col].min())
        data_max = float(df[col].max())
        cov_min, cov_max = cov[col]
        is_outside = data_min < cov_min or data_max > cov_max
        outside = outside or is_outside
        mark = "OUTSIDE" if is_outside else "covered"
        print(
            f"{col:<10} data=[{data_min:.3f}, {data_max:.3f}] "
            f"calibrate=[{cov_min:.3f}, {cov_max:.3f}] {mark}"
        )
    if outside:
        print(
            "Recommendation: extend calibration sweeps to cover the real "
            "data ranges above before freezing coefficients in production code."
        )
    else:
        print("Real distribution is inside the current calibration ranges.")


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
    bs_list = parse_number_list(args.gpu_bs_list, int)
    if_list = parse_number_list(args.gpu_if_list, float)
    l_sum = args.gpu_l_sum

    for bs in bs_list:
        for if_value in if_list:
            for trial in range(max(1, args.num_random_trials)):
                rng = np.random.default_rng(args.seed + 1_000_000 + 10_000 * bs + 100 * int(if_value) + trial)
                seq_lens = reconstruct_seq_lens(
                    bs,
                    l_sum,
                    if_value,
                    args.length_dist,
                    args.request_order,
                    rng,
                )
                latency = run_decode_kernel(seq_lens, disable_split_kv=args.disable_split_kv)
                row = row_from_seq_lens(
                    seq_lens,
                    latency=latency,
                    src=f"gpu_{args.length_dist}_{args.request_order}",
                    cta_order=args.cta_order,
                    ctas_per_sm=args.ctas_per_sm,
                    split_kv=not args.disable_split_kv,
                    kv_chunk_tokens=args.kv_chunk_tokens,
                )
                row["trial"] = trial
                rows.append(row)
                print(
                    f"BS={bs:3d} IF={if_value:5.1f} trial={trial:2d} "
                    f"Lmax={int(seq_lens.max()):7d} T={latency:.6f} ms"
                )
    return pd.DataFrame(rows)


def run_real_log(args: argparse.Namespace) -> pd.DataFrame:
    if not args.log:
        raise ValueError("--source real-log requires --log /path/to/server.log")

    samples = parse_real_log(
        args.log,
        min_bs=args.min_bs,
        max_bs=args.max_bs,
        max_samples=args.max_samples,
    )
    if not samples:
        raise ValueError("no matching decode snapshots found in server.log")

    rows = []
    trials = max(1, args.num_random_trials)
    for sample_idx, sample in enumerate(samples):
        for trial in range(trials):
            rng = np.random.default_rng(args.seed + 2_000_000 + 10_000 * sample_idx + trial)
            try:
                seq_lens = make_seq_lens_random_with_max(
                    int(sample["BS"]),
                    int(sample["L_sum"]),
                    int(sample["L_max"]),
                    rng,
                )
            except ValueError as exc:
                print(
                    f"skip line={int(sample['line_no'])}: {exc}"
                )
                continue

            seq_lens = apply_request_order(seq_lens, args.request_order, rng)
            latency = run_decode_kernel(seq_lens, disable_split_kv=args.disable_split_kv)
            row = row_from_seq_lens(
                seq_lens,
                latency=latency,
                src=f"real_log_random_{args.request_order}",
                cta_order=args.cta_order,
                ctas_per_sm=args.ctas_per_sm,
                split_kv=not args.disable_split_kv,
                kv_chunk_tokens=args.kv_chunk_tokens,
            )
            row.update(
                {
                    "sample_idx": sample_idx,
                    "trial": trial,
                    "line_no": int(sample["line_no"]),
                    "L_mean_log": float(sample["L_mean_log"]),
                    "IF_log": float(sample["IF_log"]),
                }
            )
            rows.append(row)
            print(
                f"[{sample_idx + 1:>3}/{len(samples)}] trial={trial:2d} "
                f"line={int(sample['line_no']):>7} BS={int(sample['BS']):>3} "
                f"L_sum={int(sample['L_sum']):>7} Lmax={int(sample['L_max']):>7} "
                f"IF_log={float(sample['IF_log']):>6.2f} "
                f"IF_gen={row['actual_IF']:>6.2f} T={latency:.6f} ms"
            )

    if not rows:
        raise ValueError("all real-log snapshots were skipped")
    return pd.DataFrame(rows)


def run_seq_lens_log(args: argparse.Namespace) -> pd.DataFrame:
    if not args.seq_lens_log:
        raise ValueError("--source seq-lens-log requires --seq-lens-log /path/to/seq_lens.log")

    samples = parse_seq_lens_log(
        args.seq_lens_log,
        min_bs=args.min_bs,
        max_bs=args.max_bs,
        max_samples=args.max_samples,
    )
    if not samples:
        raise ValueError("no matching full seq-lens snapshots found")

    rows = []
    for sample_idx, sample in enumerate(samples):
        rng = np.random.default_rng(args.seed + 3_000_000 + sample_idx)
        seq_lens = apply_request_order(
            sample["seq_lens"],  # type: ignore[arg-type]
            args.request_order,
            rng,
        )
        latency = run_decode_kernel(seq_lens, disable_split_kv=args.disable_split_kv)
        row = row_from_seq_lens(
            seq_lens,
            latency=latency,
            src=f"seq_lens_log_{args.request_order}",
            cta_order=args.cta_order,
            ctas_per_sm=args.ctas_per_sm,
            split_kv=not args.disable_split_kv,
            kv_chunk_tokens=args.kv_chunk_tokens,
        )
        row.update(
            {
                "sample_idx": sample_idx,
                "line_no": int(sample["line_no"]),
                "timestamp": sample["timestamp"],
                "gpu": int(sample["gpu"]),
                "dp": int(sample["dp"]),
                "tp": int(sample["tp"]),
                "log_min": int(sample["log_min"]),
                "log_max": int(sample["log_max"]),
                "log_mean": float(sample["log_mean"]),
                "log_sum": int(sample["log_sum"]),
            }
        )
        rows.append(row)
        print(
            f"[{sample_idx + 1:>3}/{len(samples)}] "
            f"line={int(sample['line_no']):>5} dp={int(sample['dp'])} "
            f"BS={row['BS']:>3.0f} L_sum={row['L_sum']:>7.0f} "
            f"Lmax={row['L_max']:>6.0f} IF={row['actual_IF']:>6.2f} "
            f"T={latency:.6f} ms"
        )

    return pd.DataFrame(rows)


def parse_number_list(value: str, cast):
    return [cast(item.strip()) for item in value.split(",") if item.strip()]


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
        ("graham_occ_bound", ["graham_occ"]),
        ("graham_nsm_bound", ["graham_nsm"]),
        ("graham_linear", ["L_sum", "L_max", "BS"]),
        ("graham_plus_bslmax", ["L_sum", "L_max", "BS", "BS_Lmax"]),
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
    parser.add_argument("--source", choices=["calibrate", "gpu", "real-log", "seq-lens-log"], default="calibrate")
    parser.add_argument("--data-dir", default=os.path.join(SCRIPT_DIR, "calibrate_results"))
    parser.add_argument("--out-dir", default=os.path.join(SCRIPT_DIR, "wave_sim_results"))
    parser.add_argument("--log", default=None, help="server.log path when --source real-log")
    parser.add_argument("--seq-lens-log", default=None, help="seq_lens.log path when --source seq-lens-log")
    parser.add_argument("--min-bs", type=int, default=52)
    parser.add_argument("--max-bs", type=int, default=None)
    parser.add_argument("--max-samples", type=int, default=150)
    parser.add_argument("--cta-order", choices=["request_outer", "kv_head_outer"], default="request_outer")
    parser.add_argument("--request-order", choices=["original", "shuffle", "sort_asc", "sort_desc"], default="original")
    parser.add_argument("--length-dist", choices=["one_long", "random"], default="one_long")
    parser.add_argument("--num-random-trials", type=int, default=1)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--ctas-per-sm", type=int, default=CTAS_PER_SM)
    parser.add_argument("--gpu-l-sum", type=int, default=80_000)
    parser.add_argument("--gpu-bs-list", default="52,60,80,100,120,160")
    parser.add_argument("--gpu-if-list", default="0,1,2,4,8,12,20")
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
        df = load_calibrate_rows(
            args.data_dir,
            args.cta_order,
            args.ctas_per_sm,
            args.length_dist,
            args.request_order,
            args.num_random_trials,
            args.seed,
        )
    elif args.source == "gpu":
        df = run_gpu_sweep(args)
    elif args.source == "real-log":
        df = run_real_log(args)
    else:
        df = run_seq_lens_log(args)

    if args.source == "real-log":
        length_desc = "real_log_random_exact_max"
    elif args.source == "seq-lens-log":
        length_desc = "seq_lens_log_actual"
    else:
        length_desc = args.length_dist
    print(
        f"\nLoaded {len(df)} samples. "
        f"cta_order={args.cta_order}, request_order={args.request_order}, "
        f"length_dist={length_desc}, source={args.source}, "
        f"wave_capacity={args.ctas_per_sm * N_SM}"
    )
    print(
        f"BS range={df['BS'].min()}..{df['BS'].max()}, "
        f"L_sum range={df['L_sum'].min()}..{df['L_sum'].max()}, "
        f"IF range={df['actual_IF'].min():.3f}..{df['actual_IF'].max():.3f}"
    )
    if args.source == "seq-lens-log":
        print_coverage_report(df, args.data_dir)

    results = evaluate_models(df)
    print_results(results)
    save_outputs(df, results, args.out_dir)
    print(f"\nSaved results to {args.out_dir}/")


if __name__ == "__main__":
    main()
