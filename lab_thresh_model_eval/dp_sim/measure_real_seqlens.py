"""
Parse real-batch sequence length distributions from attention_seq_lens.log,
measure decode kernel latency one by one on GPU, and output a CSV with T.

The output CSV can be used directly as graham_calibrate.py of --holdout-csv,
or passed to validate_graham_holdout.py of --test-csv.

Usage:
  python3 measure_real_seqlens.py \\
      --log tmp/20260512/shareGPT/graham_lb/attention_seq_lens.log \\
      --out-csv real_seqlens_measured/measured_data.csv

Options:
  --dp INT    Keep only snapshots for the specified DP rank (default: all ranks)
  --warmup INT  Run N warmup iterations before measuring each batch (default: 5)
  --repeats INT Number of samples for the median (default: 11)
  --dedup    Skip snapshots whose (BS, L_sum, L_max) are identical to the previous one
"""

import argparse
import math
import os
import re
import sys

import numpy as np
import pandas as pd
import torch
import flashinfer
from flashinfer.testing.utils import bench_gpu_time

# --- GPU config (Qwen3-30B-A3B on A800) ---
PAGE_BLOCK_SIZE = 16
NUM_KV_HEADS    = 4
NUM_QO_HEADS    = 32
HEAD_DIM        = 128
DTYPE           = torch.bfloat16
N_SM            = 108

# --- paper baseline ---
ALPHA_POST = 1.4229e-6
BETA       = 0.1234


# ============================================================
# 1. Parse log
# ============================================================

def parse_log(log_path: str, dp_filter: int | None = None) -> list[dict]:
    """
    Parse attention_seq_lens.log and return fields for each snapshot.
    For truncated seq_lens (including '...(+N more)') rows, fill missing slots uniformly.
    """
    pattern = re.compile(
        r"attn_dp: (\d+).*?"
        r"#seq: (\d+).*?"
        r"min: (\d+).*?"
        r"max: (\d+).*?"
        r"mean: ([\d.]+).*?"
        r"sum: (\d+).*?"
        r"seq_lens: \[(.*?)\]"
    )
    more_pattern = re.compile(r"\.\.\.\(\+(\d+) more\)")

    snapshots = []
    with open(log_path) as f:
        for line in f:
            m = pattern.search(line)
            if not m:
                continue
            dp_rank = int(m.group(1))
            if dp_filter is not None and dp_rank != dp_filter:
                continue

            bs      = int(m.group(2))
            lmin    = int(m.group(3))
            lmax    = int(m.group(4))
            lmean   = float(m.group(5))
            lsum    = int(m.group(6))
            raw_str = m.group(7)

            # Check whether truncated
            more_m = more_pattern.search(raw_str)
            truncated = more_m is not None
            n_missing = int(more_m.group(1)) if truncated else 0

            # Parse listed integers
            clean = more_pattern.sub("", raw_str)
            listed = [int(x.strip()) for x in clean.split(",") if x.strip().lstrip("-").isdigit()]

            if truncated and n_missing > 0:
                # Fill missing slots uniformly with remaining tokens
                listed_sum = sum(listed)
                remaining  = lsum - listed_sum
                # Try to preserve lmax correctness(listed values already include max because truncation is from the tail)
                fill_val = max(1, remaining // n_missing)
                fill     = [fill_val] * n_missing
                # Add the remainder to the last fill slot
                diff = remaining - fill_val * n_missing
                if diff != 0:
                    fill[-1] = max(1, fill[-1] + diff)
                seq_lens = listed + fill
            else:
                seq_lens = listed

            # Validate
            if len(seq_lens) != bs:
                # Skip when lengths do not match (parse anomaly)
                print(f" [WARN] dp={dp_rank} bs={bs} len(seq_lens)={len(seq_lens)} mismatch, skipping")
                continue
            if sum(seq_lens) != lsum:
                # Adjust the last slot to fix rounding error
                diff = lsum - sum(seq_lens)
                seq_lens[-1] = max(1, seq_lens[-1] + diff)

            snapshots.append({
                "dp_rank":   dp_rank,
                "bs":        bs,
                "lsum":      lsum,
                "lmax":   lmax,   # exact max field from the log
                "lmin":      lmin,
                "seq_lens":  seq_lens,
                "truncated": truncated,
            })

    return snapshots


# ============================================================
# 2. GPU measurement
# ============================================================

def run_decode_kernel(seq_lens_list: list[int], warmup: int, repeats: int) -> float:
    bs  = len(seq_lens_list)
    seq = torch.tensor(seq_lens_list, dtype=torch.int32, device="cpu")

    seq_blocks    = torch.ceil(seq.float() / PAGE_BLOCK_SIZE).int()
    #.int() force conversion to int32; cumsum in some PyTorch versions promotes int32 to int64,
    # cat after cat the type becomes int64, while FlashInfer plan() expects int32; without.int() it may read garbage values.
    kv_indptr     = torch.cat([torch.tensor([0]), torch.cumsum(seq_blocks, 0)]).int()
    last_page_len = (seq - (seq_blocks - 1) * PAGE_BLOCK_SIZE).int()
    num_blocks    = int(kv_indptr[-1].item())

    q        = torch.rand(bs, NUM_QO_HEADS, HEAD_DIM, dtype=DTYPE, device="cuda:0")
    kv_data  = torch.randn(num_blocks, 2, PAGE_BLOCK_SIZE, NUM_KV_HEADS, HEAD_DIM,
                            device="cuda:0").to(DTYPE)
    workspace = torch.empty(256 * 1024 * 1024, dtype=torch.uint8, device="cuda:0")

    wrapper = flashinfer.BatchDecodeWithPagedKVCacheWrapper(
        workspace, kv_layout="NHD", use_tensor_cores=True
    )
    wrapper.plan(
        kv_indptr.to("cuda:0"),
        torch.arange(num_blocks, dtype=torch.int32, device="cuda:0"),
        last_page_len.to("cuda:0"),
        NUM_QO_HEADS, NUM_KV_HEADS, HEAD_DIM, PAGE_BLOCK_SIZE,
        data_type=DTYPE, q_data_type=DTYPE,
    )

    return float(np.median(bench_gpu_time(
        lambda: wrapper.run(q, kv_data),
        dry_run_iters=warmup,
        repeat_iters=repeats,
    )))


# ============================================================
# 3. Compute features(consistent with validate_graham_holdout.py)
# ============================================================

def compute_features(bs: int, lsum: int, lmax: int, T: float) -> dict:
    lmean     = lsum / bs
    actual_IF = lmax / lmean - 1

    def waves_nsm(b):
        return math.ceil(b * NUM_KV_HEADS / N_SM)

    w          = waves_nsm(bs)
    paper_feat = lsum * (1 + BETA * actual_IF)
    waves_nsm_Lmax  = w * lmax
    # waves_occ_Lmax: occupancy model — ceil(BS/N_SM) * L_max(single kv_head)
    waves_occ       = math.ceil(bs / N_SM)
    waves_occ_Lmax  = waves_occ * lmax
    # wave_cost = waves * L_max(NSM variant)
    wave_cost       = w * lmax
    wave_cost_nsm   = w * lmax   # same as wave_cost for NSM config

    # Graham bounds: T ≈ α*(L_sum + waves*L_max)
    graham_occ = lsum + waves_occ * lmax
    graham_nsm = lsum + w * lmax
    BS_Lmax    = bs * lmax

    return dict(
        BS=bs, L_sum=lsum, L_max=lmax, T=T, actual_IF=actual_IF,
        paper_feat=paper_feat,
        waves_nsm_Lmax=waves_nsm_Lmax,
        waves_occ_Lmax=waves_occ_Lmax,
        wave_cost=wave_cost,
        wave_cost_nsm=wave_cost_nsm,
        graham_occ=graham_occ,
        graham_nsm=graham_nsm,
        BS_Lmax=BS_Lmax,
        num_ctas=bs * NUM_KV_HEADS,
        waves_occ=waves_occ,
    )


# ============================================================
# 4. Main
# ============================================================

def parse_args():
    here = os.path.dirname(os.path.abspath(__file__))
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--log",
        default=os.path.join(here, "../../tmp/20260512/shareGPT/graham_lb/attention_seq_lens.log"),
    )
    parser.add_argument(
        "--out-csv",
        default=os.path.join(here, "real_seqlens_measured", "measured_data.csv"),
    )
    parser.add_argument("--dp",      type=int, default=None,
                        help="Keep only snapshots for this DP rank (default: all)")
    parser.add_argument("--max-bs",  type=int, default=200,
                        help="Filter snapshots whose BS exceeds this value(default 200;large BS indicates a burst backlog state,"
                             "does not represent steady-state decode, and FlashInfer has compatibility issues with extremely large BS)")
    parser.add_argument("--warmup",  type=int, default=5)
    parser.add_argument("--repeats", type=int, default=11)
    parser.add_argument("--dedup",   action="store_true",
                        help="Skip snapshots whose (BS, L_sum, L_max) are identical to the previous snapshot")
    return parser.parse_args()


def main():
    args = parse_args()

    print(f"Parse log: {args.log}")
    snapshots = parse_log(args.log, dp_filter=args.dp)
    print(f" Total {len(snapshots)} snapshots"
          + (f"(DP{args.dp})" if args.dp is not None else "(all ranks)"))

    # Filter large BS (burst backlog state)
    before = len(snapshots)
    snapshots = [s for s in snapshots if s["bs"] <= args.max_bs]
    if len(snapshots) < before:
        print(f" Filtered BS > {args.max_bs}: discarded {before - len(snapshots)} rows, "
              f"remaining {len(snapshots)} rows")

    # Deduplicate
    if args.dedup:
        seen = set()
        filtered = []
        for s in snapshots:
            key = (s["bs"], s["lsum"], s["lmax"])
            if key not in seen:
                seen.add(key)
                filtered.append(s)
        print(f" After deduplication: {len(filtered)} rows")
        snapshots = filtered

    # Coverage statistics
    bsv   = [s["bs"]   for s in snapshots]
    lsv   = [s["lsum"] for s in snapshots]
    lmv   = [s["lmax"] for s in snapshots]
    ifv   = [(s["lmax"] / (s["lsum"] / s["bs"])) - 1 for s in snapshots]
    trunc = sum(s["truncated"] for s in snapshots)
    print(f"  BS:    [{min(bsv)}, {max(bsv)}], median={np.median(bsv):.0f}")
    print(f"  L_sum: [{min(lsv)}, {max(lsv)}], median={np.median(lsv):.0f}")
    print(f"  L_max: [{min(lmv)}, {max(lmv)}], median={np.median(lmv):.0f}")
    print(f"  IF:    [{min(ifv):.2f}, {max(ifv):.2f}], median={np.median(ifv):.2f}")
    print(f" Truncated rows (incomplete seq_lens, uniformly filled): {trunc}/{len(snapshots)}")
    print()

    os.makedirs(os.path.dirname(os.path.abspath(args.out_csv)), exist_ok=True)

    rows = []
    n = len(snapshots)
    for i, s in enumerate(snapshots):
        bs, lsum, lmax = s["bs"], s["lsum"], s["lmax"]
        trunc_flag = "T" if s["truncated"] else " "
        print(f"[{i+1:>3}/{n}]{trunc_flag} dp={s['dp_rank']} "
              f"BS={bs:>4}, L_sum={lsum:>7}, L_max={lmax:>6} ...", end="", flush=True)

        try:
            T = run_decode_kernel(s["seq_lens"], args.warmup, args.repeats)
        except Exception as e:
            print(f"  ERROR: {e}")
            continue

        feats = compute_features(bs, lsum, lmax, T)
        feats["dp_rank"]   = s["dp_rank"]
        feats["truncated"] = s["truncated"]
        rows.append(feats)
        print(f"  T={T:.4f} ms, IF={feats['actual_IF']:.2f}")

    df = pd.DataFrame(rows)
    df.to_csv(args.out_csv, index=False)
    print(f"\nDone! Measured total {len(df)} rows, Saved to {args.out_csv}")

    # Simple statistics
    if len(df) > 0:
        print(f"\nCoverage range (measured):")
        print(f"  BS:    [{df['BS'].min()}, {df['BS'].max()}]")
        print(f"  L_sum: [{df['L_sum'].min()}, {df['L_sum'].max()}]")
        print(f"  L_max: [{df['L_max'].min()}, {df['L_max'].max()}]")
        print(f"  IF:    [{df['actual_IF'].min():.2f}, {df['actual_IF'].max():.2f}]")
        print(f"  T:     [{df['T'].min():.4f}, {df['T'].max():.4f}] ms")


if __name__ == "__main__":
    main()
