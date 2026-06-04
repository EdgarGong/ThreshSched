"""
DP Attention Simulation for ThreshDPLB validation.

Simulates NUM_DP ranks each running their own FlashInfer decode attention kernel
on a single GPU.  Because all 4 "ranks" run sequentially here (not in parallel on
4 separate GPUs), the wall-clock sim time != real inference time, but each rank's
measured latency faithfully represents what that rank *would* spend on attention in
a real run.  The bottleneck (max across ranks) is therefore a valid proxy for the
DP step duration.

Usage:
    python dp_sim.py                          # run all strategies, 2000 steps
    python dp_sim.py --strategy thresh_dplb   # one strategy
    python dp_sim.py --steps 500 --no-gpu     # analytical model, fast
    python dp_sim.py --beta 0.0               # sweep beta
    python dp_sim.py --compare-beta           # compare beta=0/0.1234/1.0
"""

import argparse
import time
import numpy as np
import torch
import flashinfer
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Dict, Optional

# ─── Model config: Qwen3-30B-A3B on A800 ────────────────────────────────────
PAGE_BLOCK_SIZE = 16
NUM_KV_HEADS    = 4
NUM_QO_HEADS    = 32
HEAD_DIM        = 128
DTYPE           = torch.bfloat16

# ─── ThreshDPLB hyper-parameters (matching data_parallel_controller.py) ─────
TAU        = 52       # concurrency threshold
ALPHA_PRE  = 1.4455e-6
ALPHA_POST = 1.4229e-6
BETA       = 0.1234   # placeholder – set via CLI --beta
LAMBDA_VAL = 1.0
EPSILON    = 1e-9
L_LONG     = 4096     # "long request" threshold for Algorithm 2

# ─── Simulation defaults ─────────────────────────────────────────────────────
NUM_DP            = 4
DEFAULT_STEPS     = 2000
WARMUP_STEPS      = 300   # discard first N steps from metrics
ARRIVALS_PER_STEP = 0.9   # Poisson mean – matches 45 req/s / 4 ranks / ~20 ms step


# ─────────────────────────────────────────────────────────────────────────────
# Request model
# ─────────────────────────────────────────────────────────────────────────────

@dataclass
class Request:
    req_id:      int
    input_len:   int
    output_len:  int
    decode_done: int = 0  # decode tokens generated so far

    @property
    def seq_len(self) -> int:
        return self.input_len + self.decode_done

    @property
    def done(self) -> bool:
        return self.decode_done >= self.output_len


def sample_requests(n: int, rng: np.random.Generator) -> List[Request]:
    """
    ShareGPT-like distribution:
      - 75% "short" prefills  (input ~lognormal mean=300, σ=1.0)
      - 25% "long"  prefills  (input ~lognormal mean=3000, σ=0.8)
      - output_len:           lognormal mean=400, σ=1.0, clipped [10, 2048]
    Steady-state batch size ≈ (45/4 req/s/rank) × 400 steps ≈ 90 per rank >> TAU=52.
    """
    if n == 0:
        return []
    is_long    = rng.random(n) < 0.25
    input_lens = np.where(
        is_long,
        rng.lognormal(np.log(3000), 0.8, n).astype(int).clip(512, 32768),
        rng.lognormal(np.log(300),  1.0, n).astype(int).clip(32,  4096),
    )
    output_lens = rng.lognormal(np.log(400), 1.0, n).astype(int).clip(10, 2048)
    return [
        Request(req_id=-1, input_len=int(il), output_len=int(ol))
        for il, ol in zip(input_lens, output_lens)
    ]


# ─────────────────────────────────────────────────────────────────────────────
# DP rank
# ─────────────────────────────────────────────────────────────────────────────

class DPRank:
    def __init__(
        self,
        rank_id: int,
        device: str = "cuda:0",
        allocate_workspace: bool = True,
    ):
        self.rank_id    = rank_id
        self.device     = device
        self.requests:  List[Request] = []
        # persistent workspace – reused across steps (flashinfer treats it as scratch)
        self._workspace = (
            torch.empty(256 * 1024 * 1024, dtype=torch.uint8, device=device)
            if allocate_workspace
            else None
        )

    @property
    def B(self) -> int:
        return len(self.requests)

    @property
    def total_tokens(self) -> int:
        return sum(r.seq_len for r in self.requests)

    @property
    def long_count(self) -> int:
        return sum(1 for r in self.requests if r.input_len >= L_LONG)

    @property
    def max_seq_len(self) -> int:
        return max((r.seq_len for r in self.requests), default=0)

    def add(self, req: Request) -> None:
        self.requests.append(req)

    def step(self) -> None:
        """Advance all requests by one decode token; remove completed ones."""
        for r in self.requests:
            r.decode_done += 1
        self.requests = [r for r in self.requests if not r.done]

    def run_attention(self) -> float:
        """
        Execute one FlashInfer decode step and return wall-clock latency (ms).
        Returns 0.0 when the rank has no requests.
        """
        if not self.requests:
            return 0.0
        if self._workspace is None:
            raise RuntimeError("run_attention() requires a CUDA workspace")

        seq_lens        = torch.tensor([r.seq_len for r in self.requests], dtype=torch.int32)
        bs              = len(self.requests)
        seq_lens_blocks = torch.ceil(seq_lens.float() / PAGE_BLOCK_SIZE).int()
        kv_indptr       = torch.cat(
            [torch.zeros(1, dtype=torch.int32), torch.cumsum(seq_lens_blocks, 0)]
        ).int()
        last_page_len   = (seq_lens - (seq_lens_blocks - 1) * PAGE_BLOCK_SIZE).int()
        num_blocks      = int(kv_indptr[-1].item())

        q       = torch.rand(bs, NUM_QO_HEADS, HEAD_DIM, dtype=DTYPE, device=self.device)
        kv_data = torch.randn(
            num_blocks, 2, PAGE_BLOCK_SIZE, NUM_KV_HEADS, HEAD_DIM,
            dtype=DTYPE, device=self.device,
        )

        wrapper = flashinfer.BatchDecodeWithPagedKVCacheWrapper(
            self._workspace, kv_layout="NHD", use_tensor_cores=True
        )
        wrapper.plan(
            kv_indptr.to(self.device),
            torch.arange(num_blocks, dtype=torch.int32, device=self.device),
            last_page_len.to(self.device),
            NUM_QO_HEADS, NUM_KV_HEADS, HEAD_DIM, PAGE_BLOCK_SIZE,
            data_type=DTYPE, q_data_type=DTYPE,
        )

        start_ev = torch.cuda.Event(enable_timing=True)
        end_ev   = torch.cuda.Event(enable_timing=True)
        start_ev.record()
        wrapper.run(q, kv_data)
        end_ev.record()
        torch.cuda.synchronize()
        return start_ev.elapsed_time(end_ev)  # ms


# ─────────────────────────────────────────────────────────────────────────────
# Analytical latency model (fast path when --no-gpu)
# ─────────────────────────────────────────────────────────────────────────────

def analytical_latency(rank: DPRank) -> float:
    """
    Very rough model: latency ≈ alpha * total_tokens (linear regime, post-threshold).
    Good enough for fast sweeps where absolute ms values don't matter.
    """
    return ALPHA_POST * rank.total_tokens * 1e6  # convert to "ms-like" units


# ─────────────────────────────────────────────────────────────────────────────
# Scheduling strategies
# ─────────────────────────────────────────────────────────────────────────────

def _dispatch_round_robin(req: Request, ranks: List[DPRank], state: dict) -> int:
    i = state["rr_idx"] % NUM_DP
    state["rr_idx"] += 1
    return i


def _dispatch_total_requests(req: Request, ranks: List[DPRank], state: dict) -> int:
    return int(np.argmin([r.B for r in ranks]))


def _dispatch_total_tokens(req: Request, ranks: List[DPRank], state: dict) -> int:
    return int(np.argmin([r.total_tokens for r in ranks]))


def _pre_threshold_score(rank: DPRank, inp: int) -> float:
    return (
        ALPHA_PRE * (rank.total_tokens + inp)
        + LAMBDA_VAL / (max(TAU - 1 - rank.B, 0) + EPSILON)
    )


def _post_threshold_score(
    total_tokens: int,
    total_requests: int,
    max_seq_len: int,
    beta: float,
) -> float:
    mean_seq_len = total_tokens / total_requests if total_requests > 0 else 1.0
    imbalance_factor = (
        max(max_seq_len / mean_seq_len - 1, 0.0) if mean_seq_len > 0 else 0.0
    )
    return ALPHA_POST * total_tokens * (1.0 + beta * imbalance_factor)


def _dispatch_thresh_dplb(req: Request, ranks: List[DPRank], state: dict,
                           beta: float = BETA) -> int:
    """
    TADS: pre-threshold uses penalized token load; post-threshold uses IF-adjusted load.
    Mirrors _dispatch_threshdplb() in data_parallel_controller.py.
    """
    inp = req.input_len

    # Match DPBudget._dispatch_threshdplb(): thresholding is global, not per-rank.
    if max((r.B for r in ranks), default=0) < TAU:
        return min(range(NUM_DP), key=lambda i: _pre_threshold_score(ranks[i], inp))

    current_scores = [
        _post_threshold_score(r.total_tokens, r.B, r.max_seq_len, beta)
        for r in ranks
    ]
    max_current = max(current_scores)
    best_rank, best_score, best_requests = 0, float("inf"), float("inf")

    for i, rank in enumerate(ranks):
        new_score = _post_threshold_score(
            rank.total_tokens + inp,
            rank.B + 1,
            max(rank.max_seq_len, inp),
            beta,
        )
        other_max = max(
            (score for j, score in enumerate(current_scores) if j != i),
            default=0.0,
        )
        unchanged_max = other_max if current_scores[i] == max_current else max_current
        scenario_max = max(new_score, unchanged_max)

        if (
            scenario_max < best_score
            or (scenario_max == best_score and rank.B < best_requests)
        ):
            best_score, best_rank, best_requests = scenario_max, i, rank.B

    return best_rank


def _dispatch_thresh_dplb_v2(req: Request, ranks: List[DPRank], state: dict,
                               beta: float = BETA) -> int:
    """
    ThreshDPLB v2 with two fixes:
      1. Algorithm 2: route long requests (input >= L_LONG) to rank with fewest long reqs.
      2. #req lower bound: penalise ranks that are "too empty" (< 70% of mean B)
         to prevent the "few-and-long" snowball where a rank gets fewer but longer requests.
    """
    inp    = req.input_len
    bs     = [r.B for r in ranks]
    mean_b = sum(bs) / NUM_DP

    # Algorithm 2: long request → rank with min long_count (break ties by tokens)
    if inp >= L_LONG:
        return min(range(NUM_DP), key=lambda i: (ranks[i].long_count, ranks[i].total_tokens))

    if max(bs, default=0) < TAU:
        return min(range(NUM_DP), key=lambda i: _pre_threshold_score(ranks[i], inp))

    current_scores = [
        _post_threshold_score(r.total_tokens, r.B, r.max_seq_len, beta)
        for r in ranks
    ]
    max_current = max(current_scores)
    best_rank, best_score, best_requests = 0, float("inf"), float("inf")

    for i, rank in enumerate(ranks):
        new_score = _post_threshold_score(
            rank.total_tokens + inp,
            rank.B + 1,
            max(rank.max_seq_len, inp),
            beta,
        )

        # Lower-bound penalty: rank is suspiciously under-loaded -> bias against it.
        if mean_b > 4 and rank.B < 0.70 * mean_b:
            new_score *= 1.5

        other_max = max(
            (score for j, score in enumerate(current_scores) if j != i),
            default=0.0,
        )
        unchanged_max = other_max if current_scores[i] == max_current else max_current
        scenario_max = max(new_score, unchanged_max)

        if (
            scenario_max < best_score
            or (scenario_max == best_score and rank.B < best_requests)
        ):
            best_score, best_rank, best_requests = scenario_max, i, rank.B

    return best_rank


STRATEGIES = {
    "round_robin":    _dispatch_round_robin,
    "total_requests": _dispatch_total_requests,
    "total_tokens":   _dispatch_total_tokens,
    "thresh_dplb":    _dispatch_thresh_dplb,
    "thresh_dplb_v2": _dispatch_thresh_dplb_v2,
}


# ─────────────────────────────────────────────────────────────────────────────
# Simulation loop
# ─────────────────────────────────────────────────────────────────────────────

def run_simulation(
    strategy_name: str,
    total_steps:   int,
    seed:          int       = 42,
    measure_gpu:   bool      = True,
    beta:          float     = BETA,
    verbose:       bool      = True,
) -> pd.DataFrame:
    if verbose:
        print(f"\n=== {strategy_name}  β={beta}  steps={total_steps} ===")

    rng    = np.random.default_rng(seed)
    ranks  = [DPRank(i, allocate_workspace=measure_gpu) for i in range(NUM_DP)]
    state  = {"rr_idx": 0}
    req_id = 0
    records: list = []

    dispatch_fn = STRATEGIES[strategy_name]

    for step in range(total_steps + WARMUP_STEPS):
        # ── Arrivals ──────────────────────────────────────────────────────────
        n_arrive = int(rng.poisson(ARRIVALS_PER_STEP))
        for req in sample_requests(n_arrive, rng):
            req.req_id = req_id
            req_id    += 1
            if strategy_name in ("thresh_dplb", "thresh_dplb_v2"):
                target = dispatch_fn(req, ranks, state, beta=beta)
            else:
                target = dispatch_fn(req, ranks, state)
            ranks[target].add(req)

        # ── Attention latencies ───────────────────────────────────────────────
        if measure_gpu:
            lats = [r.run_attention() for r in ranks]
        else:
            lats = [analytical_latency(r) for r in ranks]

        lat_max  = max(lats)
        lat_mean = float(np.mean([l for l in lats if l > 0])) if any(l > 0 for l in lats) else 0.0
        imbalance = lat_max / (lat_mean + EPSILON) - 1.0

        # ── Record (after warmup) ─────────────────────────────────────────────
        if step >= WARMUP_STEPS:
            rec = {
                "step":      step - WARMUP_STEPS,
                "lat_max":   lat_max,
                "lat_mean":  lat_mean,
                "imbalance": imbalance,
            }
            for i in range(NUM_DP):
                rec[f"lat_{i}"]    = lats[i]
                rec[f"nreq_{i}"]   = ranks[i].B
                rec[f"tokens_{i}"] = ranks[i].total_tokens
            records.append(rec)

        # ── Advance each rank by one decode token ─────────────────────────────
        for r in ranks:
            r.step()

        if verbose and (step + 1) % 200 == 0:
            bs_str = " ".join(f"R{i}:{ranks[i].B:3d}" for i in range(NUM_DP))
            print(f"  step {step+1:4d}  {bs_str}  "
                  f"lat_max={lat_max:.3f}ms  IF={imbalance:.3f}")

    return pd.DataFrame(records)


# ─────────────────────────────────────────────────────────────────────────────
# Comparison helpers
# ─────────────────────────────────────────────────────────────────────────────

def _summary_row(name: str, df: pd.DataFrame) -> dict:
    return {
        "strategy":       name,
        "lat_max_mean":   round(df["lat_max"].mean(),   4),
        "lat_max_p50":    round(df["lat_max"].quantile(0.50), 4),
        "lat_max_p95":    round(df["lat_max"].quantile(0.95), 4),
        "imbal_mean":     round(df["imbalance"].mean(), 4),
        "imbal_p95":      round(df["imbalance"].quantile(0.95), 4),
        "nreq_cv_mean":   round(
            df[[f"nreq_{i}" for i in range(NUM_DP)]].std(axis=1).mean()
            / (df[[f"nreq_{i}" for i in range(NUM_DP)]].mean(axis=1).mean() + EPSILON),
            4,
        ),
    }


def _make_plots(results: Dict[str, pd.DataFrame], out_dir: Path,
                title_suffix: str = "") -> None:
    sns.set_theme(style="whitegrid")
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    palette   = plt.cm.tab10.colors
    window    = 50

    metrics = [
        ("lat_max",   "Max-rank attention latency (ms)",    axes[0]),
        ("imbalance", "Imbalance (L_max/L_mean − 1)",       axes[1]),
    ]

    for idx, (name, df) in enumerate(results.items()):
        c = palette[idx % len(palette)]
        for col, ylabel, ax in metrics:
            ax.plot(df["step"], df[col].rolling(window, min_periods=1).mean(),
                    label=name, color=c, linewidth=1.5)

    # Per-rank nreq for the first two strategies side-by-side
    for idx, (name, df) in enumerate(list(results.items())[:2]):
        ax = axes[2]
        linestyles = ["-", "--", "-.", ":"]
        for i in range(NUM_DP):
            ax.plot(df["step"],
                    df[f"nreq_{i}"].rolling(window, min_periods=1).mean(),
                    linestyle=linestyles[i], color=palette[idx], linewidth=1.2,
                    label=f"{name} R{i}")

    for col, ylabel, ax in metrics:
        ax.set(xlabel="Step", ylabel=ylabel)
        ax.legend(fontsize=8)
        ax.grid(True, linestyle="--", alpha=0.5)
        if title_suffix:
            ax.set_title(title_suffix, fontsize=9)

    axes[2].set(xlabel="Step", ylabel="#running-req (smoothed)")
    axes[2].legend(fontsize=7, ncol=2)
    axes[2].grid(True, linestyle="--", alpha=0.5)

    plt.tight_layout()
    fname = out_dir / f"comparison{'_' + title_suffix if title_suffix else ''}.png"
    fig.savefig(fname, dpi=180)
    plt.close(fig)
    print(f"Plot saved → {fname}")


def compare_strategies(
    strategy_names: List[str],
    steps:          int,
    measure_gpu:    bool,
    beta:           float,
    out_dir:        Path,
) -> pd.DataFrame:
    out_dir.mkdir(parents=True, exist_ok=True)
    results: Dict[str, pd.DataFrame] = {}

    for name in strategy_names:
        df = run_simulation(name, steps, measure_gpu=measure_gpu, beta=beta)
        df.to_csv(out_dir / f"{name}.csv", index=False)
        results[name] = df

    summary = pd.DataFrame([_summary_row(n, df) for n, df in results.items()])
    summary.to_csv(out_dir / "summary.csv", index=False)
    print("\n=== Summary ===")
    print(summary.to_string(index=False))

    _make_plots(results, out_dir)
    return summary


def compare_beta(
    strategy:   str,
    betas:      List[float],
    steps:      int,
    measure_gpu: bool,
    out_dir:    Path,
) -> pd.DataFrame:
    out_dir.mkdir(parents=True, exist_ok=True)
    results: Dict[str, pd.DataFrame] = {}

    for b in betas:
        name = f"{strategy}_β={b}"
        df   = run_simulation(strategy, steps, measure_gpu=measure_gpu, beta=b)
        df.to_csv(out_dir / f"{name}.csv", index=False)
        results[name] = df

    summary = pd.DataFrame([_summary_row(n, df) for n, df in results.items()])
    summary.to_csv(out_dir / "summary_beta.csv", index=False)
    print("\n=== Beta Sweep Summary ===")
    print(summary.to_string(index=False))

    _make_plots(results, out_dir, title_suffix=f"{strategy} beta sweep")
    return summary


# ─────────────────────────────────────────────────────────────────────────────
# Entry point
# ─────────────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        description="DP Attention Simulation for ThreshDPLB validation",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--strategy", default="all",
        help="Strategy or 'all': " + ", ".join(STRATEGIES),
    )
    parser.add_argument("--steps",        type=int,   default=DEFAULT_STEPS)
    parser.add_argument("--beta",         type=float, default=BETA,
                        help="β for thresh_dplb / thresh_dplb_v2")
    parser.add_argument("--no-gpu",       action="store_true",
                        help="Use analytical latency model (fast, no CUDA)")
    parser.add_argument("--compare-beta", action="store_true",
                        help="Sweep β ∈ {0, 0.1234, 1.0} for thresh_dplb")
    parser.add_argument("--out-dir",      default="dp_sim_results")
    args = parser.parse_args()

    measure_gpu = not args.no_gpu
    if measure_gpu and not torch.cuda.is_available():
        print("WARNING: no CUDA device – falling back to analytical model.")
        measure_gpu = False

    out_dir = Path(args.out_dir)

    if args.compare_beta:
        compare_beta(
            strategy    = "thresh_dplb",
            betas       = [0.0, 0.1234, 1.0],
            steps       = args.steps,
            measure_gpu = measure_gpu,
            out_dir     = out_dir / "beta_sweep",
        )
    elif args.strategy == "all":
        compare_strategies(
            strategy_names = list(STRATEGIES),
            steps          = args.steps,
            measure_gpu    = measure_gpu,
            beta           = args.beta,
            out_dir        = out_dir,
        )
    else:
        if args.strategy not in STRATEGIES:
            parser.error(f"Unknown strategy '{args.strategy}'. Choose from: {list(STRATEGIES)}")
        df = run_simulation(args.strategy, args.steps,
                            measure_gpu=measure_gpu, beta=args.beta)
        out_dir.mkdir(parents=True, exist_ok=True)
        df.to_csv(out_dir / f"{args.strategy}.csv", index=False)
        print(_summary_row(args.strategy, df))


if __name__ == "__main__":
    main()
