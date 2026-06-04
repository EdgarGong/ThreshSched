"""
Single-step DP attention latency probe.

Runs exactly ONE decode step with user-defined batch compositions for each
DP rank, measures per-rank attention latency, and compares scheduling-score
predictions against the actual measured bottleneck.

Goal: understand how request count (B), average seq_len, and seq_len variance
affect per-rank attention latency and DP imbalance.

Usage:
    python single_step_probe.py                      # all preset scenarios
    python single_step_probe.py --scenario snowball  # one preset
    python single_step_probe.py --no-gpu             # analytical model, no CUDA
    python single_step_probe.py --list               # list available scenarios
    python single_step_probe.py --custom             # interactive custom batch
"""

import argparse
import sys
import numpy as np
import torch
from dataclasses import dataclass, field
from typing import List, Optional

# ─── Model config: Qwen3-30B-A3B on A800 ────────────────────────────────────
PAGE_BLOCK_SIZE = 16
NUM_KV_HEADS    = 4
NUM_QO_HEADS    = 32
HEAD_DIM        = 128
DTYPE           = torch.bfloat16
NUM_DP          = 4

# ─── ThreshDPLB hyper-parameters ─────────────────────────────────────────────
TAU        = 52
ALPHA_PRE  = 1.4455e-6
ALPHA_POST = 1.4229e-6
BETA       = 0.1234
LAMBDA_VAL = 1.0
EPSILON    = 1e-9


# ─────────────────────────────────────────────────────────────────────────────
# Batch description
# ─────────────────────────────────────────────────────────────────────────────

@dataclass
class RankBatch:
    """Describes the batch state of one DP rank for a single decode step."""
    seq_lens: np.ndarray  # shape (B,), seq_len of each in-flight request

    @property
    def B(self) -> int:
        return len(self.seq_lens)

    @property
    def total_tokens(self) -> int:
        return int(self.seq_lens.sum())

    @property
    def max_seq_len(self) -> int:
        return int(self.seq_lens.max()) if self.B > 0 else 0

    @property
    def mean_seq_len(self) -> float:
        return float(self.seq_lens.mean()) if self.B > 0 else 0.0

    @property
    def IF(self) -> float:
        """Imbalance factor = max_seq_len / mean_seq_len - 1."""
        return max(self.max_seq_len / self.mean_seq_len - 1, 0.0) if self.mean_seq_len > 0 else 0.0

    def summary(self) -> str:
        if self.B == 0:
            return "empty"
        return (
            f"B={self.B:3d}  total={self.total_tokens:6d}  "
            f"mean={self.mean_seq_len:6.0f}  max={self.max_seq_len:6d}  "
            f"IF={self.IF:.3f}"
        )


@dataclass
class Scenario:
    name:        str
    description: str
    batches:     List[RankBatch]  # one per DP rank


# ─────────────────────────────────────────────────────────────────────────────
# Batch factory helpers
# ─────────────────────────────────────────────────────────────────────────────

def _lognormal(mean: float, sigma: float, n: int,
               lo: int, hi: int, rng: np.random.Generator) -> np.ndarray:
    return rng.lognormal(np.log(mean), sigma, n).astype(int).clip(lo, hi)


def uniform_batch(n: int, mean: int, sigma: float = 0.3,
                  rng: Optional[np.random.Generator] = None) -> RankBatch:
    """n requests with roughly uniform seq_lens around mean."""
    rng = rng or np.random.default_rng(0)
    return RankBatch(_lognormal(mean, sigma, n, 32, 32768, rng))


def bimodal_batch(n_short: int, n_long: int,
                  short_mean: int = 300, long_mean: int = 3000,
                  rng: Optional[np.random.Generator] = None) -> RankBatch:
    """Mix of short and long requests."""
    rng = rng or np.random.default_rng(0)
    shorts = _lognormal(short_mean, 0.5, n_short, 32, 2048, rng)
    longs  = _lognormal(long_mean,  0.5, n_long,  512, 32768, rng)
    return RankBatch(np.concatenate([shorts, longs]))


def fixed_batch(seq_lens: List[int]) -> RankBatch:
    """Exact seq_lens, no randomness."""
    return RankBatch(np.array(seq_lens, dtype=int))


# ─────────────────────────────────────────────────────────────────────────────
# Preset scenarios
# ─────────────────────────────────────────────────────────────────────────────

def _make_scenarios() -> dict:
    rng = np.random.default_rng(42)
    s   = {}

    # ── 1. Balanced baseline ──────────────────────────────────────────────────
    s["balanced"] = Scenario(
        name="balanced",
        description="All ranks have ~90 requests with similar seq_lens (~600 tok)",
        batches=[uniform_batch(90, 600, 0.5, rng) for _ in range(NUM_DP)],
    )

    # ── 2. few-and-long (few-long) ──────────────────────────────────────────────────
    # Rank 0 ended up with few but very long requests (the "snowball" state)
    # Ranks 1-3 have normal loads
    s["few_long"] = Scenario(
        name="few_long",
        description=(
            "Rank 0: 30 long reqs (~3000 tok each)\n"
            "Ranks 1-3: 90 short reqs (~300 tok each)\n"
            "total_tokens: R0≈90k >> R1-3≈27k — is R0 actually slower?"
        ),
        batches=[
            uniform_batch(30, 3000, 0.5, rng),  # R0: few long
            uniform_batch(90,  300, 0.5, rng),  # R1: many short
            uniform_batch(90,  300, 0.5, rng),  # R2: many short
            uniform_batch(90,  300, 0.5, rng),  # R3: many short
        ],
    )

    # ── 3. Equal total_tokens, different B ────────────────────────────────────
    # total_tokens equal across ranks: does latency still differ?
    s["equal_tokens"] = Scenario(
        name="equal_tokens",
        description=(
            "All ranks have ~54k total tokens, but different B and seq_len:\n"
            "R0: 90×600  R1: 18×3000  R2: 60×900  R3: 180×300\n"
            "Tests whether total_tokens is a faithful latency proxy"
        ),
        batches=[
            uniform_batch(90,  600, 0.3, rng),   # R0: 90 × 600 ≈ 54k
            uniform_batch(18, 3000, 0.3, rng),   # R1: 18 × 3000 ≈ 54k
            uniform_batch(60,  900, 0.3, rng),   # R2: 60 × 900 ≈ 54k
            uniform_batch(180, 300, 0.3, rng),   # R3: 180 × 300 ≈ 54k
        ],
    )

    # ── 4. High variance (high variance) ─────────────────────────────────────────────
    # Rank 0 has extreme bimodal distribution: a few very long + many very short
    # High IF but same total_tokens as others
    s["high_variance"] = Scenario(
        name="high_variance",
        description=(
            "Rank 0: bimodal — 10 very long (8000 tok) + 80 very short (100 tok)\n"
            "Ranks 1-3: 90 uniform (~960 tok)\n"
            "All ranks have similar total_tokens; IF is very high for R0"
        ),
        batches=[
            bimodal_batch(80, 10, short_mean=100, long_mean=8000, rng=rng),
            uniform_batch(90, 960, 0.3, rng),
            uniform_batch(90, 960, 0.3, rng),
            uniform_batch(90, 960, 0.3, rng),
        ],
    )

    # ── 5. Snowball state ─────────────────────────────────────────────────────
    # Simulates what thresh_dplb v1 creates: R0 received fewer but longer reqs
    # due to the IF underestimation bug, and now has a slightly lower B but
    # higher mean_seq_len.  Should scheduler send the next request to R0?
    s["snowball"] = Scenario(
        name="snowball",
        description=(
            "Simulates the few-and-long snowball: R0 got fewer but longer requests\n"
            "R0: 50 reqs × 2000 tok  (total=100k)\n"
            "R1: 90 reqs × 600 tok   (total=54k)\n"
            "R2: 90 reqs × 550 tok   (total=49.5k)\n"
            "R3: 90 reqs × 580 tok   (total=52.2k)\n"
            "total_tokens correctly identifies R0 as bottleneck;\n"
            "but IF(R0) may be low if mean_seq_len ≈ max_seq_len"
        ),
        batches=[
            uniform_batch(50, 2000, 0.3, rng),  # R0: snowball victim
            uniform_batch(90,  600, 0.4, rng),  # R1
            uniform_batch(90,  550, 0.4, rng),  # R2
            uniform_batch(90,  580, 0.4, rng),  # R3
        ],
    )

    # ── 6. IF stress test ─────────────────────────────────────────────────────
    # One rank has one outlier long request dragging max_seq_len up,
    # but mostly short requests → high IF, moderate total_tokens
    s["if_stress"] = Scenario(
        name="if_stress",
        description=(
            "Rank 0: 89 short (200 tok) + 1 outlier (20000 tok) → very high IF\n"
            "Ranks 1-3: 90 uniform (~600 tok)\n"
            "Tests: does the outlier make R0 the bottleneck despite similar total_tokens?"
        ),
        batches=[
            RankBatch(np.concatenate([
                np.full(89, 200),   # 89 short
                np.array([20000]),  # 1 outlier
            ])),
            uniform_batch(90, 600, 0.3, rng),
            uniform_batch(90, 600, 0.3, rng),
            uniform_batch(90, 600, 0.3, rng),
        ],
    )

    return s


SCENARIOS = _make_scenarios()


# ─────────────────────────────────────────────────────────────────────────────
# Attention kernel
# ─────────────────────────────────────────────────────────────────────────────

def run_attention_for_batch(batch: RankBatch, device: str = "cuda:0",
                             n_warmup: int = 3, n_repeat: int = 10) -> float:
    """
    Run FlashInfer batched decode attention for a given RankBatch.
    Returns mean latency in ms over n_repeat runs (after n_warmup warmup runs).
    Returns 0.0 for empty batches.
    """
    if batch.B == 0:
        return 0.0

    import flashinfer

    seq_lens        = torch.tensor(batch.seq_lens, dtype=torch.int32)
    seq_lens_blocks = torch.ceil(seq_lens.float() / PAGE_BLOCK_SIZE).int()
    kv_indptr       = torch.cat(
        [torch.zeros(1, dtype=torch.int32), torch.cumsum(seq_lens_blocks, 0)]
    ).to(device)
    last_page_len   = (seq_lens - (seq_lens_blocks - 1) * PAGE_BLOCK_SIZE).int().to(device)
    num_blocks      = int(kv_indptr[-1].item())

    q       = torch.rand(batch.B, NUM_QO_HEADS, HEAD_DIM, dtype=DTYPE, device=device)
    kv_data = torch.randn(
        num_blocks, 2, PAGE_BLOCK_SIZE, NUM_KV_HEADS, HEAD_DIM,
        dtype=DTYPE, device=device,
    )
    workspace = torch.empty(256 * 1024 * 1024, dtype=torch.uint8, device=device)

    wrapper = flashinfer.BatchDecodeWithPagedKVCacheWrapper(
        workspace, kv_layout="NHD", use_tensor_cores=True
    )
    wrapper.plan(
        kv_indptr,
        torch.arange(num_blocks, dtype=torch.int32, device=device),
        last_page_len,
        NUM_QO_HEADS, NUM_KV_HEADS, HEAD_DIM, PAGE_BLOCK_SIZE,
        data_type=DTYPE, q_data_type=DTYPE,
    )

    # Warmup
    for _ in range(n_warmup):
        wrapper.run(q, kv_data)
    torch.cuda.synchronize()

    # Timed runs
    start = torch.cuda.Event(enable_timing=True)
    end   = torch.cuda.Event(enable_timing=True)
    start.record()
    for _ in range(n_repeat):
        wrapper.run(q, kv_data)
    end.record()
    torch.cuda.synchronize()

    return start.elapsed_time(end) / n_repeat  # ms


def analytical_latency(batch: RankBatch) -> float:
    """Linear approximation: latency ∝ total_tokens."""
    return ALPHA_POST * batch.total_tokens * 1e6


# ─────────────────────────────────────────────────────────────────────────────
# Scheduling score predictions
# ─────────────────────────────────────────────────────────────────────────────

def _scores_total_tokens(batches: List[RankBatch]) -> List[float]:
    return [float(b.total_tokens) for b in batches]


def _scores_total_requests(batches: List[RankBatch]) -> List[float]:
    return [float(b.B) for b in batches]


def _scores_thresh_dplb(batches: List[RankBatch],
                         input_len: int = 300, beta: float = BETA) -> List[float]:
    """
    Compute thresh_dplb score for each rank given a hypothetical new request.
    Lower score = preferred routing target.
    Uses global threshold (max B across ranks).
    """
    max_b = max(b.B for b in batches)
    scores = []
    if max_b < TAU:
        for b in batches:
            scores.append(
                ALPHA_PRE * (b.total_tokens + input_len)
                + LAMBDA_VAL / (max(TAU - 1 - b.B, 0) + EPSILON)
            )
    else:
        # mini-max: compute current scores, then pick candidate that minimises max
        current = []
        for b in batches:
            mean = b.mean_seq_len if b.B > 0 else 1.0
            IF   = max(b.max_seq_len / mean - 1, 0.0)
            current.append(ALPHA_POST * b.total_tokens * (1.0 + beta * IF))

        max_current = max(current)
        scenario_maxes = []
        for i, b in enumerate(batches):
            new_tok  = b.total_tokens + input_len
            new_b    = b.B + 1
            new_mean = new_tok / new_b
            new_max  = max(b.max_seq_len, input_len)
            new_IF   = max(new_max / new_mean - 1, 0.0)
            new_s    = ALPHA_POST * new_tok * (1.0 + beta * new_IF)
            other_max = max((s for j, s in enumerate(current) if j != i), default=0.0)
            unchanged = other_max if current[i] == max_current else max_current
            scenario_maxes.append(max(new_s, unchanged))
        scores = scenario_maxes

    return scores


# ─────────────────────────────────────────────────────────────────────────────
# Run & display
# ─────────────────────────────────────────────────────────────────────────────

def run_scenario(scenario: Scenario, use_gpu: bool,
                 device: str = "cuda:0") -> List[float]:
    """Returns per-rank latencies (ms or analytical units)."""
    lats = []
    for i, batch in enumerate(scenario.batches):
        if use_gpu:
            lat = run_attention_for_batch(batch, device)
        else:
            lat = analytical_latency(batch)
        lats.append(lat)
    return lats


def print_scenario_results(scenario: Scenario, latencies: List[float],
                            use_gpu: bool) -> None:
    unit = "ms" if use_gpu else "au"  # au = analytical units

    print(f"\n{'='*70}")
    print(f"  Scenario: {scenario.name}")
    # print description with indentation
    for line in scenario.description.splitlines():
        print(f"    {line}")
    print(f"{'='*70}")

    # Batch composition + latency table
    print(f"\n  {'Rank':<6} {'B':>4}  {'total_tok':>9}  {'mean_sl':>7}  "
          f"{'max_sl':>7}  {'IF':>5}  {'latency':>10}")
    print(f"  {'-'*64}")
    for i, (b, lat) in enumerate(zip(scenario.batches, latencies)):
        lat_str = f"{lat:.4f} {unit}"
        print(f"  R{i:<5} {b.B:>4}  {b.total_tokens:>9}  {b.mean_seq_len:>7.0f}  "
              f"{b.max_seq_len:>7}  {b.IF:>5.2f}  {lat_str:>10}")

    # Imbalance
    valid_lats = [l for l in latencies if l > 0]
    lat_max  = max(latencies)
    lat_mean = sum(valid_lats) / len(valid_lats) if valid_lats else 0
    imbal    = lat_max / (lat_mean + EPSILON) - 1.0
    bot_rank = latencies.index(lat_max)

    print(f"\n  Bottleneck:  R{bot_rank}  "
          f"(lat_max={lat_max:.4f} {unit},  imbalance={imbal:.3f})")

    # Scheduling score predictions
    print(f"\n  --- Scheduling score predictions (lower = would be preferred target) ---")
    scores_tt  = _scores_total_tokens(scenario.batches)
    scores_tr  = _scores_total_requests(scenario.batches)
    scores_td  = _scores_thresh_dplb(scenario.batches)

    print(f"\n  {'Rank':<6} {'total_tokens':>13}  {'total_reqs':>11}  {'thresh_dplb':>12}")
    print(f"  {'-'*50}")
    for i in range(NUM_DP):
        tt_mark = " ←" if scores_tt.index(min(scores_tt)) == i else ""
        tr_mark = " ←" if scores_tr.index(min(scores_tr)) == i else ""
        td_mark = " ←" if scores_td.index(min(scores_td)) == i else ""
        print(f"  R{i:<5} {scores_tt[i]:>13.0f}  {scores_tr[i]:>11.0f}  "
              f"{scores_td[i]:>12.4f}{tt_mark or tr_mark or td_mark}")

    # Agreement check
    best_tt  = scores_tt.index(min(scores_tt))
    best_tr  = scores_tr.index(min(scores_tr))
    best_td  = scores_td.index(min(scores_td))
    print(f"\n  Preferred routing target:")
    print(f"    total_tokens  → R{best_tt}")
    print(f"    total_reqs    → R{best_tr}")
    print(f"    thresh_dplb   → R{best_td}")
    print(f"    actual bottleneck = R{bot_rank} "
          f"{'← all agree' if best_tt == bot_rank == best_td else '← DISAGREEMENT'}")
    print()


# ─────────────────────────────────────────────────────────────────────────────
# Entry point
# ─────────────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        description="Single-step DP attention latency probe",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--scenario", default="all",
        help="Scenario name or 'all'. Use --list to see options.",
    )
    parser.add_argument("--no-gpu",  action="store_true",
                        help="Use analytical latency model (no CUDA required)")
    parser.add_argument("--list",    action="store_true",
                        help="List available scenarios and exit")
    parser.add_argument("--warmup",  type=int, default=3,
                        help="GPU warmup runs per batch (GPU mode only)")
    parser.add_argument("--repeat",  type=int, default=10,
                        help="Timed runs per batch to average (GPU mode only)")
    args = parser.parse_args()

    if args.list:
        print("Available scenarios:")
        for name, sc in SCENARIOS.items():
            first_line = sc.description.splitlines()[0]
            print(f"  {name:<16} {first_line}")
        sys.exit(0)

    use_gpu = not args.no_gpu
    if use_gpu and not torch.cuda.is_available():
        print("WARNING: no CUDA device detected — falling back to analytical model.")
        use_gpu = False

    if args.scenario == "all":
        to_run = list(SCENARIOS.values())
    elif args.scenario in SCENARIOS:
        to_run = [SCENARIOS[args.scenario]]
    else:
        print(f"Unknown scenario '{args.scenario}'. Use --list to see options.")
        sys.exit(1)

    mode = "GPU kernel" if use_gpu else "analytical model"
    print(f"\nRunning {len(to_run)} scenario(s) using {mode}.")
    if use_gpu:
        print(f"(warmup={args.warmup}, repeat={args.repeat} per batch)")

    for sc in to_run:
        lats = run_scenario(sc, use_gpu=use_gpu)
        print_scenario_results(sc, lats, use_gpu=use_gpu)


if __name__ == "__main__":
    main()
