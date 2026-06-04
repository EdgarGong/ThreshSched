# dp_sim — Graham-bound cost-model calibration toolkit

This directory contains the complete script set for calibrating and validating the ThreshDPLB / Graham_LB load-score formulas.

Core formula (graham_linear):

```
T = α₁·L_sum + α₂·L_max + α₃·BS + c₀
```

where T is one decode-attention latency in milliseconds, L_sum is total batch tokens, L_max is the longest sequence length, and BS is batch size.

---

## Recommended workflow (calibrate with real sequence distributions)

### Prerequisite: obtain `attention_seq_lens.log`

You need sequence-length snapshot logs from a real inference experiment.
Add this when starting the server `--attention-seq-lens-log-interval 1` to enable logging:

```bash
zsh myscripts/fake_decode.sh shareGPT/graham_lb graham_lb \
    --attention-seq-lens-log-interval 1
```

The complete three-step experiment flow (start server -> send requests -> optional trace) is documented in
[`myscripts/README.md`](../../myscripts/README.md).

The log is written by default to `tmp/<YYYYMMDD>/<path>/attention_seq_lens.log`.

### Step 1:Measure real-batch latency on GPU

```bash
cd lab_thresh_model_eval/dp_sim

python3 measure_real_seqlens.py \
    --log /path/to/attention_seq_lens.log \
    --out-csv real_seqlens_measured/measured_data.csv
```

**What it does**: Parse `seq_lens` from each batch snapshot in the log and run the following GPU kernel for each snapshot:
`BatchDecodeWithPagedKVCacheWrapper` kernel, write measured latency T and features
(BS, L_sum, L_max, actual_IF,...) to CSV together.

**Common options**:

| Options       | default | Description                            |
| ---------------- | ------ | ---------------------------------------------------------- |
| `--max-bs 200` | 200  | Filter snapshots whose BS exceeds this value (large BS indicates burst backlog, not steady state) |
| `--dp 0`    | all  | Keep only snapshots from the specified DP rank                 |
| `--warmup 5`  | 5   | Number of warmup runs before each measurement                    |
| `--repeats 11` | 11   | Number of samples used for the median                     |
| `--dedup`   | off   | Skip duplicate snapshots with identical (BS, L_sum, L_max)         |

**Runtime**: about 10-15 minutes (232 snapshots, about 3-4 seconds each).

---

### Step 2:Fit coefficients + validation

```bash
python3 graham_calibrate.py \
    --train-csv real_seqlens_measured/measured_data.csv \
    --out-dir graham_calibrate_results_reallog
```

**What it does**:

1. Load `measured_data.csv`, random 80/20 split train/test
2. Fit the graham_linear and graham_plus models with OLS on the train set
3. Report in-sample MAPE and holdout MAPE using fixed coefficients to predict the test set
4. Save coefficients to `graham_calibrate_results_reallog/graham_params.csv` and print constants that can be pasted directly into the scheduler

**Common options**:

| Options                 | Description                    |
| ------------------------------------ | ------------------------------------------- |
| `--test-split 0.2`         | Internal test-set split ratio (default 0.2)      |
| `--min-bs 52`           | Filter low-load samples whose BS in the real log is below this value; <=0 means no filtering |
| `--seed 42`            | Random seed for the random split             |
| `--holdout-csv /path/to/other.csv` | Additional external holdout set (evaluation only, not used for training) |

**Typical output**:

```
graham_linear    in-sample 9.1%   holdout 9.9%   Δ +0.8%
graham_plus      in-sample 6.7%   holdout 8.5%   Δ +1.8%
```

Δ smaller means better generalization (basically no overfitting).

---

### Step 3:Update scheduler code

Paste the output parameters into:

```
python/sglang/srt/managers/data_parallel_controller.py
```

Find `self.graham_alpha1` and update those four lines.

---

## Other script descriptions

### `validate_graham_holdout.py` — cross-distribution generalization diagnostics

**Purpose**: Use synthetic calibration data as train and real log data as test to diagnose whether synthetic calibration coefficients fail on real distributions.

```bash
python3 validate_graham_holdout.py \
    --calibrate-dir calibrate_results \
    --test-csv wave_sim_results_seq_lens_log_actual/wave_sim_data.csv \
    --out-dir validate_holdout_results
```

For multiple candidate models (graham_linear, paper formula, wave_cost, etc.), report in-sample and holdout MAPE and output a residual-feature correlation table to diagnose which model generalizes best.

---

### `calibrate_model.py` — early two-stage synthetic calibration (replaced by measure_real_seqlens)

**Purpose**: Use artificial one-long-n-short sequences to sweep a (BS, L_sum, IF) grid on GPU and calibrate the paper parameters `alpha(BS)` and `beta`.

```bash
python3 calibrate_model.py     # full flow
python3 calibrate_model.py --exp 1 # run only Phase 1(sweep BS × L_sum, IF=0)
python3 calibrate_model.py --exp 2 # run only Phase 2(sweep BS × IF, fix L_sum)
```

**Limitation**: Training data is an artificial one-long-n-short distribution and generalizes poorly to real multimodal distributions (holdout gap about 7%). Prefer `measure_real_seqlens.py`.

---

### `validate_cost_model.py` — paper formula structure validation

**Purpose**:Validate whether the original paper formula `T = α_post × L_sum × (1 + β × IF)` structure holds, and fit beta.

```bash
python3 validate_cost_model.py
```

Three sub-experiments:fix IF sweep L_sum(validate linearity), fix L_sum sweep IF(Fit β), random sampling(compute MAPE).

---

### `fit_physical_model.py` — physical three-parameter model fitting

**Purpose**:Fit calibration data with `T = α₁·L_sum + α₂·waves(BS)·L_max + c₀`, where `waves(BS) = ⌈BS × N_kvhead / N_SM⌉`.

```bash
python3 fit_physical_model.py
python3 fit_physical_model.py --data-dir calibrate_results --out-dir fit_results
```

---

### `sim_flashinfer_waves.py` — CTA wave cost-model simulation comparison

**Purpose**: Compare multiple load features (paper formula, wave_cost, graham_occ, graham_linear, etc.) in simulation and analyze which feature has the lowest MAPE for different sequence distributions (one_long / random / real log).

```bash
# Compare with synthetic distributions
python3 sim_flashinfer_waves.py --source calibrate --cta-order request_outer

# Compare with real log distributions(Note:MAPE is in-sample here and does not indicate generalization)
python3 sim_flashinfer_waves.py --source seq-lens-log
```

> **Note**: The MAPE reported by this script is in-sample (the same data is used for both fitting and evaluation), which is not diagnostic for multi-feature models. Use `validate_graham_holdout.py` for proper holdout evaluation.

---

### `dp_sim.py` — multi-strategy DP scheduling simulation

**Purpose**: Simulate N DP ranks each running an attention kernel, and compare scheduling strategies (total_tokens, thresh_dplb, graham_lb) for step runtime and load-balance effect.

```bash
python3 dp_sim.py             # all strategies, 2000 steps
python3 dp_sim.py --strategy graham_lb  # run only graham_lb
python3 dp_sim.py --steps 500 --no-gpu  # run quickly with the parsed model, no GPU required
```

---

### `single_step_probe.py` — single-step latency probe

**Purpose**: Given the batch composition of each DP rank (manually specified seq_lens), run one decode step and print measured latency plus each model prediction for debugging and intuition validation.

```bash
python3 single_step_probe.py           # all preset scenarios
python3 single_step_probe.py --scenario snowball # specified scenario
python3 single_step_probe.py --list        # list available scenarios
```

---

### `validate_real_log.py` — validate paper formula from server.log

**Purpose**: Parse Decode batch snapshots from SGLang `server.log` (including `#token`, `max_seq_len`, etc.), compare with paper-formula predictions, and compute MAPE.

```bash
python3 validate_real_log.py --log /path/to/server.log
python3 validate_real_log.py --log /path/to/server.log --min-bs 52 --max-samples 200
```

---

### `analyze_seqlen_latency.py` — sequence-length and latency correlation analysis

**Purpose**:Analyze from seq_lens.log and trace profiles max_seq_len / IF / total_tokens which predicts per-rank attention latency better.

```bash
python3 analyze_seqlen_latency.py \
    --log /path/to/seq_lens.log \
    --trace-dir /path/to/profiles/ \
    --out analysis_results
```

---

## GPU configuration(Qwen3-30B-A3B on A800)

GPU parameters hard-coded in scripts:

| parameter        | Value    |
| ------------------- | -------- |
| `NUM_KV_HEADS`    | 4        |
| `NUM_QO_HEADS`    | 32       |
| `HEAD_DIM`        | 128      |
| `PAGE_BLOCK_SIZE` | 16       |
| `N_SM`            | 108      |
| `DTYPE`           | bfloat16 |

Update these constants when changing the model or GPU.
