# ThreshSched Experiment Workflow

This document describes the recommended workflow for ThreshSched and
Graham_LB experiments in this repository. The workflow has two phases:

1. Run offline calibration first to fit the Graham cost model parameters.
2. Update the scheduler constants, then run the real benchmark experiment.

The main Graham model used by the scheduler is:

```text
T = alpha1 * L_sum + alpha2 * L_max + alpha3 * BS + c0
```

where `T` is one decode-attention latency in milliseconds, `L_sum` is the
total batch tokens, `L_max` is the longest sequence length in the batch, and
`BS` is the batch size.

## Project and Environment

This project is based on SGLang **v0.5.8** and extends the SGLang
data-parallel load-balancing workflow for ThreshSched, Graham_LB profiling,
and Graham cost-model calibration.

The experiments described here assume the following environment:

| Component | Version / Requirement |
| --------- | --------------------- |
| SGLang    | v0.5.8                |
| Python    | 3.12.9                |
| CUDA      | 12.4                  |
| NIXL      | required              |

The server workflow assumes Qwen3-30B-A3B-Instruct, DP4 EP4 TP4, fake decode
mode, PyTorch profiler support, and NIXL for the Mooncake experiment path.

## Directory Map

The relevant experiment and analysis files are mainly in these locations:

| Path                                                                              | Purpose                                                                                                                       |
| --------------------------------------------------------------------------------- | ----------------------------------------------------------------------------------------------------------------------------- |
| [`myscripts/`](myscripts/)                                                         | Server launch scripts, benchmark scripts, profiler trigger scripts, trace parsing, plotting, and run configuration snapshots. |
| [`myscripts/mooncake_profile_workflow.md`](myscripts/mooncake_profile_workflow.md) | Mooncake-specific profiling SOP. The Graham_LB-relevant profiling steps are merged into this document.                        |
| [`lab_thresh_model_eval/dp_sim/`](lab_thresh_model_eval/dp_sim/)                   | Graham cost-model calibration, validation, and DP scheduling simulation tools.                                                |

Most experiment outputs are written under:

```text
tmp/<YYYYMMDD>/<experiment-path>/
```

The latest experiment directory is also recorded in:

```text
tmp/.latest_run_dir
```

Later scripts can reuse this path automatically.

## Workflow Overview

Use separate dataset splits for calibration and final benchmarking:

| Split           | Example name                 | Purpose                                                                                            |
| --------------- | ---------------------------- | -------------------------------------------------------------------------------------------------- |
| Profile split   | `<dataset>_profile.json`   | Run a short real inference workload to collect `attention_seq_lens.log` for offline calibration. |
| Benchmark split | `<dataset>_benchmark.json` | Run the final benchmark after scheduler constants are updated.                                     |

The workflow has two parts:

```text
Part 1: offline calibration
  1. Run the profile split and collect attention_seq_lens.log.
  2. Replay FlashInfer decode attention kernels on GPU.
  3. Fit Graham coefficients and update scheduler constants.

Part 2: benchmark experiment
  1. Restart the server with the updated scheduler constants.
  2. Optionally trigger PyTorch trace.
  3. Run the benchmark split and analyze the results.
```

## Phase 1: Offline Calibration

Offline calibration estimates the dataset-specific coefficients in:

```text
T = alpha1 * L_sum + alpha2 * L_max + alpha3 * BS + c0
```

The high-level idea is:

1. Run a real server and send the profile split workload.
2. Record per-DP-rank batch sequence-length snapshots.
3. Replay each recorded batch distribution through the FlashInfer
   `BatchDecodeWithPagedKVCacheWrapper` kernel.
4. Fit `{T, L_sum, L_max, BS}` to the Graham formula.
5. Paste the fitted constants back into the scheduler.

### Step 1: Collect Attention Sequence Logs

Start the fake decode server with `graham_lb` and enable sequence-length
logging:

```bash
zsh myscripts/fake_decode.sh shareGPT/graham_lb_profile graham_lb \
    --attention-seq-lens-log-interval 100
```

The server uses fake decode mode:

```text
--disaggregation-mode decode
--disaggregation-decode-enable-fake-auto
```

Wait until `server.log` contains:

```text
The server is fired up and ready to roll!
```

Then point the benchmark script at the profile split, for example
`<dataset>_profile.json`, and run it. In the current
[`myscripts/bench_sharegpt.sh`](myscripts/bench_sharegpt.sh), this means setting
the script's `--dataset-path` to the profile JSON before launching:

```bash
zsh myscripts/bench_sharegpt.sh
```

The sequence-length log is written by default to:

```text
tmp/<YYYYMMDD>/<experiment-path>/attention_seq_lens.log
```

Relevant server options:

| Parameter                               | Description                                                                                                                                                                      |
| --------------------------------------- | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `--attention-seq-lens-log-interval N` | Record each DP rank's batch `seq_lens` distribution every `N` steps. `0` disables logging. Use `100` for low-overhead profile runs, or `1` for dense calibration logs. |
| `--attention-seq-lens-log-file PATH`  | Specify the log path manually. By default, it is placed in the experiment output directory.                                                                                      |
| `--load-balance-method`               | Load-balancing strategy. It can also be passed as the second positional argument to `fake_decode.sh`.                                                                          |

### Step 2: Measure Real-Batch Latency on GPU

Use the recorded `attention_seq_lens.log` as input:

```bash
cd lab_thresh_model_eval/dp_sim

python3 measure_real_seqlens.py \
    --log /path/to/attention_seq_lens.log \
    --out-csv real_seqlens_measured/measured_data.csv
```

[`measure_real_seqlens.py`](lab_thresh_model_eval/dp_sim/measure_real_seqlens.py)
parses every batch snapshot, runs the FlashInfer
`BatchDecodeWithPagedKVCacheWrapper` kernel on GPU, and writes measured latency
`T` plus features such as `BS`, `L_sum`, `L_max`, and `actual_IF` to CSV.

Common options:

| Option           | Default | Description                                                                                                                  |
| ---------------- | ------- | ---------------------------------------------------------------------------------------------------------------------------- |
| `--max-bs 200` | `200` | Filter snapshots whose BS exceeds this value. Very large BS often indicates burst backlog rather than steady-state behavior. |
| `--dp 0`       | all     | Keep only snapshots from the specified DP rank.                                                                              |
| `--warmup 5`   | `5`   | Number of warmup runs before each measurement.                                                                               |
| `--repeats 11` | `11`  | Number of samples used for the median.                                                                                       |
| `--dedup`      | off     | Skip duplicate snapshots with identical `(BS, L_sum, L_max)`.                                                              |

Expected runtime is about 10-15 minutes for a few hundred snapshots.

### Step 3: Fit Coefficients and Validate

Fit the Graham models from measured kernel latency:

```bash
python3 graham_calibrate.py \
    --train-csv real_seqlens_measured/measured_data.csv \
    --out-dir graham_calibrate_results_reallog
```

[`graham_calibrate.py`](lab_thresh_model_eval/dp_sim/graham_calibrate.py) does
the following:

1. Loads `measured_data.csv`.
2. Randomly splits train/test, usually 80/20.
3. Fits `graham_linear` and `graham_plus` with OLS on the train set.
4. Reports in-sample MAPE and holdout MAPE.
5. Saves coefficients to `graham_calibrate_results_reallog/graham_params.csv`.
6. Prints constants that can be pasted directly into the scheduler.

Common options:

| Option                               | Description                                                                       |
| ------------------------------------ | --------------------------------------------------------------------------------- |
| `--test-split 0.2`                 | Internal test-set split ratio. Default is `0.2`.                                |
| `--min-bs 52`                      | Optional low-load filter.`<=0` means no filtering.                              |
| `--seed 42`                        | Random seed for the split.                                                        |
| `--holdout-csv /path/to/other.csv` | Additional external holdout set for evaluation only. It is not used for training. |

Typical output shape:

```text
graham_linear    in-sample 9.1%   holdout 9.9%   delta +0.8%
graham_plus      in-sample 6.7%   holdout 8.5%   delta +1.8%
```

A smaller holdout gap means better generalization and less overfitting.

### Step 4: Update Scheduler Constants

Paste the fitted parameters into:

```text
python/sglang/srt/managers/data_parallel_controller.py
```

Find the `self.graham_alpha1` parameter block and update the relevant
constants, including `alpha1`, `alpha2`, `alpha3`, and `c0`.

After this step, restart the server before running the final experiment.

## Phase 2: Benchmark Experiment

After offline calibration is complete and the scheduler constants are updated,
run the final benchmark on the benchmark split.

The standard experiment pipeline is:

```text
┌─────────────────┐     ┌────────────────────┐     ┌─────────────────┐
│ fake_decode.sh  │ --> │ pytorch_trace.sh    │ --> │ bench_*.sh      │
│ start server    │     │ optional profiling  │     │ send requests   │
└─────────────────┘     └────────────────────┘     └─────────────────┘
```

Recommended terminal layout:

1. Terminal 1: start the fake decode server.
2. Terminal 2: optionally trigger PyTorch profiling after the server is ready.
3. Terminal 3: run the benchmark workload.
4. After traces and plots are confirmed, stop the benchmark and server.

### Step 1: Start the Server

Basic examples:

```bash
# ThreshSched
zsh myscripts/fake_decode.sh shareGPT/thresh_dplb thresh_dplb

# Graham_LB
zsh myscripts/fake_decode.sh shareGPT/graham_lb graham_lb

# Graham_LB with DP lookahead window
zsh myscripts/fake_decode.sh shareGPT/graham_lb_lookahead graham_lb \
    --enable-dp-lookahead-window

# Optional: also collect sequence-length logs during the benchmark
zsh myscripts/fake_decode.sh shareGPT/graham_lb graham_lb \
    --attention-seq-lens-log-interval 100
```

Available load-balancing strategies include:

```text
total_tokens  thresh_dplb  graham_lb
round_robin   total_requests  adaptive  sbs
```

Important outputs:

| Path                                                        | Description                                                                    |
| ----------------------------------------------------------- | ------------------------------------------------------------------------------ |
| `tmp/<YYYYMMDD>/<experiment-path>/server.log`             | Full server log.                                                               |
| `tmp/<YYYYMMDD>/<experiment-path>/attention_seq_lens.log` | Sequence-length snapshots if `--attention-seq-lens-log-interval` is enabled. |
| `tmp/.latest_run_dir`                                     | Latest experiment path, reused by later scripts.                               |

Wait for the ready line before profiling or benchmarking:

```text
The server is fired up and ready to roll!
```

### Step 2: Trigger PyTorch Trace, Optional

After the server is ready, trigger profiling from another terminal:

```bash
zsh myscripts/pytorch_trace.sh
```

The script reuses the latest experiment directory from:

```text
tmp/.latest_run_dir
```

You can also explicitly specify the experiment path:

```bash
zsh myscripts/pytorch_trace.sh shareGPT/thresh_dplb
```

The script sends a request to the server's `/start_profile` endpoint and
collects GPU traces into the experiment output directory. Trigger profiling
before starting the benchmark so the trace covers request-serving behavior.

If [`myscripts/pytorch_trace.sh`](myscripts/pytorch_trace.sh) was recently
modified, confirm its actual profiling parameters before running. At the time
this workflow was written, the important request parameters were:

```json
{
  "start_step": 5000,
  "num_steps": 5000,
  "activities": ["GPU"],
  "merge_profiles": false
}
```

### Step 3: Send Benchmark Requests

Run the benchmark only after the server is ready. If profiling is enabled,
trigger profiling before starting the benchmark.

Common benchmark scripts:

```bash
# ShareGPT dataset, main workflow.
# First set --dataset-path in myscripts/bench_sharegpt.sh to the benchmark split.
zsh myscripts/bench_sharegpt.sh

# Other datasets
zsh myscripts/bench_ares.sh
zsh myscripts/bench_ares_output_lengths.sh
zsh myscripts/bench_long_skewed.sh
zsh myscripts/bench_glm.sh
zsh myscripts/bench_mooncake.sh
```

Each benchmark script automatically calls
[`myscripts/record_run_config.sh`](myscripts/record_run_config.sh). It saves
snapshots of the actually used scripts into the experiment output directory:

- [`myscripts/fake_decode.sh`](myscripts/fake_decode.sh)
- [`myscripts/pytorch_trace.sh`](myscripts/pytorch_trace.sh)
- the benchmark script that was actually run

Output example:

```text
tmp/<YYYYMMDD>/<experiment-path>/run_config_<timestamp>.md
```

This makes it easier to confirm the exact run configuration and dataset later.

Dataset notes:

| Dataset      | Typical shape                                     |
| ------------ | ------------------------------------------------- |
| `glm`      | Many long sequences, short input and long output. |
| `mooncake` | Many long sequences, long input and short output. |
| `shareGPT` | Sequence lengths are usually less extreme.        |

## Mooncake Profiling Workflow

Mooncake experiments follow the same server -> profiler -> benchmark flow, but
usually use a timestamped run name to avoid overwriting old results.

### Start One Graham_LB Mooncake Experiment

```bash
RUN_NAME=mooncake/graham_lb_alltraces_$(date +%Y%m%d_%H%M%S)

PATH=/Your_Work_Path/miniconda3/envs/sgl/bin:$PATH \
zsh myscripts/fake_decode.sh "$RUN_NAME" graham_lb
```

[`myscripts/fake_decode.sh`](myscripts/fake_decode.sh) writes the current
experiment directory to:

```text
tmp/.latest_run_dir
```

Wait for `server.log` to show the ready message before continuing.

### Start Profiling and Mooncake Benchmark

After the server is ready, trigger profiling:

```bash
PATH=/Your_Work_Path/miniconda3/envs/sgl/bin:$PATH \
zsh myscripts/pytorch_trace.sh
```

Then start the Mooncake benchmark:

```bash
PATH=/Your_Work_Path/miniconda3/envs/sgl/bin:$PATH \
HOST=127.0.0.1 \
zsh myscripts/bench_mooncake.sh
```

At the time this workflow was written,
[`myscripts/bench_mooncake.sh`](myscripts/bench_mooncake.sh) used:

```bash
TRACE_FILE="${1:-conversation_trace_x10_half.jsonl}"
--request-rate 18
```

If the script has changed, check the current value before running the
experiment. The benchmark does not need to finish all requests naturally. For
profiling experiments, stop after traces are fully exported and the plot or
summary has been generated successfully.

## Trace Completion Checks

Do not start parsing as soon as 4 `.trace.json.gz` filenames appear. The gzip
files may still be writing.

Set `DIR` to the experiment directory:

```bash
DIR=/Your_Work_Path/tmp/20260515/mooncake/your_graham_lb_run_dir
LOG="$DIR/server.log"
```

Check profiling status:

```bash
rg "DP[0-3].*Stop profiling|DP[0-3].*Profiling done" "$LOG"
```

List trace files:

```bash
find "$DIR" -maxdepth 1 -type f -name '*.trace.json.gz' -printf '%f\n' | sort
```

Most importantly, verify that all gzip files are complete:

```bash
for f in "$DIR"/*.trace.json.gz; do
  gzip -t "$f" && echo OK "$(basename "$f")"
done
```

Only proceed to parsing and plotting after all 4 DP-rank traces pass `gzip -t`.

If parsing starts too early, a common error is:

```text
EOFError: Compressed file ended before the end-of-stream marker was reached
```

## Trace Parsing and DP Imbalance Plots

Use [`myscripts/parse_pytorch_trace.py`](myscripts/parse_pytorch_trace.py) to
parse traces collected by [`myscripts/pytorch_trace.sh`](myscripts/pytorch_trace.sh):

```bash
python3 myscripts/parse_pytorch_trace.py \
    --trace-dir tmp/20260512/shareGPT/thresh_dplb \
    --prefix thresh_dplb \
    --gap-threshold-ms 500
```

The parser summarizes attention-kernel runtime distributions for each DP rank,
especially `BatchPrefillWithPagedKVCacheKernel` latency statistics.

Use [`myscripts/plot_batchprefill_dp_imbalance.py`](myscripts/plot_batchprefill_dp_imbalance.py)
to generate the standard DP imbalance plot:

```bash
python3 myscripts/plot_batchprefill_dp_imbalance.py \
  --trace-dir "$DIR"
```

Expected outputs:

```text
$DIR/batchprefill_dp_imbalance_curve.png
$DIR/batchprefill_dp_imbalance_summary.txt
```

## Stop Benchmark and Server

Stop the benchmark and server only after the required plot and summary were
generated successfully.

Recommended order:

1. Stop the benchmark with Ctrl-C.
2. Stop the server with Ctrl-C.
3. Confirm no experiment-related processes remain.

Process check:

```bash
ps -eo pid,ppid,stat,cmd | \
  rg 'sglang\.launch_server|bench_serving_dplb|fake_decode|bench_mooncake' || true
```

If the benchmark remains briefly after Ctrl-C, run one cleanup command:

```bash
pkill -INT -f 'python3 -m sglang.bench_serving_dplb' || true
```

## Simulation and Validation Tools

The [`lab_thresh_model_eval/dp_sim/`](lab_thresh_model_eval/dp_sim/) directory
also contains additional Graham cost-model diagnostics and simulation scripts.

| Script                                                                                 | Purpose                                                                                                                                                                       |
| -------------------------------------------------------------------------------------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| [`validate_graham_holdout.py`](lab_thresh_model_eval/dp_sim/validate_graham_holdout.py) | Cross-distribution generalization diagnostics. Use synthetic calibration data as train and real log data as test.                                                             |
| [`calibrate_model.py`](lab_thresh_model_eval/dp_sim/calibrate_model.py)                 | Early two-stage synthetic calibration with artificial one-long-n-short sequences. This is replaced by the real-log `measure_real_seqlens.py` workflow for main calibration. |
| [`validate_cost_model.py`](lab_thresh_model_eval/dp_sim/validate_cost_model.py)         | Validate the original paper formula structure `T = alpha_post * L_sum * (1 + beta * IF)`.                                                                                   |
| [`fit_physical_model.py`](lab_thresh_model_eval/dp_sim/fit_physical_model.py)           | Fit a physical three-parameter model using `waves(BS)` and `L_max`.                                                                                                       |
| [`sim_flashinfer_waves.py`](lab_thresh_model_eval/dp_sim/sim_flashinfer_waves.py)       | Compare multiple load features in simulation, such as paper formula, wave cost,`graham_occ`, and `graham_linear`.                                                         |
| [`dp_sim.py`](lab_thresh_model_eval/dp_sim/dp_sim.py)                                   | Simulate multi-DP-rank scheduling with `graham_lb`.                                                                                                                         |
| [`single_step_probe.py`](lab_thresh_model_eval/dp_sim/single_step_probe.py)             | Run one decode step for manually specified per-rank `seq_lens` scenarios and compare measured latency with model predictions.                                               |
| [`validate_real_log.py`](lab_thresh_model_eval/dp_sim/validate_real_log.py)             | Parse decode batch snapshots from `server.log`, compare with paper-formula predictions, and compute MAPE.                                                                   |
| [`analyze_seqlen_latency.py`](lab_thresh_model_eval/dp_sim/analyze_seqlen_latency.py)   | Analyze which sequence-length features best predict per-rank attention latency from `seq_lens.log` and trace profiles.                                                      |

Example simulation commands:

```bash
cd lab_thresh_model_eval/dp_sim

# Run only Graham_LB
python3 dp_sim.py --strategy graham_lb

# Fast no-GPU simulation
python3 dp_sim.py --strategy graham_lb --steps 500 --no-gpu
```

## Other Plotting and Utility Scripts

Additional utility scripts under [`myscripts/`](myscripts/) include:

| Script                                                                            | Purpose                                                                                                                          |
| --------------------------------------------------------------------------------- | -------------------------------------------------------------------------------------------------------------------------------- |
| [`plot_batchprefill_dp_imbalance.py`](myscripts/plot_batchprefill_dp_imbalance.py) | Draw per-rank attention latency comparison charts from traces.                                                                   |
| [`plot_prefill_imbalance.py`](myscripts/plot_prefill_imbalance.py)                 | Analyze prefill-stage imbalance.                                                                                                 |
| [`plot_sharegpt_lengths.py`](myscripts/plot_sharegpt_lengths.py)                   | Plot ShareGPT sequence-length distribution histograms.                                                                           |
| [`record_run_config.sh`](myscripts/record_run_config.sh)                           | Save snapshots of the launch, profiling, and benchmark scripts used in a run. Usually called automatically by benchmark scripts. |

## GPU and Model Constants

The calibration scripts are written for Qwen3-30B-A3B on A800. Some constants
are hard-coded:

| Parameter           | Value        |
| ------------------- | ------------ |
| `NUM_KV_HEADS`    | `4`        |
| `NUM_QO_HEADS`    | `32`       |
| `HEAD_DIM`        | `128`      |
| `PAGE_BLOCK_SIZE` | `16`       |
| `N_SM`            | `108`      |
| `DTYPE`           | `bfloat16` |

Update these constants if changing the model or GPU.

## Typical Full Workflow

```bash
# Phase 1: offline calibration on profile split
zsh myscripts/fake_decode.sh shareGPT/graham_lb_profile graham_lb \
    --attention-seq-lens-log-interval 100

# After the server is ready, send profile requests.
# Set --dataset-path in myscripts/bench_sharegpt.sh to sharegpt_profile.json first.
zsh myscripts/bench_sharegpt.sh

# Stop the profile run after enough seq_lens snapshots are collected.
cd lab_thresh_model_eval/dp_sim
python3 measure_real_seqlens.py \
    --log ../../tmp/$(date +%Y%m%d)/shareGPT/graham_lb_profile/attention_seq_lens.log \
    --out-csv real_seqlens_measured/measured_data.csv
python3 graham_calibrate.py \
    --train-csv real_seqlens_measured/measured_data.csv \
    --out-dir graham_calibrate_results_reallog

# Paste the fitted constants into:
# python/sglang/srt/managers/data_parallel_controller.py

# Phase 2: final benchmark on benchmark split
cd ../../
zsh myscripts/fake_decode.sh shareGPT/thresh_dplb thresh_dplb

# After the server is ready, optionally start trace.
zsh myscripts/pytorch_trace.sh

# Send benchmark requests.
# Set --dataset-path in myscripts/bench_sharegpt.sh to sharegpt_benchmark.json first.
zsh myscripts/bench_sharegpt.sh

# Verify trace gzip integrity before parsing.
DIR=tmp/$(date +%Y%m%d)/shareGPT/thresh_dplb
for f in "$DIR"/*.trace.json.gz; do
  gzip -t "$f" && echo OK "$(basename "$f")"
done

# Generate DP imbalance plot.
python3 myscripts/plot_batchprefill_dp_imbalance.py \
    --trace-dir "$DIR"
```

## Common Issues and Notes

- Offline calibration should run before the final benchmark if the benchmark is
  meant to use dataset-specific Graham coefficients.
- Use a profile split for calibration and a separate benchmark split for final
  numbers.
- `Stop profiling...` is not a completion condition. Trace export can continue
  after that log line.
- Seeing 4 `.trace.json.gz` filenames is not enough. Always run `gzip -t` on
  every trace file before parsing.
- If parsing starts too early, `EOFError: Compressed file ended before the end-of-stream marker was reached` usually means a trace file was incomplete.
- Use a new timestamped directory for each Mooncake experiment to avoid
  overwriting previous results.
- [`myscripts/pytorch_trace.sh`](myscripts/pytorch_trace.sh) without arguments
  uses the path recorded in `tmp/.latest_run_dir`. Confirm that this points to
  the current experiment directory before profiling.
- For low-overhead Graham cost-model calibration, use
  `--attention-seq-lens-log-interval 100`; for dense logs, use `1`.
- The benchmark does not always need to run all requests. For profiling
  experiments, stop after traces are fully exported and the plot or summary is
  generated successfully.
