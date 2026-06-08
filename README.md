# Graham_LB Experiment Workflow

This document describes the end-to-end workflow used in this repository for Graham_LB experiments: starting a fake decode server, running benchmark workloads, collecting PyTorch profiler traces, generating DP imbalance plots, and calibrating the Graham cost model from real sequence-length snapshots.

## Project and environment

This project is based on SGLang **v0.5.8** and extends the SGLang data-parallel load-balancing workflow for Graham_LB experiments, profiling, and cost-model calibration.

The experiments described here assume the following environment:

| Component | Version / Requirement |
| --- | --- |
| SGLang | v0.5.8 |
| Python | 3.12.9 |
| CUDA | 12.4 |
| NIXL | required |

The workflow assumes a fake decode server setup with DP/EP/TP parallelism, PyTorch profiler support, and NIXL available for the Mooncake-related experiment path.

## Directory map

The relevant experiment and analysis files are mainly in two locations:

| Path | Purpose |
| --- | --- |
| [`myscripts/`](myscripts/) | Server launch scripts, benchmark scripts, profiler trigger scripts, trace parsing, plotting, and run configuration snapshots. |
| [`myscripts/mooncake_profile_workflow.md`](myscripts/mooncake_profile_workflow.md) | Mooncake-specific profiling SOP. The Graham_LB-relevant profiling steps are merged into this document. |
| [`lab_thresh_model_eval/dp_sim/`](lab_thresh_model_eval/dp_sim/) | Graham cost-model calibration, validation, and DP scheduling simulation tools. |

Most experiment outputs are written under:

```text
tmp/<YYYYMMDD>/<experiment-path>/
```

The latest experiment directory is also recorded in:

```text
tmp/.latest_run_dir
```

Later scripts can reuse this path automatically.

## End-to-end workflow overview

The standard experiment pipeline is:

```text
┌─────────────────┐     ┌────────────────────┐     ┌─────────────────┐
│ fake_decode.sh  │ --> │ pytorch_trace.sh    │ --> │ bench_*.sh      │
│ start server    │     │ optional profiling  │     │ send requests   │
└─────────────────┘     └────────────────────┘     └─────────────────┘
        │
        └── attention_seq_lens.log can be enabled for Graham cost-model calibration
```

Recommended terminal layout:

1. Terminal 1: start the fake decode server with `graham_lb`.
2. Terminal 2: optionally trigger PyTorch profiling after the server is ready.
3. Terminal 3: run the benchmark workload.
4. After traces and plots are confirmed, stop the benchmark and server.
5. Use `attention_seq_lens.log` for Graham cost-model calibration if needed.

## Step 1: Start the fake decode server

Use [`myscripts/fake_decode.sh`](myscripts/fake_decode.sh) to start the server.

Basic examples:

```bash
# Graham_LB
zsh myscripts/fake_decode.sh shareGPT/graham_lb graham_lb

# Graham_LB with DP lookahead window
zsh myscripts/fake_decode.sh shareGPT/graham_lb_lookahead graham_lb \
    --enable-dp-lookahead-window
```

The server uses Qwen3-30B-A3B-Instruct, DP4 EP4 TP4, fake decode mode:

```text
--disaggregation-mode decode
--disaggregation-decode-enable-fake-auto
```

### Enable real sequence-length logging

For Graham cost-model calibration, start the server with `--attention-seq-lens-log-interval 1`:

```bash
zsh myscripts/fake_decode.sh shareGPT/graham_lb graham_lb \
    --attention-seq-lens-log-interval 1
```

This records per-DP-rank batch sequence-length snapshots to:

```text
tmp/<YYYYMMDD>/<experiment-path>/attention_seq_lens.log
```

The resulting log is the main input for the calibration workflow under [`lab_thresh_model_eval/dp_sim/`](lab_thresh_model_eval/dp_sim/).

Relevant options:

| Parameter | Description |
| --- | --- |
| `--attention-seq-lens-log-interval N` | Record batch `seq_lens` distributions for each DP rank every `N` steps. Use `1` for calibration logs. `0` disables logging. |
| `--attention-seq-lens-log-file PATH` | Specify the log path manually. By default, it is placed in the experiment output directory. |
| `--load-balance-method` | Load-balancing strategy. Use `graham_lb` for this workflow. |

### Server readiness condition

Wait until `server.log` contains:

```text
The server is fired up and ready to roll!
```

Only after this line appears should you trigger profiling or start the benchmark.

## Step 2: Trigger PyTorch profiling, optional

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
zsh myscripts/pytorch_trace.sh shareGPT/graham_lb
```

The script sends a request to the server's `/start_profile` endpoint and collects GPU traces into the experiment output directory.

If [`myscripts/pytorch_trace.sh`](myscripts/pytorch_trace.sh) was recently modified, confirm its actual profiling parameters before running. At the time of the Mooncake workflow note, the important request parameters were:

```json
{
  "start_step": 5000,
  "num_steps": 5000,
  "activities": ["GPU"],
  "merge_profiles": false
}
```

## Step 3: Run a benchmark workload

Run the benchmark only after the server is ready. If profiling is enabled, trigger profiling before starting the benchmark so the trace covers the GPU behavior during request serving.

Common benchmark scripts:

```bash
# ShareGPT dataset, main workflow
zsh myscripts/bench_sharegpt.sh

# Other datasets
zsh myscripts/bench_ares.sh
zsh myscripts/bench_ares_output_lengths.sh
zsh myscripts/bench_long_skewed.sh
zsh myscripts/bench_glm.sh
```

Each benchmark script automatically calls [`myscripts/record_run_config.sh`](myscripts/record_run_config.sh). It saves snapshots of the actually used scripts into the experiment output directory:

- [`myscripts/fake_decode.sh`](myscripts/fake_decode.sh)
- [`myscripts/pytorch_trace.sh`](myscripts/pytorch_trace.sh)
- the benchmark script that was actually run

Output example:

```text
tmp/<YYYYMMDD>/<experiment-path>/run_config_<timestamp>.md
```

This makes it easier to confirm the exact run configuration and dataset later.

## Mooncake profiling workflow

Mooncake experiments follow the same basic server -> profiler -> benchmark flow, but usually use a timestamped run name to avoid overwriting old results.

### Start one Graham_LB Mooncake experiment

```bash
RUN_NAME=mooncake/graham_lb_alltraces_$(date +%Y%m%d_%H%M%S)

PATH=/Your_Work_Path/miniconda3/envs/sgl/bin:$PATH \
zsh myscripts/fake_decode.sh "$RUN_NAME" graham_lb
```

[`myscripts/fake_decode.sh`](myscripts/fake_decode.sh) writes the current experiment directory to:

```text
tmp/.latest_run_dir
```

Wait for `server.log` to show the ready message before continuing.

### Start profiling and Mooncake benchmark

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

At the time the Mooncake workflow note was written, [`myscripts/bench_mooncake.sh`](myscripts/bench_mooncake.sh) used:

```bash
TRACE_FILE="${1:-conversation_trace_max_30000_x10.jsonl}"
--request-rate 65
```

If the script has changed, check the current value before running the experiment.

The benchmark does not need to finish all requests naturally. After traces are fully exported and the plot/summary are generated successfully, stop the benchmark and server.

## Trace completion checks

Do not start parsing as soon as 4 `.trace.json.gz` filenames appear. The gzip files may still be writing.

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

## Trace parsing and DP imbalance plots

### Parse PyTorch traces

Use [`myscripts/parse_pytorch_trace.py`](myscripts/parse_pytorch_trace.py) to parse traces collected by [`myscripts/pytorch_trace.sh`](myscripts/pytorch_trace.sh):

```bash
python3 myscripts/parse_pytorch_trace.py \
    --trace-dir tmp/20260512/shareGPT/graham_lb \
    --prefix graham_lb \
    --gap-threshold-ms 500
```

The parser summarizes attention-kernel runtime distributions for each DP rank, especially `BatchPrefillWithPagedKVCacheKernel` latency statistics.

### Generate the standard DP imbalance plot

Use [`myscripts/plot_batchprefill_dp_imbalance.py`](myscripts/plot_batchprefill_dp_imbalance.py):

```bash
python3 myscripts/plot_batchprefill_dp_imbalance.py \
  --trace-dir "$DIR"
```

Expected outputs:

```text
$DIR/batchprefill_dp_imbalance_curve.png
$DIR/batchprefill_dp_imbalance_summary.txt
```

## Stop benchmark and server

Stop the benchmark and server only after the required plot and summary were generated successfully.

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

## Graham cost-model calibration from real sequence distributions

The calibration toolkit lives in [`lab_thresh_model_eval/dp_sim/`](lab_thresh_model_eval/dp_sim/). It calibrates and validates the Graham_LB load-score formula.

The recommended model is `graham_linear`:

```text
T = α₁·L_sum + α₂·L_max + α₃·BS + c₀
```

Where:

| Symbol | Meaning |
| --- | --- |
| `T` | One decode-attention latency in milliseconds. |
| `L_sum` | Total batch tokens. |
| `L_max` | Longest sequence length in the batch. |
| `BS` | Batch size. |

### Prerequisite: collect `attention_seq_lens.log`

Start the server with:

```bash
zsh myscripts/fake_decode.sh shareGPT/graham_lb graham_lb \
    --attention-seq-lens-log-interval 1
```

The log is written by default to:

```text
tmp/<YYYYMMDD>/<experiment-path>/attention_seq_lens.log
```

### Step 1: Measure real-batch latency on GPU

```bash
cd lab_thresh_model_eval/dp_sim

python3 measure_real_seqlens.py \
    --log /path/to/attention_seq_lens.log \
    --out-csv real_seqlens_measured/measured_data.csv
```

[`measure_real_seqlens.py`](lab_thresh_model_eval/dp_sim/measure_real_seqlens.py) parses `seq_lens` from each batch snapshot in the log, runs the `BatchDecodeWithPagedKVCacheWrapper` kernel on GPU, and writes measured latency `T` plus features such as `BS`, `L_sum`, `L_max`, and `actual_IF` to CSV.

Common options:

| Option | Default | Description |
| --- | --- | --- |
| `--max-bs 200` | `200` | Filter snapshots whose BS exceeds this value. Large BS may indicate burst backlog rather than steady state. |
| `--dp 0` | all | Keep only snapshots from the specified DP rank. |
| `--warmup 5` | `5` | Number of warmup runs before each measurement. |
| `--repeats 11` | `11` | Number of samples used for the median. |
| `--dedup` | off | Skip duplicate snapshots with identical `(BS, L_sum, L_max)`. |

Expected runtime is about 10-15 minutes for a few hundred snapshots.

### Step 2: Fit coefficients and validate

```bash
python3 graham_calibrate.py \
    --train-csv real_seqlens_measured/measured_data.csv \
    --out-dir graham_calibrate_results_reallog \
    --min-bs 52
```

[`graham_calibrate.py`](lab_thresh_model_eval/dp_sim/graham_calibrate.py) does the following:

1. Loads `measured_data.csv`.
2. Randomly splits train/test, usually 80/20.
3. Fits `graham_linear` and `graham_plus` with OLS on the train set.
4. Reports in-sample MAPE and holdout MAPE.
5. Saves coefficients to `graham_calibrate_results_reallog/graham_params.csv`.
6. Prints constants that can be pasted directly into the scheduler.

Common options:

| Option | Description |
| --- | --- |
| `--test-split 0.2` | Internal test-set split ratio. Default is `0.2`. |
| `--min-bs 52` | Filter low-load samples whose BS in the real log is below this value. `<=0` means no filtering. |
| `--seed 42` | Random seed for the split. |
| `--holdout-csv /path/to/other.csv` | Additional external holdout set for evaluation only. It is not used for training. |

Typical output shape:

```text
graham_linear    in-sample 9.1%   holdout 9.9%   Δ +0.8%
graham_plus      in-sample 6.7%   holdout 8.5%   Δ +1.8%
```

A smaller holdout gap means better generalization.

### Step 3: Update scheduler parameters

Paste the fitted parameters into:

```text
python/sglang/srt/managers/data_parallel_controller.py
```

Find the `self.graham_alpha1` parameter block and update the relevant constants.

## Simulation and validation tools

The [`lab_thresh_model_eval/dp_sim/`](lab_thresh_model_eval/dp_sim/) directory also contains additional Graham cost-model diagnostics and simulation scripts.

| Script | Purpose |
| --- | --- |
| [`validate_graham_holdout.py`](lab_thresh_model_eval/dp_sim/validate_graham_holdout.py) | Cross-distribution generalization diagnostics. Use synthetic calibration data as train and real log data as test. |
| [`calibrate_model.py`](lab_thresh_model_eval/dp_sim/calibrate_model.py) | Early two-stage synthetic calibration with artificial one-long-n-short sequences. This is replaced by the real-log `measure_real_seqlens.py` workflow for main calibration. |
| [`validate_cost_model.py`](lab_thresh_model_eval/dp_sim/validate_cost_model.py) | Validate the original paper formula structure `T = α_post × L_sum × (1 + β × IF)`. |
| [`fit_physical_model.py`](lab_thresh_model_eval/dp_sim/fit_physical_model.py) | Fit a physical three-parameter model using `waves(BS)` and `L_max`. |
| [`sim_flashinfer_waves.py`](lab_thresh_model_eval/dp_sim/sim_flashinfer_waves.py) | Compare multiple load features in simulation, such as paper formula, wave cost, `graham_occ`, and `graham_linear`. |
| [`dp_sim.py`](lab_thresh_model_eval/dp_sim/dp_sim.py) | Simulate multi-DP-rank scheduling with `graham_lb`. |
| [`single_step_probe.py`](lab_thresh_model_eval/dp_sim/single_step_probe.py) | Run one decode step for manually specified per-rank `seq_lens` scenarios and compare measured latency with model predictions. |
| [`validate_real_log.py`](lab_thresh_model_eval/dp_sim/validate_real_log.py) | Parse decode batch snapshots from `server.log`, compare with paper-formula predictions, and compute MAPE. |
| [`analyze_seqlen_latency.py`](lab_thresh_model_eval/dp_sim/analyze_seqlen_latency.py) | Analyze which sequence-length features best predict per-rank attention latency from `seq_lens.log` and trace profiles. |

Example simulation commands:

```bash
cd lab_thresh_model_eval/dp_sim

# Run only Graham_LB
python3 dp_sim.py --strategy graham_lb

# Fast no-GPU simulation
python3 dp_sim.py --strategy graham_lb --steps 500 --no-gpu
```

## Other plotting and utility scripts

Additional utility scripts under [`myscripts/`](myscripts/) include:

| Script | Purpose |
| --- | --- |
| [`plot_batchprefill_dp_imbalance.py`](myscripts/plot_batchprefill_dp_imbalance.py) | Draw per-rank attention latency comparison charts from traces. |
| [`plot_prefill_imbalance.py`](myscripts/plot_prefill_imbalance.py) | Analyze prefill-stage imbalance. |
| [`plot_sharegpt_lengths.py`](myscripts/plot_sharegpt_lengths.py) | Plot ShareGPT sequence-length distribution histograms. |
| [`record_run_config.sh`](myscripts/record_run_config.sh) | Save snapshots of the launch, profiling, and benchmark scripts used in a run. Usually called automatically by benchmark scripts. |

## GPU and model constants used by calibration scripts

The calibration scripts are written for Qwen3-30B-A3B on A800. Some constants are hard-coded:

| Parameter | Value |
| --- | --- |
| `NUM_KV_HEADS` | `4` |
| `NUM_QO_HEADS` | `32` |
| `HEAD_DIM` | `128` |
| `PAGE_BLOCK_SIZE` | `16` |
| `N_SM` | `108` |
| `DTYPE` | `bfloat16` |

Update these constants if changing the model or GPU.

## Typical full workflow

```bash
# Terminal 1: start Graham_LB server and collect dense sequence-length logs
zsh myscripts/fake_decode.sh shareGPT/graham_lb graham_lb \
    --attention-seq-lens-log-interval 1

# Terminal 2: after the server is ready, optionally trigger profiling
zsh myscripts/pytorch_trace.sh

# Terminal 3: send requests
zsh myscripts/bench_sharegpt.sh

# After profiling traces are complete, verify gzip integrity
DIR=tmp/$(date +%Y%m%d)/shareGPT/graham_lb
for f in "$DIR"/*.trace.json.gz; do
  gzip -t "$f" && echo OK "$(basename "$f")"
done

# Generate DP imbalance plot
python3 myscripts/plot_batchprefill_dp_imbalance.py \
    --trace-dir "$DIR"

# Calibrate Graham cost model from real sequence-length logs
cd lab_thresh_model_eval/dp_sim
python3 measure_real_seqlens.py \
    --log ../../tmp/$(date +%Y%m%d)/shareGPT/graham_lb/attention_seq_lens.log \
    --out-csv real_seqlens_measured/measured_data.csv
python3 graham_calibrate.py \
    --train-csv real_seqlens_measured/measured_data.csv \
    --out-dir graham_calibrate_results_reallog \
    --min-bs 52
```

## Common issues and notes

- `Stop profiling...` is not a completion condition. Trace export can continue after that log line.
- Seeing 4 `.trace.json.gz` filenames is not enough. Always run `gzip -t` on every trace file before parsing.
- If parsing starts too early, `EOFError: Compressed file ended before the end-of-stream marker was reached` usually means a trace file was incomplete.
- Use a new timestamped directory for each Mooncake experiment to avoid overwriting previous results.
- [`myscripts/pytorch_trace.sh`](myscripts/pytorch_trace.sh) without arguments uses the path recorded in `tmp/.latest_run_dir`. Confirm that this points to the current experiment directory before profiling.
- For Graham cost-model calibration, use `--attention-seq-lens-log-interval 1` to collect dense real-batch snapshots.
- The benchmark does not always need to run all requests. For profiling experiments, stop after traces are fully exported and the plot/summary are generated successfully.
