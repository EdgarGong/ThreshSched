# myscripts — Experiment Run Workflow

This directory contains a three-step workflow script set for ThreshDPLB / Graham_LB experiments.
All output is written to `tmp/<YYYYMMDD>/<experiment-path>/` for date-based archiving and comparison.

---

## Workflow overview

```
┌─────────────────┐     ┌──────────────────┐     ┌─────────────────┐
│  fake_decode.sh │ --> │  pytorch_trace   │ --> │  bench_*.sh     │
│ Start server  │   │ (optional) trigger trace│   │ send requests / run benchmark │
└─────────────────┘     └──────────────────┘     └─────────────────┘
        |
        └── attention_seq_lens logging can also be enabled (for cost-model calibration)
```

Run the three steps in three terminals. After the server is ready, trigger tracing first, then send requests,
so the trace fully covers GPU behavior during benchmarking.

---

## Step 1:Start server — `fake_decode.sh`

```bash
# Basic usage (path is saved automatically, later steps can omit the path parameter)
zsh myscripts/fake_decode.sh shareGPT/thresh_dplb thresh_dplb

# Specify load-balancing strategy
zsh myscripts/fake_decode.sh shareGPT/graham_lb graham_lb

# Turn on DP lookahead window
zsh myscripts/fake_decode.sh shareGPT/graham_lb_lookahead graham_lb \
    --enable-dp-lookahead-window

# Also enable sequence-length distribution logs(write once every N steps, for cost-model calibration)
zsh myscripts/fake_decode.sh shareGPT/graham_lb graham_lb \
    --attention-seq-lens-log-interval 100

# Available load-balancing strategies:
#   total_tokens  thresh_dplb  graham_lb
#   round_robin   total_requests  adaptive  sbs
```

**Output**:
- `tmp/<YYYYMMDD>/<path>/server.log` — server full log
- `tmp/<YYYYMMDD>/<path>/attention_seq_lens.log` — sequence-length snapshots(requires enabling `--attention-seq-lens-log-interval`)
- `tmp/.latest_run_dir` — records this output path for reuse by later scripts

**Configuration notes**:

| parameter | Description |
|------|------|
| `--attention-seq-lens-log-interval N` | Record batch seq_lens distributions for each DP rank every N steps; 0 disables logging |
| `--attention-seq-lens-log-file PATH` | Specify log path (default: placed automatically in the output directory) |
| `--load-balance-method` | Load-balancing strategy; can also be passed as the second positional parameter |

> The server uses Qwen3-30B-A3B-Instruct, DP4 EP4 TP4, fake decode mode
> (`--disaggregation-mode decode --disaggregation-decode-enable-fake-auto`).

---

## Step 2(optional):Trigger PyTorch trace — `pytorch_trace.sh`

After the server is ready, trigger tracing in another terminal, then send requests so the trace covers the whole benchmark:

```bash
# Reuse the path saved by fake_decode.sh (no parameter needed)
zsh myscripts/pytorch_trace.sh

# Or explicitly specify the path
zsh myscripts/pytorch_trace.sh shareGPT/thresh_dplb
```

The script sends `/start_profile` to the server, collects GPU traces(3000 steps)and saves them to the output directory.

After collection finishes, use `parse_pytorch_trace.py` to parse:

```bash
python3 myscripts/parse_pytorch_trace.py \
    --trace-dir tmp/20260512/shareGPT/thresh_dplb \
    --prefix thresh_dplb
```

Output each DP rank's `BatchPrefillWithPagedKVCacheKernel` latency statistics for analyzing DP imbalance.

---

## Step 3:send requests — `bench_*.sh`

Run in another terminal(after the server is ready and tracing has been triggered):

```bash
# ShareGPT dataset(mainly use this)
zsh myscripts/bench_sharegpt.sh

# Other datasets
zsh myscripts/bench_ares.sh       # ares-fig2 dataset
zsh myscripts/bench_ares_output_lengths.sh
zsh myscripts/bench_long_skewed.sh   # long-tail skewed distribution
zsh myscripts/bench_glm.sh
```

Each bench script automatically calls `record_run_config.sh`, save the actually used
`fake_decode.sh`, `pytorch_trace.sh` and the current bench script content snapshot to the output directory,
making it easy to confirm run configuration and dataset later. It does not record other bench scripts that were not run.

**Output**:`tmp/<YYYYMMDD>/<path>/run_config_<timestamp>.md`(script snapshot)

---

## How to obtain `attention_seq_lens.log`(for cost-model calibration)

Add this when starting the server in Step 1: `--attention-seq-lens-log-interval 100`:

```bash
zsh myscripts/fake_decode.sh shareGPT/graham_lb graham_lb \
    --attention-seq-lens-log-interval 100
```

The log is written to `tmp/<YYYYMMDD>/shareGPT/graham_lb/attention_seq_lens.log`.

> **Note**:Older logs record only the first 128 seq_lens values per line.
> This limit has been removed in `python/sglang/srt/utils/attention_seq_len_logging.py`,
> New experiments record the complete seq_lens list.

After log collection finishes, enter the cost-model calibration workflow; see
[`lab_thresh_model_eval/dp_sim/README.md`](../lab_thresh_model_eval/dp_sim/README.md).

---

## Other utility scripts

### `parse_pytorch_trace.py`
to parse `pytorch_trace.sh` collected `.trace.json.gz` files and summarize attention-kernel runtime distributions for each DP rank.

```bash
python3 myscripts/parse_pytorch_trace.py \
    --trace-dir tmp/20260512/shareGPT/thresh_dplb \
    --prefix thresh_dplb \
    --gap-threshold-ms 500  # A gap above this value between trace segments is treated as a segment boundary
```

### `record_run_config.sh`
Save the actually used `fake_decode.sh`, `pytorch_trace.sh`, and current bench script content snapshot to the output directory. The bench script calls it automatically, so it usually does not need to be run manually.

### `plot_*.py`
Visualization scripts:
- `plot_batchprefill_dp_imbalance.py` — draw per-rank attention latency comparison charts from traces
- `plot_prefill_imbalance.py` — prefill-stage imbalance analysis
- `plot_sharegpt_lengths.py` — ShareGPT sequence-length distribution histogram

---

## Typical full experiment workflow

```bash
# Terminal 1:Start server, enable sequence-length logging
zsh myscripts/fake_decode.sh shareGPT/graham_lb graham_lb \
    --attention-seq-lens-log-interval 100

# Terminal 2:after the server is ready, trigger tracing first (optional)
zsh myscripts/pytorch_trace.sh

# Terminal 3:send requests
zsh myscripts/bench_sharegpt.sh

# After the benchmark ends, calibrate the cost model
cd lab_thresh_model_eval/dp_sim
python3 measure_real_seqlens.py \
    --log ../../tmp/$(date +%Y%m%d)/shareGPT/graham_lb/attention_seq_lens.log \
    --out-csv real_seqlens_measured/measured_data.csv
python3 graham_calibrate.py \
    --train-csv real_seqlens_measured/measured_data.csv \
    --out-dir graham_calibrate_results_reallog \
    --min-bs 52
```
