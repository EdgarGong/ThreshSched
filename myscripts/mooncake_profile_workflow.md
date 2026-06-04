# Mooncake Profiling experiment Workflow

This document records the complete Mooncake load-balance profiling experiment workflow. It is an independent description file and does not replace or modify `README.md`.

## experiment goal

Start a decode server for one load-balance method, run the Mooncake benchmark, collect PyTorch traces from 4 DP ranks, and generate the standard DP imbalance plot. Stop the benchmark and server only after confirming that the plot and summary were generated successfully.

Common methods include:

- `total_tokens`
- `total_requests`
- `thresh_dplb`

## Current script inputs

`pytorch_trace.sh` sends a request to `/start_profile` request. The exact parameters are determined by the current script content. At the time this document was written, the key parameters were:

```json
{
  "start_step": 5000,
  "num_steps": 5000,
  "activities": ["GPU"],
  "merge_profiles": false
}
```

`bench_mooncake.sh` controls the Mooncake workload and request rate. At the time this document was written, the default was:

```bash
TRACE_FILE="${1:-conversation_trace_max_30000_x10.jsonl}"
--request-rate 65
```

If scripts were just modified, confirm the parameters in both scripts before running the experiment.

## Start one experiment

Use a new timestamped directory to avoid overwriting old results.

```bash
cd /Your_Work_Path/

RUN_NAME=mooncake/total_requests_alltraces_$(date +%Y%m%d_%H%M%S)

PATH=/Your_Work_Path/miniconda3/envs/sgl/bin:$PATH \
zsh myscripts/fake_decode.sh "$RUN_NAME" total_requests
```

To run `total_tokens`, only change the final method parameter:

```bash
PATH=/Your_Work_Path/miniconda3/envs/sgl/bin:$PATH \
zsh myscripts/fake_decode.sh "$RUN_NAME" total_tokens
```

`fake_decode.sh` writes the current experiment directory to:

```bash
/Your_Work_Path/tmp/.latest_run_dir
```

Wait for `server.log` to appear:

```text
The server is fired up and ready to roll!
```

After this line appears, the server is ready.

## Start profiling and benchmark

After the server is ready, start profiling:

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

The benchmark does not need to finish naturally. After the profiling traces are fully exported and the plot is generated successfully, proactively stop the benchmark and server.

## Monitor whether traces are complete

Set `DIR` to point to this experiment directory:

```bash
DIR=/Your_Work_Path/tmp/20260515/mooncake/your_run_dir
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

Most important: do not start parsing merely because 4 `.trace.json.gz` filenames are visible. When filenames appear, gzip files may not have finished writing. You must check that all 4 gzip files are complete:

```bash
for f in "$DIR"/*.trace.json.gz; do
  gzip -t "$f" && echo OK "$(basename "$f")"
done
```

Only after traces for all 4 DP ranks pass `gzip -t` should you proceed to parsing and plotting.

## Generate the standard plot

Run the standard parsing script:

```bash
PATH=/Your_Work_Path/miniconda3/envs/sgl/bin:$PATH \
python3 myscripts/plot_batchprefill_dp_imbalance.py \
  --trace-dir "$DIR"
```

Expected output:

```bash
$DIR/batchprefill_dp_imbalance_curve.png
$DIR/batchprefill_dp_imbalance_summary.txt
```

## Stop benchmark and server

Stop only after both the plot and summary are generated successfully.

Recommended order:

1. First stop the benchmark with Ctrl-C.
2. Then stop the server with Ctrl-C.
3. Finally confirm no experiment-related processes remain.

Process check:

```bash
ps -eo pid,ppid,stat,cmd | \
  rg 'sglang\.launch_server|bench_serving_dplb|fake_decode|bench_mooncake' || true
```

If the benchmark remains briefly after Ctrl-C, run one cleanup command:

```bash
pkill -INT -f 'python3 -m sglang.bench_serving_dplb' || true
```

## Common issues and notes

- `Stop profiling...` is not a completion condition. Trace export still needs time after this log.
- Seeing 4 `.trace.json.gz` filenames is also not a completion condition. You must run `gzip -t`.
- If parsing is too early, common errors are:

  ```text
  EOFError: Compressed file ended before the end-of-stream marker was reached
  ```

- The benchmark does not need to run all requests. Stop after traces are fully exported and the plot is generated successfully.
- Each experiment should use a new timestamped directory to avoid overwriting old results.
- `pytorch_trace.sh` without parameters uses the path recorded in `tmp/.latest_run_dir`. Confirm that this path points to the current experiment directory before starting profiling.
