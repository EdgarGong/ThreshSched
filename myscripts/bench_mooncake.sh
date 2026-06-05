#!/usr/bin/env bash
set -euo pipefail

TRACE_DIR="${MOONCAKE_TRACE_DIR:-/Your_Path_To/mooncake/FAST25-release/traces}"
TRACE_FILE="${1:-conversation_trace_x10_half.jsonl}"
NUM_PROMPTS="${NUM_PROMPTS:-99999}"
BENCH_HOST="${BENCH_HOST:-127.0.0.1}"
BENCH_PORT="${BENCH_PORT:-30000}"

"$(dirname "$0")/record_run_config.sh" "" "$0"

python3 -m sglang.bench_serving_dplb \
    --backend sglang \
    --dataset-name mooncake \
    --dataset-path "${TRACE_DIR}" \
    --mooncake-trace-file "${TRACE_FILE}" \
    --num-prompts "${NUM_PROMPTS}" \
    --tokenize-prompt \
    --host "${BENCH_HOST}" \
    --port "${BENCH_PORT}" \
    --request-rate 18
