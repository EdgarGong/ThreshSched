#!/usr/bin/env bash
set -euo pipefail

TRACE_DIR="${MOONCAKE_TRACE_DIR:-/ssd/lxy/datasets/mooncake/FAST25-release/traces}"
TRACE_FILE="${1:-conversation_trace_max_30000.jsonl}"
NUM_PROMPTS="${NUM_PROMPTS:-99999}"
HOST="${HOST:-127.0.0.1}"
PORT="${PORT:-30000}"

python3 -m sglang.bench_serving_dplb \
    --backend sglang \
    --dataset-name mooncake \
    --dataset-path "${TRACE_DIR}" \
    --mooncake-trace-file "${TRACE_FILE}" \
    --num-prompts "${NUM_PROMPTS}" \
    --tokenize-prompt \
    --host "${HOST}" \
    --port "${PORT}" \
    --request-rate 65
