"$(dirname "$0")/record_run_config.sh" "${1:-}" "$0"

NO_PROXY=127.0.0.1 python3 -m sglang.bench_serving_dplb \
    --backend sglang \
    --dataset-name sharegpt \
    --dataset-path /ssd/gpy/datasets/GLM-5.1-Reasoning-1M-Cleaned/sample_100000.jsonl \
    --num-prompts 100000 \
    --request-rate 70 \
    --host 127.0.0.1 --port 30000
