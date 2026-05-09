"$(dirname "$0")/record_run_config.sh" "${1:-}"

python3 -m sglang.bench_serving_dplb \
    --backend sglang \
    --dataset-name sharegpt \
    --dataset-path /ssd/lxy/datasets/GLM-5.1-Reasoning-1M-Cleaned/sample_2000.jsonl \
    --num-prompts 5000 \
    --request-rate 50 \
    --host 127.0.0.1 --port 30000
