"$(dirname "$0")/record_run_config.sh" "${1:-}" "$0"

# python3 -m sglang.bench_serving_dplb \
#     --backend sglang \
#     --dataset-name sharegpt \
#     --dataset-path /ssd/gpy/datasets/sharegpt/ShareGPT_V3_unfiltered_cleaned_split.json \
#     --num-prompts 1000 \
#     --request-rate 66 \
#     --host 127.0.0.1 --port 30000

# For a finite run, set --num-prompts to request_rate * seconds.
python3 -m sglang.bench_serving_dplb \
    --backend sglang \
    --dataset-name sharegpt \
    --dataset-path /ssd/gpy/datasets/sharegpt/ShareGPT_V3_unfiltered_cleaned_split.json \
    --num-prompts 999999 \
    --request-rate 45 \
    --max-concurrency 4096 \
    --host 127.0.0.1 --port 30000
