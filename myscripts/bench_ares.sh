"$(dirname "$0")/record_run_config.sh" "${1:-}" "$0"

python3 -m sglang.bench_serving_dplb \
    --backend sglang \
    --dataset-name ares-fig2 \
    --dataset-path /ssd/gpy/datasets/sharegpt/ShareGPT_V3_unfiltered_cleaned_split.json \
    --num-prompts 1000 \
    --random-input-len 256 \
    --random-range-ratio 0.6 \
    --request-rate 100 \
    --host 127.0.0.1 --port 30000
