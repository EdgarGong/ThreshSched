"$(dirname "$0")/record_run_config.sh" "${1:-}" "$0"

python3 -m sglang.bench_serving_dplb --backend sglang --dataset-name random-long-tail-skewed \
        --dataset-path /ssd/gpy/datasets/sharegpt/ShareGPT_V3_unfiltered_cleaned_split.json \
        --num-prompts 256 --random-input-len 1000 --random-output-len 30000 --random-range-ratio 1.0 \
        --host 127.0.0.1 --port 30000
