"$(dirname "$0")/record_run_config.sh" "${1:-}" "$0"

python3 -m sglang.bench_serving \
  --backend sglang \
  --dataset-name random \
  --dataset-path /ssd/gpy/datasets/sharegpt/ShareGPT_V3_unfiltered_cleaned_split.json \
  --num-prompts 1000 \
  --random-input-len 256 \
  --random-output-len 512 \
  --random-range-ratio 1.0 \
  --request-rate 20 \
  --host 127.0.0.1 \
  --port 30000
