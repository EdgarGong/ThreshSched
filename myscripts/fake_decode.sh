SGLANG_LOG_FORWARD_ITERS=1 python3 -m sglang.launch_server \
        --model-path /ssd/gpy/models/Qwen3-30B-A3B-Instruct-2507    \
        --host 0.0.0.0  \
        --port 31000 \
        --dp 4 --ep 4 --tp 4 \
        --enable-dp-attention \
        --enable-dp-lm-head \
        --mem-fraction-static=0.9 \
        --disable-radix-cache \
        --attention-backend flashinfer \
        --decode-log-interval 100 \
        --disaggregation-mode decode \
        --disaggregation-transfer-backend nixl \
        --disaggregation-decode-enable-fake-auto \
    	--load-balance-method sbs
        # --skip-warm-up
