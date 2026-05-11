LOAD_BALANCE_METHOD=${LOAD_BALANCE_METHOD:-total_requests}
PORT=${PORT:-30000}
ATTENTION_SEQ_LENS_LOG_INTERVAL=${ATTENTION_SEQ_LENS_LOG_INTERVAL:-100}
ATTENTION_SEQ_LENS_LOG_FILE=${ATTENTION_SEQ_LENS_LOG_FILE:-}

EXTRA_ARGS=()
if [ -n "${ATTENTION_SEQ_LENS_LOG_FILE}" ]; then
        EXTRA_ARGS+=(--attention-seq-lens-log-file "${ATTENTION_SEQ_LENS_LOG_FILE}")
fi

SGLANG_LOG_FORWARD_ITERS=true python3 -m sglang.launch_server \
        --model-path /ssd/gpy/models/Qwen3-30B-A3B-Instruct-2507    \
        --host 0.0.0.0  \
        --port ${PORT} \
        --dp 4 --ep 4 --tp 4 \
        --enable-dp-attention \
        --enable-dp-lm-head \
        --mem-fraction-static=0.90 \
        --disable-radix-cache \
        --attention-backend flashinfer \
        --decode-log-interval 100 \
        --attention-seq-lens-log-interval ${ATTENTION_SEQ_LENS_LOG_INTERVAL} \
        "${EXTRA_ARGS[@]}" \
        --disaggregation-mode decode \
        --disaggregation-transfer-backend nixl \
        --disaggregation-decode-enable-fake-auto \
        --skip-server-warmup \
        --log-level-http error \
    	--load-balance-method ${LOAD_BALANCE_METHOD}
