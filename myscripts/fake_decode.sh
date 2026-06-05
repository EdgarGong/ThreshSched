# "auto",
# "round_robin",
# "follow_bootstrap_room",
# "total_requests",
# "total_tokens",
# "adaptive",
# "thresh_dplb",
# "sbs",
# "graham_lb",

RUN_PATH=""
LOAD_BALANCE_METHOD="thresh_dplb"
POSITIONAL_LOAD_BALANCE_METHOD=""
POSITIONAL_COUNT=0
SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
LATEST_RUN_DIR_FILE="$REPO_ROOT/tmp/.latest_run_dir"
RUN_DATE="$(date +%Y%m%d)"
ATTENTION_SEQ_LENS_LOG_INTERVAL="${ATTENTION_SEQ_LENS_LOG_INTERVAL:-0}"
ATTENTION_SEQ_LENS_LOG_FILE="${ATTENTION_SEQ_LENS_LOG_FILE:-}"
ATTENTION_SEQ_LENS_LOG_FILE_SET=0
DP_LOOKAHEAD_WINDOW="${DP_LOOKAHEAD_WINDOW:-0}"
DP_LOOKAHEAD_WINDOW_MIN_SIZE="${DP_LOOKAHEAD_WINDOW_MIN_SIZE:-}"
DP_LOOKAHEAD_WINDOW_MAX_SIZE="${DP_LOOKAHEAD_WINDOW_MAX_SIZE:-}"
DP_LOOKAHEAD_WINDOW_EWMA_ALPHA="${DP_LOOKAHEAD_WINDOW_EWMA_ALPHA:-}"
DP_LOOKAHEAD_WINDOW_GAMMA="${DP_LOOKAHEAD_WINDOW_GAMMA:-}"
DP_LOOKAHEAD_WINDOW_WAIT_BUDGET="${DP_LOOKAHEAD_WINDOW_WAIT_BUDGET:-}"
EXTRA_ARGS=()
if [[ -n "$ATTENTION_SEQ_LENS_LOG_FILE" ]]; then
        ATTENTION_SEQ_LENS_LOG_FILE_SET=1
fi

add_positional_arg() {
        POSITIONAL_COUNT=$((POSITIONAL_COUNT + 1))
        case "$POSITIONAL_COUNT" in
                1)
                        RUN_PATH="$1"
                        ;;
                2)
                        POSITIONAL_LOAD_BALANCE_METHOD="$1"
                        ;;
                *)
                        echo "ERROR: too many positional arguments" >&2
                        exit 1
                        ;;
        esac
}

while [[ $# -gt 0 ]]; do
        case "$1" in
                --load-balance-method)
                        if [[ $# -lt 2 ]]; then
                                echo "ERROR: --load-balance-method requires a value" >&2
                                exit 1
                        fi
                        LOAD_BALANCE_METHOD="$2"
                        shift 2
                        ;;
                --load-balance-method=*)
                        LOAD_BALANCE_METHOD="${1#*=}"
                        shift
                        ;;
                --attention-seq-lens-log-interval)
                        if [[ $# -lt 2 ]]; then
                                echo "ERROR: --attention-seq-lens-log-interval requires a value" >&2
                                exit 1
                        fi
                        ATTENTION_SEQ_LENS_LOG_INTERVAL="$2"
                        shift 2
                        ;;
                --attention-seq-lens-log-interval=*)
                        ATTENTION_SEQ_LENS_LOG_INTERVAL="${1#*=}"
                        shift
                        ;;
                --attention-seq-lens-log-file)
                        if [[ $# -lt 2 ]]; then
                                echo "ERROR: --attention-seq-lens-log-file requires a value" >&2
                                exit 1
                        fi
                        ATTENTION_SEQ_LENS_LOG_FILE="$2"
                        ATTENTION_SEQ_LENS_LOG_FILE_SET=1
                        shift 2
                        ;;
                --attention-seq-lens-log-file=*)
                        ATTENTION_SEQ_LENS_LOG_FILE="${1#*=}"
                        ATTENTION_SEQ_LENS_LOG_FILE_SET=1
                        shift
                        ;;
                --enable-dp-lookahead-window)
                        DP_LOOKAHEAD_WINDOW=1
                        shift
                        ;;
                --disable-dp-lookahead-window)
                        DP_LOOKAHEAD_WINDOW=0
                        shift
                        ;;
                --dp-lookahead-window-min-size)
                        if [[ $# -lt 2 ]]; then
                                echo "ERROR: --dp-lookahead-window-min-size requires a value" >&2
                                exit 1
                        fi
                        DP_LOOKAHEAD_WINDOW_MIN_SIZE="$2"
                        shift 2
                        ;;
                --dp-lookahead-window-min-size=*)
                        DP_LOOKAHEAD_WINDOW_MIN_SIZE="${1#*=}"
                        shift
                        ;;
                --dp-lookahead-window-max-size)
                        if [[ $# -lt 2 ]]; then
                                echo "ERROR: --dp-lookahead-window-max-size requires a value" >&2
                                exit 1
                        fi
                        DP_LOOKAHEAD_WINDOW_MAX_SIZE="$2"
                        shift 2
                        ;;
                --dp-lookahead-window-max-size=*)
                        DP_LOOKAHEAD_WINDOW_MAX_SIZE="${1#*=}"
                        shift
                        ;;
                --dp-lookahead-window-ewma-alpha)
                        if [[ $# -lt 2 ]]; then
                                echo "ERROR: --dp-lookahead-window-ewma-alpha requires a value" >&2
                                exit 1
                        fi
                        DP_LOOKAHEAD_WINDOW_EWMA_ALPHA="$2"
                        shift 2
                        ;;
                --dp-lookahead-window-ewma-alpha=*)
                        DP_LOOKAHEAD_WINDOW_EWMA_ALPHA="${1#*=}"
                        shift
                        ;;
                --dp-lookahead-window-gamma)
                        if [[ $# -lt 2 ]]; then
                                echo "ERROR: --dp-lookahead-window-gamma requires a value" >&2
                                exit 1
                        fi
                        DP_LOOKAHEAD_WINDOW_GAMMA="$2"
                        shift 2
                        ;;
                --dp-lookahead-window-gamma=*)
                        DP_LOOKAHEAD_WINDOW_GAMMA="${1#*=}"
                        shift
                        ;;
                --dp-lookahead-window-wait-budget)
                        if [[ $# -lt 2 ]]; then
                                echo "ERROR: --dp-lookahead-window-wait-budget requires a value" >&2
                                exit 1
                        fi
                        DP_LOOKAHEAD_WINDOW_WAIT_BUDGET="$2"
                        shift 2
                        ;;
                --dp-lookahead-window-wait-budget=*)
                        DP_LOOKAHEAD_WINDOW_WAIT_BUDGET="${1#*=}"
                        shift
                        ;;
                -h|--help)
                        echo "Usage: zsh fake_decode.sh [path-under-tmp-date] [load-balance-method] [options]" >&2
                        echo "Example: zsh fake_decode.sh shareGPT/thresh_dplb thresh_dplb" >&2
                        echo "Example: zsh fake_decode.sh shareGPT/thresh_dplb thresh_dplb --attention-seq-lens-log-interval 100" >&2
                        echo "Example: zsh fake_decode.sh shareGPT/graham_lb_lookahead graham_lb --enable-dp-lookahead-window" >&2
                        echo "Options:" >&2
                        echo "  --load-balance-method VALUE" >&2
                        echo "  --attention-seq-lens-log-interval VALUE  Default: 0. Set >0 to enable." >&2
                        echo "  --attention-seq-lens-log-file VALUE      Default: tmp/<YYYYMMDD>/shareGPT/thresh_dplb/attention_seq_lens.log" >&2
                        echo "  --enable-dp-lookahead-window             Enable adaptive DP lookahead-window dispatch." >&2
                        echo "  --disable-dp-lookahead-window            Disable adaptive DP lookahead-window dispatch." >&2
                        echo "  --dp-lookahead-window-min-size VALUE     Default: 1." >&2
                        echo "  --dp-lookahead-window-max-size VALUE     Default: 3 * dp_size." >&2
                        echo "  --dp-lookahead-window-ewma-alpha VALUE   Default: 0.2." >&2
                        echo "  --dp-lookahead-window-gamma VALUE        Default: 0.05." >&2
                        echo "  --dp-lookahead-window-wait-budget VALUE  Default: 0.05 seconds; gamma must be <= this." >&2
                        echo "When a path is provided, later pytorch_trace/benchmark scripts can reuse it without args." >&2
                        exit 0
                        ;;
                --)
                        shift
                        while [[ $# -gt 0 ]]; do
                                add_positional_arg "$1"
                                shift
                        done
                        break
                        ;;
                -*)
                        echo "ERROR: unknown option: $1" >&2
                        exit 1
                        ;;
                *)
                        add_positional_arg "$1"
                        shift
                        ;;
        esac
done

if [[ -n "$POSITIONAL_LOAD_BALANCE_METHOD" ]]; then
        LOAD_BALANCE_METHOD="$POSITIONAL_LOAD_BALANCE_METHOD"
fi

case "$LOAD_BALANCE_METHOD" in
        auto|round_robin|follow_bootstrap_room|total_requests|total_tokens|adaptive|thresh_dplb|sbs|graham_lb) ;;
        *)
                echo "ERROR: unknown load balance method: $LOAD_BALANCE_METHOD" >&2
                exit 1
                ;;
esac

if [[ -n "$RUN_PATH" ]]; then
        RUN_PATH="${RUN_PATH#./}"
        RUN_PATH="${RUN_PATH#/}"

        if [[ "$RUN_PATH" == *".."* ]]; then
                echo "ERROR: path must stay under tmp/<date> and cannot contain '..'" >&2
                exit 1
        fi

        RUN_DIR="$REPO_ROOT/tmp/$RUN_DATE/$RUN_PATH"
        mkdir -p "$RUN_DIR"
        printf '%s\n' "$RUN_DIR" > "$LATEST_RUN_DIR_FILE"
        echo "[fake_decode] saving server log to $RUN_DIR/server.log"
        echo "[fake_decode] latest run dir saved to $LATEST_RUN_DIR_FILE"
fi

if [[ "$ATTENTION_SEQ_LENS_LOG_FILE_SET" -eq 0 ]]; then
        if [[ -n "$RUN_PATH" ]]; then
                ATTENTION_SEQ_LENS_LOG_FILE="$RUN_DIR/attention_seq_lens.log"
        else
                ATTENTION_SEQ_LENS_LOG_FILE="$REPO_ROOT/tmp/$RUN_DATE/shareGPT/thresh_dplb/attention_seq_lens.log"
        fi
fi

case "$DP_LOOKAHEAD_WINDOW" in
        1|true|TRUE|yes|YES|on|ON)
                EXTRA_ARGS+=(--enable-dp-lookahead-window)
                DP_LOOKAHEAD_WINDOW=1
                ;;
        0|false|FALSE|no|NO|off|OFF)
                DP_LOOKAHEAD_WINDOW=0
                ;;
        *)
                echo "ERROR: DP_LOOKAHEAD_WINDOW must be boolean-like, got: $DP_LOOKAHEAD_WINDOW" >&2
                exit 1
                ;;
esac

if [[ -n "$DP_LOOKAHEAD_WINDOW_MIN_SIZE" ]]; then
        EXTRA_ARGS+=(--dp-lookahead-window-min-size "$DP_LOOKAHEAD_WINDOW_MIN_SIZE")
fi
if [[ -n "$DP_LOOKAHEAD_WINDOW_MAX_SIZE" ]]; then
        EXTRA_ARGS+=(--dp-lookahead-window-max-size "$DP_LOOKAHEAD_WINDOW_MAX_SIZE")
fi
if [[ -n "$DP_LOOKAHEAD_WINDOW_EWMA_ALPHA" ]]; then
        EXTRA_ARGS+=(--dp-lookahead-window-ewma-alpha "$DP_LOOKAHEAD_WINDOW_EWMA_ALPHA")
fi
if [[ -n "$DP_LOOKAHEAD_WINDOW_GAMMA" ]]; then
        EXTRA_ARGS+=(--dp-lookahead-window-gamma "$DP_LOOKAHEAD_WINDOW_GAMMA")
fi
if [[ -n "$DP_LOOKAHEAD_WINDOW_WAIT_BUDGET" ]]; then
        EXTRA_ARGS+=(--dp-lookahead-window-wait-budget "$DP_LOOKAHEAD_WINDOW_WAIT_BUDGET")
fi

echo "[fake_decode] load_balance_method=$LOAD_BALANCE_METHOD"
echo "[fake_decode] attention_seq_lens_log_interval=$ATTENTION_SEQ_LENS_LOG_INTERVAL"
echo "[fake_decode] attention_seq_lens_log_file=$ATTENTION_SEQ_LENS_LOG_FILE"
echo "[fake_decode] enable_dp_lookahead_window=$DP_LOOKAHEAD_WINDOW"
if [[ -n "$DP_LOOKAHEAD_WINDOW_MIN_SIZE" ]]; then
        echo "[fake_decode] dp_lookahead_window_min_size=$DP_LOOKAHEAD_WINDOW_MIN_SIZE"
fi
if [[ -n "$DP_LOOKAHEAD_WINDOW_MAX_SIZE" ]]; then
        echo "[fake_decode] dp_lookahead_window_max_size=$DP_LOOKAHEAD_WINDOW_MAX_SIZE"
fi
if [[ -n "$DP_LOOKAHEAD_WINDOW_EWMA_ALPHA" ]]; then
        echo "[fake_decode] dp_lookahead_window_ewma_alpha=$DP_LOOKAHEAD_WINDOW_EWMA_ALPHA"
fi
if [[ -n "$DP_LOOKAHEAD_WINDOW_GAMMA" ]]; then
        echo "[fake_decode] dp_lookahead_window_gamma=$DP_LOOKAHEAD_WINDOW_GAMMA"
fi
if [[ -n "$DP_LOOKAHEAD_WINDOW_WAIT_BUDGET" ]]; then
        echo "[fake_decode] dp_lookahead_window_wait_budget=$DP_LOOKAHEAD_WINDOW_WAIT_BUDGET"
fi

run_server() {
SGLANG_LOG_FORWARD_ITERS=true python3 -m sglang.launch_server \
        --model-path /Your_Path_To/Qwen3-30B-A3B-Instruct-2507    \
        --host 0.0.0.0  \
        --port 30000 \
        --dp 4 --ep 4 --tp 4 \
        --enable-dp-attention \
        --enable-dp-lm-head \
        --mem-fraction-static=0.90 \
        --disable-radix-cache \
        --attention-backend flashinfer \
        --decode-log-interval 100 \
        --attention-seq-lens-log-interval "$ATTENTION_SEQ_LENS_LOG_INTERVAL" \
        --attention-seq-lens-log-file "$ATTENTION_SEQ_LENS_LOG_FILE" \
        "${EXTRA_ARGS[@]}" \
        --disaggregation-mode decode \
        --disaggregation-transfer-backend nixl \
        --disaggregation-decode-enable-fake-auto \
        --skip-server-warmup \
        --log-level-http error \
        --load-balance-method "$LOAD_BALANCE_METHOD"
}

if [[ -n "$RUN_PATH" ]]; then
        run_server 2>&1 | tee "$RUN_DIR/server.log"
else
        run_server
fi
