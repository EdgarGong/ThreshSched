#!/usr/bin/env bash
# 把本次实验实际使用的 fake_decode.sh / pytorch_trace.sh / bench 脚本
# 拼成一个文件写到 trace 目录里，文件名带时间戳。
#
# 用法：
#   ./record_run_config.sh                         # 复用 fake_decode.sh 保存的 latest run dir
#   ./record_run_config.sh shareGPT/thresh_dplb    # 写到 tmp/<YYYYMMDD>/shareGPT/thresh_dplb
#   ./record_run_config.sh /path/to/trace_dir      # 也支持绝对路径
#   ./record_run_config.sh "" bench_sharegpt.sh    # 记录指定的 bench 脚本

set -euo pipefail

SCRIPT_PATH="${BASH_SOURCE[0]:-$0}"
SCRIPT_DIR="$(cd "$(dirname "$SCRIPT_PATH")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
LATEST_RUN_DIR_FILE="$REPO_ROOT/tmp/.latest_run_dir"

TRACE_ARG="${1:-}"
RUN_SCRIPT_ARG="${2:-}"

if [[ -z "$TRACE_ARG" ]]; then
    if [[ ! -f "$LATEST_RUN_DIR_FILE" ]]; then
        echo "ERROR: no path provided and $LATEST_RUN_DIR_FILE does not exist" >&2
        echo "Run fake_decode.sh with a path first, e.g. zsh fake_decode.sh shareGPT/thresh_dplb thresh_dplb" >&2
        exit 1
    fi
    TRACE_DIR="$(sed -n '1p' "$LATEST_RUN_DIR_FILE")"
else
    if [[ "$TRACE_ARG" == *".."* ]]; then
        echo "ERROR: path must not contain '..'" >&2
        exit 1
    fi

    if [[ "$TRACE_ARG" == /* ]]; then
        TRACE_DIR="$TRACE_ARG"
    elif [[ "$TRACE_ARG" == tmp/* || "$TRACE_ARG" == ./tmp/* ]]; then
        TRACE_DIR="$REPO_ROOT/${TRACE_ARG#./}"
    else
        TRACE_DATE="$(date +%Y%m%d)"
        TRACE_ARG="${TRACE_ARG#./}"
        TRACE_ARG="${TRACE_ARG#/}"
        TRACE_DIR="$REPO_ROOT/tmp/$TRACE_DATE/$TRACE_ARG"
    fi
    mkdir -p "$TRACE_DIR"
    printf '%s\n' "$TRACE_DIR" > "$LATEST_RUN_DIR_FILE"
fi

mkdir -p "$TRACE_DIR"

TS="$(date +%Y%m%d_%H%M%S)"
OUT="$TRACE_DIR/run_config_${TS}.md"

SCRIPT_SNAPSHOT_FILES=(fake_decode.sh pytorch_trace.sh)
if [[ -n "$RUN_SCRIPT_ARG" ]]; then
    RUN_SCRIPT_NAME="$(basename "$RUN_SCRIPT_ARG")"
    if [[ "$RUN_SCRIPT_NAME" == *"/"* || "$RUN_SCRIPT_NAME" == *".."* ]]; then
        echo "ERROR: script name must not contain path traversal: $RUN_SCRIPT_ARG" >&2
        exit 1
    fi
    if [[ ! -f "$SCRIPT_DIR/$RUN_SCRIPT_NAME" ]]; then
        echo "ERROR: script does not exist under $SCRIPT_DIR: $RUN_SCRIPT_NAME" >&2
        exit 1
    fi
    SCRIPT_SNAPSHOT_FILES+=("$RUN_SCRIPT_NAME")
fi

{
    echo "# Run Config"
    echo
    echo "_recorded at $(date -Iseconds)_"
    echo
    echo "_trace_dir: ${TRACE_DIR}_"
    echo
    echo "_scripts: ${SCRIPT_SNAPSHOT_FILES[*]}_"
    for f in "${SCRIPT_SNAPSHOT_FILES[@]}"; do
        if [[ -f "$SCRIPT_DIR/$f" ]]; then
            echo
            echo "## \`$f\`"
            echo
            echo '```bash'
            grep -vE '^\s*(#|$)' "$SCRIPT_DIR/$f" || true
            echo '```'
        fi
    done
} > "$OUT"

echo "[record_run_config] saved to $OUT"
