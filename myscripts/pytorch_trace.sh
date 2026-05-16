# Usage:
#   zsh pytorch_trace.sh                    # reuse the path saved by fake_decode.sh
#   zsh pytorch_trace.sh shareGPT/thresh_dplb
#
# The output dir is resolved to:
#   tmp/<YYYYMMDD>/<path>

RUN_PATH="${1:-}"
SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
LATEST_RUN_DIR_FILE="$REPO_ROOT/tmp/.latest_run_dir"

if [[ -z "$RUN_PATH" ]]; then
  if [[ ! -f "$LATEST_RUN_DIR_FILE" ]]; then
    echo "ERROR: no path provided and $LATEST_RUN_DIR_FILE does not exist" >&2
    echo "Run fake_decode.sh with a path first, e.g. zsh fake_decode.sh shareGPT/thresh_dplb thresh_dplb" >&2
    exit 1
  fi
  OUTPUT_DIR="$(sed -n '1p' "$LATEST_RUN_DIR_FILE")"
else
  RUN_DATE="$(date +%Y%m%d)"
  RUN_PATH="${RUN_PATH#./}"
  RUN_PATH="${RUN_PATH#/}"

  if [[ "$RUN_PATH" == *".."* ]]; then
    echo "ERROR: path must stay under tmp/<date> and cannot contain '..'" >&2
    exit 1
  fi

  OUTPUT_DIR="$REPO_ROOT/tmp/$RUN_DATE/$RUN_PATH"
  mkdir -p "$OUTPUT_DIR"
  printf '%s\n' "$OUTPUT_DIR" > "$LATEST_RUN_DIR_FILE"
fi

mkdir -p "$OUTPUT_DIR"
echo "[pytorch_trace] output_dir=$OUTPUT_DIR"

NO_PROXY=127.0.0.1 curl -X POST http://127.0.0.1:30000/start_profile \
  -H "Content-Type: application/json" \
  -d "{\"output_dir\":\"$OUTPUT_DIR\",\"start_step\":15000,\"num_steps\":3000,\"activities\":[\"GPU\"],\"merge_profiles\":false}"
