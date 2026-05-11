PROFILE_OUTPUT_DIR=${PROFILE_OUTPUT_DIR:-./tmp/profiles/sharegpt_total_requests}
PROFILE_START_STEP=${PROFILE_START_STEP:-1000}
PROFILE_NUM_STEPS=${PROFILE_NUM_STEPS:-3000}
PORT=${PORT:-30000}

# NO_PROXY=127.0.0.1 curl -X POST http://127.0.0.1:30000/start_profile \
#   -H "Content-Type: application/json" \
#   -d '{"output_dir": "/tmp/gpy/profiles/sbs", "start_step": 20, "num_steps": 200, "activities": ["GPU"], "merge_profiles": true}'

# curl -X POST http://127.0.0.1:30000/start_profile -H "Content-Type: application/json" -d '{"output_dir":"./tmp/profiles/sharegpt_thresh_dplb","start_step":100, "num_steps": 200, "activities":["CPU","GPU"], "merge_profiles": true}'

NO_PROXY=127.0.0.1 curl -X POST http://127.0.0.1:${PORT}/start_profile \
  -H "Content-Type: application/json" \
  -d "{\"output_dir\":\"${PROFILE_OUTPUT_DIR}\",\"start_step\":${PROFILE_START_STEP},\"num_steps\":${PROFILE_NUM_STEPS},\"activities\":[\"GPU\"],\"merge_profiles\":true}"
