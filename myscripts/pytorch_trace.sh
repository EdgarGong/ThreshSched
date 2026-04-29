# NO_PROXY=127.0.0.1 curl -X POST http://127.0.0.1:30000/start_profile \
#   -H "Content-Type: application/json" \
#   -d '{"output_dir": "/tmp/gpy/profiles/sbs", "start_step": 20, "num_steps": 200, "activities": ["GPU"], "merge_profiles": true}'

# curl -X POST http://127.0.0.1:30000/start_profile -H "Content-Type: application/json" -d '{"output_dir":"./tmp/profiles/sharegpt_thresh_dplb","start_step":100, "num_steps": 200, "activities":["CPU","GPU"], "merge_profiles": true}'

NO_PROXY=127.0.0.1 curl -X POST http://127.0.0.1:30000/start_profile -H "Content-Type: application/json" -d '{"output_dir":"./tmp/profiles/glm_total_requests","start_step":100, "num_steps": 5000, "activities":["GPU"], "merge_profiles": true}'