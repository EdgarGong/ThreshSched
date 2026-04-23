# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Repository structure

- `python/sglang/lang/`: the frontend language / user-facing programming model.
- `python/sglang/srt/`: the serving runtime. This is the core backend engine: HTTP/gRPC entrypoints, scheduler, tensor-parallel workers, model execution, KV cache, distributed runtime, disaggregation, tracing, and metrics.
- `python/sglang/launch_server.py`: the main server entrypoint. It dispatches to HTTP mode, gRPC mode, or encoder-only mode.
- `test/`: runnable test scripts and suite definitions. Backend suite composition lives in `test/srt/run_suite.py`.
- `sgl-kernel/`: separate Python package for low-level CUDA/C++ kernels used by SGLang.
- `sgl-model-gateway/`: separate gateway/router project (Rust + Python bindings) for HTTP/gRPC/OpenAI-compatible routing, PD routing, history storage, MCP integration, and load balancing.

## Common commands

### Core package setup

```bash
pip install -e "python[dev]"
```

If you are touching multimodal diffusion code:

```bash
pip install -e "python[dev,diffusion]"
```

CI uses editable installs with extras from `python/pyproject.toml`; local source install is documented in `docs/get_started/install.md`.

### Lint / format

```bash
pip install pre-commit
pre-commit install
pre-commit run --all-files
```

If pre-commit fixes files on the first run, run it again.

### Core tests

Backend tests use runnable Python files, not just `pytest` discovery.

```bash
cd test/srt

# Run one file
python3 test_srt_endpoint.py

# Run one unittest
python3 test_srt_endpoint.py TestSRTEndpoint.test_simple_decode

# Run a backend suite
python3 run_suite.py --suite per-commit-4-gpu
```

Frontend language tests:

```bash
cd test/lang
python3 test_choices.py
```

Top-level CI-style suite entrypoint:

```bash
cd test
python3 run_suite.py --hw cuda --suite stage-a-test-1
python3 run_suite.py --hw cpu --suite stage-a-cpu-only
```

### Launch a local server

```bash
python3 -m sglang.launch_server --model-path meta-llama/Llama-3.1-8B-Instruct
```

### Accuracy sanity check

If a change is expected to affect model outputs, the contribution guide uses this as a quick sanity check:

```bash
python3 -m sglang.launch_server --model Qwen/Qwen2-7B-Instruct
python3 -m sglang.test.few_shot_gsm8k --num-questions 200
```

### Docs

```bash
cd docs
pip install -r requirements.txt
make html
bash serve.sh
```

### `sgl-kernel`

```bash
cd sgl-kernel
make build
pytest tests/
```

### `sgl-model-gateway`

```bash
cd sgl-model-gateway
cargo build --release
cargo test
cd bindings/python && maturin develop
cd ../..
pytest e2e_test/
```

## Architecture notes

### Core serving runtime

The main execution path starts in `python/sglang/launch_server.py`, then enters `python/sglang/srt/entrypoints/http_server.py` or the gRPC entrypoint depending on flags.

Inside `python/sglang/srt/`, the load-bearing control loop is the scheduler in `python/sglang/srt/managers/scheduler.py`. It is a large mixin-based class that coordinates:

- request admission and batching
- prefix/KV cache reuse
- overlap scheduling
- speculative decoding
- LoRA handling
- tracing and metrics
- PD disaggregation
- DP/TP/PP execution details

The scheduler delegates actual model execution to tensor-parallel workers in `python/sglang/srt/managers/tp_worker.py`, which own tokenizer / processor initialization, model runner setup, memory-pool sizing, LoRA loading, weight updates, and forward passes.

### Frontend vs runtime split

`python/sglang/lang/` and `python/sglang/srt/` are intentionally separate. If a change affects the user-facing language API or program construction, start in `lang/`. If it affects serving, scheduling, memory, distributed execution, OpenAI-compatible serving, or model execution, start in `srt/`.

### Cache and disaggregation subsystems

Two major subsystems span multiple directories and docs:

- **PD disaggregation**: separates prefill and decode workers so they can be scheduled and routed independently. Start with `docs/advanced_features/pd_disaggregation.md` and the disaggregation code under `python/sglang/srt/disaggregation/`.
- **HiCache**: hierarchical KV cache with GPU L1, host-memory L2, and storage-backed L3. Start with `docs/advanced_features/hicache_design.md` and `python/sglang/srt/mem_cache/`.

### Model gateway

`sgl-model-gateway/` is not just a thin wrapper around SRT. It is its own control plane + data plane:

- control plane: worker registry, job queue, health checking, service discovery
- data plane: HTTP routing, gRPC routing, OpenAI-compatible proxying, PD routing, retries/circuit breakers/rate limiting
- storage/privacy layer: conversation history, response storage, MCP integrations

If work touches router behavior or OpenAI-compatible multi-worker routing, inspect `sgl-model-gateway/` rather than `python/sglang/srt/` alone.

### `sgl-kernel`

`sgl-kernel/` is versioned and released separately from the main `sglang` Python package. Kernel changes and SGLang runtime changes are intentionally decoupled.

## Repository-specific gotchas

- `python/setup.py` compiles gRPC/protobuf Python bindings during build and editable install. Do not hand-edit generated `*_pb2.py`, `*_pb2_grpc.py`, or `.pyi` files.
- The scheduler proto must stay identical in both places:
  - `python/sglang/srt/grpc/sglang_scheduler.proto`
  - `sgl-model-gateway/src/proto/sglang_scheduler.proto`
- If you add or move tests, update the relevant suite definitions. `test/srt/run_suite.py` explicitly checks for missing or nonexistent suite entries.
- Backend tests are commonly executed as `python3 test_file.py`, so new test files should remain directly runnable.
- Keep test entries alphabetically sorted in suite lists; `test/srt/run_suite.py` notes this explicitly.
- Runtime code is performance-sensitive. In hot paths, avoid unnecessary CPU↔GPU synchronization (`tensor.item()`, `tensor.cpu()`) and avoid repeating invariant runtime checks inside per-layer forward loops.
- When adding support for new hardware/features, prefer isolated files/components over invasive edits to the common path; keep the existing/common branch first where possible.
- If you change `sgl-kernel`, do not assume you can modify the kernel package and consume the new API in the same PR. The contribution guide requires a multi-PR flow: kernel change, version bump/release, then SGLang adoption.
- If you edit docs, prefer notebooks for common workflows, markdown for more complex distributed features, and use relative links rather than absolute `docs.sglang.io` links.
- In the official CUDA 13 Docker images, do not reinstall SGLang as editable; the install guide explicitly warns that this overrides the curated library versions in those images.
