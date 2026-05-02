# Repository Guidelines

## Project Structure & Module Organization
SGLang is a multi-package runtime repository. Core Python code lives in `python/sglang/`, with serving internals under `python/sglang/srt/`, frontend language APIs under `python/sglang/lang/`, CLI code under `python/sglang/cli/`, and reusable test utilities under `python/sglang/test/`. Main tests are in `test/`, especially `test/srt/`, `test/manual/`, and `test/registered/`. CUDA/C++ kernels are in `sgl-kernel/` (`csrc/`, `include/`, `python/sgl_kernel/`, `tests/`). The model gateway is in `sgl-model-gateway/`. Documentation, examples, benchmarks, Docker files, and assets are in `docs/`, `examples/`, `benchmark/`, `docker/`, and `assets/`.

## Build, Test, and Development Commands
- `pip install -e "python"`: install SGLang from source for local development.
- `pip install -e "python[dev]"`: install development and test extras.
- `python3 -m sglang.launch_server --model-path <model> --port 30000`: run a local server.
- `cd test/srt && python3 test_srt_endpoint.py`: run one runtime test file.
- `cd test/srt && python3 run_suite.py --suite per-commit`: run the per-commit suite.
- `pre-commit run --all-files`: run formatting, linting, spell checks, notebook cleanup, and clang-format.
- `cd docs && pip install -r requirements.txt && make html`: build documentation.

## Coding Style & Naming Conventions
Python code targets Python 3.10+. Black formats Python, isort orders imports, Ruff checks selected correctness rules, and clang-format handles C++/CUDA. Use descriptive `snake_case` for Python functions and tests, `PascalCase` for classes, and local naming conventions in CUDA/C++. Keep runtime hot paths efficient: avoid unnecessary CPU-GPU synchronization, repeated checks in model forward paths, and broad unrelated refactors.

## Testing Guidelines
Most tests are Python `unittest` or `pytest` files named `test_*.py`. CI runs files directly, so new unittest files should include `unittest.main()` and pytest files should include `sys.exit(pytest.main([__file__]))`. Add runtime tests under `test/srt/`, kernel tests under `sgl-kernel/tests/`, and nightly or long-running coverage under documented nightly suites. Prefer small models, reuse server launches, and include accuracy or benchmark results when outputs or speed may change.

## Commit & Pull Request Guidelines
Recent local history uses short imperative summaries, but contributors should prefer clear, scoped subjects such as `fix scheduler cache release` or `add fp8 kernel test`. Do not commit directly to `main`; create a feature branch. PRs should include motivation, modifications, relevant tests, docs updates, and accuracy or benchmark data when applicable. Follow `.github/pull_request_template.md`, get CODEOWNER review, and ask authorized maintainers to trigger CI when needed.

## Security & Configuration Tips
Do not commit private keys, model credentials, generated checkpoints, or large artifacts. Use environment variables for tokens and keep machine-specific configuration out of tracked files.
