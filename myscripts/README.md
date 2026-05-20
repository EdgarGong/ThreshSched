# myscripts — 实验运行工作流

本目录包含跑 ThreshDPLB / Graham_LB 实验的三步工作流脚本。
所有输出统一写到 `tmp/<YYYYMMDD>/<实验路径>/` 下，便于按日期归档对比。

---

## 工作流总览

```
┌─────────────────┐     ┌──────────────────┐     ┌─────────────────┐
│  fake_decode.sh │ --> │  pytorch_trace   │ --> │  bench_*.sh     │
│  启动 server    │     │  (可选) 触发 trace│     │  发请求 / 跑压测 │
└─────────────────┘     └──────────────────┘     └─────────────────┘
        |
        └── 同时可开启 attention_seq_lens 日志（用于代价模型标定）
```

三步在**三个终端**里分别运行。server 就绪后先触发 trace，再发请求，
这样 trace 能完整覆盖压测期间的 GPU 行为。

---

## 第一步：启动 server — `fake_decode.sh`

```bash
# 基本用法（路径自动保存，后续步骤可省略路径参数）
zsh myscripts/fake_decode.sh shareGPT/thresh_dplb thresh_dplb

# 指定负载均衡策略
zsh myscripts/fake_decode.sh shareGPT/graham_lb graham_lb

# 同时开启序列长度分布日志（每 N 步写一次，用于代价模型标定）
zsh myscripts/fake_decode.sh shareGPT/graham_lb graham_lb \
    --attention-seq-lens-log-interval 100

# 可用的负载均衡策略：
#   total_tokens  thresh_dplb  graham_lb
#   round_robin   total_requests  adaptive  sbs
```

**输出**：
- `tmp/<YYYYMMDD>/<路径>/server.log` — server 完整日志
- `tmp/<YYYYMMDD>/<路径>/attention_seq_lens.log` — 序列长度快照（需开启 `--attention-seq-lens-log-interval`）
- `tmp/.latest_run_dir` — 记录本次输出路径，供后续脚本复用

**配置说明**：

| 参数 | 说明 |
|------|------|
| `--attention-seq-lens-log-interval N` | 每 N 步记录一次各 DP rank 的 batch seq_lens 分布，0 表示关闭 |
| `--attention-seq-lens-log-file PATH` | 指定日志路径（默认自动放到输出目录下） |
| `--load-balance-method` | 负载均衡策略，也可作为第二个位置参数传入 |

> server 用的是 Qwen3-30B-A3B-Instruct，DP4 EP4 TP4，fake decode 模式
> （`--disaggregation-mode decode --disaggregation-decode-enable-fake-auto`）。

---

## 第二步（可选）：触发 PyTorch trace — `pytorch_trace.sh`

server 就绪后，在另一个终端里触发 trace，然后再发请求，让 trace 覆盖整个压测过程：

```bash
# 复用 fake_decode.sh 保存的路径（无需参数）
zsh myscripts/pytorch_trace.sh

# 或显式指定路径
zsh myscripts/pytorch_trace.sh shareGPT/thresh_dplb
```

脚本向 server 发送 `/start_profile` 请求，采集 GPU trace（3000 steps）并保存到输出目录。

采集完成后用 `parse_pytorch_trace.py` 解析：

```bash
python3 myscripts/parse_pytorch_trace.py \
    --trace-dir tmp/20260512/shareGPT/thresh_dplb \
    --prefix thresh_dplb
```

输出每个 DP rank 的 `BatchPrefillWithPagedKVCacheKernel` 延迟统计，用于分析 DP 不均衡程度。

---

## 第三步：发请求 — `bench_*.sh`

在另一个终端里运行（server 就绪、trace 已触发后）：

```bash
# ShareGPT 数据集（主要用这个）
zsh myscripts/bench_sharegpt.sh

# 其他数据集
zsh myscripts/bench_ares.sh             # ares-fig2 数据集
zsh myscripts/bench_ares_output_lengths.sh
zsh myscripts/bench_long_skewed.sh      # 长尾偏斜分布
zsh myscripts/bench_glm.sh
```

每个 bench 脚本启动时都会自动调用 `record_run_config.sh`，把本次实验实际使用的
`fake_decode.sh`、`pytorch_trace.sh` 和当前这个 bench 脚本内容快照保存到输出目录，
方便事后确认运行配置和数据集。不会记录其它没有运行的 bench 脚本。

**输出**：`tmp/<YYYYMMDD>/<路径>/run_config_<时间戳>.md`（脚本快照）

---

## 如何获取 `attention_seq_lens.log`（代价模型标定用）

在第一步启动 server 时加上 `--attention-seq-lens-log-interval 100`：

```bash
zsh myscripts/fake_decode.sh shareGPT/graham_lb graham_lb \
    --attention-seq-lens-log-interval 100
```

日志会写到 `tmp/<YYYYMMDD>/shareGPT/graham_lb/attention_seq_lens.log`。

> **注意**：日志里每行只记录前 128 条 seq_lens（旧版限制）。
> 已在 `python/sglang/srt/utils/attention_seq_len_logging.py` 中去掉了这个限制，
> 新跑的实验会记录完整的 seq_lens 列表。

日志收集完成后，进入代价模型标定流程，见
[`lab_thresh_model_eval/dp_sim/README.md`](../lab_thresh_model_eval/dp_sim/README.md)。

---

## 其他工具脚本

### `parse_pytorch_trace.py`
解析 `pytorch_trace.sh` 采集的 `.trace.json.gz` 文件，统计各 DP rank 的 attention kernel 耗时分布。

```bash
python3 myscripts/parse_pytorch_trace.py \
    --trace-dir tmp/20260512/shareGPT/thresh_dplb \
    --prefix thresh_dplb \
    --gap-threshold-ms 500   # 两段 trace 之间超过此值视为分段边界
```

### `record_run_config.sh`
把本次实验实际使用的 `fake_decode.sh`、`pytorch_trace.sh` 和当前 bench 脚本内容快照保存到输出目录，bench 脚本会自动调用它，一般不需要手动跑。

### `plot_*.py`
可视化脚本：
- `plot_batchprefill_dp_imbalance.py` — 从 trace 绘制各 rank attention 耗时对比图
- `plot_prefill_imbalance.py` — prefill 阶段不均衡分析
- `plot_sharegpt_lengths.py` — ShareGPT 序列长度分布直方图

---

## 典型完整实验流程

```bash
# 终端 1：启动 server，开启序列长度日志
zsh myscripts/fake_decode.sh shareGPT/graham_lb graham_lb \
    --attention-seq-lens-log-interval 100

# 终端 2：server 就绪后先触发 trace（可选）
zsh myscripts/pytorch_trace.sh

# 终端 3：发请求
zsh myscripts/bench_sharegpt.sh

# bench 结束后，标定代价模型
cd lab_thresh_model_eval/dp_sim
python3 measure_real_seqlens.py \
    --log ../../tmp/$(date +%Y%m%d)/shareGPT/graham_lb/attention_seq_lens.log \
    --out-csv real_seqlens_measured/measured_data.csv
python3 graham_calibrate.py \
    --train-csv real_seqlens_measured/measured_data.csv \
    --out-dir graham_calibrate_results_reallog \
    --min-bs 52
```
