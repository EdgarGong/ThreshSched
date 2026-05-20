# dp_sim — Graham-bound 代价模型标定工具集

本目录包含用于标定和验证 **ThreshDPLB / Graham_LB** 负载分数公式的全套脚本。

核心公式（graham_linear）：

```
T = α₁·L_sum + α₂·L_max + α₃·BS + c₀
```

其中 T 是一次 decode attention 的延迟（毫秒），L_sum 是 batch 总 token 数，L_max 是最长序列长度，BS 是 batch size。

---

## 推荐工作流（用真实序列分布标定）

### 前提：获取 `attention_seq_lens.log`

需要一份真实推理实验产生的序列长度快照日志。
启动 server 时加上 `--attention-seq-lens-log-interval 1` 即可开启记录：

```bash
zsh myscripts/fake_decode.sh shareGPT/graham_lb graham_lb \
    --attention-seq-lens-log-interval 1
```

完整的三步实验流程（启动 server → 发请求 → 可选 trace）见
[`myscripts/README.md`](../../myscripts/README.md)。

日志默认写到 `tmp/<YYYYMMDD>/<路径>/attention_seq_lens.log`。

### 第一步：在 GPU 上测量真实批次延迟

```bash
cd lab_thresh_model_eval/dp_sim

python3 measure_real_seqlens.py \
    --log /path/to/attention_seq_lens.log \
    --out-csv real_seqlens_measured/measured_data.csv
```

**做了什么**：解析日志里每条 batch 快照的 `seq_lens`，在 GPU 上逐条跑
`BatchDecodeWithPagedKVCacheWrapper` kernel，把实测延迟 T 和特征
(BS, L_sum, L_max, actual_IF, ...) 一起写入 CSV。

**常用选项**：

| 选项             | 默认值 | 说明                                                       |
| ---------------- | ------ | ---------------------------------------------------------- |
| `--max-bs 200` | 200    | 过滤 BS 超过此值的快照（大 BS 是请求积压突发，不代表稳态） |
| `--dp 0`       | 全部   | 只保留指定 DP rank 的快照                                  |
| `--warmup 5`   | 5      | 每条测量前的预热次数                                       |
| `--repeats 11` | 11     | 取中位数的采样次数                                         |
| `--dedup`      | 关     | 跳过完全相同 (BS, L_sum, L_max) 的重复快照                 |

**耗时**：约 10–15 分钟（232 条快照，每条约 3–4 秒）。

---

### 第二步：拟合系数 + 验证

```bash
python3 graham_calibrate.py \
    --train-csv real_seqlens_measured/measured_data.csv \
    --out-dir graham_calibrate_results_reallog
```

**做了什么**：

1. 加载 `measured_data.csv`，随机 80/20 划分 train/test
2. 在 train 上用 OLS 拟合 graham_linear 和 graham_plus 两个模型
3. 报告 in-sample MAPE 和 holdout MAPE（用固定系数预测 test 集）
4. 将系数保存至 `graham_calibrate_results_reallog/graham_params.csv`，并打印可直接粘贴到调度器的常量

**常用选项**：

| 选项                                 | 说明                                        |
| ------------------------------------ | ------------------------------------------- |
| `--test-split 0.2`                 | 内部划分的测试集比例（默认 0.2）            |
| `--min-bs 52`                      | 过滤真实 log 中 BS 小于该值的低负载样本，<=0 表示不过滤 |
| `--seed 42`                        | 随机划分的随机种子                          |
| `--holdout-csv /path/to/other.csv` | 额外的外部 holdout 集（不参与训练，仅评估） |

**典型输出**：

```
graham_linear    in-sample 9.1%   holdout 9.9%   Δ +0.8%
graham_plus      in-sample 6.7%   holdout 8.5%   Δ +1.8%
```

Δ 越小说明泛化越好（基本无过拟合）。

---

### 第三步：更新到调度器代码

把输出的参数粘贴到：

```
python/sglang/srt/managers/data_parallel_controller.py
```

找到 `self.graham_alpha1` 等四行更新即可。

---

## 其他脚本说明

### `validate_graham_holdout.py` — 跨分布泛化诊断

**用途**：用合成 calibrate 数据做 train，真实 log 数据做 test，诊断"合成标定系数在真实分布上是否失效"。

```bash
python3 validate_graham_holdout.py \
    --calibrate-dir calibrate_results \
    --test-csv wave_sim_results_seq_lens_log_actual/wave_sim_data.csv \
    --out-dir validate_holdout_results
```

同时对多个候选模型（graham_linear、paper 公式、wave_cost 等）报告 in-sample 和 holdout MAPE，并输出残差与各特征的相关性表，方便诊断哪个模型泛化最好。

---

### `calibrate_model.py` — 早期两阶段合成标定（已被 measure_real_seqlens 取代）

**用途**：用人造"1长n短"序列在 GPU 上扫描 (BS, L_sum, IF) 网格，标定论文中的 `α(BS)` 和 `β`。

```bash
python3 calibrate_model.py          # 全流程
python3 calibrate_model.py --exp 1  # 只跑 Phase 1（扫 BS × L_sum，IF=0）
python3 calibrate_model.py --exp 2  # 只跑 Phase 2（扫 BS × IF，固定 L_sum）
```

**局限**：训练数据是人造的"1长n短"分布，对真实多峰分布泛化差（holdout gap 约 7%）。推荐改用 `measure_real_seqlens.py`。

---

### `validate_cost_model.py` — 论文公式结构验证

**用途**：验证原论文公式 `T = α_post × L_sum × (1 + β × IF)` 的结构是否成立，并拟合 β。

```bash
python3 validate_cost_model.py
```

三个子实验：固定 IF 扫 L_sum（验证线性）、固定 L_sum 扫 IF（拟合 β）、随机采样（算 MAPE）。

---

### `fit_physical_model.py` — 物理三参数模型拟合

**用途**：用 calibrate 数据拟合 `T = α₁·L_sum + α₂·waves(BS)·L_max + c₀`，其中 `waves(BS) = ⌈BS × N_kvhead / N_SM⌉`。

```bash
python3 fit_physical_model.py
python3 fit_physical_model.py --data-dir calibrate_results --out-dir fit_results
```

---

### `sim_flashinfer_waves.py` — CTA wave 代价模型仿真比较

**用途**：对多种负载特征（paper 公式、wave_cost、graham_occ、graham_linear 等）做仿真对比，分析哪种特征对不同序列分布（one_long / random / real log）的 MAPE 最低。

```bash
# 用合成分布对比
python3 sim_flashinfer_waves.py --source calibrate --cta-order request_outer

# 用真实 log 分布对比（注意：此时 MAPE 是 in-sample，不代表泛化）
python3 sim_flashinfer_waves.py --source seq-lens-log
```

> **注意**：该脚本报告的 MAPE 是 in-sample（同一份数据既拟合又评估），对多特征模型没有诊断意义。用 `validate_graham_holdout.py` 做正确的 holdout 评估。

---

### `dp_sim.py` — 多策略 DP 调度仿真

**用途**：模拟 N 个 DP rank 各自运行 attention kernel，比较不同调度策略（total_tokens、thresh_dplb、graham_lb）的 step 耗时和负载均衡效果。

```bash
python3 dp_sim.py                         # 全策略，2000 steps
python3 dp_sim.py --strategy graham_lb    # 只跑 graham_lb
python3 dp_sim.py --steps 500 --no-gpu    # 用解析模型快速跑，不需要 GPU
```

---

### `single_step_probe.py` — 单步延迟探针

**用途**：给定各 DP rank 的 batch 组成（人工指定 seq_lens），运行一步 decode，打印实测延迟和各模型的预测值，用于调试和直觉验证。

```bash
python3 single_step_probe.py                      # 全部预设场景
python3 single_step_probe.py --scenario snowball  # 指定场景
python3 single_step_probe.py --list               # 列出可用场景
```

---

### `validate_real_log.py` — 从 server.log 验证论文公式

**用途**：从 SGLang 的 `server.log` 里解析 Decode batch 快照（含 `#token`、`max_seq_len` 等），与论文公式预测对比，计算 MAPE。

```bash
python3 validate_real_log.py --log /path/to/server.log
python3 validate_real_log.py --log /path/to/server.log --min-bs 52 --max-samples 200
```

---

### `analyze_seqlen_latency.py` — 序列长度与延迟相关性分析

**用途**：从 `seq_lens.log` 和 trace profile 中分析 max_seq_len / IF / total_tokens 哪个对 per-rank attention 延迟预测力更强。

```bash
python3 analyze_seqlen_latency.py \
    --log /path/to/seq_lens.log \
    --trace-dir /path/to/profiles/ \
    --out analysis_results
```

---

## GPU 配置（Qwen3-30B-A3B on A800）

脚本里硬编码的 GPU 参数：

| 参数                | 值       |
| ------------------- | -------- |
| `NUM_KV_HEADS`    | 4        |
| `NUM_QO_HEADS`    | 32       |
| `HEAD_DIM`        | 128      |
| `PAGE_BLOCK_SIZE` | 16       |
| `N_SM`            | 108      |
| `DTYPE`           | bfloat16 |

换模型或换 GPU 时需要同步修改这些常量。
