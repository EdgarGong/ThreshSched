# 当前测试脚本的重新评估结论

## 背景

本文件记录基于以下两个测试脚本的重新评估结论：

- `fake_decode.sh`
- `bench_0312.sh`

目标是回答三个问题：

1. 这两个脚本当前到底在测试什么
2. 为什么基于这两个脚本得到的结论可能有偏差
3. 接下来代码修改方案是否需要调整优先级

本文件是对前述 `ThreshDPLB` 审阅文档的补充，但单独成文，重点只放在测试设置本身，而不重复全部论文对照内容。

---

## 一、两个脚本当前实际在做什么

## 1. `bench_0312.sh`

脚本内容：

```bash
python3 -m sglang.bench_serving \
  --backend sglang \
  --dataset-name random \
  --dataset-path /ssd/gpy/datasets/sharegpt/ShareGPT_V3_unfiltered_cleaned_split.json \
  --num-prompts 1000 \
  --random-input-len 256 \
  --random-output-len 512 \
  --random-range-ratio 1.0 \
  --request-rate 20 \
  --port 30000
```

### 关键结论

这个脚本虽然写的是 `dataset-name random`，但在当前参数下，请求长度实际上几乎是固定的：

- 输入长度：256
- 输出长度：512
- `random-range-ratio = 1.0`

而 `compute_random_lens()` 的实现是：

```python
np.random.randint(max(int(full_len * range_ratio), 1), full_len + 1, size=num)
```

当 `range_ratio = 1.0` 时：

- 输入长度只能取 `256`
- 输出长度只能取 `512`

所以这个“random”数据集在当前脚本下，**并不是长短混合的随机分布**，而是近似所有请求长度都一样。

### 这意味着什么

当前 benchmark 更像是在测试：

- 固定长度请求在一定 request rate 下的吞吐与延迟表现

而不是在测试：

- 不同长度请求混合下，负载均衡策略是否能更好地平衡 attention 负载

---

## 2. `fake_decode.sh`

脚本内容：

```bash
python3 -m sglang.launch_server \
        --model-path /ssd/gpy/models/Qwen3-30B-A3B-Instruct-2507    \
        --host 0.0.0.0  \
        --port 30000 \
        --dp 4 --ep 4 --tp 4 \
        --enable-dp-attention \
        --enable-dp-lm-head \
        --mem-fraction-static=0.9 \
        --disable-radix-cache \
        --attention-backend flashinfer \
        --decode-log-interval 100 \
        --disaggregation-mode decode \
        --disaggregation-transfer-backend nixl \
        --disaggregation-decode-enable-fake-auto \
        --load-balance-method round_robin
```

### 关键结论

这个脚本启动的不是普通 unified serving，而是：

- decode-only 模式
- DP + EP + TP 并行
- `enable_dp_attention`
- fake auto decode disaggregation
- `flashinfer` attention backend

也就是说，当前测试环境不是一个“完整线上路径”的普通服务，而更像是：

- **decode controller 内部 DP rank 分发表现**
- 外加 fake-auto bootstrap / decode disaggregation 队列行为

### 这意味着什么

当前测试结果不只是由 DP load balancing 决定，还会被以下因素影响：

- decode-only 流水线本身的等待队列
- fake auto bootstrap room 的自动分配
- decode prealloc / transfer queue 的排队情况
- disaggregation 路径下的 waiting load 统计

因此当前实验结果不能简单等同于：

- 论文里的 DP attention active load balance 效果

---

## 二、为什么基于这两个脚本的测试结论容易失真

## 1. 当前 workload 天然压缩了 `TOTAL_REQUESTS` 与 `TOTAL_TOKENS` 的差异

在 `bench_0312.sh` 中：

- 每个请求输入长度固定 256
- 每个请求输出长度固定 512

因此每个请求的 token 贡献几乎相同。

这意味着：

- `TOTAL_REQUESTS`：本质上按“请求数”均衡
- `TOTAL_TOKENS`：本质上按“请求数 × 常数 token”均衡

在这种情况下，二者理论上本来就应该接近。

### 结论

如果当前测试看到 `TOTAL_REQUESTS` 与 `TOTAL_TOKENS` 效果相差不大，这并不能说明 token-aware 策略无效，首先更可能说明：

- 当前 workload 根本没有提供足够的长度异质性来拉开两者差距

---

## 2. 当前测试不适合验证 LenSched / ThreshDPLB 的核心收益

LenSched 论文真正想解决的问题包括：

- request length 异质性
- threshold crossing
- post-threshold 的 intra-batch length imbalance
- long request 聚集导致的 contention
- burst traffic 下 stale snapshot 带来的级联误分配

而当前测试脚本中：

- 请求长度几乎固定
- 没有显式 long-tail 混合
- 不容易制造长请求 / 短请求聚集问题
- 不适合触发 IF 差异
- 不适合触发 long-sequence distribution-aware 优势

### 结论

当前这套脚本更适合检查：

- 算法是否有明显副作用
- 是否有明显实现 bug
- 不同调度策略在“等长请求”下是否行为稳定

但不适合回答：

- ThreshDPLB 是否优于 TOTAL_TOKENS
- TOTAL_TOKENS 是否应显著优于 TOTAL_REQUESTS
- long-sequence aware / AWTS 是否必要

---

## 3. `decode + fake_auto` 模式让实验结果更偏向“队列行为”，而不是论文中的 active batch 负载

当前 load 统计里，worker 上报的是：

- running batch
- waiting queue
- decode prealloc queue
- decode transfer queue
- retracted queue

也就是说，当前调度器看到的是：

- **decode pipeline backlog 的混合 load**

而不是：

- 纯粹的 active attention batch load

在 decode-only fake_auto 模式下，这种偏差会比普通 unified serving 更明显。

### 结论

因此当前测试更容易体现的是：

- 当前 load metric 是否能平衡 disaggregation pipeline backlog

而不是：

- attention layer latency 建模是否准确

---

## 4. 当前实验结果更适合用来暴露“统计口径问题”，而不是评价论文设计本身

从这两个脚本的组合来看，当前实验最能说明的是：

- 现有 `num_reqs / num_tokens` 的定义会不会把不同策略都拉向同一类 backlog balancing
- waiting queue 混入 load 后会不会掩盖 active batch 差异
- token-aware 策略在固定长度 workload 下为什么不会有优势

### 结论

当前实验更适合作为：

- 对现有实现与 load metric 的反向检验

而不适合作为：

- 对 LenSched 论文方法有效性的最终证据

---

## 三、基于这两个脚本，对当前代码问题的重新判断

结合这两个脚本，我对“当前代码测试为什么有问题”的判断如下。

## 1. 测试脚本本身就是问题的一部分

这是最重要的新结论。

之前我们把重心更多放在代码实现偏差上，但结合脚本后可以确认：

- 当前测试脚本本身就在压缩不同策略之间的差异
- 即使代码完全正确，这套测试也未必能把 `TOTAL_TOKENS` / `ThreshDPLB` 的优势测出来

### 结论

后续不能只改代码，不改测试。

---

## 2. `TOTAL_TOKENS` 当前仍有实现层面的弱化问题，但它不是当前现象的唯一主因

当前代码里，`TOTAL_TOKENS` 在调度时没有把 `req` 传入 `dispatch()`，因此本地 token heuristic update 不生效。

这当然是问题。

但是结合当前 `bench_0312.sh` 的 workload：

- 每个请求 token 长度本来就几乎一样

所以即使修了这个问题，`TOTAL_TOKENS` 也未必会在这套测试里明显优于 `TOTAL_REQUESTS`。

### 结论

这个实现问题仍然应该修，但不能把它当作解释当前实验现象的唯一核心原因。

---

## 3. active / waiting 统计不分离，仍然是当前设计中最根本的问题之一

这条结论在看完脚本后反而更强了。

因为当前环境是：

- decode-only
- fake_auto
- disaggregation queue 很重要

在这种环境下，如果 `num_reqs / num_tokens` 继续把 waiting queues 混在一起，那么：

- 所有策略更像是在平衡 pipeline backlog
- 而不是在平衡 active attention load

### 结论

如果目标是验证论文方法或 token-aware 策略，active / waiting 拆分仍然是最关键的代码修改方向之一。

---

## 四、接下来代码修改方案是否需要调整

答案是：**需要调整，而且要把“改测试”放到和“改代码”同等重要的位置。**

---

## 新的优先级建议

## 第一优先级：先修改测试方案

在当前 `bench_0312.sh` 基础上，不建议继续用以下设置判断算法优劣：

- `dataset-name random`
- `random-range-ratio 1.0`

因为这会生成固定长度请求，无法区分 token-aware / threshold-aware 策略。

### 建议改法

优先改成下面几类 workload 之一：

1. `random-range-ratio < 1.0`
   - 例如 `0.2`、`0.5`
   - 让 input/output 长度真正产生分布

2. 使用更长尾的 workload
   - 例如 `mixed-long-tail`
   - 或者自定义长短混合数据集

3. 保持总 token 接近，但拉大单请求长度差异
   - 这样更容易区分 request-aware 与 token-aware

---

## 第二优先级：拆分 active / waiting 统计

建议修改 load 上报与 `DPBudget` 使用方式：

- `active_num_reqs`
- `active_num_tokens`
- `waiting_num_reqs`
- `waiting_num_tokens`

后续所有真正与 attention latency 建模相关的策略，都优先使用 active 版本的状态。

### 结论

这是最值得优先改的代码层修改。

---

## 第三优先级：修复 `TOTAL_TOKENS` 的即时 token update 问题

建议在 `total_tokens_scheduler()` 中把 `req` 传给 `dispatch()`。

这一步改动很小、也应该做，但在当前测试脚本不变的情况下，收益未必能立即通过实验体现出来。

### 结论

应该修，但不要把它误当成当前实验现象的唯一解释。

---

## 第四优先级：暂缓更复杂的 LenSched 增强实现

在当前测试还不能有效区分策略之前，不建议立刻投入大量工程量去实现：

- long-sequence distribution-aware enhancement
- AWTS

原因不是这些不重要，而是：

- 当前 workload 还测不出它们的价值
- 先做，容易“改很多，看不出差别”

### 结论

应先把：

- workload
- load 统计口径
- 基础 token-aware 实现

这三件事理顺，再进入更复杂的论文增强部分。

---

## 五、最终结论

基于 `fake_decode.sh` 和 `bench_0312.sh` 的重新评估，可以得到如下最终判断：

1. 当前测试结果之所以“看不出策略差异”，**测试脚本本身就是重要原因之一**。
2. `bench_0312.sh` 在当前参数下生成的是近似固定长度请求，不适合验证 `TOTAL_TOKENS` 或 `ThreshDPLB` 的优势。
3. `fake_decode.sh` 使用 decode-only fake_auto disaggregation 模式，会让实验结果更偏向 pipeline backlog 行为，而不是论文中的 active attention load。
4. 因此，当前实验更适合暴露现有 load 统计口径的问题，而不适合作为判断论文方法有效性的最终依据。
5. 接下来的工作应当调整优先级：
   - 先改测试
   - 再改 active / waiting load 统计
   - 再修 `TOTAL_TOKENS` 的实现弱化问题
   - 最后再做更复杂的 LenSched 增强实现

---

## 建议的下一步

如果要继续推进，我建议按下面顺序执行：

### 第一步：改 benchmark

把 `bench_0312.sh` 改成能真正制造长度异质性的 workload。

### 第二步：改 load 上报

拆 active / waiting 统计。

### 第三步：修基础实现问题

让 `TOTAL_TOKENS` 在 dispatch 时真正吸收当前请求的 token 增量。

### 第四步：重新比较

重新比较：

- `TOTAL_REQUESTS`
- `TOTAL_TOKENS`
- `ThreshDPLB`

在这一步之后，再判断是否继续投入 long-sequence aware 和 AWTS 的实现。
