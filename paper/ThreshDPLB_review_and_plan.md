# ThreshDPLB / LenSched 审阅结论与修改建议

## 背景

本审阅针对最新提交 `d665f8589` 中对 `python/sglang/srt/managers/data_parallel_controller.py` 的修改，重点关注：

- `DPBudget` 的新增状态与调度逻辑
- `_dispatch_threshdplb()` 对 `paper/_26EuroSys_LenSched.pdf` 所述方法的实现情况
- 当前实现与论文方法之间的差异
- 为什么当前测试结果可能不佳
- 建议的后续修改方案

本次审阅不涉及代码修改，只记录结论与建议。

---

## 审阅范围

### 代码

- `python/sglang/srt/managers/data_parallel_controller.py:88-209`
- `python/sglang/srt/managers/io_struct.py:1703-1710`
- `python/sglang/srt/managers/scheduler_metrics_mixin.py:587-615`
- `python/sglang/srt/managers/tokenizer_manager.py:1617-1622`

### 论文

- `paper/_26EuroSys_LenSched.pdf`

重点参考论文中的以下设计：

- Threshold-aware load modeling
- TADS（Threshold-Aware Dynamic Scheduling）
- Long-sequence distribution-aware enhancement
- AWTS（Adaptive Window-based TADS）

---

## 总体结论

当前 `ThreshDPLB` 实现已经抓住了论文方法的两个外形特征：

1. 根据阈值把调度分成 pre-threshold / post-threshold 两段
2. 在 post-threshold 阶段采用 min-max 风格的候选 rank 比较

但是，从严格对照论文的角度看，当前实现更准确地说是：

> 一个受 LenSched / TADS 启发的简化近似实现，而不是论文完整方法的复现。

造成这一结论的主要原因有三类：

1. **状态定义没有和论文对齐**
2. **阈值与 penalty 参数没有按论文方式动态化**
3. **论文后续增强模块没有实现**

因此，如果实验是以“论文方法复现”作为目标，当前实现与论文之间仍存在明显距离；如果实验目标只是“做一个 threshold-aware 的启发式调度器”，那么当前版本是一个可运行的初始版本，但还不能期待论文级别的效果。

---

## 当前实现做对了什么

### 1. 引入了分段调度框架

代码：`python/sglang/srt/managers/data_parallel_controller.py:147-209`

当前实现已经明确区分：

- `max_padded_bs < t`：pre-threshold
- `max_padded_bs >= t`：post-threshold

这与论文先判断 `B_max` 是否越过阈值 `τ` 的思路是一致的。

### 2. post-threshold 分支采用了 min-max 思路

代码：`python/sglang/srt/managers/data_parallel_controller.py:174-209`

当前逻辑会：

- 枚举每个 candidate rank
- 模拟新请求被放入该 rank 后的 load
- 计算该情景下的全局最大负载
- 选择让最大负载最小的 rank

这与论文 TADS 的 post-threshold 分支在目标函数层面是一致的。

### 3. 新增了论文所需的两个 worker 侧 load 字段

代码：

- `python/sglang/srt/managers/io_struct.py:1703-1710`
- `python/sglang/srt/managers/scheduler_metrics_mixin.py:590-615`

新增字段：

- `max_seq_len`
- `padded_bs`

这两个字段确实是论文方法所需要的关键统计量，因此这个扩展方向是正确的。

---

## 主要问题与论文偏差

## 1. 阈值 `t` 被硬编码为 52

代码：`python/sglang/srt/managers/data_parallel_controller.py:97`

```python
self.t = 52
```

### 审阅结论

论文中的阈值 `τ` 不是固定常数，而是由以下量决定：

- GPU 的 SM 数量
- 每个 SM 可并发 block 数
- 模型的 KV heads 数
- 实际实现中的安全系数

论文说明中明确提出：

- `τ` 应在系统启动时根据当前硬件与模型计算
- 不应写死为某个经验值

### 影响

如果当前实验环境不是与论文示例完全相同的 GPU / model / backend 组合，那么 `52` 很可能不是正确阈值。阈值错误后：

- pre-threshold / post-threshold 分支切换时机会错误
- penalty 和 min-max 的适用条件都会错位
- 整个调度器行为会系统性偏离论文设计

### 结论

这是一个高优先级问题。

---

## 2. `lambda_val` 被固定为常数 1.0

代码：`python/sglang/srt/managers/data_parallel_controller.py:101`

```python
self.lambda_val = 1.0
```

### 审阅结论

论文中的 `λ` 不是固定超参数，而是动态量：

- `λ = max_k (Load_post(k) - Load_pre(k))`

也就是说，它反映的是“当前系统状态下，跨过阈值带来的最坏负载增量”。论文还说明：

- `λ` 应在 load update 时重算
- 调度时使用最近一次更新得到的值

而当前代码直接把 `λ` 固定为 `1.0`，没有随系统状态变化。

### 影响

这会导致 pre-threshold 分支中“接近阈值时的惩罚项”尺度错误：

- 如果 `1.0` 太小，调度器会过于激进，容易把某个 rank 推过阈值
- 如果 `1.0` 太大，调度器又会过度保守，影响前期负载均衡

### 结论

这是一个高优先级问题，也是当前实现与论文最明显的公式性偏差之一。

---

## 3. 当前使用的 `num_reqs` 不是论文中的 `B(i)`

代码：

- `python/sglang/srt/managers/scheduler_metrics_mixin.py:608-615`
- `python/sglang/srt/managers/data_parallel_controller.py:154-156`

worker 上报：

```python
num_reqs=len(self.running_batch.reqs) + num_waiting_reqs
```

### 审阅结论

论文中的 `B(i)` 表示的是 **当前 batch concurrency / active requests**，用于决定 attention operator 是否进入 threshold 以上的 regime。

但当前 SGLang 上报的 `num_reqs` 包含：

- 当前 running batch
- waiting queues

即：它是“系统 backlog 大小”，不是“当前 attention batch concurrency”。

当前 `_dispatch_threshdplb()` 直接把这个值拿来做 threshold penalty：

```python
denom = max(self.t - 1 - self.total_requests[i], 0) + self.epsilon
```

这在语义上已经偏离论文。

### 影响

某个 rank 的 waiting queue 很长，并不代表当前 decode attention 正在以同样 batch size 执行。用这个值代替论文中的 `B(i)`，会造成：

- threshold proximity 判断被污染
- pre-threshold penalty 项失真
- 可能过早或过度惩罚某些 rank

### 结论

这是一个高优先级问题。

---

## 4. 当前使用的 `num_tokens` 不是论文中的 `L_sum`

代码：`python/sglang/srt/managers/scheduler_metrics_mixin.py:587-615`

当前 `num_tokens` 会累计：

- running batch 的 token 量
- waiting queues 的 token 量

### 审阅结论

论文中的 `L_sum` 是 active batch 的总 sequence length，它建模的是 **当前 attention layer latency**。

当前实现把 waiting queue 也算进 `num_tokens` 后，优化目标变成了：

- 更像是在平衡“系统 backlog”
- 而不是在平衡“当前 decode attention 的实际负载”

### 影响

这会同时污染：

- pre-threshold 的 `Load_pre`
- post-threshold 的 `Load_post`
- `mean_seq_len`
- `IF`

也就是说，当前调度器虽然写出了论文的公式外形，但代入的 load state 已经不是论文里的那个量。

### 结论

这是一个高优先级问题。

---

## 5. pre-threshold 分支是“形似”，不是“严格等价”

代码：`python/sglang/srt/managers/data_parallel_controller.py:147-163`

```python
score = self.alpha_pre * (self.total_tokens[i] + input_len) + self.lambda_val / denom
```

### 审阅结论

这一段显然是在实现论文 pre-threshold 的 score：

- 第一项是 base load
- 第二项是接近阈值时的 penalty

从结构上说，这个方向是正确的。

但由于以下量都没有对齐论文：

- `L_sum`
- `B(i)`
- `λ`
- `τ`

所以当前实现只是“外形相似”，并不是论文 Eq. (7) 的严格实现。

### 结论

这一段是可保留的骨架，但需要把输入状态和参数机制整体修正后，才能真正接近论文。

---

## 6. post-threshold 分支目标函数正确，但 load model 输入仍然不对

代码：`python/sglang/srt/managers/data_parallel_controller.py:164-209`

### 审阅结论

当前实现里：

- `mean_seq_len = total_tokens / total_requests`
- `IF = max_seq_len / mean_seq_len - 1`
- `score = alpha_post * total_tokens * (1 + beta * IF)`

然后对每个 candidate 做模拟，并选择使全局最大负载最小的 rank。

这在结构上与论文 post-threshold 的 TADS 非常接近。

问题不在优化目标，而在输入状态：

- `total_tokens` 混入 waiting queue
- `total_requests` 混入 waiting queue
- `max_seq_len` 只来自 running batch，而分母又混入 waiting queue，统计口径并不一致

### 影响

这会让：

- `mean_seq_len` 变小或变大都可能失真
- `IF` 的大小不可控
- post-threshold score 和真实 attention latency 的相关性下降

### 结论

这一段也属于“优化框架是对的，但 load model 输入没对齐论文”。

---

## 7. 没有实现论文的 Long-sequence distribution-aware 增强

### 审阅结论

论文在基础版 TADS 之后，进一步指出：

- 仅靠 `IF` 还不够
- 当多个 long requests 聚集在同一 GPU 上时，会出现更严重的 HBM / L2 contention
- 因此需要对 long requests 做专门的分布控制

论文要求维护两个额外状态：

- `K(i)`：当前 rank 上的 long request 数量
- `S_long(i)`：当前 rank 上 long request 总长度

对于 long requests，post-threshold 时优先选择：

1. `K(i)` 最小的 rank
2. 若相同，再看 `S_long(i)` 最小的 rank

### 当前代码情况

当前实现中没有：

- long/short request 分类
- `K(i)` / `S_long(i)` 跟踪
- post-threshold 中对 long requests 的单独处理

### 影响

如果测试流量包含明显 long-tail 请求，当前实现依然可能把多个长请求堆到同一 rank 上，导致：

- GPU 间 straggler 更严重
- IF 虽然能部分表达 skew，但不能直接避免 long request 聚集

### 结论

这意味着当前实现只停留在论文基础设计，没有实现论文的增强版设计。

---

## 8. 没有实现 AWTS（窗口收集 + LPT + 预测状态修正）

### 审阅结论

论文明确指出，在 bursty traffic 下，多个请求会在同一 load snapshot 下被连续调度，从而出现：

- stale state
- cascade misallocation
- 重复把请求打到同一个“看起来最轻”的 rank 上

为了解决这个问题，论文提出 AWTS，包括：

- 窗口收集
- 按长度降序排序（LPT）
- 在窗口内做 predicted-state correction
- 根据到达率动态调整窗口大小

### 当前代码情况

当前 DataParallelController 仍然是逐请求即时调度：

- `event_loop()` 里收到请求就 dispatch
- 没有窗口缓存
- 没有 LPT 重排
- 没有窗口级 predicted-state snapshot

当前实现里唯一接近“局部状态修正”的，是 dispatch 后做的 heuristic：

```python
self.total_requests[target_rank] += 1
self.total_tokens[target_rank] += len(req.input_ids)
```

但这只是单请求级的本地补丁，远达不到论文 AWTS 的效果。

### 影响

在 bursty traffic 或较长的 load report interval 下，当前实现会非常容易被 stale state 影响。

### 结论

这是论文方法中缺失的关键部分，也是测试效果不佳的重要可能原因之一。

---

## 9. `input_len = len(req.input_ids)` 的语义需要再确认

代码：`python/sglang/srt/managers/data_parallel_controller.py:142`

```python
input_len = len(req.input_ids)
```

### 审阅结论

论文中的 `l_new` 表示的是新请求当前 sequence length。

而在 SGLang 当前路径中，`req.input_ids` 的语义需要再确认：

- 它是新进入 decode controller 的 prompt 长度？
- 还是当前该请求的真实 sequence length？
- 是否与 worker 端统计的 `req.seqlen` 严格一致？

如果这两者不是同一语义，那么 dispatch 阶段的预测量和 worker 侧的状态量将处于不同坐标系。

### 结论

这是一个中优先级风险点，建议在后续修改前先统一语义。

---

## 10. `alpha_pre / alpha_post / beta` 缺少当前环境的重新标定

代码：`python/sglang/srt/managers/data_parallel_controller.py:98-100`

```python
self.alpha_pre = 1.4455e-6
self.alpha_post = 1.4229e-6
self.beta = 0.1234
```

### 审阅结论

论文要求这些参数通过 offline benchmarking + regression 拟合得到，而不是作为通用常数直接移植。

如果当前实验环境和参数来源环境不一致（模型、GPU、backend、kernel 配置不同），那么这些系数可能会明显失效。

### 结论

这是一个中优先级问题。若前面的状态定义问题不修复，即使重标定这些参数，也无法根治效果问题；但在前述问题修复后，这一步仍然是必要的。

---

## 为什么当前测试结果可能不佳

基于上述审阅，当前结果不佳最可能由以下几项共同导致。

### 第一优先级

1. `num_reqs` / `num_tokens` 混入 waiting queue，负载统计口径与论文不一致
2. `lambda_val` 固定为 1.0，没有动态反映 regime transition 的代价
3. `t` 固定为 52，没有根据当前 GPU / model 配置调整

### 第二优先级

4. post-threshold 没有实现 long-sequence aware 分布控制
5. 完全缺失 AWTS，burst 情况下容易被 stale state 打爆

### 第三优先级

6. `input_len` 的语义可能与 worker 侧 `seqlen` 不一致
7. `alpha_pre / alpha_post / beta` 未按当前环境重新拟合

---

## 关于 `TOTAL_REQUESTS` 与 `TOTAL_TOKENS` 效果接近的补充分析

在测试中观察到：

- `TOTAL_REQUESTS`（按每个 GPU 的请求数均衡）
- `TOTAL_TOKENS`（按每个 GPU 的 token 数均衡）

两者效果差距不大，甚至接近。这一现象在理论上并不理想，因为如果 token 数能够更准确反映 attention 负载，那么 `TOTAL_TOKENS` 通常应优于 `TOTAL_REQUESTS`。结合当前代码实现，造成两者效果接近的原因主要有以下几类。

### 1. 当前 `TOTAL_TOKENS` 没有把新请求的 token 增量即时计入本地预算

代码：

- `python/sglang/srt/managers/data_parallel_controller.py:129-132`
- `python/sglang/srt/managers/data_parallel_controller.py:650-663`

当前 `DPBudget.dispatch()` 在所有策略下都会做本地 heuristic update：

```python
self.total_requests[target_rank] += 1
if req and hasattr(req, 'input_ids'):
    self.total_tokens[target_rank] += len(req.input_ids)
```

但 `TOTAL_TOKENS` 调用时并没有把 `req` 传入：

```python
target_worker = self.dp_budget.dispatch(LoadBalanceMethod.TOTAL_TOKENS)
```

这意味着：

- `TOTAL_REQUESTS` 每分配一个请求，本地会立刻 `+1 request`
- `TOTAL_TOKENS` 每分配一个请求，本地虽然也会 `+1 request`，但不会立刻 `+token`
- 因此在两个 worker load update 之间，`TOTAL_TOKENS` 使用的 token 视图基本是旧快照

在 bursty traffic 或较长 load report interval 下，这会导致 `TOTAL_TOKENS` 退化为：

- 基于旧 token snapshot 做决策
- 当 token state 相同或陈旧时，再用 request state 间接拉平

### 结论

这是造成两者效果接近的第一优先级原因，也是最直接的实现问题。

---

### 2. 当前 `num_reqs` 与 `num_tokens` 的统计口径会让两者天然高度相关

代码：

- `python/sglang/srt/managers/scheduler_metrics_mixin.py:569-588`
- `python/sglang/srt/managers/scheduler_metrics_mixin.py:608-615`

当前 worker 上报的 load 是：

- `num_reqs = len(running_batch.reqs) + num_waiting_reqs`
- `num_tokens = running_tokens + waiting_queue_tokens`

也就是说，当前两种策略比较的都不是纯 active batch，而是“running + waiting”的混合状态。

这会产生一个后果：

- 请求数多的 rank，通常 token 也多
- 请求数少的 rank，通常 token 也少

因此：

- `TOTAL_REQUESTS` 平衡的是 backlog 大小
- `TOTAL_TOKENS` 平衡的也是 backlog 大小，只是换了另一个高度相关的量

当 workload 没有极端长尾时，这两个指标本来就会非常接近。

### 结论

即使 `TOTAL_TOKENS` 没有实现 bug，在当前统计口径下，它也未必会显著优于 `TOTAL_REQUESTS`。

---

### 3. 当前 `TOTAL_TOKENS` 平衡的是“系统总 token backlog”，而不是纯 attention active load

代码：

- `python/sglang/srt/managers/scheduler_metrics_mixin.py:576-588`

从论文和 attention latency 建模角度看，更理想的 token-aware 调度应该关注：

- 当前 running batch 的 active token 总量

而当前实现使用的是：

- running batch token
- 加上 waiting queues token

这意味着 `TOTAL_TOKENS` 现在更像是在优化：

- 系统堆积量

而不是：

- 当前 GPU decode attention 的真实工作量

### 结论

这会削弱 `TOTAL_TOKENS` 相比 `TOTAL_REQUESTS` 的理论优势。

---

### 4. benchmark workload 本身也可能让两者差距变小

代码：

- `python/sglang/bench_threshdplb.py:3696-3764`
- `python/sglang/bench_threshdplb.py:676-686`
- `python/sglang/bench_threshdplb.py:1413-1516`

当前 benchmark 支持多种数据集，但如果主要测试的是以下几类场景：

- `random`
- 固定 `random_input_len` / `random_output_len`
- `random_range_ratio` 较小
- 输出长度基本一致

那么请求之间的 token 差异本来就不会特别大。此时：

- 按请求数均衡
- 按 token 数均衡

从负载角度会天然接近。

反过来说，`TOTAL_TOKENS` 更容易显现优势的场景通常是：

- 输入长度明显长尾
- 长短请求混跑
- bursty arrival
- attention latency 确实主要受 sequence length 差异驱动

### 结论

如果当前实验使用的 workload 不够长尾，`TOTAL_TOKENS` 和 `TOTAL_REQUESTS` 接近并不奇怪。

---

### 5. `TOTAL_TOKENS` 的策略优势目前同时被“实现问题”和“统计口径问题”双重削弱

综合来看，当前 `TOTAL_TOKENS` 之所以没有明显优于 `TOTAL_REQUESTS`，并不是单一原因，而是至少叠加了两层影响：

1. **实现层面**：没有即时把 `req` 的 token 增量记入预算，导致 token-aware heuristic 弱化
2. **建模层面**：`num_tokens` 统计的是 running + waiting 的 backlog，而不是纯 active attention load

这两层叠加后，`TOTAL_TOKENS` 在当前代码里并不是“真正意义上的 token-aware load balancing”，而更像是：

- 基于陈旧 token snapshot 的近似 backlog balancing

因此它的收益被明显压缩。

---

### 对这一现象的最终判断

当前观察到 `TOTAL_REQUESTS` 与 `TOTAL_TOKENS` 效果相差不多，是可以解释的，且与当前实现一致。最可能的原因排序如下：

#### 第一优先级

1. `TOTAL_TOKENS` 调用 `dispatch()` 时未传入 `req`，导致 token heuristic update 不生效
2. `num_reqs` / `num_tokens` 都混入 waiting queue，二者天然高度相关

#### 第二优先级

3. benchmark workload 的长度分布不够长尾
4. 输出长度设置较固定，进一步降低了 per-request token 差异

#### 第三优先级

5. 在 bursty traffic 下，即使是 token-aware 策略，若 state update 不及时，也会快速退化

---

### 对后续修改的直接建议

如果希望先验证 `TOTAL_TOKENS` 是否应该优于 `TOTAL_REQUESTS`，建议优先做两个最小改动：

1. 在 `total_tokens_scheduler()` 中把 `req` 传给 `dispatch()`，使 token heuristic update 生效
2. 拆分 active token 与 waiting token，先用 active token 做 `TOTAL_TOKENS` 的调度输入

如果做完这两步后，`TOTAL_TOKENS` 仍然几乎不优于 `TOTAL_REQUESTS`，那就更可能说明：

- 当前 workload 的长度分布不足以体现 token-aware 优势
- 或者 attention latency 并不主要由当前所用的 token 统计量决定

---

## 建议的修改方案

下面给出一个分阶段、可落地的修改建议。目标不是一次性把论文所有组件都塞进去，而是按收益优先级逐步对齐。

---

## 方案一：最小可行修正（建议优先做）

目标：先把当前实现从“启发式近似”修正到“接近论文基础版 TADS”。

### 修改点 A：拆分 active load 与 queue load

建议：不要直接用当前 `GetLoadReqOutput.num_reqs / num_tokens` 作为论文 load model 的输入。

至少需要区分：

- `active_num_reqs`
- `active_num_tokens`
- `num_waiting_reqs`
- `waiting_num_tokens`

建议做法：

- 新增字段，而不是复用已有字段语义
- `DPBudget` 内部专门使用 active 版本的统计量参与论文 load model
- queue 统计量如果需要，可以保留给其他启发式或 debug 使用

### 修改点 B：动态计算阈值 `τ`

建议：

- 在初始化阶段基于当前 GPU + model + attention backend 计算 `τ`
- 至少不要把 `52` 写死在 `DPBudget` 里

如果短期内实现不了论文精确公式，也建议至少：

- 通过 backend 能力探测 / 配置读取 / 一次微基准确定当前阈值
- 把阈值变成 startup-time 计算结果而不是常数

### 修改点 C：动态更新 `λ`

建议：

- 在 `update_budget()` 中根据当前所有 rank 的 state 计算：
  - `Load_pre(k)`
  - `Load_post(k)`
  - `lambda_val = max(Load_post(k) - Load_pre(k))`
- dispatch 过程中直接复用最近一次更新好的 `lambda_val`

### 修改点 D：统一 `input_len` 与 worker 侧 `seqlen` 语义

建议：

- 明确 dispatch 端用的 `input_len` 是否应等于 worker 侧的 `req.seqlen`
- 如果不是，就引入一个统一的“当前请求长度”字段，避免两边 load model 量纲不一致

### 修改点 E：先不改调度骨架，只替换输入状态

当前 `_dispatch_threshdplb()` 的整体骨架可以保留：

- pre-threshold：`argmin Score_pre`
- post-threshold：`argmin max Load_post`

但必须先把参与计算的状态量换成与论文一致的 active batch 统计。

---

## 方案二：实现论文增强版 post-threshold long-sequence 逻辑

目标：解决 TADS 基础版对 long request 聚集不敏感的问题。

### 建议新增状态

在 `DPBudget` 中新增：

- `long_req_counts[i]` 对应论文 `K(i)`
- `long_req_total_tokens[i]` 对应论文 `S_long(i)`

### 建议新增逻辑

当：

- 系统已处于 post-threshold
- 且 `l_new >= L_long`

则优先按以下规则分配：

1. `K(i)` 最小
2. 若相同，则 `S_long(i)` 最小
3. 若还相同，可再用当前 `B(i)` 做 tie-break

### `L_long` 建议

先不要做复杂自适应，可用简单可控方案：

- 固定阈值
- 或者 `3x ~ 5x` 当前 mean sequence length
- 或者当前 active requests 的 P90 / P95

建议先用一个简单版本上线验证，再决定是否做动态 percentile。

---

## 方案三：实现 AWTS（建议在基础版稳定后再做）

目标：解决 bursty traffic + stale load snapshot 问题。

### 最小实现建议

先做一个简化 AWTS，而不是直接上论文完整版：

1. 增加一个短窗口 buffer
2. 当一个 polling cycle 内收集到多个请求时：
   - 按 `input_len` 降序排序
   - 用当前 state 复制一个 predicted snapshot
   - 在 snapshot 上逐个调用 TADS
   - 每次分配后即时更新 snapshot
3. 最后再按最终结果发给对应 worker

### 暂时可以不做的部分

第一版可以先不做：

- EWMA arrival rate
- 自适应窗口大小
- latency budget 约束

先固定一个小窗口，比如：

- `W = 4` / `8` / `2 * dp_size`

验证窗口级 state correction 是否已经显著改善结果。

---

## 方案四：重新做参数标定

目标：让 `alpha_pre / alpha_post / beta` 真正适配当前环境。

建议流程：

1. 固定模型、GPU、attention backend
2. 构造 synthetic batch
3. 覆盖 pre-threshold 与 post-threshold 两个 regime
4. 测量 decode attention latency
5. 重新拟合：
   - `alpha_pre`
   - `alpha_post`
   - `beta`
6. 将参数按环境保存，而不是直接写死通用值

在前述状态定义修复完成前，这一步的收益有限；但在状态对齐后，这一步很重要。

---

## 推荐的实施顺序

### Phase 1：先把基础版 TADS 做对

1. 拆 active / waiting 统计
2. 动态计算 `τ`
3. 动态计算 `λ`
4. 统一 `input_len` 语义
5. 保留现有 `_dispatch_threshdplb()` 骨架

### Phase 2：加论文增强版 post-threshold

6. 新增 `K(i)` / `S_long(i)`
7. 对 long requests 做专门分流

### Phase 3：解决 burst 问题

8. 实现简化版 AWTS
9. 再逐步演进到论文里的 adaptive window sizing

### Phase 4：参数标定与实验回归

10. 重新拟合 `alpha_pre / alpha_post / beta`
11. 做消融实验：
   - 仅 TADS
   - TADS + dynamic λ / τ
   - TADS + long-sequence aware
   - TADS + AWTS

---

## 建议补充的实验与观测指标

为了判断问题究竟出在哪一层，建议在修改前后对以下指标做对比。

### 核心调度指标

- 每个 dp rank 的 active batch size
- 每个 dp rank 的 active token sum
- 每个 dp rank 的 max seq len
- 每个 dp rank 的 long request count
- rank 间 max/min load ratio

### regime 相关指标

- 每轮 dispatch 时的 `B_max`
- 进入 post-threshold 的比例
- 因单个 rank 越阈值导致全局切换的次数

### 结果指标

- decode latency / step latency
- end-to-end latency
- throughput
- straggler rank 占比
- burst 场景下连续命中同一 rank 的次数

### 消融建议

- Round-Robin
- Min-Request
- Min-Token
- 当前 ThreshDPLB
- 修正后的基础版 TADS
- TADS + long-sequence aware
- TADS + AWTS

---

## 最终结论

当前 `ThreshDPLB` 的实现可以视为：

- 一个 **有正确方向感的初版实现**
- 但还不是论文 `LenSched` 的完整实现

最关键的问题不是 score 公式外形，而是：

1. **调度输入状态没有和论文对齐**
2. **阈值与 penalty 机制没有动态化**
3. **论文后续增强模块没有落地**

因此，当前测试结果不佳并不意外。

如果目标是尽快得到更接近论文的实验结果，建议优先完成：

- active / waiting 状态拆分
- `τ` 动态化
- `λ` 动态化

在此基础上，再逐步加入：

- long-sequence distribution-aware enhancement
- AWTS
- 参数重标定

这样能以最小改动先验证：问题到底出在“实现偏差”，还是论文方法本身在当前工作负载下收益有限。
