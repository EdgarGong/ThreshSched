# Mooncake Profiling 实验流程

本文档记录 Mooncake load-balance profiling 实验的完整流程。该文档是独立说明文件，不替代也不修改 `README.md`。

## 实验目标

针对某一种 load-balance method 启动 decode server，运行 Mooncake benchmark，收集 4 个 DP 的 PyTorch trace，生成标准 DP imbalance 图。确认图和 summary 生成成功后，再停止 benchmark 和 server。

常用方法包括：

- `total_tokens`
- `total_requests`
- `thresh_dplb`

## 当前脚本输入

`pytorch_trace.sh` 会向 `/start_profile` 发送请求，具体参数以脚本当前内容为准。编写本文档时，关键参数为：

```json
{
  "start_step": 5000,
  "num_steps": 5000,
  "activities": ["GPU"],
  "merge_profiles": false
}
```

`bench_mooncake.sh` 控制 Mooncake workload 和 request rate。编写本文档时，默认值为：

```bash
TRACE_FILE="${1:-conversation_trace_max_30000_x10.jsonl}"
--request-rate 65
```

如果刚修改过脚本，跑实验前应先确认这两个脚本里的参数。

## 启动一次实验

使用带时间戳的新目录，避免覆盖旧结果。

```bash
cd /Your_Work_Path/

RUN_NAME=mooncake/total_requests_alltraces_$(date +%Y%m%d_%H%M%S)

PATH=/Your_Work_Path/miniconda3/envs/sgl/bin:$PATH \
zsh myscripts/fake_decode.sh "$RUN_NAME" total_requests
```

如果要跑 `total_tokens`，只需要修改最后一个 method 参数：

```bash
PATH=/Your_Work_Path/miniconda3/envs/sgl/bin:$PATH \
zsh myscripts/fake_decode.sh "$RUN_NAME" total_tokens
```

`fake_decode.sh` 会把当前实验目录写入：

```bash
/Your_Work_Path/tmp/.latest_run_dir
```

等待 `server.log` 中出现：

```text
The server is fired up and ready to roll!
```

出现该行后说明 server ready。

## 启动 Profiling 和 Benchmark

server ready 后，启动 profiling：

```bash
PATH=/Your_Work_Path/miniconda3/envs/sgl/bin:$PATH \
zsh myscripts/pytorch_trace.sh
```

然后启动 Mooncake benchmark：

```bash
PATH=/Your_Work_Path/miniconda3/envs/sgl/bin:$PATH \
HOST=127.0.0.1 \
zsh myscripts/bench_mooncake.sh
```

benchmark 不需要自然跑完。profiling trace 完整导出并成功画图后，应主动停止 benchmark 和 server。

## 监控 Trace 是否完整

令 `DIR` 指向本次实验目录：

```bash
DIR=/Your_Work_Path/tmp/20260515/mooncake/your_run_dir
LOG="$DIR/server.log"
```

查看 profiling 状态：

```bash
rg "DP[0-3].*Stop profiling|DP[0-3].*Profiling done" "$LOG"
```

列出 trace 文件：

```bash
find "$DIR" -maxdepth 1 -type f -name '*.trace.json.gz' -printf '%f\n' | sort
```

最重要的一点：不能只看到 4 个 `.trace.json.gz` 文件名就开始解析。文件名出现时，gzip 文件可能还没有写完。必须检查 4 个 gzip 文件都完整：

```bash
for f in "$DIR"/*.trace.json.gz; do
  gzip -t "$f" && echo OK "$(basename "$f")"
done
```

只有 4 个 DP 的 trace 都通过 `gzip -t` 后，才进入解析画图步骤。

## 生成标准图

运行标准解析脚本：

```bash
PATH=/Your_Work_Path/miniconda3/envs/sgl/bin:$PATH \
python3 myscripts/plot_batchprefill_dp_imbalance.py \
  --trace-dir "$DIR"
```

预期输出：

```bash
$DIR/batchprefill_dp_imbalance_curve.png
$DIR/batchprefill_dp_imbalance_summary.txt
```

## 停止 Benchmark 和 Server

只有在图和 summary 都生成成功后再停止。

推荐顺序：

1. 先用 Ctrl-C 停止 benchmark。
2. 再用 Ctrl-C 停止 server。
3. 最后确认没有实验相关进程残留。

进程检查：

```bash
ps -eo pid,ppid,stat,cmd | \
  rg 'sglang\.launch_server|bench_serving_dplb|fake_decode|bench_mooncake' || true
```

如果 Ctrl-C 后 benchmark 短暂残留，可以补一次：

```bash
pkill -INT -f 'python3 -m sglang.bench_serving_dplb' || true
```

## 常见问题和注意事项

- `Stop profiling...` 不是完成条件。该日志之后还需要一段时间导出 trace。
- 看到 4 个 `.trace.json.gz` 文件名也不是完成条件。必须对 4 个文件全部运行 `gzip -t`。
- 如果解析太早，常见错误是：

  ```text
  EOFError: Compressed file ended before the end-of-stream marker was reached
  ```

- benchmark 不需要跑完全部请求。trace 导出完整且图生成成功后即可停止。
- 每次实验都应使用新的时间戳目录，避免覆盖旧结果。
- `pytorch_trace.sh` 不传参数时会使用 `tmp/.latest_run_dir` 中记录的路径。启动 profiling 前应确认该路径指向当前实验目录。
