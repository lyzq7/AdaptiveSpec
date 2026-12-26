# CLI、C++ 与本地 HTTP 接口

命令从仓库根目录执行。CPU 最小安装运行 `scripts/bootstrap.sh`，真实学习型草稿需要 `--learned`，图表和 PyTorch 需要 `--python`。Windows PowerShell 调用方式见 [README](../README.md)。命令示例只使用随仓库锁定的公开模型，推理时没有外部模型 API。

## 一次补全

```bash
build/release/aspec --help
build/release/aspec --tokenize --prompt '测一测这个词表'
build/release/aspec --config configs/cpu.json --mode baseline --prompt 'The sky is' --max-tokens 8 --stream
build/release/aspec --mode fixed --k 4 --prompt 'ab cd ab cd ab cd ab' --trace
build/release/aspec --mode tree --k 4 --width 3 --prompt 'The color is red. The color is blue. The color'
```

`--tokenize` 只返回 `tokens` 和 `ids`，加载相同的模型与上下文，不执行前向。可配合 `--jsonl`，不能与流式输出、回放、标定或学习型草稿共用。

输入是原始文本补全，程序不自动套聊天模板。`stdout` 发送 JSON，`stderr` 发送加载与标定事件。`--stream` 先逐项写 `{"event":"token","id":...}`，末行仍有完整结果。单项未必解码为完整 UTF-8，显示文本若出现半个尾字符会替换无效片段。权威对照使用 ID 和停止原因。

|模型或设备参数|无配置文件时的默认值与限制|
|---|---|
|`--model`|`models/Qwen3-0.6B-Q8_0.gguf`，只接入兼容的全因果 decoder|
|`--context`|2048，接口范围 2 到 131072，另受训练窗口及可分配内存限制|
|`--batch`|默认取 256 与 context 的较小值，允许 1 到 min(4096,context)|
|`--sequences`|4，允许 1 到 16，树宽不得超过此值|
|`--threads`|6，范围 1 到 256。CPU 示例配置指定 8，HIP 示例指定 4|
|`--gpu-layers`|0，允许 0 到 1024，非零要求对应后端。99 表示请求尽可能多的层，实际以运行时日志为准|
|`--hip-argmax`|默认关闭。仅供 HIP 单序列全层卸载，非 Flash，普通或线性历史草稿 K≤8，见 [hip-top1.json](../configs/hip-top1.json)。JSON 字段为 `hip_argmax`。每批至多 9 个预测，`runtime.argmax` 为 `hip`。|
|`--flash`|默认关闭。仅用于数值对照，开发阶段出现过稳定性问题|
|`--draft-model`、`--dflash2`|二者互斥，省略时按历史查找。独立辅助只支持单路径|
|`--calibrate`|进程启动时预先标定四种动作。硬件策略也能在首次请求时触发，要求 context≥32、batch≥9|

配置文件顶层仅有 `model`、`limits` 和 `request`，可参考 [cpu.json](../configs/cpu.json)、[hip.json](../configs/hip.json)。CLI 设备字段的连字符在 JSON 改成下划线。命令行覆盖文件，JSONL 中每条输入再覆盖请求默认值。模型与设备配置在进程内固定。

## 请求对象

|字段|CLI|语义|
|---|---|---|
|`prompt`|`--prompt`|必填非空 UTF-8 字符串，上限 1048576 字节，分词至少留一格|
|`mode`|`--mode`|默认 baseline。可用 fixed、tree、acceptance、cost、hardware|
|`k`|`--k`|默认 4，范围 0 到 64。固定和树策略使用，自适应从 0、2、4、8 动态选择|
|`width`|`--width`|默认 3，范围 1 到 16。仅 tree 使用，受序列数和空闲容量限制|
|`max_tokens`|`--max-tokens`|默认 32，允许 1 到 131072。HTTP 另有 max_output|
|`timeout_ms`|`--timeout-ms`|默认 60000，允许 1 到 3600000。服务按入队后总时间判断|
|`trace`|`--trace`|默认 false，收集并返回每轮观测。baseline 的轮次数组为空|
|`indexed`|`--scan`|默认 true，设 false 改用线性历史扫描|
| `gate` | `--no-gate` |默认 true，设 false 关闭硬件策略的后缀证据筛选|
|`min_match`|`--min-match`|默认 2，可设 2–8 的整数。高于 2 只支持开启 gate 的 hardware 历史草稿。可用来量化短后缀误猜的代价|

```bash
printf '%s\n' '{"prompt":"1, 2, 3,","mode":"baseline","max_tokens":8}' \
  '{"prompt":"1, 2, 3,","mode":"hardware","max_tokens":8,"trace":true}' \
  | build/release/aspec --jsonl --calibrate
build/release/aspec --mode hardware --prompt 'red green red green red' --trace \
  | build/release/aspec --replay
```

`--replay` 每行接收一份包含 trace 的完整自适应结果。无需 GGUF，会返回 `ok` 和 `verified_rounds`。用于核对策略与计数一致性，不能重建未执行的动作或证明 ID 的正确性。JSONL 处理失败的单行返回错误对象并继续，出现任何错误最终退出码为 2。进程级启动或单次执行失败退出码为 1。正常为 0。

## 可选真实模型

```bash
T=models/Qwen3-1.7B-Q8_0.gguf
A=models/Qwen3-0.6B-Q8_0.gguf
D=models/qwen3-17b-dflash2-q4mix-d2t64k-hQ4_0.gguf
build/release/aspec --model "$T" --draft-model "$A" --mode fixed --k 3 --prompt 'int add(' --trace
build/release/aspec --model "$T" --dflash2 "$D" --mode tree --width 3 --k 7 --prompt 'int add(' --trace
```

DFlash2 仅验证上述组合，草稿最大 7 项。使用 AMD 先 `source scripts/rocm-env.sh`，换成 `build/hip/aspec --config configs/hip.json` 并保留显式 `--model "$T"`。草稿配置只通过 CLI 或 C++ 工厂接入，HTTP 当前仅使用 N-gram。

## 结果、日志与计时

|结果字段|含义|
|---|---|
|`ok, schema, mode, draft, ids, text`|成功标志、版本、策略、草稿来源、ID 向量与展示字符串|
|`stop, prompt_tokens, generated`|eos / length / context，提示长度及生成数。EOG 计入 ids 与 generated|
|`runtime`|batch、context、线程、请求卸载层数、flash、词表、argmax、每项 KV 字节、权重和可选标定表|
|`metrics.ttft_ms, tpot_ms, tokens_s, latency_ms, request_ms`|引擎首项、平均后续项、整段吞吐、Session 总时间、Runner 时间。后者包含按需标定|
|`prefill_ms, draft_ms, verify_ms, rollback_ms`|提示处理、草稿和后续特征注入、目标批验、结算。特征式 prefill 的首次注入属于 prefill。baseline 的 verify 是后续前向近似值|
|`forward_ms, sample_ms`|目标执行总时间及其中的主机贪心。二者嵌套|
|`target_calls, prefill_calls, target_rows, logit_rows`|前向总次数、提示批数、处理的总输入行数、返回预测的总行数|
|`rounds, batched_calls, switches, rejects, trimmed`|后续轮次、实际多行轮次、动作变化、拒绝轮次、被筛掉的候选数|
|`proposed, accepted, acceptance, mean_accepted`|猜测数、命中数、两者之比、每次有候选的平均命中数。无对应分母为 null。树仅按赢家统计|
|`rss_kib, peak_rss_kib, cpu_pct, gpu_pct, vram_mib`|进程驻留、进程峰值、进程 CPU 时间百分比。GPU 两项仅在有主机采样的 benchmark 中填入|

trace 版本 2 每轮包含 `context, remaining, free_ratio, requested, reason, match, candidate, proposed, rows, accepted, emitted, rejected, draft_ms, verify_ms, rollback_ms, wall_ms`。`requested` 是动作，`proposed` 是裁剪后的实际长度，`rows` 含 pending 及树的其他节点。具体判定见 [12](12-adaptive-scheduling.md)。输出和 trace 可能包含用户内容，默认不用于公开日志。

## 环回 HTTP 服务

```bash
build/release/aspec_server --config configs/server.json --port 8080
```

计划使用硬件策略时，可将命令改为 `build/release/aspec_server --config configs/server.json --port 8080 --calibrate`。该开关在创建调度线程和开放监听前标定，启动事件的 `device.calibration_ms` 与 `device.profile` 可用于核对。默认仍由第一笔 hardware 请求触发，标定会占用该请求的超时预算，也可能使同批次的其他请求排队。每次响应中的 `runtime.calibration_ms` 是实例累计一次的标定记录，不能跨请求累加。程序运行期间切换策略不会重新标定。

在另一个本机终端运行以下命令。端口 0 让系统选取空闲端口，`listening` 事件给出实际端口。默认 [服务配置](../configs/server.json) 允许等待 4 个、运行 1 个，限制单请求 256 个输出项、32768 字节正文。配置范围分别为 1–8、1–4096 且不超过 context、256–1048576。连接池和模型队列分别有上限。

```bash
base=http://127.0.0.1:8080
curl -fsS "$base/health"
curl -fsS -H 'Content-Type: application/json' -d '{"id":"r1","prompt":"Hello","mode":"fixed","k":2,"max_tokens":12}' "$base/generate"
curl -fsS "$base/metrics"
```

- `POST /generate` 接收一层 JSON 对象，增加由字母、数字、下划线或短横线组成的 1–64 字符 `id`。拒绝重复键和嵌套容器。响应含 `serial, queue_ms, service_ms`。成功返回完整 JSON，暂不提供 SSE。
- `DELETE /requests/r1` 在另一终端对活动或排队任务请求取消，接受返回 202，不存在返回 404。对应生成请求结束时返回 409。已经结束的请求不能撤销。
- `GET /health` 返回 `scheduling=serial_fifo`。`GET /metrics` 读取一致的计数快照。接受的总数应等于完成、失败、取消、超时、活动和等待的总数。`busy` 与 `duplicates` 统计未准入请求。
- 退出按 Ctrl+C 或向本进程发送 SIGTERM。正在执行的任务协作取消，未开始的请求也会完成 future。只绑定 IPv4 回环，检查本地 Host 且拒绝 Origin。没有用户认证与 TLS，不提供外网部署保证。

|HTTP 状态|条件|
|---|---|
|400、403、404|无效字段、本地来源检查未通过、未知路径或请求|
|409、413、415|ID 冲突或取消、正文过大、类型不符合要求|
|422、429|上下文或输出超限、模型队列已满|
|500、503、504|执行错误、资源不足或已关闭、请求超时|

## C++ 调用

链接 `aspec_runtime` 与 `aspec_llama`，包含 `adaptivespec/runtime.hpp`。以下同步调用持有权重直到最后一次请求返回。更底层可直接调用 [baseline 与 speculative](../include/adaptivespec/engine.hpp)。

```cpp
auto backend = aspec::load_model("models/Qwen3-0.6B-Q8_0.gguf", {});
aspec::Runner runner(*backend);
auto task = aspec::parse_task({{"prompt", "int main("}, {"mode", "fixed"}, {"k", 4}});
const auto result = runner.run(task);
```

同一 Runner、Backend 和 DraftGenerator 不支持并发重入。多个线程提交时使用 [Dispatcher](../include/adaptivespec/dispatcher.hpp)。Control 使用单调时钟和 stop_token。模块直接调用抛出 C++ 异常，HTTP 层对外隐藏异常详情，CLI stderr 适合本机诊断。
