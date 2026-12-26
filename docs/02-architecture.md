# 架构与实施顺序

单进程带一套 GGUF 权重。请求独占可变的上下文、缓存日志、策略和草稿历史。批量前向只跨同一请求的候选位置；跨请求合批另行实验。前端只接触值对象。

```mermaid
flowchart LR
  CLI --> Engine
  HTTP --> Queue --> Worker --> Engine
  Engine --> Policy --> Draft
  Engine --> KV --> Backend --> GGUF
  Backend --> Verify --> KV
  Engine --> Trace --> Replay
```

先跑无需草稿的贪心基线，再实现可回退的事务。每次 prefill 后已有一个预测但还没为它计算 KV；每轮从这个 pending token 开始。一次输入 [pending,d1,…,dk]，第 i 行预测下一项。保留 pending 与接受前缀，删去失败后缀，补偿或奖励成为下一轮 pending。物理游标应与后端查询一致。
验证顺序是纯函数、确定性假后端、Q8_0 真模型、异常注入与 HTTP 压力、锁定运行参数后交错实验。先用手算和 Torch 的树掩码对照，再用多序列 KV 的可见性验证真实路径。各阶段结果由 STATUS 和实验报告引用。
