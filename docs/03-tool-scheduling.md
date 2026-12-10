# 第 3 课：并发与顺序调度

目标：将 Claude Code 批量工具调度中的关键机制应用到自己的 Python Agent，同时保留可测的串行基线。

## 1. 为什么把批量调度和单工具执行分开

`ToolExecutor` 按原调用顺序向 Registry 查询并发资格，把连续安全调用组成一组，其余调用独占。Registry 保留单工具的最终校验与权限检查。MCP 服务可通过 `readOnlyHint` 表达工具是否只读，CodeAgent 只在显式接入的受信任服务上使用该注解。 [批量执行器](../codeagent/execution.py) · [MCP 工具规范](https://modelcontextprotocol.io/specification/2025-11-25/server/tools)

我们实现的是批量非流式路径：同一组中明确安全的读取可重叠执行，整批结束才将完整结果写入 Session。没有并发运行状态 modifier，也没有模型还没输出完就启动工具的路径。

## 2. 并发资格：显式、保守、与权限无关

阅读 [Tool 与 Registry](../codeagent/tools.py) 的 `concurrency_safe` 和 `is_concurrency_safe`。

- 工具定义可提供布尔声明或基于已校验参数的纯判定函数。默认不可并发。
- 先查找工具、解析和校验参数，再判定资格。未知、无权、参数错误、判定异常走独占。
- 内置工具需显式声明并发安全。显式接入的受信任 MCP 服务可以用 `readOnlyHint: true` 标记可并发的读取。缺少该注解的工具独占执行，配置 `parallelReads: false` 可让整个服务的工具采用独占调度。
- 判定不是授权。执行时仍走原 Registry 管线。存在任意前/后 Hook 时采用串行回退：这些函数可能改变参数或共享状态，不能假设安全。
- 元数据只给 Host，不放进模型 Schema。因此串行/并发切换不改变模型的工具声明。

## 3. 分组、限流、补位

阅读 [ToolExecutor.partition / _run_parallel](../codeagent/execution.py)。

```text
Read A, Read B, Read C, Edit D, Read E
        ↓
[A B C] → [D] → [E]
```

并发上限为 2 时，先提交 A、B；B 先结束，C 立即补位，不等 A。只有 A、B、C 全部结束，D 才能启动；E 必须等 D 完成。

核心 Python 原理：

- `ThreadPoolExecutor.submit` 返回 Future，提交不等于执行完成。
- `wait(pending, return_when=FIRST_COMPLETED)` 等待至少一个已提交 Future 结束。取回结果后填充空槽；不预提交全部候选，不按固定波次等待。
- `pending: Future → 原索引` 与 `completed: 原索引 → 结果` 分离等待顺序和提交顺序。用 `with` 管理线程池，一批一池，没有常驻工具线程。
- 本地默认上限 4，可配置为 1–16；1 是串行对照。它是单批次在途上限，不是整个 Host 的并发上限。线程适合等待阻塞 I/O；CPython 3.11 的 GIL 使 CPU 密集型纯 Python 代码通常不能靠多个线程获得同等加速。

## 4. 结果与失败

每个成功或预期工具错误都保留原调用 ID。同组完成次序可能是 B、C、A，返回的消息仍按 A、B、C；下一模型调用等待完整批次。旧的 ContextWindow 仍负责结果预算。

同一 stdio 服务可以同时承接多条在途请求。发送端用短锁保证 JSON-RPC 帧不交错，唯一的读线程按请求 ID 将响应交给对应 Future。实际重叠程度取决于服务自己的执行方式。对 MCP 工具错误、RPC 错误、超时和掉线，配对结果与 Trace 记录对应的 `error_code`。超时后本轮执行状态可能未知，连接退出可用池。

普通工具错误作为配对结果回传，不取消同组兄弟。遇到意外 Python 异常时停止后续提交（发现异常后不再补位），等待已经在途的工作，向上抛出并记录 `tool_batch_error`；不继续后面的独占调用，也不伪造完整 exchange 或自动重试。已经发生的副作用不保证回滚。没有实现强制线程取消、流式模型回退或跨进程隔离。

## 5. 如何证明机制有效

运行：

```powershell
python -m unittest tests.test_scheduling -v
python -m codeagent bench-schedule --workers 4 --runs 7
```

行为测试用 Event 同步来验证 B 释放槽位后 C 能在 A 还运行时启动，并检查全部读结束后写才开始；另测真实文件的读→写→再读、结果 ID、异常、Hooks，以及串行和并发输出一致。

实验用相同的模拟阻塞 I/O 轨迹，不调用模型。每种负载各 7 组配对运行，交替运行顺序；串/并行工具输出完全一致（14/14），读写重叠检查全部通过。Python 3.11.2 / Windows，4 个并发槽位：

| 负载 | 工具数 | 串行 P50 | 并发 P50 | 降幅 |
|---|---:|---:|---:|---:|
| 纯读 | 8 | 284.483 ms | 94.972 ms | 66.6% |
| 读写混合 | 9 | 317.314 ms | 216.636 ms | 31.7% |

原始样本：[scheduling-microbench.json](../benchmarks/scheduling-microbench.json)。这里是模拟 I/O 的调度层微基准，不是 Agent 端到端提速，也不能推广到 CPU 密集调用或带未审查 Hook 的串行路径。

Trace 的 `schedule.peak_inflight` 是已提交但还未被调度器取回的槽位峰值，不是实测 CPU 并行度；每次调用的 `start_ms / finish_ms` 是相对于整个批次开始的时间，`completion_order` 表示实际结束的次序。

## 6. 复习追问

不看代码，画出上面五个调用的时间轴。解释为什么不能简单把全部只读调用提取到第一组；如果 B 是普通失败，C 是否还会启动？为什么把一个无副作用的 Hook 当成并发安全需要额外保证？最后说清：这个版本为什么不需要 Claude Code 的 contextModifier 有序状态合并，却仍然要按调用 ID 配对结果。
