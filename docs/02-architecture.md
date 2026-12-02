# 第 2 课：从 LCC 风格基线到 v0.1

目标不是增加功能数量，而是为下一阶段的 Tool、Context、Memory 留清晰的修改边界。

## 与本地 Claude Code 对照

| 本地参考位置（工作区的 Claude Code 快照） | 借鉴的设计 | CodeAgent v0.1 |
|---|---|---|
| QueryEngine.ts、query.ts | 入口生命周期与循环职责分离。迭代状态、模型调用、工具执行有明确边界。 | 保留 Harness + Agent；用户事件 ID 标识一轮任务，每次调用有记录。不复制完整状态机。 |
| query.ts 的模型调用前处理、services/api/claude.ts 的请求组装 | 模型看到的是组装后的消息和工具，不直接等于全部运行状态。 | RequestBuilder + ContextWindow → ModelRequest。 |
| Tool.ts、services/tools/toolExecution.ts、services/tools/toolOrchestration.ts | 单工具的校验与执行不同于一批工具的编排。 | Registry.execute + ToolExecutor.execute。保留串行基线。 |
| tools.ts 的工具池组装 | 各能力先形成统一 Tool，再按运行环境组装。 | capabilities.py 包装会话、记忆、技能、任务等服务；Harness 组装和授予权限。 |

这些是职责划分的借鉴，不是声称复制了 Claude Code 的全部实现。

## 跟一轮核心路径

1. [core.py](../codeagent/core.py) 接收用户输入，记下用户事件 ID（也是 turn_id）。每次模型请求之前收集通知。
2. [context.py](../codeagent/context.py) 的 RequestBuilder 在用户轮开始召回一次 Memory，随后逐轮取得工具声明并交给 ContextWindow 组消息。返回 [ModelRequest](../codeagent/protocol.py)，不是给模型执行工具。
3. Agent 调用模型之前记录 request 元数据，得到 request_id；正常响应记录 usage，异常记录 model_error。摘要调用也走同一记录入口。
4. 有工具调用时，[execution.py](../codeagent/execution.py) 校验整批 ID、按原顺序调用 Registry。它不需要模型或 Session 就能单测。ContextWindow 对结果预算做处理后，Agent 写入完整 exchange。
5. 无工具调用时记录最终 answer。全程一个循环。

## 设计原理

- **分层与依赖方向：** Provider 和 Executor 共用 protocol.py，不需要通过 Agent 类获得数据类型。状态服务不需要知道 JSON Schema；capabilities.py 是它们的工具适配层。
- **组合与接口：** RequestBuilder 和 ToolExecutor 都持有同一个当前 Agent 的 Registry。组装工具声明与执行授权各做各的检查；以后按需发现不会因此自动获得权限。
- **可观察性：** request_id 将请求、模型 usage 和工具批次关联起来，turn_id 将主调用与摘要调用归为同一用户任务。只记录请求形状，不复制请求全文。字符数用于本地预算观察，真实 API 的 token 仍从 usage 获取。

## 这次明确不做什么

不添加通用插件系统、大型运行时上下文对象、异步流式引擎、工作流引擎或外部持久任务队列。也没有开始优化并发、Tool Search、摘要算法或记忆更新策略。本轮已有 15 项回归行为测试；另加架构测试覆盖请求关联、摘要 usage、失败路径、独立批次执行、轮数边界和旧会话兼容。

### 下一阶段的接入点

- Tool 的并发/串行对照从 ToolExecutor 入手；Tool Search 从 Registry 和 RequestBuilder 的声明选择入手。
- Context 的分层策略、预算估算、会话快照仍由 ContextWindow/Session 协作，不在主循环复制压缩算法。
- Memory 的证据、版本、检索策略在 Memory 自己的模块实现，RequestBuilder 只消费合法的召回结果。

先运行 `python -m codeagent demo --full`，挑一个 `request_id` 追踪它的 `model` 和 `exchange`。再解释：为何可以替换 ToolExecutor 的调度算法，却不应该修改模型回复的调用 ID 规则？
