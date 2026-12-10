# CodeAgent 的运行边界

CodeAgent 沿用 LCC 的单一 Agent Loop，把宿主装配、请求组装与工具执行拆成独立职责。理解模型和宿主如何交接，可以对照公开的 Claude Code 文档。 [LCC 集成 Harness](https://github.com/shareAI-lab/learn-claude-code/tree/main/s15_integrated_harness) · [Claude Code 运行机制](https://code.claude.com/docs/en/how-claude-code-works)

## 跟一轮核心路径

1. [Harness](../codeagent/harness.py) 给各角色装配模型、会话、工具与权限。[capabilities.py](../codeagent/capabilities.py) 把记忆、任务和技能等状态服务包装成 `Tool`，业务服务无需知道模型的 Schema。
2. [Agent Loop](../codeagent/core.py) 将用户输入保存为用户事件，该事件 ID 就是 `turn_id`。每轮模型调用前收集通知。[RequestBuilder](../codeagent/context.py) 从当前可用工具池选择 Schema，按本次用户请求召回生效的项目记忆，再交给 ContextWindow 组装历史视图。准备完毕后复核工具池和记忆版本，发现变化时重建请求。
3. 发送 [ModelRequest](../codeagent/protocol.py) 前记录 `request` 事件，得到 `request_id`。模型返回的 usage 或模型错误关联该 ID。同步摘要另有请求，后台摘要由主线程收割后单独记账。
4. [ToolExecutor](../codeagent/execution.py) 校验整批调用 ID，按并发资格分组。Registry 执行单工具的参数校验、Hooks、权限及 handler。ContextWindow 处理结果体积后，Agent 把本批调用和完整配对结果保存为 `exchange`。只有自然语言回复时写入最终 `answer`。

## 三种状态

| 状态 | 内容 |
| --- | --- |
| 会话证据 | `.codeagent/sessions/<id>/events.jsonl` 保存交互、关联 ID、压缩边界和 Trace。大结果保存在同会话的 `artifacts/`。可选快照写入 `session-memory.json`。|
| 本轮模型请求 | 历史投影、系统提示、记忆和完整工具 Schema。Trace 保存结构、体积及部分版本信息。压缩后仍可从原始日志和产物读取证据。 |
| 工作区与项目状态 | 文件代表当前代码。`.codeagent/` 内的任务、记忆与定时配置可跨会话使用。作业、队友信箱和待送通知存在当前进程中。 |

## CLI 配置速查

`run` 和 `chat` 的可用参数可通过 `--help` 查看。

| 选项 | 行为 |
| --- | --- |
| `--allow-write` | 允许改动或创建工作区中的可见文本文件。 |
| `--test-command` | 接收一个固定 argv 的 JSON 数组，例如 `["python","-m","unittest"]`。若已有确认的生效测试规则，两者需一致。 |
| `--allow-memory-write` | 开放普通笔记的写入及已确认规则的后台整理。 |
| `--mcp ./server.json` | 显式选择受信任的本地 stdio 服务。配置含 `name`、`command`，可选 `alwaysLoad: true` 常驻声明和 `parallelReads: false` 禁用并发读取。 |
| `--tool-concurrency 4` | 单个批次最多同时在途的安全调用数，取值 1–16，设为 1 可做串行对照。 |
| `--tool-search-mode auto` | CLI 默认 `auto`。可用 `off` 全量声明，或用 `on` 和快捷参数 `--tool-search` 开启按需声明。默认自动阈值为 10%，本轮已发现 Schema 预算默认是硬预算的 20%。 [启用条件与恢复机制](04-tool-search.md) |
| `--context-chars 32000`、`--context-headroom` | 设置本地字符硬上限和下一轮增长余量。默认余量取 3000 和硬上限 10% 的较小值。超出软预算触发治理。 |
| `--context-strategy summary` | 仅历史摘要的实验对照。默认 `layered` 启用三层压缩。 |
| `--session-memory` | 主 Agent 的可选后台摘要，要求 `layered`。后台模型调用需计量，用户轮结束时会收回已启动的任务。 |
| `--cache-aware` | 在 `layered` 模式下保留预算内的历史投影，与 `--session-memory` 可以一起使用。 |
| `--max-steps 12` | 一次用户任务的模型轮数上限，保留最后一轮处理已有工具结果。 |

固定命令、路径校验、环境过滤及 Hooks 由宿主实施。测试与 MCP 以当前 OS 用户权限运行。使用真实 API 时，模型会收到完成任务所需的文件片段。会话和产物可能包含私有数据，默认由 Git 忽略。

## 从源码验证边界

运行 `python -m codeagent demo --full`，选一个 `request_id` 关联 `model`、`exchange` 与下一轮请求。修改批次调度时，在 [独立执行器测试](../tests/test_scheduling.py) 检查屏障、配对和异常。修改模型协议时，在 [适配器测试](../tests/test_cli.py) 检查请求、调用 ID、usage 和非法响应。
