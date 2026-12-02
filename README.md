# CodeAgent

CodeAgent 是一个 Python Coding Agent CLI。它把模型请求组装、工具执行和会话记录拆到各自的模块，便于替换模型、单测工具和追踪一次代码修改。当前 `v0.1` 按 V1 阶段记录重建。

## 快速运行

需要 Python 3.11+。在项目根目录运行，演示和测试均可离线完成。

```powershell
python -m codeagent demo
python -m codeagent demo --full
python -m unittest discover -s tests -v
```

`demo` 在临时工作区复现一个 Python 单测失败、修改实现并再次验证的过程。脚本模型按预定步骤作出决策，实际执行的是文件工具和单测。`demo --full` 还演示本地 stdio MCP、任务委派、后台作业、定时通知、会话压缩与跨会话笔记召回。

## 一次任务如何执行

1. `Harness` 组装模型、工具注册表、会话和能力工厂。[harness.py](codeagent/harness.py)
2. `RequestBuilder` 从会话选择消息、加入项目笔记并生成工具声明。[context.py](codeagent/context.py)
3. `Agent` 调用模型并保留 `turn_id` 与 `request_id`。`ToolExecutor` 校验整批调用 ID，按原顺序交给 `Registry` 完成参数校验、Hook、权限检查和调用。[core.py](codeagent/core.py) · [execution.py](codeagent/execution.py) · [tools.py](codeagent/tools.py)
4. `Session` 将助手的工具请求与结果保存为完整的 `exchange`，通过原调用 ID 回传给模型。过长的工具结果可以落盘并分页回查。[store.py](codeagent/store.py)

会话超过请求字符预算时，`ContextWindow` 同步摘要旧的完整事件，保留当前用户请求和最近一次工具交换。摘要覆盖位置保存在会话里，可供重启后复用。长历史分块摘要、后台会话快照和并发工具调度属于后续阶段。

## 使用真实模型

通过环境变量 `DEEPSEEK_API_KEY` 提供凭据，再运行以下命令。可用 `--model` 或 `DEEPSEEK_MODEL` 指定模型。测试中的模型协议由模拟响应覆盖。

```powershell
python -m codeagent run --workspace C:/path/to/project --session study "Review the parser."
python -m codeagent chat --workspace C:/path/to/project --session study
python -m codeagent trace --workspace C:/path/to/project --session study
```

默认以只读工具检查项目文件。`--allow-write` 开启项目文件写入，`--test-command` 接收显式批准的固定命令参数数组，`--mcp` 指定受信任的本地服务配置。选择工作区时请确认其中的相关代码可以发给模型。会话、产物、任务板和项目笔记存于所选工作区的 `.codeagent/`。

## 设计笔记

- 跟踪一次读取工具调用如何进入下一轮请求。[Agent Loop](docs/01-agent-loop.md)
- 从请求构建到单次工具授权，理解 V1 的职责边界。[架构](docs/02-architecture.md)

参考了 Learn Claude Code 的工具映射与集成 Harness，以及 MCP 的工具协议。[LCC 工具映射](https://github.com/shareAI-lab/learn-claude-code/blob/main/s02_tool_use/code.py) · [LCC 集成 Harness](https://github.com/shareAI-lab/learn-claude-code/tree/main/s15_integrated_harness) · [MCP 工具规范](https://modelcontextprotocol.io/specification/2025-11-25/server/tools)
