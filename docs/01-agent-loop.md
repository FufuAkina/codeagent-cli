# 第 1 课：从一次 Read 看 Agent Loop

**目标：** 跑完一次工具来回后，能明确讲出「模型提议了什么、框架验证并执行了什么、下一次请求为何能匹配这份结果」。先不读 Teams 和 Memory。

## 1. 先看实际运行

在项目根目录执行 `python -m codeagent demo`。只看 trace 这几条：

```text
user → model → exchange: read_file + run_check (failed-tests)
     → model → exchange: edit_file
     → model → exchange: run_check (passed)
     → model → answer
```

注意：第一次 `run_check` **调用成功**、**验证失败**。这不是框架异常。Agent 得到退出码和测试输出后才有依据修改；最后一次同一验证通过，才有依据说修好了。

## 2. 按顺序读三个地方

1. [core.py / Agent.run](../codeagent/core.py)：主循环每次拿到一个 `Reply`。没有调用才可以用文本结束；有调用先检查剩余轮数，再交给 [ToolExecutor](../codeagent/execution.py) 校验批次、分组调用 Registry。正常成功与预期工具错误都有配对结果，连同同批 assistant 消息一起写为一条 `exchange`。
2. [tools.py / Registry.execute](../codeagent/tools.py)：`ToolCall.arguments` 是模型给出的 **JSON 字符串**，不是 Python 实参。用 `json.loads` 解成字典，校验最终参数和权限后才用 `handler(**arguments)` 调用函数。`**` 把字典键展开为关键字参数，参数名必须与 Schema 和 handler 对齐。
3. [test_agent.py / test_model_observes_tool_result_by_original_id](../tests/test_agent.py)：测试用一个函数代替 API。第一次函数返回 `ToolCall('call_1', …)`；第二次函数检查传进来的请求确实有 `tool_call_id='call_1'`。这样测的是 Harness 的协议，不依赖模型听不听话。

## 3. 和参考实现对照

- [LCC s02](https://github.com/shareAI-lab/learn-claude-code/blob/main/s02_tool_use/code.py)：找 `TOOLS`、`TOOL_HANDLERS` 和 `agent_loop`。LCC 把声明和函数映射分开放；我们用 Python 的 `Tool` dataclass 把同一个工具的声明、函数和权限放在一起，再从注册表派生请求里的 Schema。
- LCC s15 展示如何把工具外的能力挂回一条循环。Claude Code 的公开文档描述了搜集上下文、采取行动、验证结果的同一循环。 [LCC s15](https://github.com/shareAI-lab/learn-claude-code/tree/main/s15_integrated_harness) · [Claude Code 运行机制](https://code.claude.com/docs/en/how-claude-code-works)

**这里做了一个故意的取舍：** [protocol.py](../codeagent/protocol.py) 里的 `Reply` 只表达我们用到的文本、工具调用和 usage，模型接口只有一个方法。它让 DeepSeek 和测试替身能换，不需要为还不存在的多个 Provider 搭插件系统。`ToolCall.to_message()` 用的是 Chat Completions 形状；LCC 使用 Anthropic 的 `tool_use/tool_result` 形状，配对原理相同，不是同一个 API 字段。

## 4. 亲手练一次

先不改实现。打开 [配对测试](../tests/test_agent.py)，用自己的话说清：

> 第一次模型调用，能看到工具 Schema 吗？能看到工具读出来的文本吗？文本在哪一步进到下一次请求，靠哪个字段配对？

再给测试增加一个断言：同一批里第二个工具返回普通错误，**结果必须仍然出现且用原 ID**。先让断言故意期待错误 ID，确认测试真的失败；改回后运行：

```powershell
python -m unittest tests.test_agent -v
```

进阶追问：如果 `Read(A)` 和 `Edit(A)` 由模型在一次回复里一起提出，哪怕执行是串行的，`Edit(A)` 能否使用只有读完才出现的信息？请区分「工具能按顺序执行」和「模型能在看到结果后重新决定参数」。这个区别是下一阶段做并发与顺序屏障的起点。
