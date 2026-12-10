# 第 6 课 · 基于会话证据的跨会话记忆纠错

项目笔记按工作区保存为可追溯的版本。`Session Memory` 仍负责同一任务的历史摘要，长期规则由本章的 `Memory` 管理。

## 一条规则如何生效

1. **记录证据。** 本地用户通过 `memory record` 确认长期规则。会话 JSONL 保存规则内容和项目范围，SQLite 登记对应的 `session_id`、`event_id` 及项目内的登记顺序。`event_id` 只在所属会话内排序。
2. **生成提案。** `memory review` 从指定来源会话的已确认规则生成提案。Agent 在 `--allow-memory-write` 开启时也可用 `memory_review` 把同一个流程交给后台作业。两条路径共用 `Memory.proposals()` 和 `Memory.publish()`。
3. **校验并发布。** `publish()` 先识别同一提案的原样重试，再比较 `base_version` 和当前生效版本。它核对工作区、规则键和内容，并重读原始事件。已获确认且更新的证据通过后，在同一个 SQLite 写事务内追加版本并推进生效指针。
4. **召回和执行。** `RequestBuilder` 在每次主模型请求的组装阶段用当前用户输入检索，按相关度和字符预算选择最多三条生效记忆。上下文组装结束后复核版本，发现变化就重建。`request.memory` 记录实际注入的版本、来源、表示形式和字符数。

`memory_search` 和自动召回的条目都有 `name`、`version`、`source`、`representation` 和 `content`。有证据时 `source` 包含 `session_id`、`event_id` 和 `sequence`，没有确认事件时为 `null`。`full` 的 `content` 是完整正文，`reference` 的 `content` 是读取提示。搜索遇到超过 600 字符的笔记时提供引用，自动召回按本轮注入预算决定。搜索按相关性排序，自动召回选完后按笔记名排序。

`memory_read` 返回当前生效版本的 `name`、`version`、`source` 和完整 `content`。传入 `expected_version` 且版本不同，成功结果还会附上 `status: version_changed` 与 `expected_version`，便于调用方识别引用过期。`run_check` 在执行前独立复核生效规则。

同一条周期性验证规则可能同时出现在普通任务、一次成功的测试结果和用户确认中。发布的语义依据是最后一种。一次成功只说明该次执行的结果，普通请求中的暂时例外沿用会话记录。

## 手动跑一遍

从项目根目录启动离线演示。脚本模型安排验证步骤，测试进程和工作区状态都真实执行。

```powershell
python -m codeagent demo-memory
```

演示应依次看到 `invalid_evidence` 保留 v1、`applied` 发布 v2、`already_applied` 识别重试、`stale_proposal` 拒绝基于 v1 的不同提案。最后一段 Trace 显示新会话的 `test-command@v2` 及其证据位置。

在自己的工作区，可以用用户确认命令记录、整理和回看规则。

```powershell
python -m codeagent memory record --workspace ./trusted-repo --session test-policy test-command '["python","-m","unittest"]'
python -m codeagent memory review --workspace ./trusted-repo --session test-policy
python -m codeagent memory history --workspace ./trusted-repo test-command
```

`test-command` 接收 JSON 参数列表。`run_check` 启动测试前重读生效规则，并与用户预先指定的 `--test-command` 比较。对齐后才执行该固定命令，工具结果记录 `argv` 和使用的规则版本，输出较长时可通过会话产物回查。一般项目规则可以记录为普通文本，例如 `project-style` 对应的 `Use four spaces.`。

## 存储与走读

- `.codeagent/memory.sqlite3` 按工作区保存证据索引、版本记录和生效指针。首次打开时导入旧 `memory.json` 为普通 v1 笔记，旧笔记仍可按原接口读写。按同一会话单写者约定使用专门的规则确认会话。
- 先看 `record_rule()`、`proposals()`、`publish()`，逐项追踪提案为何成功或失败。[memory.py](../codeagent/memory.py)
- 再看 `RequestBuilder.build()`，跟踪从选出记忆到复核版本以及请求 Trace 的生成。[context.py](../codeagent/context.py) · [protocol.py](../codeagent/protocol.py)
- 最后看 `Harness._run_check()`，模拟模型拿到旧规则后才发生跨会话更新，观察真正执行命令前的校验。[harness.py](../codeagent/harness.py) · [test_memory.py](../tests/test_memory.py)

本版整理由用户命令或后台工具显式触发，候选来自已登记的确认事件。结构化确认让证据是否支持长期规则成为确定性校验。参考了先回查会话再整理记忆的思路。[Anthropic · The components of agent memory](https://www.anthropic.com/research/components-of-agent-memory)

