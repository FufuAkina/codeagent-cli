# 第 4 课：Tool Search 从检索到下一轮声明

## 1. 从 LCC 到 Claude Code，再到 CodeAgent

LCC 的工具列表同时告诉模型能调用哪些工具、每个工具的参数是什么。对于十几项常用工具，这样最直接。工具数量上升后，每一轮发送全部 Schema，即使大部分工具不用，也会占据上下文。

Anthropic 的公开方案通过 Tool Search 发现延迟工具，再将其完整声明加入上下文。CodeAgent 用普通 JSON 工具结果传递命中的名称，宿主将确认的发现项写入会话，并在下一轮组装 Schema，沿用 DeepSeek Chat Completions 的消息协议。 [Anthropic Tool Search](https://www.anthropic.com/research/advanced-tool-use) · [CodeAgent 实现](../codeagent/tool_search.py)

## 2. 为什么要区分四种工具状态

1. **注册**：Registry 内确实存在 handler。
2. **可用**：当前权限允许，且工具的连接仍然可用。
3. **发现**：成功的 tool_search 结果中包含延迟工具名，并且宿主把名称与 exchange 一起写入 Session。
4. **声明**：本次请求提供完整函数 Schema。开启按需模式时，包含当前可用的常驻项和在预算内选出的部分已发现延迟项。

所有模式都检查当轮声明快照。真正执行仍需校验最终参数、权限和连接健康。请求组装在上下文处理后复核工具池，期间掉线就用新的可用集合重新组装。

Harness 的 `RESIDENT_TOOLS` 保留文件读写、恢复日志、Todo、运行已批准测试和后台状态查询。MCP 默认可延迟，可用服务配置中的 `alwaysLoad: true` 固定为常驻。所有工具都经过当前权限和健康过滤。

## 3. 如何检索

`tool_search.py: search_tools` 独立于模型和存储：

- 直接 `select:tool_a,tool_b`：按请求顺序去重，最多 max_results，精确整名；裸工具名也支持直接匹配。
- `mcp__docs`：匹配完整的 server 命名段，不混入 docs2。
- `+docs lookup`：所有 +词先满足；普通词用于排序，不要求每个词都命中。
- 普通关键词：名称词精确匹配 10 分，长度至少 3 的名称子串 5 分，search_hint 命中 4 分，description 命中 2 分；词项去重，累加；零分丢弃。同分按工具名排序，默认 Top-5，最大 10。

这不是 BM25、语义向量或分类模型。英文词项归一化以正则分词为主，不支持可靠中文分词或复杂语义改写。全量扫描与排序对当前几十到几百条候选足够；将来真实评测证明需要扩大规模再加索引。

## 4. 一次发现到底怎样接到 Agent Loop

```text
RequestBuilder → 常驻 Schema + 名称目录
       ↓
   LLM: tool_search("+notes lookup")
       ↓
ToolExecutor → Registry → ToolSearch.search
       ↓
普通 tool_result: {"ok":true,"output":{"matches":[...]}}
       ↓
Agent 从原始且成功的搜索结果提取 discovered_tools
       ↓
Session.record("exchange", ..., discovered_tools=[...])
       ↓
下一轮 RequestBuilder → 当前可用 ∩ (常驻 ∪ 本轮选中的历史发现)
       ↓
           LLM 按完整 Schema 调用
```

### 概念 A：集合与快照

宿主根据事件集合重建 discovered，不能从模型的自然语言声称或任意其它工具的相似 JSON 字段读出发现记录。每次都和 Registry.available() 取交集。因此工具从当前池移除或权限收回后不会重新声明。历史记录保持不变，不会回溯抹除曾经出现过的名称或结果。

Agent 发请求之前生成 frozenset 作为本批声明快照：

```python
visible_names = frozenset(schema["function"]["name"] for schema in request.tools)
```

如果模型在同一批同时搜索 A 和调用 A，而 A 此前未声明，A 返回配对错误，不运行 handler。即使搜索先完成，这个不可变集合也不会改变。最终权限仍由 Registry 重新检查。原则可迁移到任何语言的不可变集合和请求级状态快照。

### 概念 B：事件与派生状态

发现记录作为完整 exchange 的元数据持久化；读取原始搜索结果、提取发现后才执行 `ContextWindow.bound_results`。因此工具结果即使变成 artifact 预览、被微压缩或摘要覆盖，下一轮仍能重建已发现集合。多项纯搜索可以并发，因为 worker 不直接修改发现状态；Agent 在批次完成后统一提交。每个 Session 有自己的发现记录，新子会话不会从父会话继承。当前仍遵循已有的单 Session 单写者和 JSONL 持久化边界，不宣称跨进程事务或崩溃恢复原子性。

### 概念 C：历史事实与本轮声明

所有已发现名称和成功调用保留在原始日志。按需声明时，先取当前可用的候选，再依次考虑本轮刚搜索到的工具、刚成功使用的工具、当前任务关键词匹配度、成功使用和发现的时间。按排名装入能容纳的 Schema，默认追加预算是上下文硬预算的 20%。Trace 分别记录历史发现数、本轮声明数和已使用字符。常驻 Schema 仍排在前面，选中的发现项按 Registry 顺序输出。

目录输出目前未声明的可用工具，包括从本轮预算移出的历史发现。整个目录最多 4000 字符，包含标题、分隔符及省略提示。未列出的工具仍可被检索，Schema 能否发出以本轮声明预算为准。

CLI 默认使用 `--tool-search-mode auto`。默认阈值是本地上下文字符预算的 10%，例如 32,000 字符预算对应 3,200 字符。达到阈值后，还需确认常驻声明、搜索 Schema 和名称目录的体积小于全量声明。阈值通过 `--tool-search-threshold` 调整，显式使用 `off` 或 `on` 可以做对照。Trace 记录配置模式、实际模式和自动决策的字符数。累计 token、额外轮次和实际缓存命中由真实评测验证。

## 5. 运行与验收

```powershell
python -m codeagent demo-search
python -m unittest tests.test_tool_search -v
python -m codeagent bench-search
```

demo 使用真实 stdio MCP 测试服务和脚本模型。第一轮只有工具名称目录，第二轮出现目标 MCP Schema 并调用工具，第三轮根据固定笔记回答。`+notes lookup` 的 `+notes` 是过滤项，`lookup` 用于排序，结果可能同时包含其他匹配工具。

历史离线快照：[`tool-search-microbench.json`](../benchmarks/tool-search-microbench.json)。100 个合成延迟工具、1 个常驻工具；24 条人工标注开发查询，名称基线 Hit@5 为 6/24（25%），名称+描述+hint 为 20/24（83.3%），保留四条失败查询。新版声明预算与提示文案以重跑结果为准。

同一脚本调用目标，全量首轮 Schema 40,651 字符、按需 861 字符（-97.9%）。以下比较的是整条路径所有请求的规范化字符数，含名称目录、搜索结果、额外模型轮次：

| 路径 | 全量 | 按需 | 累计降幅 | 额外请求 |
|---|---:|---:|---:|---:|
| 只用常驻项 | 82,488 | 7,472 | 90.9% | 0 |
| 发现并使用1项 | 82,504 | 12,537 | 84.8% | 1 |
| 一次发现并使用2项 | 82,763 | 13,670 | 83.5% | 1 |
| 小目录：1常驻+3延迟，发现1项 | 4,338 | 6,057 | -39.6% | 1 |

四条路径实际调用结果一致，但这是脚本替身的协议验证，不是模型任务成功率。字符不是 token，host 一次耗时也不是端到端模型延迟。小目录反例说明启用决策应考虑整个任务成本，而不是只看首轮 Schema。未来保持同模型、真实任务和工具集，记录 Hit@5/MRR、搜索次数、总 prompt_tokens（包含搜索轮）、正确调用率、任务通过率、端到端 P50/P95 与 cache hit usage。

## 6. 自己动手与面试验收

修改 `search_tools` 中的一个权重，在不改查询标签的情况下重新运行基准，解释哪些排序变化、哪些误召回变多；不要只挑更好的样本。回答：

1. 如果同一轮先成功搜索并发现 A，再调用 A，为什么后者必须返回错误？下一轮权限又被收回时怎么办？
2. 为什么不直接扫描模型上下文里的 tool_result 来恢复全部已发现工具？哪一段代码让压缩和重启不丢状态？
3. 为什么 100 工具的场景累计字符减少，而四工具场景反而增多？如果连续发现很多工具，应该增加哪个指标和对照？
