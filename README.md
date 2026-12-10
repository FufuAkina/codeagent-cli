# CodeAgent

**一个从最小 Agent Loop 逐步搭建的 Python Coding Agent，重点实践 Tool、Context、Memory 与 Prompt Cache。**

最初，我先打通“用户输入 → 模型调用 → 工具执行 → 结果回填”的循环，让 Agent 能读取代码、修改文件并运行测试。随着工具和状态增多，我参考 Claude Code 的 Harness 设计，将请求构建拆到 `RequestBuilder`，批次执行拆到 `ToolExecutor`，再由 `Harness` 统一装配模型、工具、会话和权限。

在这个骨架上，我重点处理四类问题：工具调用如何并行且保持顺序、长任务压缩后如何继续、跨会话规则如何可靠更新，以及怎样协调上下文压缩与缓存前缀。各模块都保留可复现的演示、测试或离线对照。

**技术栈：** Python 3.11 · DeepSeek API · MCP（stdio）· SQLite；项目实现仅使用 Python 标准库。

## 整体架构

下面展示从最小循环到当前 Harness 的演进。**黑色是最小闭环，蓝色是职责拆分与能力组件，红色是四个重点增强。** 向下箭头表示设计扩展，实际执行顺序见后面的调用链。

```mermaid
flowchart TB
    subgraph minimal["① 最小可行 Agent"]
        direction LR
        U["用户输入"] --> A["Agent Loop"]
        A --> L["模型"]
        L --> T["工具执行"]
        T --> H["消息历史 / 结果回填"]
        H --> A
    end

    subgraph components["② 拆分职责，接入组件"]
        direction LR
        B["RequestBuilder<br/>ContextWindow"] ~~~ E["ToolExecutor<br/>Registry / 权限 / Hooks"]
        E ~~~ S["Session / Trace<br/>Project Memory"]
        S ~~~ C["Skills / MCP<br/>Task System / Subagent"]
    end

    subgraph highlights["③ 在既有模块中增强"]
        direction LR
        FT["Tool<br/>有界并发 / ToolSearch"] ~~~ FC["Context<br/>三层压缩 / 任务续接"]
        FC ~~~ FM["Memory<br/>证据校验 / 版本纠错"]
        FM ~~~ FP["Prompt Cache<br/>稳定历史投影 / 前缀诊断"]
    end

    minimal -->|拆分请求、执行与状态职责| components
    components -->|围绕四类问题优化| highlights

    classDef base fill:#ffffff,stroke:#202020,color:#111111,stroke-width:2px;
    classDef component fill:#eff6ff,stroke:#2563eb,color:#1e40af,stroke-width:1.5px;
    classDef highlight fill:#fff1f2,stroke:#dc2626,color:#991b1b,stroke-width:1.5px;
    class U,A,L,T,H base;
    class B,E,S,C component;
    class FT,FC,FM,FP highlight;
    style minimal fill:#ffffff,stroke:#202020,color:#111111;
    style components fill:#f8fbff,stroke:#2563eb,color:#1e40af;
    style highlights fill:#fffafa,stroke:#dc2626,color:#991b1b;
    linkStyle 0,1,2,3,4 stroke:#202020,stroke-width:1.8px;
```

### 代码结构

```text
codeagent/
├── cli.py               # 命令行入口
├── harness.py           # 装配角色、模型、工具和权限
├── core.py              # Agent Loop，提交请求与交互事件
├── protocol.py          # 模型请求、回复和工具调用契约
├── providers.py         # DeepSeek 适配
├── tools.py             # Tool 定义、Registry 与工作区工具
├── execution.py         # 批次分组、有界并发与结果回填
├── tool_search.py       # 工具发现与按需声明
├── context.py           # RequestBuilder、请求预算与压缩
├── session_memory.py    # 后台会话摘要与快照检查
├── memory.py            # 跨会话项目记忆与版本发布
├── prompt_cache.py      # 前缀变化诊断与 usage 汇总
├── store.py             # Session 事件与原始产物
└── capabilities.py      # 将任务、技能等服务包装成 Tool
docs/                    # 模块设计、取舍与复现说明
tests/                   # 行为与回归测试
benchmarks/              # 已归档的离线对照报告
```

主循环只负责推进任务；请求组装与批次执行可独立调整；状态服务通过统一 Tool 契约接入。[架构走读](docs/02-architecture.md)

### 一条调用链

```text
CLI → Harness.agent() → Agent.run()
  → RequestBuilder.build()：工具声明 + 项目记忆 + ContextWindow.prepare()
  → ModelRequest → 模型
  → tool_calls → ToolExecutor.execute() → Registry.execute() → handler
  → 结果预算处理 → Session.record(exchange) → 下一轮请求
  → 模型不再调用工具时，记录并返回最终答复
```

## 四个重点设计

### 1. Tool：有界并发与按需发现

**实现与结果**

- `Tool` 定义 Schema、权限与并发资格；`Registry` 处理单工具校验、Hooks 和执行；`ToolExecutor` 负责整批调度。
- 按原顺序将连续安全调用分组，组内限流并发、空槽及时补位；写入等调用独占，组间等待。完成顺序可以不同，回填仍按原调用 ID 与顺序。
- ToolSearch 对名称、描述和提示词加权检索，在下一轮预算内声明完整 Schema。发现记录独立持久化，压缩后按当前工具池恢复。
- 模拟混合 I/O 批次 P50 耗时降低 **31.7%**；24 条离线标注查询 Hit@5 从 **6/24 提升至 20/24**。[调度报告](docs/03-tool-scheduling.md) · [检索报告](docs/04-tool-search.md)

**为什么这样设计：** 读取可以重叠，读写顺序需要保护；工具增多后，全量 Schema 会挤占任务上下文。并发资格、工具发现和执行授权分别检查，避免把“搜到了”当成“可以执行”。

**边界与后续：** 当前是批量非流式调度，工具错误不等于副作用回滚；ToolSearch 有额外轮次成本，小目录可能更贵。保留串行、全量声明和自动启用对照，后续用真实任务验证调用正确率与总成本。

**参考与对照：** 主要参考 Claude Code 的编排与按需发现思路。当前通过普通工具结果和下一轮声明加载工具；[Claude API](https://platform.claude.com/docs/en/agents-and-tools/tool-use/tool-use-with-prompt-caching) 提供原生 `tool_reference`，接口能力不同。

### 2. Context：三层压缩与任务续接

**实现与结果**

- **L1 大结果落盘：** 工具执行后，将超预算结果保存为 artifact，向模型提供可回查引用。
- **L2 旧结果引用化：** 保留近期完整交互，将较旧的大结果替换为事件与调用 ID 引用。
- **L3 历史分块摘要：** 超软预算后按完整事件总结，记录实际覆盖边界，重建用户原文与未覆盖的完整工具轮次。
- 可选后台 Session Memory 提前生成摘要，经过覆盖边界和重建预算检查才复用，否则回退同步摘要。
- 离线对照累计输入字符较仅历史摘要降低 **8.4%**；启用后台摘要后，同步调用 **3→0**，另有 **5 次后台调用**，已计入开销。[设计与报告](docs/05-context.md)

**为什么这样设计：** 先用可回查引用减小体积，再对历史做有损摘要。任务续接依赖“摘要覆盖到哪里、哪些原文仍需保留”；工具发现状态另存于 Session 元数据，避免依赖摘要保留 Schema 信息。

**边界与后续：** 当前使用字符预算，摘要覆盖检查也不能证明语义完整。后续补充约束遗失、证据回查和摘要错误场景，评估实际 token 与任务通过率。

**参考与对照：** 主要借鉴 Claude Code 的上下文治理与摘要续接；对照 [Gemini CLI 压缩服务](https://github.com/google-gemini/gemini-cli/blob/main/packages/core/src/context/chatCompressionService.ts) 的历史切分、近期内容保留和压缩后复核。

### 3. Memory：基于会话证据的跨会话规则纠错

**实现与验证**

- SQLite 分别保存证据、历史版本与生效指针。普通笔记可受控新增；长期规则更正需用户明确确认的会话事件。
- 发布事务先识别幂等重试，再校验基础版本、原始事件和证据新旧，防止重复发布与过期覆盖。
- 每次主模型请求按预算召回生效记忆，统一返回版本、来源与正文/引用；读取支持 `expected_version` 变化提示，测试命令执行前再次复核生效规则。
- 离线演示覆盖无效证据拒绝、v1→v2 发布、重复/过期提案、新会话召回与实际执行命令校验。[设计与演示](docs/06-memory.md)

**为什么这样设计：** 一次成功测试、一次临时例外和用户确认的长期变更，含义不同。把来源、版本发布、召回和执行分别验证，才能解释规则为何改变、后续实际用了哪个版本。

**边界与后续：** 当前 review 是显式触发的确定性流程，尚未自动识别自然语言中的全部矛盾。后续可让模型提出候选记忆与冲突，再由宿主校验来源并发布。

**参考与对照：** 参考 [Anthropic 的日志回查与记忆整理思路](https://www.anthropic.com/research/components-of-agent-memory)，对照 [LangMem](https://github.com/langchain-ai/langmem) 的前台写入和后台整理；当前未实现自动 Dreaming。

### 4. Prompt Cache：协调压缩时机与前缀稳定性

**实现与结果**

- 开启 `--cache-aware` 后，预算内沿用上次请求的历史投影，超过软阈值才推进微压缩边界，减少对已发送历史的反复改写。
- 固定选中记忆的注入顺序；Trace 记录消息与 Schema 前缀、system 公共前缀字符数，以及目录、记忆、摘要的变化。
- 预算触发策略的离线 A/B 中，相邻请求前缀完整保留 **12/39→18/39**，累计输入字符增加 **3.6%**。[设计与报告](docs/07-prompt-cache.md)

**为什么这样设计：** 立即压缩能缩短输入，也可能改写较早内容、减少前缀复用。需要同时观察输入量、缓存 usage 和摘要开销；工具、权限和记忆变化仍须及时生效。

**边界与后续：** 服务端缓存由 Provider 管理，本地前缀保留不代表实际命中。后续补充真实 API 对照，研究动态知识追加和摘要请求的前缀复用。

**参考与对照：** 对照 [Claude Code 的前缀组织](https://code.claude.com/docs/en/prompt-caching) 与 [Codex 的配置变更追加策略](https://openai.com/index/unrolling-the-codex-agent-loop/)，关注动态状态进入请求的位置。

## 其他能力

| 模块 | 实现与边界 |
| --- | --- |
| Task System | 持久化任务依赖、所有者和状态；后台作业通过 ID 查询结果，通知进入后续模型轮次。 |
| Subagent | 独立 Session 与受限工具集，复用同一 Loop；当前主要用于只读调查和审查。 |
| Skills | 先展示目录，再按需读取正文，减少无关知识进入上下文。 |
| MCP | 将 stdio JSON-RPC 工具适配成统一 Tool，复用权限、调度与结果协议。 |
| Trace | 关联用户轮、模型请求、工具结果和摘要，可按 ID 回查过程与 usage。 |

## 快速体验

### 1. 准备环境

克隆或下载本仓库，在包含 `README.md` 和 `codeagent/` 的根目录打开终端。确认 Python 为 3.11 或更高版本，无需安装第三方依赖：

```sh
python --version
```

### 2. 先跑无需密钥的演示

```sh
python -m codeagent demo
```

会看到读取代码、运行失败测试、修改文件、再次测试通过的过程，以及各轮 Trace。演示使用脚本模型，文件和测试进程实际执行，临时工作区结束后自动清理。

其他入口按需运行：

| 命令 | 观察内容 |
| --- | --- |
| `python -m codeagent demo --full` | 完整能力串联，包括 Skills、Subagent、MCP 和上下文压缩 |
| `python -m codeagent demo-search` | 搜索工具 → 下一轮加载 Schema → 调用真实 stdio MCP |
| `python -m codeagent demo-memory` | 规则更新 → 新会话召回 → 验证实际命令 |
| `python -m unittest discover -s tests -v` | 运行测试 |

### 3. 接入真实模型

在本地终端配置环境变量 `DEEPSEEK_API_KEY` 后运行。以下为 PowerShell 示例；将工作区路径替换成自己的代码目录：

```powershell
$env:DEEPSEEK_API_KEY = "<你的 API Key>"
python -m codeagent run --workspace ./trusted-repo --session review "阅读项目，说明代码入口和测试方式"
python -m codeagent trace --workspace ./trusted-repo --session review
```

需要编辑时加 `--allow-write`；执行测试需通过 `--test-command` 指定固定命令。更多预算、MCP 和后台摘要选项见 [配置说明](docs/02-architecture.md) 或 `python -m codeagent run --help`。真实模型请求会产生 API 用量，测试与 MCP 子进程以当前用户权限运行。

上述量化结果来自仓库保存的离线对照，字符数与计费 token 分别统计；真实模型的任务通过率、端到端延迟和成本收益仍需独立评测。
