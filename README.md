# CodeAgent

**一个从最小 Agent Loop 逐步搭建的 Python Coding Agent，聚焦工具增多后的调度与按需发现、长任务上下文压缩与任务接续、Memory跨会话规则纠错，以及上下文变化时的缓存前缀稳定性。**

**实现：** 
- 先打通“用户输入 → 模型调用 → 工具执行 → 结果回填”的最小闭环，让 Agent 能读取代码、修改文件并运行测试；
- 随后参接入 Skills、MCP、Subagent 、Task System等能力；
- 能力增多后，参考 Claude Code 的 Harness 思路，将请求构建拆到 `RequestBuilder`、批次调度拆到 `ToolExecutor`，由 `Harness` 统一装配模型、工具、会话与权限，让新能力通过明确的接口接入。便于后续测试与扩展。

**个人理解：Agent 运行时需要同时管理“工作”和“控制”。** 
- 工作包括agent运行时的**请求模型、执行工具与反馈结果**；
- 控制包括**用户追加输入、授权、取消、预算限制和退出清理等等** 
- 从最小循环走向成熟的 Agent，需要在工作链运行期间持续响应控制事件。当前项目已将权限与 Hooks 检查、轮数与上下文预算、轮间后台通知和资源清理放在宿主侧；运行中追加输入与统一取消通道仍是后续方向。



## 整体架构

下面用三张图展示设计演进：**黑色为最小闭环，黄色为参考 LCC 接入的能力，蓝色为参考 Claude Code 后的职责拆分，红色为四个重点增强。**

### ① 先跑通最小闭环

```mermaid
flowchart LR
    U([用户输入]) --> H[消息历史]
    H --> M[请求模型]
    M --> D{是否调用工具}
    D -->|是| T[执行工具]
    T -->|结果回填| H
    D -->|否| F([返回答复])
    classDef base fill:#ffffff,stroke:#202020,color:#111111,stroke-width:1.5px;
    class U,H,M,D,T,F base;
    linkStyle default stroke:#404040;
```

最小版本只需维护消息历史、工具定义和一个循环：模型选择动作，宿主执行动作，再把结果交回模型。

### ② 扩展能力，再重组运行边界

```mermaid
flowchart TB
    subgraph lcc["在最小循环上扩展能力"]
        K["Skills / MCP<br/>知识加载与外部工具"]
        W["Subagent / Task System<br/>子任务隔离与任务状态"]
    end
    subgraph runtime["参考 Claude Code：按职责组织 Harness"]
        H["Harness<br/>装配模型、Registry、Session 与权限"]
        H --> A["Agent Loop<br/>推进轮次、收集通知、处理预算与结束"]
        A --> B["RequestBuilder / ContextWindow<br/>选择 Schema、召回记忆、组装历史"]
        B --> M["ModelRequest → 模型"]
        M --> D{tool_calls?}
        D -->|有| E["ToolExecutor → Registry<br/>批次调度 → 单工具校验与执行"]
        E --> S["结果预算处理 → Session<br/>保存完整调用与配对结果"]
        S -->|进入下一轮| A
        D -->|无| F["记录答复，结束本轮"]
    end
    K -->|统一 Tool 接口| H
    W -->|服务与工具装配| H
    classDef extension fill:#fff8dd,stroke:#c79016,color:#77550c,stroke-width:1.5px;
    classDef runtimeNode fill:#eff6ff,stroke:#3978bb,color:#183e6a,stroke-width:1.5px;
    class K,W extension;
    class H,A,B,M,D,E,S,F runtimeNode;
    style lcc fill:#fffdf5,stroke:#c79016,color:#77550c;
    style runtime fill:#f8fbff,stroke:#3978bb,color:#183e6a;
```

请求如何构建、工具如何调度、状态如何保存分别由独立模块负责；权限、Hooks 和清理职责落在宿主边界，新增能力可复用同一 Loop。**这仍是同步批次运行时，尚未实现完整的异步控制事件循环。** [架构走读](docs/02-architecture.md)

### ③ 聚焦四个模块深入

```mermaid
flowchart LR
    T["Tool<br/>有界并发 · ToolSearch"]
    C["Context<br/>三层压缩 · 任务续接"]
    M["Memory<br/>会话证据 · 版本纠错"]
    P["Prompt Cache<br/>预算触发 · 前缀诊断"]
    T -->|结果引用 / 发现状态| C
    C -->|历史投影变化| P
    M -->|召回内容与注入顺序| P
    classDef highlight fill:#fff3f3,stroke:#cb4b4b,color:#842d2d,stroke-width:1.5px;
    class T,C,M,P highlight;
    linkStyle default stroke:#b25a5a;
```

四项增强分别落在工具执行与声明、请求历史重组、项目状态存储和请求前缀诊断中；图中箭头表示联动关系，具体机制见下文。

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

### 1. Tool：有界并发与 ToolSearch 按需发现

最初实现“向模型声明工具 → 按名称找到函数 → 执行并回填”。随后拆出三层底座：`Tool` 定义 Schema、权限与并发资格，`Registry` 负责单次校验和执行，`ToolExecutor` 负责批次编排，在此基础上增加并发与按需发现。

- **有界并发：** 按原顺序将连续安全调用分组，以线程池限流并在完成后补位；写入等调用独占，组间形成屏障。完成次序可以不同，结果仍按原调用 ID 与顺序回填。
- **ToolSearch：** 对名称、描述和提示词加权排序；保留常驻工具，按需搜索延迟项，再由下一轮 `RequestBuilder` 在预算内声明完整 Schema。
- **状态与准入：** 从成功搜索结果提取发现记录，随完整交互独立持久化；压缩后与当前可用工具池取交集恢复。执行时校验当轮声明快照，再检查权限与连接健康。
- **离线对照：** 模拟混合 I/O 批次 P50 耗时降低 **31.7%**；24 条标注查询 Hit@5 从 **6/24 提升至 20/24**。[调度报告](docs/03-tool-scheduling.md) · [检索报告](docs/04-tool-search.md)

**设计思路：** 读取等待可以重叠，读写顺序需要保护；工具多时，全量 Schema 会挤占上下文。并发和按需声明分别减少执行等待与请求负担。

**设计细节：** 工具默认不具备并发资格，需显式声明安全；存在 Hooks 时保守回退串行。搜索成功只改变后续声明候选，不授予执行权限，也不能让同批尚未声明的调用提前执行。主要借鉴 Claude Code 的编排与工具发现思路，适配当前 DeepSeek 的函数调用协议。

**边界与优化：** 当前是批量非流式调度，异常不能撤销已有副作用；关键词搜索不具备完整语义理解，小目录按需发现可能因额外轮次更贵。保留串行、全量声明和自动启用对照，后续结合真实任务评估调用正确率、延迟与总成本。

### 2. Context：三层压缩与任务续接

最初每轮直接发送完整消息历史；历史增长后，将请求视图从原始 Session 中分离，由 `ContextWindow` 治理体积、`RequestBuilder` 组装请求。压缩改变发送给模型的视图，原始事件和产物仍可回查。

- **L1 大结果落盘：** 工具执行后，将超预算结果保存为 artifact，向模型提供可回查引用。
- **L2 旧结果引用化：** 保留近期完整交互，将较旧的大结果替换为事件与调用 ID 引用。
- **L3 历史分块摘要：** 超软预算后按完整事件总结，记录实际覆盖边界，重建用户原文与未覆盖的完整工具轮次。
- **后台摘要：** 可选 Session Memory 提前生成摘要，经过覆盖边界和重建预算检查才复用，否则回退同步摘要。
- **离线对照：** 累计输入字符较仅历史摘要降低 **8.4%**；启用后台摘要后，同步调用 **3→0**，另有 **5 次后台调用**，计入总开销。[设计与报告](docs/05-context.md)

**设计思路：** 先以可回查引用替换大结果，再对历史做有损摘要；任务续接依赖明确的覆盖边界和仍需保留的原文。主要借鉴 Claude Code 的上下文治理思路，并对照其他 Agent 的历史切分与压缩后复核。

**设计细节：** L1 位于工具执行后；L2、L3 位于下一轮请求构建时。摘要按完整事件处理，调用与结果成对保留。Tool Schema 每轮依据当前工具池和独立保存的发现状态重新选择，无需依赖摘要记住工具；后台会话摘要与跨会话项目 Memory 分别管理。

**边界与优化：** 当前使用字符预算，覆盖检查不能证明摘要语义完整；后台摘要减少前台等待，也会增加调用开销。后续补充约束遗失、证据回查和错误摘要场景，验证实际 token、任务通过率与总成本。

### 3. Memory：基于会话证据的跨会话规则纠错

最初将跨会话笔记作为可检索的项目状态 --> 为处理“用户纠正旧规则、旧会话仍带着旧结论”的情况，引入 SQLite 管理证据、历史版本和生效指针，让规则更新与召回都有可校验的依据。

- **证据约束：** 普通笔记可受控新增；长期规则更正关联用户明确确认的会话事件，校验原始记录和证据新旧。
- **版本化发布：** 同一事务先识别幂等重试，再校验基础版本，保存新版本并更新生效指针，防止重复发布与过期覆盖。
- **召回与执行联动：** 每次主模型请求按预算召回生效记忆，携带版本、来源与正文/引用；读取支持 `expected_version` 变化提示，测试命令执行前再次复核当前规则。
- **离线验证：** 演示覆盖无效证据拒绝、v1→v2 发布、重复/过期提案、新会话召回与实际命令校验。[设计与演示](docs/06-memory.md)

**设计思路：** 一次成功测试、一次临时例外和用户确认的长期变更，含义不同。参考日志回查与记忆整理思路，将来源、发布、召回和执行分别验证，才能解释规则为何改变、后续用了哪个版本。

**设计细节：** SQLite 事务保证规则版本与生效指针一起更新；召回只选择当前生效项，历史版本保留供审查。版本变化时提示重新读取，固定测试命令还需在实际执行前校验，避免仅更新提示词却继续执行旧命令。

**边界与优化：** 当前 review 是显式触发的确定性流程，未实现自动 Dreaming，也不能识别自然语言中的全部矛盾。后续可让模型提出候选记忆与冲突，再由宿主校验来源并发布。

### 4. Prompt Cache：预算触发压缩与前缀稳定性

Context关注压缩后的输入长度，但是频繁改写旧历史也会改变请求前缀。因此在请求构建层加入缓存感知策略和诊断，协调 Context 的压缩时机、Memory 的注入顺序与工具声明变化。

- **预算触发：** 开启 `--cache-aware` 后，预算内沿用上次请求的历史投影，超过软阈值才推进微压缩边界，减少对已发送历史的反复改写。
- **稳定注入与诊断：** 固定选中记忆的注入顺序；Trace 记录消息与 Schema 前缀、system 公共前缀字符数，以及目录、记忆、摘要的变化。
- **离线 A/B：** 相邻请求前缀完整保留 **12/39→18/39**，累计输入字符增加 **3.6%**。[设计与报告](docs/07-prompt-cache.md)

**设计思路：** 立即压缩能缩短输入，也可能改写较早内容、减少前缀复用。参考 Claude Code、Codex 对请求组织的思路，同时观察输入量、缓存 usage 与摘要开销，评估取舍。

**设计细节：** 稳定的是预算内的历史投影和选中记忆的排列；工具池、权限与记忆版本变化仍需及时生效。前缀变化诊断与 Provider 返回的缓存 usage 分别记录，不将本地前缀相同直接计为服务端命中。

**边界与优化：** 服务端缓存由 Provider 管理，离线前缀保留数据尚不能证明真实费用下降。后续补充真实 API 对照，研究动态知识追加和摘要请求的前缀复用。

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
