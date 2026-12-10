# 第 5 课：分层压缩、任务续接和 Session Memory

会话记录与本轮模型上下文分别管理。保留原始会话证据，让请求视图可以按预算裁剪或重建。 [Anthropic · Scaling Managed Agents](https://www.anthropic.com/research/managed-agents)

## 1. 不要把会话、请求和工作区混在一起

Session 是完整的逻辑证据序列（大结果通过 artifact 引用保存），工作区是文件的当前真实状态，模型 Context 只是本次请求视图。Context 缩短并不意味着删除会话，也不会回滚文件操作。跨会话长期 Memory（项目经验）与同会话 Session Memory（当前任务/历史摘要）是不同机制。

本地 Claude Code 参考入口：

| 文件（参考源码 src 内） | 值得理解 |
|---|---|
| services/compact/autoCompact.ts | 有效窗口、预留输出空间、自动压缩阈值 |
| services/compact/microCompact.ts | 旧工具结果治理，以及相关缓存路径 |
| services/compact/sessionMemoryCompact.ts | 根据已总结边界保留未覆盖历史、维护 API 工具配对约束、复用失败的回退 |
| services/SessionMemory/sessionMemory.ts | 后台记忆提取的初始化与增量更新阈值 |

本项目独立实现的是适合当前 Python/DeepSeek adapter 的简洁版本。没有复刻 Claude 的具体 token 阈值、服务端缓存编辑、完整附件恢复或所有压缩分支。

## 2. 三层压缩怎么工作

```text
执行工具结束
    │
    ▼
L1 单条/批量结果预算  → 完整原始结果落盘 artifact，返回短引用
    │
Session 保存完整 exchange（调用、结果、ID、发现状态）
    │
    ▼
L2 请求投影 → 老结果换为 event_id/call_id 引用
    │
    ├─ <= 软阈值：直接发给模型（可提前准备 Session Memory）
    │
    ▼
L3 任务历史摘要 → 先选完整前缀/近期尾部 → 复用有效快照或现场分块总结
    │
    ▼
重新校验预算 → 当前用户原文 + 摘要 + 未覆盖完整尾部
```

输入硬上限默认 32,000 序列化字符，不是模型 token 窗口。软阈值默认硬上限减 min(3000, 硬上限10%)，作为后续请求增长余量。模型输出由 provider 的 max_tokens 另行限制，我们没有模型 tokenizer，不能将这个字符阈值包装成提供商 token 安全保证。

- L1：单条默认 4000、批量内容预算默认 9000，先处理较大项。原始结果保存成功才替换为预览和 artifact_id；写入失败保留原始证据。批量目标是尽量缩减而非无条件硬截断，若引用/参数/最新交换仍超输入硬限，停止而不是伪造结果。
- L2：旧结果（默认保留最近两个 exchange，旧文本超过360字符才替换）使用 read_result(event_id, call_id) 回查。引用保留已知的 ok 状态，旧格式没有可靠状态时不自行推断。若回查得到 artifact 引用，再用 read_artifact 分页读取。不会修改历史事件，也不会仅留下工具调用而丢掉结果 ID。
- L3：原始输入先经过前两层，达到软阈值才选择摘要。优先保留当前任务最近完整 exchange；空间不足时可以缩短保留的旧尾部，但不丢当前任务最后一次完整 exchange。当前最新用户原文始终保留。软限失败且仍在硬限内时允许延后；硬限失败明确报错。

`summary` 基线关闭 L1/L2，使用相同的 L3 完整事件摘要算法。对比必须使用新的会话，不能拿已经落盘压缩过的日志冒充未经压缩的基线。

## 3. 续接：为什么覆盖边界比一份摘要更重要

旧实现曾在摘要输入过大时裁切整段 JSON 的前半部分，却继续记录整个前缀已经摘要，可能造成丢信息。新版本按完整事件分块，冻结 SummaryPlan：

```python
@dataclass(frozen=True)
class SummaryPlan:
    base_through_id: int
    through_id: int
    previous_summary: str
    current_request: str
    entries: tuple[str, ...]  # 每项是一整个事件的序列化快照
```

摘要通过滚动 fold 更新：之前摘要 + 下一批完整事件 → 新摘要。每次摘要输入均检查硬预算、输出检查非空和字符上限；任何一步失败，都不会发布新的 compact 检查点。覆盖 ID 表示这些事件确实作为摘要输入被处理，不表示 LLM 语义上一定保留了每一条事实。

重组规则：以最新有效 compact.through_id 为边界，选择 Session 中 ID 更大的全部消息事件。重新组装当前系统提示、已发现工具 Schema、摘要、最新用户原文（避免重复）和未覆盖尾部。压缩发布当下保留尾部的原始完整消息（L1 已保存的 artifact 引用属于会话原始记录），后续请求仍可对逐渐变旧的结果执行 L2。

Tool Search 的 discovered_tools 由原始 exchange 元数据独立恢复，不依赖摘要。历史当前工作区状态不一定等同于最新文件，重要验证仍应重新读取。这里不实施崩溃时自动重放未确认的写操作；新用户请求也不等同于上一任务的原文自动恢复。最新用户请求是原文 pin，早期约束依赖摘要和原始证据回查。

### 请求组装的两项工具约束

每轮的候选工具和历史发现都从当前状态生成。按需模式给发现项单独分配 Schema 字符预算，常驻工具和当前用户要求继续进入总请求预算。压缩检查点保存消息摘要和覆盖边界。重启时通过同一份 Session 日志恢复压缩视图和发现事实，再根据当前任务、权限和预算重新选工具。

`RequestBuilder` 在上下文处理前取得工具池快照，处理后复核版本。版本根据可用工具身份、权限和 Schema 内容变化推进。同名工具变更、断连或权限变化都会使旧组装结果失效，触发有界重建。执行阶段仍核对本轮声明、参数、权限和连接健康。

## 4. Session Memory：把部分压缩工作提前

不是后台不停运行另一个全功能 Agent。开启 `--session-memory` 后，主 Agent 每次 turn 最多有一个后台工作在途。

- 初始化：请求体积达到软阈值的65%，且有可以处理的稳定旧前缀时，生成冻结的 SummaryPlan。
- 增量：已有有效快照时，仅总结新覆盖的事件。至少新增2个完整事件且序列化字符增长达到 max(256, min(3000, soft_limit//10)) 才更新。否则复用较旧的候选或到阈值同步回退。
- Worker：单工作线程，输入冻结快照，只调用模型生成无工具的摘要，返回摘要和调用统计；不操作 Session 或工作区。
- 主线程：在请求准备等安全边界收割结果、记录 usage，并原子写入 session-memory.json。结构含 session_id、版本、base_through_id、through_id、summary、memory_job_id。

为什么不能在后台用 `session.events[-1].id` 当摘要覆盖边界？因为 worker 运行期间前台会增加事件。必须使用开始时冻结的实际 through_id；之后的消息没有进入该摘要，必须完整保留。

当达到软阈值，先尝试快照：

1. 文件/结构有效，session_id 匹配。
2. base_through_id 与当前有效 compact 一致，through_id 是实际存在的完整消息事件。
3. 覆盖不能侵入必须保留的尾部。
4. 用**实际**覆盖 ID 重建，全部未覆盖事件仍在，重建后必须低于软阈值且体积减少。
5. 任一不满足就走同步分块摘要；不等待仍在运行的 worker。若前台已推进 compact，旧 worker 返回时标记 discarded，不覆盖新基线。

这是事件快照/版本检查与 I/O 并发的通用机制。线程池退出会等待已经启动的摘要工作并记账；不承诺强制结束 Python 线程，也不承诺总延迟一定更小。后台请求/响应的日志由主线程收割后写入，其事件 ID 顺序是收割顺序；实际开始由 session_memory_start 关联。DeepSeek adapter 每次独立发请求，其他自定义模型需自己确保可并发。子 Agent 仍用同步压缩，避免默认扩大后台调用数量。

## 5. 验收与实验

```powershell
python -m unittest tests.test_context tests.test_context_layers tests.test_session_memory -v
python -m codeagent bench-context --runs 3
```

归档实验中，三种模式各运行 3 次，交替次序。脚本模型读取 12 个本地日志，从当前视图和摘要重建进度，检查用户原文与工具 ID 配对，最后使用 `read_result` 找回原始参考码。验收也检查公开 API 文件的内容。9/9 次通过脚本验收，前台模型和摘要分别模拟 40 ms 与 25 ms 等待。

| 模式 | 累计 input 字符 P50 | 同步摘要调用 | 后台摘要调用 | 前台压缩准备耗时 P50 | 整次执行 P50 |
|---|---:|---:|---:|---:|---:|
| 单层摘要 | 82,124 | 7 | 0 | 210.546 ms | 864.704 ms |
| 分层同步 | 75,198 | 3 | 0 | 91.467 ms | 789.268 ms |
| 分层 + Session Memory | 79,176 | 0 | 5 | 13.474 ms | 722.182 ms |

原始样本：[context-microbench.json](../benchmarks/context-microbench.json)。

分层同步相对单层累计输入字符下降8.4%，同步摘要调用7→3。Session Memory 相比分层同步的前台压缩准备耗时减少85.3%，但累计字符增加5.3%；该样本2次压缩均复用快照，5次后台模型调用均计入总字符。前台压缩准备耗时是一次任务中成功压缩的 request prepare_ms 之和的跨样本中位数，不是网络模型延迟。

后续真实评测：保持模型/任务/工具一致，计入所有 agent、sync summary、session_memory 的实际 prompt_tokens 和缓存 usage，报告任务通过率、明确约束违例率、证据回查成功率、平均每任务摘要次数、前台压缩停顿 P50/P95 和总耗时。对照场景包括 snapshot 未就绪、长尾太大、突然大输出和摘要错误。

## 6. 走读与复习

先读 context.py 的 bound_results、_view、summarize_plan、prepare，再读 session_memory.py 的 start、candidate、poll。尝试调整 result_chars 或 background 更新门槛之一，预先预测哪项指标会上升、哪项会下降，再复跑对照。不要为了得到更漂亮的数字修改任务或只保留成功样本。

1. 当前请求硬上限72,000字符，软阈值65,000，第一层/第二层处理完只剩56,000，为什么不应立即调用同步摘要？
2. 后台摘要覆盖120号事件，前台已经记录到126；检查点复用后，哪些事件必须留在模型视图？如果前台先发布覆盖124的检查点，旧后台结果如何处理？
3. Session Memory 的前台停顿减少但总输入增加，怎样判断是否值得启用？为什么不可以将后台调用从评测分母中删掉？
