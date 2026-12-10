# Prompt Cache 与预算触发压缩

DeepSeek 默认对可匹配的请求前缀复用计算状态。CodeAgent 的优化位于请求组装层。历史窗口有余量时，尽量在已发送的历史后追加新消息。Provider 在 `usage` 中返回实际命中和未命中的输入 token。 [DeepSeek 上下文缓存](https://api-docs.deepseek.com/guides/kv_cache/)

## 压缩和续接

1. **L1 大结果落盘。** 工具执行结束时，超预算结果从第一轮就以可回查的引用进入会话。
2. **L2 旧结果按软预算改写。** 开启 `--cache-aware` 后，沿用上次主模型请求的 `micro_through_id`。这个事件 ID 决定哪段历史参与微压缩，新事件先追加。请求超过软预算时才推进该边界，用引用替换合格的旧结果并裁剪过时通知。之后在同一摘要边界内沿用该投影，重开会话时也能从已记录的请求恢复。
3. **L3 摘要。** L2 后仍超软预算时，沿用当前的 Session Memory 候选检查或同步分块摘要。L3 建立新请求前缀，重建用户原文和未覆盖的完整工具交互，然后重置 L2 边界。硬预算和原证据回查仍由 ContextWindow 负责。

工具发现、权限变化和记忆更正会正常进入下次请求。按需模式保留稳定排序的常驻工具段，后接发现项。Trace 对比相邻请求的相同开头消息数和工具 Schema 数，并标记工具、记忆版本、摘要边界、系统消息和历史变化。排序减少宿主的声明顺序抖动，工具目录与 Schema 内容变化仍可能影响缓存。实际命中数据可用 `request_id` 与模型返回的 usage 对齐。 [context.py](../codeagent/context.py) · [prompt_cache.py](../codeagent/prompt_cache.py)

`request.cache` 在同一次用户任务内比较相邻主请求。`common_system_prefix_chars` 记录首条 system 消息的公共前缀字符数，`first_changed_message` 是从 0 开始的消息下标，只有尾部追加时为 `null`。这个下标为 0 时，system 内部仍可能有较长的公共前缀。

- `catalog_changed` 和 `summary_changed` 比较实际注入文本的指纹。摘要边界变化另记为 `summary_boundary`，因此同一边界上的正文变化也可识别。
- `memory_changed` 比较注入的笔记及版本、来源和表示形式。随着工具、权限或生效记忆变化，请求仍会按最新状态组装。
- 每个用户任务的首个请求标记为 `first_request`。前缀字符数用于本地诊断，缓存命中 token 以关联的 `model.usage` 为准。

## 复现实验

```powershell
python -m codeagent bench-cache --runs 3
python -m codeagent bench-cache --probe
python -m codeagent bench-cache --live --runs 1
```

- **离线 A/B** 使用脚本模型和本地合成日志。两组使用相同的 L1、L3、工具和任务，只切换 L2 策略。验收检查首次读取日志的顺序、末轮答案中的证据码，以及公开 API 文件的内容。统计主循环和摘要的累计输入字符。
- **真实 API 探针** 发送初始长请求，再分别重复、追加尾部和改动开头，调用间隔固定为 2 秒。四次请求发送的都是合成文本。服务商缓存写入耗时和淘汰可能影响结果。 [DeepSeek 前缀匹配规则](https://api-docs.deepseek.com/guides/kv_cache/#cache-persistence-and-hit-rules)
- **真实模型 A/B** 让 DeepSeek 驱动同一取证任务，交替两种策略的运行次序，每个样本使用独立的开头标识。报告任务通过率、总耗时、输入 token 及命中 token 占比。可用 `--input-prices` 依次传入命中价和未命中价，单位为美元每百万 token，估算所有尝试的输入成本除以成功任务数。缺少任何请求的缓存 usage 时，费用留空。 [DeepSeek 定价](https://api-docs.deepseek.com/quick_start/pricing/)

## 离线实测

同一 12 文件取证任务，每组 3 次。 [原始报告](../benchmarks/prompt-cache-microbench.json)

| L2 策略 | 通过 | 完整保留相邻请求前缀 | 每任务累计输入字符中位数 |
|---|---:|---:|---:|
| 提前微压缩 | 3/3 | 12/39 | 79,332 |
| 预算触发微压缩 | 3/3 | 18/39 | 82,171 |

预算触发策略保留了更多完整前缀，累计输入字符增加约 3.6%。前缀数据基于本地组装的完整消息比较。真实 API 命中、计费 token 和成本需要使用配置好的 DeepSeek API 实测。

## 走读入口

从 `ContextWindow._prepare_history` 看压缩边界如何推进。再沿 `Agent._call_model` 看请求差异和 usage 如何通过 ID 配对。最后读 `bench_cache.benchmark`，确认哪些调用进入总开销、任务成功如何验收。
