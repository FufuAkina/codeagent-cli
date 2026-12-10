"""对比请求前缀，按 Provider 返回的 usage 汇总真实缓存数据。"""

from collections.abc import Iterable, Mapping

from .protocol import ModelRequest


def _common_system_prefix_chars(previous: ModelRequest, current: ModelRequest) -> int:
    if not previous.messages or not current.messages:
        return 0
    before, after = previous.messages[0], current.messages[0]
    if before.get('role') != 'system' or after.get('role') != 'system':
        return 0
    before_text, after_text = before.get('content'), after.get('content')
    if not isinstance(before_text, str) or not isinstance(after_text, str):
        return 0
    for index, (before_char, after_char) in enumerate(zip(before_text, after_text)):
        if before_char != after_char:
            return index
    return min(len(before_text), len(after_text))


def compare_requests(previous: ModelRequest | None, current: ModelRequest) -> dict:
    """比较同一任务内相邻请求的组装结果。"""
    if previous is None:
        return {
            'shared_prefix_messages': 0,
            'previous_messages': 0,
            'shared_prefix_tools': 0,
            'previous_tools': 0,
            'common_system_prefix_chars': 0,
            'first_changed_message': None,
            'catalog_changed': False,
            'memory_changed': False,
            'summary_changed': False,
            'changes': ['first_request'],
        }

    shared_messages = 0
    for previous_message, current_message in zip(previous.messages, current.messages):
        if previous_message != current_message:
            break
        shared_messages += 1

    changes = []
    if previous.tools != current.tools:
        changes.append('tool_schemas')
    memory_changed = previous.memory_stats.get('notes', []) != current.memory_stats.get(
        'notes', []
    )
    if memory_changed:
        changes.append('memory')
    previous_context, current_context = previous.context_stats, current.context_stats
    catalog_changed = previous_context.get('catalog_digest') != current_context.get(
        'catalog_digest'
    )
    if catalog_changed:
        changes.append('tool_catalog')
    summary_changed = previous_context.get('summary_digest') != current_context.get(
        'summary_digest'
    )
    if summary_changed:
        changes.append('summary')
    if previous_context.get('through_id') != current_context.get('through_id'):
        changes.append('summary_boundary')
    if previous.messages[:1] != current.messages[:1]:
        changes.append('system')
    previous_count = len(previous.messages)
    if previous.messages[1:] != current.messages[1:previous_count]:
        changes.append('history')
    # 仅追加消息时，上一请求的消息没有发生变化。
    first_changed_message = shared_messages if shared_messages < previous_count else None

    shared_tools = 0
    for previous_tool, current_tool in zip(previous.tools, current.tools):
        if previous_tool != current_tool:
            break
        shared_tools += 1
    return {
        'shared_prefix_messages': shared_messages,
        'previous_messages': previous_count,
        'shared_prefix_tools': shared_tools,
        'previous_tools': len(previous.tools),
        'common_system_prefix_chars': _common_system_prefix_chars(previous, current),
        'first_changed_message': first_changed_message,
        'catalog_changed': catalog_changed,
        'memory_changed': memory_changed,
        'summary_changed': summary_changed,
        'changes': changes,
    }


def summarize_usage(usages: Iterable[Mapping[str, int]]) -> dict:
    """汇总 DeepSeek 的缓存计数，保留 usage 缺失的样本数。"""
    requests = measured = hit_tokens = miss_tokens = 0
    for usage in usages:
        requests += 1
        hits = usage.get('prompt_cache_hit_tokens')
        misses = usage.get('prompt_cache_miss_tokens')
        if type(hits) is not int or type(misses) is not int or min(hits, misses) < 0:
            continue
        measured += 1
        hit_tokens += hits
        miss_tokens += misses

    input_tokens = hit_tokens + miss_tokens
    return {
        'requests': requests,
        'with_cache_usage': measured,
        'hit_tokens': hit_tokens if measured else None,
        'miss_tokens': miss_tokens if measured else None,
        'input_tokens': input_tokens if measured else None,
        'hit_token_ratio': hit_tokens / input_tokens if input_tokens else None,
    }
