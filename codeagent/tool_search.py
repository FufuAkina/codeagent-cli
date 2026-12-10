"""从当前权限允许的工具中检索，新发现的工具在下一次请求中声明。"""

import json
import re
from collections.abc import Sequence
from typing import Literal

from .protocol import ToolCall
from .store import Session, dumps
from .tools import INTEGER, TEXT, Registry, Tool, ToolError, object_schema


SEARCH_NAME = 'tool_search'
CATALOG_CHARS = 4000
DEFAULT_THRESHOLD_PERCENT = 10
SearchMode = Literal['off', 'on', 'auto']


def _words(text: str) -> set[str]:
    spaced_text = re.sub(r'([a-z0-9])([A-Z])', r'\1 \2', text)
    return set(re.findall(r'[^\W_]+', spaced_text.casefold()))


def _keyword_score(tool: Tool, required_terms: set[str], query_terms: set[str]) -> int:
    name_terms = _words(tool.name)
    description_terms = _words(tool.description)
    hint_terms = _words(tool.search_hint)
    tool_score = 0
    for term in query_terms:
        name_score = 0
        if term in name_terms:
            name_score = 10
        elif len(term) >= 3 and any(term in name_term for name_term in name_terms):
            name_score = 5
        term_score = (
            name_score + 4 * (term in hint_terms) + 2 * (term in description_terms)
        )
        if term_score == 0 and term in required_terms:
            return 0
        tool_score += term_score
    return tool_score


def search_tools(tools: list[Tool], query: str, max_results: int = 5) -> list[str]:
    """依次处理精确名称、MCP 服务前缀与关键词排序。"""
    normalized_query = query.strip().casefold()
    if (
        not normalized_query
        or len(normalized_query) > 400
        or type(max_results) is not int
        or not 1 <= max_results <= 10
    ):
        raise ToolError('query must contain 1–400 characters; max_results must be 1–10')
    canonical_names = {tool.name.casefold(): tool.name for tool in tools}
    if normalized_query.startswith('select:'):
        selected_names = normalized_query.removeprefix('select:').split(',')
        matched_names = (canonical_names.get(name.strip()) for name in selected_names)
        return list(dict.fromkeys(name for name in matched_names if name))[:max_results]
    if normalized_query in canonical_names:
        return [canonical_names[normalized_query]]

    # 精确查询也可以找到常驻工具，模糊查询只需检索延迟声明的工具。
    deferred_tools = [tool for tool in tools if tool.deferred]
    if normalized_query.startswith('mcp__') and ' ' not in normalized_query:
        service_prefix = normalized_query.rstrip('_')
        if '__' not in service_prefix.removeprefix('mcp__'):
            # 补全服务名分隔符，避免裸服务名 docs 命中 docs2。
            service_prefix += '__'
        return sorted(
            tool.name
            for tool in deferred_tools
            if tool.name.casefold().startswith(service_prefix)
        )[:max_results]

    required_terms: set[str] = set()
    optional_terms: set[str] = set()
    for term in normalized_query.split():
        if term.startswith('+'):
            required_terms.update(_words(term))
        else:
            optional_terms.update(_words(term))
    query_terms = required_terms | optional_terms
    ranked_tools = []
    for tool in deferred_tools:
        score = _keyword_score(tool, required_terms, query_terms)
        if score:
            ranked_tools.append((-score, tool.name))
    return [name for _, name in sorted(ranked_tools)[:max_results]]


class ToolSearch:
    """并发工具任务只返回候选名，发现记录统一随整批结果写入会话。"""

    def __init__(
        self,
        registry: Registry,
        *,
        mode: Literal['on', 'auto'] = 'on',
        threshold_percent: int = DEFAULT_THRESHOLD_PERCENT,
    ) -> None:
        self.registry = registry
        self.mode = mode
        self.threshold_percent = threshold_percent
        registry.add(
            Tool(
                SEARCH_NAME,
                'Find deferred tools by English keywords, +required terms, MCP server prefix '
                '(mcp__docs), or select:name1,name2. Names only: matching schemas compete '
                'for space in the next model request. Call only tools declared there.',
                object_schema(
                    {
                        'query': TEXT,
                        'max_results': {
                            **INTEGER,
                            'description': 'Maximum matches, 1–10 (default 5).',
                        },
                    },
                    ('query',),
                ),
                self.search,
                concurrency_safe=True,
            )
        )

    def search(self, query: str, max_results: int = 5) -> dict[str, list[str] | str]:
        matches = search_tools(self.registry.available(), query, max_results)
        return {
            'matches': matches,
            'hint': (
                'Check which full schemas fit in the next request before calling.'
                if matches
                else 'No match; try different keywords.'
            ),
        }

    def plan(
        self,
        session: Session,
        available: Sequence[Tool],
        context_chars: int,
        *,
        task_query: str,
        deferred_budget_chars: int,
    ) -> tuple[list[dict], str, dict]:
        resident = [tool for tool in available if not tool.deferred]
        deferred = [tool for tool in available if tool.deferred]
        resident_schemas = [tool.declaration() for tool in resident]
        deferred_schemas = {tool.name: tool.declaration() for tool in deferred}
        mode = self.mode
        stats: dict = {'configured_mode': mode, 'effective_mode': 'off'}
        if mode == 'auto':
            full_schemas = [
                deferred_schemas[tool.name] if tool.deferred else tool.declaration()
                for tool in available
                if tool.name != SEARCH_NAME
            ]
            full_chars = len(dumps(full_schemas))
            deferred_chars = len(dumps(list(deferred_schemas.values()))) - 2
            limit_chars = context_chars * self.threshold_percent / 100
            first_catalog = self._catalog([tool.name for tool in deferred])
            initial_chars = (
                len(dumps(resident_schemas)) + len(dumps(first_catalog)) - 2
            )
            # 以未发现时的成本决定模式，避免搜索命中后切换回全量声明。
            should_defer = (
                bool(deferred)
                and deferred_chars >= limit_chars
                and initial_chars < full_chars
            )
            stats.update(
                deferred_schema_chars=deferred_chars,
                threshold_chars=limit_chars,
                initial_savings_chars=full_chars - initial_chars,
            )
            if not should_defer:
                return full_schemas, '', stats
        if not any(tool.name == SEARCH_NAME for tool in resident):
            # 搜索工具被撤权时，直接声明当前仍可用的工具。
            return [tool.declaration() for tool in available], '', stats

        active, active_stats = self._select_discovered(
            session, deferred, deferred_schemas, task_query, deferred_budget_chars
        )
        # 排序用于选择候选，实际声明仍按 Registry 顺序，常驻前缀保持稳定。
        visible_schemas = list(resident_schemas)
        hidden_names = []
        for tool in deferred:
            if tool.name in active:
                visible_schemas.append(deferred_schemas[tool.name])
            else:
                hidden_names.append(tool.name)
        return visible_schemas, self._catalog(hidden_names), {
            **stats, **active_stats, 'effective_mode': 'on',
        }

    @staticmethod
    def _select_discovered(
        session: Session,
        deferred: list[Tool],
        schemas: dict[str, dict],
        task_query: str,
        budget_chars: int,
    ) -> tuple[set[str], dict]:
        discovered_at: dict[str, int] = {}
        used_at: dict[str, int] = {}
        latest_discoveries: set[str] = set()
        latest_exchange_id = 0
        for event in session.events:
            if event['kind'] == 'user':
                latest_discoveries.clear()
                latest_exchange_id = 0
            if event['kind'] != 'exchange':
                continue
            latest_exchange_id = event['id']
            latest_discoveries = set(event.get('discovered_tools', ()))
            for name in latest_discoveries:
                discovered_at[name] = event['id']
            for attempt in event.get('tools', ()):
                if attempt.get('ok') and 'tool' in attempt:
                    used_at[attempt['tool']] = event['id']

        query_terms = _words(task_query)
        required_terms: set[str] = set()
        ranked = sorted(
            (tool for tool in deferred if tool.name in discovered_at),
            key=lambda tool: (
                tool.name not in latest_discoveries,
                used_at.get(tool.name) != latest_exchange_id,
                -_keyword_score(tool, required_terms, query_terms),
                -used_at.get(tool.name, 0),
                -discovered_at[tool.name],
                tool.name,
            ),
        )
        active: set[str] = set()
        used_chars = 0
        for tool in ranked:
            # tool_search 本身是常驻项，追加一个 Schema 会再占用一个逗号。
            extra_chars = len(dumps(schemas[tool.name])) + 1
            if used_chars + extra_chars <= budget_chars:
                active.add(tool.name)
                used_chars += extra_chars
        return active, {
            'history_discovered': len(discovered_at),
            'eligible_discovered': len(ranked),
            'declared_discovered': len(active),
            'deferred_budget_chars': budget_chars,
            'declared_deferred_chars': used_chars,
        }

    @staticmethod
    def _catalog(deferred_names: list[str]) -> str:
        if not deferred_names:
            return ''
        header = '\nDeferred tools (names only; search before calling): '
        ordered_names = sorted(deferred_names)
        catalog = header + ', '.join(ordered_names)
        if len(catalog) <= CATALOG_CHARS:
            return catalog

        # 给省略提示预留空间，整个目录都受预算约束。
        suffix_template = ' (and {} more; use keyword search)'
        suffix_chars = len(suffix_template.format(len(ordered_names)))
        listed_names: list[str] = []
        catalog_chars = len(header) + suffix_chars
        for name in ordered_names:
            next_chars = len(name) + (2 if listed_names else 0)
            if catalog_chars + next_chars > CATALOG_CHARS:
                break
            listed_names.append(name)
            catalog_chars += next_chars
        omitted_count = len(ordered_names) - len(listed_names)
        return header + ', '.join(listed_names) + suffix_template.format(omitted_count)

    def discoveries(
        self, calls: Sequence[ToolCall], messages: Sequence[dict]
    ) -> list[str]:
        """收录成功搜索命中的工具，按首次出现的顺序去重。"""
        eligible_names = {
            tool.name for tool in self.registry.available() if tool.deferred
        }
        discovered_names: dict[str, None] = {}
        for call, message in zip(calls, messages, strict=True):
            if call.name != SEARCH_NAME:
                continue
            result = json.loads(message['content'])
            if not result['ok']:
                continue
            for name in result['output']['matches']:
                if name in eligible_names:
                    discovered_names[name] = None
        return list(discovered_names)
