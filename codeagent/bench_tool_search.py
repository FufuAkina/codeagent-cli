"""用脚本模型度量工具检索效果和声明策略的请求字符数。"""

import json
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

from .context import ContextWindow
from .core import Agent
from .protocol import Reply, ToolCall
from .store import Session, dumps
from .tool_search import search_tools
from .tools import INTEGER, TEXT, Registry, Tool, object_schema


# 模拟工具只返回构造的数据，检索对照全程在本地运行。
DOMAINS = {
    'python': 'interpreter language',
    'testing': 'pytest assertions',
    'frontend': 'browser interface',
    'backend': 'web service',
    'database': 'relational SQL',
    'packaging': 'dependency distribution',
    'git': 'version control',
    'style': 'formatting conventions',
    'build': 'compilation artifacts',
    'docs': 'reference manual',
}
ACTIONS = {
    'lookup': ('retrieve one matching reference', 'find locate'),
    'list': ('enumerate entries in the catalog', 'browse inventory'),
    'describe': ('explain one concept in detail', 'definition meaning'),
    'examples': ('return sample snippets', 'illustration tutorial'),
    'compare': ('show differences between two entries', 'contrast versus'),
    'summarize': ('condense an entry into key points', 'digest overview'),
    'outline': ('return the headings of a section', 'structure sections'),
    'related': ('find associated entries', 'similar alternatives'),
    'history': ('return revision notes', 'changelog evolution'),
    'validate': ('check a reference against rules', 'verify correctness'),
}

# 先按查询语义标注目标工具，再比较排序。样例包括歧义和改写。
KEYWORD_CASES = (
    ('python lookup', 'python', 'lookup'),
    ('pytest sample snippets', 'testing', 'examples'),
    ('browser interface contrast', 'frontend', 'compare'),
    ('web service definition', 'backend', 'describe'),
    ('SQL verify', 'database', 'validate'),
    ('dependency distribution overview', 'packaging', 'summarize'),
    ('version control changelog', 'git', 'history'),
    ('formatting conventions structure', 'style', 'outline'),
    ('compilation artifacts alternatives', 'build', 'related'),
    ('reference manual inventory', 'docs', 'list'),
    ('+testing verify', 'testing', 'validate'),
    ('+database sample', 'database', 'examples'),
    ('+docs compare', 'docs', 'compare'),
    ('+frontend +browser tutorial', 'frontend', 'examples'),
    ('git evolution', 'git', 'history'),
    ('python headings', 'python', 'outline'),
    ('packaging find', 'packaging', 'lookup'),
    ('build digest', 'build', 'summarize'),
    ('style meaning', 'style', 'describe'),
    ('backend inventory', 'backend', 'list'),
    ('persistent storage walkthrough', 'database', 'examples'),
    ('how did the interface change over time', 'frontend', 'history'),
    ('python refs', 'python', 'related'),
    ('checking package compatibility', 'packaging', 'validate'),
)


def _fixture_tool(
    name: str, description: str, *, hint: str = '', deferred: bool = True
) -> Tool:
    def lookup(query: str, limit: int = 5) -> dict[str, str]:
        return {'reference': name, 'query': query}

    schema = object_schema(
        {
            'query': {
                'type': 'string',
                'description': 'Reference or topic to look up.',
            },
            'limit': {
                'type': 'integer',
                'description': 'Maximum number of matching catalog entries.',
            },
        },
        ('query',),
    )
    return Tool(
        name,
        description,
        schema,
        lookup,
        concurrency_safe=True,
        deferred=deferred,
        search_hint=hint,
    )


def _catalog() -> list[Tool]:
    tools = [
        _fixture_tool(
            'read_reference', 'Read the common project guide.', deferred=False
        )
    ]
    for domain, subject in DOMAINS.items():
        for action, (description, hint) in ACTIONS.items():
            tools.append(
                _fixture_tool(
                    f'mcp__{domain}__{action}',
                    f'{description.capitalize()} for {subject} documentation.',
                    hint=hint,
                )
            )
    return tools


def _retrieval(tools: list[Tool]) -> dict:
    name_only_tools = [replace(tool, description='', search_hint='') for tool in tools]
    query_results = []
    for query, domain, action in KEYWORD_CASES:
        target_name = f'mcp__{domain}__{action}'
        name_only_matches = search_tools(name_only_tools, query)
        weighted_matches = search_tools(tools, query)
        weighted_hit = target_name in weighted_matches
        query_results.append(
            {
                'query': query,
                'target': target_name,
                'name_only_top5': name_only_matches,
                'weighted_top5': weighted_matches,
                'name_only_hit': target_name in name_only_matches,
                'weighted_hit': weighted_hit,
                'weighted_rank': weighted_matches.index(target_name) + 1
                if weighted_hit
                else None,
            }
        )
    query_count = len(query_results)
    name_only_hits = sum(result['name_only_hit'] for result in query_results)
    weighted_hits = sum(result['weighted_hit'] for result in query_results)
    return {
        'query_count': query_count,
        'name_only_hits': name_only_hits,
        'weighted_hits': weighted_hits,
        'name_only_hit_at5_pct': round(100 * name_only_hits / query_count, 1),
        'weighted_hit_at5_pct': round(100 * weighted_hits / query_count, 1),
        'weighted_mrr_at5': round(
            sum(
                1 / result['weighted_rank']
                for result in query_results
                if result['weighted_rank']
            )
            / query_count,
            3,
        ),
        'queries': query_results,
    }


def _run_case(
    tools: list[Tool], root: Path, name: str, targets: list[str], lazy: bool
) -> dict:
    session = Session(root, name + ('-lazy' if lazy else '-full'))

    def model(messages: list[dict], schemas: list[dict]) -> Reply:
        visible_tool_names = {schema['function']['name'] for schema in schemas}
        if any(message.get('tool_call_id') == 'target-0' for message in messages):
            resolved_targets = [
                json.loads(message['content'])['output']['reference']
                for message in messages
                if message.get('tool_call_id', '').startswith('target-')
            ]
            assert resolved_targets == targets
            return Reply(dumps(resolved_targets))
        missing_targets = [
            target for target in targets if target not in visible_tool_names
        ]
        if missing_targets:
            assert lazy and 'tool_search' in visible_tool_names
            return Reply(
                calls=(
                    ToolCall(
                        'discover',
                        'tool_search',
                        dumps({'query': 'select:' + ','.join(missing_targets)}),
                    ),
                )
            )
        return Reply(
            calls=tuple(
                ToolCall(f'target-{index}', target, dumps({'query': 'example'}))
                for index, target in enumerate(targets)
            )
        )

    agent = Agent(
        model,
        Registry(tools),
        session,
        tool_search=lazy,
        context=ContextWindow(200_000),
    )
    started_at = perf_counter()
    answer = agent.run('Retrieve the selected reference entries.')
    elapsed_ms = round(1000 * (perf_counter() - started_at), 3)
    requests = [event for event in session.events if event['kind'] == 'request']
    assert all(
        request['purpose'] == 'agent' for request in requests
    ), 'fixture must not trigger summary'
    return {
        'answer': json.loads(answer),
        'model_requests': len(requests),
        'first_schema_chars': requests[0]['schema_chars'],
        'first_input_chars': requests[0]['input_chars'],
        'total_schema_chars': sum(request['schema_chars'] for request in requests),
        'total_input_chars': sum(request['input_chars'] for request in requests),
        'host_elapsed_ms': elapsed_ms,
        'requests': [
            {
                key: request[key]
                for key in ('round', 'tool_names', 'schema_chars', 'input_chars')
            }
            for request in requests
        ],
    }


def benchmark() -> dict:
    tools = _catalog()
    cases = [
        ('resident-only', ['read_reference']),
        ('one-deferred', ['mcp__testing__examples']),
        ('two-deferred', ['mcp__database__validate', 'mcp__python__lookup']),
    ]

    def compare(
        pool: list[Tool], directory: Path, name: str, targets: list[str]
    ) -> dict:
        full = _run_case(pool, directory, name, targets, False)
        lazy = _run_case(pool, directory, name, targets, True)
        assert full['answer'] == lazy['answer']
        return {
            'case': name,
            'targets': targets,
            'full': full,
            'lazy': lazy,
            'first_schema_reduction_pct': round(
                100 * (1 - lazy['first_schema_chars'] / full['first_schema_chars']), 1
            ),
            'total_input_reduction_pct': round(
                100 * (1 - lazy['total_input_chars'] / full['total_input_chars']), 1
            ),
            'extra_model_requests': lazy['model_requests'] - full['model_requests'],
        }

    with TemporaryDirectory(
        prefix='.codeagent-bench-search-', dir=Path(__file__).resolve().parents[1]
    ) as directory:
        root = Path(directory)
        results = [compare(tools, root, name, targets) for name, targets in cases]
        # 小工具池沿用相同的声明和目标，用来观察搜索额外一轮的成本。
        small = [
            tool
            for tool in tools
            if tool.name
            in {
                'read_reference',
                'mcp__testing__examples',
                'mcp__python__lookup',
                'mcp__database__validate',
            }
        ]
        small_result = compare(small, root, 'small-catalog', ['mcp__testing__examples'])
    return {
        'scope': 'synthetic reference catalog; scripted model, host request characters, not tokens or live traffic',
        'deferred_tools': sum(tool.deferred for tool in tools),
        'resident_tools': sum(not tool.deferred for tool in tools),
        'retrieval': _retrieval(tools),
        'request_volume': results,
        'small_catalog': {
            'deferred_tools': 3,
            'resident_tools': 1,
            'comparison': small_result,
        },
    }
