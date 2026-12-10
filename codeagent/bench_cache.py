"""用同一取证任务对比 L2 策略，或用最小请求验证 Provider 的前缀缓存。"""

import json
from math import isfinite
from pathlib import Path
from statistics import median
from tempfile import TemporaryDirectory
from time import perf_counter, sleep
from uuid import uuid4

from .bench_context import (
    GOAL,
    LOGS,
    MARKER,
    PUBLIC_API_SOURCE,
    FixtureModel,
    write_fixture,
)
from .capabilities import session_tools
from .context import ContextWindow
from .core import SYSTEM, Agent
from .prompt_cache import summarize_usage
from .protocol import Model
from .store import Session
from .tools import Registry, Workspace, workspace_tools


CACHE_GOAL = (
    GOAL + ' Read files log-00.txt through log-11.txt. Use one read_file call per round, '
    'waiting for its result before reading the next log. '
    'Include the exact reference code in your final answer.'
)


def probe(model: Model, *, pause_seconds: float = 2) -> dict:
    """固定模型与间隔，观察重复、追加尾部和改动开头的请求。"""
    instruction = ' is the experiment ID. Reply with OK only.'
    system = {
        'role': 'system',
        'content': uuid4().hex + instruction,
    }
    user = {
        'role': 'user',
        'content': 'Synthetic log for evaluation:\n'
        + '\n'.join(f'event {index:04d}: verified parser output' for index in range(240)),
    }
    seed = [system, user]
    appended = [
        *seed,
        {'role': 'assistant', 'content': 'OK'},
        {'role': 'user', 'content': 'Say OK again.'},
    ]
    changed_system = {**system, 'content': uuid4().hex + instruction}
    requests = [
        ('initial', seed),
        ('repeat', seed),
        ('append_tail', appended),
        ('change_start', [changed_system, user]),
    ]
    samples = []
    for case, messages in requests:
        if samples:
            sleep(pause_seconds)
        started_at = perf_counter()
        reply = model(messages, [])
        samples.append(
            {
                'case': case,
                'elapsed_ms': round((perf_counter() - started_at) * 1000, 3),
                'usage': summarize_usage([reply.usage]),
            }
        )
    return {'pause_seconds': pause_seconds, 'samples': samples}


def _run_sample(
    root: Path, policy: str, sample: int, model: Model | None
) -> tuple[dict, list[dict[str, int]]]:
    session = Session(root / '.state', f'{policy}-{sample}')
    tools = [
        tool for tool in workspace_tools(Workspace(root)) if tool.name == 'read_file'
    ] + session_tools(session)
    agent = Agent(
        model if model is not None else FixtureModel(CACHE_GOAL),
        Registry(tools),
        session,
        context=ContextWindow(
            max_chars=7200,
            result_chars=1400,
            batch_chars=2500,
            keep_recent=2,
            headroom_chars=900,
            cache_aware=policy == 'budget',
        ),
        max_steps=24,
        # 每个样本的首段不同，样本内保持原样，减少两组互相预热。
        system=f'{uuid4().hex} is the evaluation run ID.\n' + SYSTEM,
    )
    started_at = perf_counter()
    answer, error = '', ''
    try:
        answer = agent.run(CACHE_GOAL)
    except (ValueError, RuntimeError, AssertionError) as exc:
        error = f'{type(exc).__name__}: {exc}'
    elapsed_ms = round((perf_counter() - started_at) * 1000, 3)

    requests = [event for event in session.events if event['kind'] == 'request']
    usage_by_id = {
        event['request_id']: event['usage']
        for event in session.events
        if event['kind'] == 'model'
    }
    usages = [usage_by_id.get(request['id'], {}) for request in requests]
    read_paths = []
    for event in session.events:
        if event['kind'] != 'exchange':
            continue
        successful_reads = {
            attempt['call_id']
            for attempt in event['tools']
            if attempt['ok'] and attempt['tool'] == 'read_file'
        }
        for call in event['messages'][0]['tool_calls']:
            if call['id'] in successful_reads:
                read_paths.append(json.loads(call['function']['arguments'])['path'])
    passed = (
        not error
        and MARKER in answer
        and list(dict.fromkeys(read_paths)) == LOGS
        and (root / 'api.py').read_text(encoding='utf-8') == PUBLIC_API_SOURCE
    )
    compared_rounds = [
        request['cache']
        for request in requests
        if request['purpose'] == 'agent' and request['cache']['previous_messages']
    ]
    result = {
        'sample': sample,
        'passed': passed,
        'error': error,
        'elapsed_ms': elapsed_ms,
        'logs_read': len(set(read_paths) & set(LOGS)),
        'input_chars': sum(request['input_chars'] for request in requests),
        'summary_requests': sum(request['purpose'] != 'agent' for request in requests),
        'compared_rounds': len(compared_rounds),
        'preserved_prefix_rounds': sum(
            not comparison['changes'] for comparison in compared_rounds
        ),
        'usage': summarize_usage(usages),
    }
    return result, usages


def benchmark(
    runs: int = 1,
    *,
    model: Model | None = None,
    input_prices: tuple[float, float] | None = None,
) -> dict:
    """保留全量请求开销，包括摘要、失败任务与缺失 usage 的请求。"""
    if not 1 <= runs <= 5:
        raise ValueError('cache benchmark requires 1–5 runs')
    if input_prices is not None and (
        model is None or any(not isfinite(price) or price < 0 for price in input_prices)
    ):
        raise ValueError('input prices require a live model and finite nonnegative rates')

    policies = ('eager', 'budget')
    samples = {policy: [] for policy in policies}
    usages: dict[str, list[dict[str, int]]] = {policy: [] for policy in policies}
    with TemporaryDirectory(
        prefix='.codeagent-bench-cache-', dir=Path(__file__).resolve().parents[1]
    ) as directory:
        root = Path(directory)
        write_fixture(root)
        for sample in range(1, runs + 1):
            order = policies if sample % 2 else tuple(reversed(policies))
            for policy in order:
                result, request_usages = _run_sample(root, policy, sample, model)
                samples[policy].append(result)
                usages[policy].extend(request_usages)

    results = []
    for policy in policies:
        runs_for_policy = samples[policy]
        passed = sum(run['passed'] for run in runs_for_policy)
        usage = summarize_usage(usages[policy])
        cost_usd = None
        if (
            input_prices is not None
            and passed
            and usage['with_cache_usage'] == usage['requests']
        ):
            hit_price, miss_price = input_prices
            total = usage['hit_tokens'] * hit_price + usage['miss_tokens'] * miss_price
            cost_usd = total / 1_000_000 / passed
        results.append(
            {
                'policy': policy,
                'runs': runs,
                'passed_runs': passed,
                'median_elapsed_ms': median(run['elapsed_ms'] for run in runs_for_policy),
                'median_input_chars': median(run['input_chars'] for run in runs_for_policy),
                'compared_rounds': sum(run['compared_rounds'] for run in runs_for_policy),
                'preserved_prefix_rounds': sum(
                    run['preserved_prefix_rounds'] for run in runs_for_policy
                ),
                'usage': usage,
                'input_usd_per_passed_task': cost_usd,
                'samples': runs_for_policy,
            }
        )
    return {
        'mode': 'live' if model is not None else 'offline',
        'logs_per_task': len(LOGS),
        'input_prices_usd_per_million': input_prices,
        'results': results,
    }
