"""用真实文件工具和脚本模型对比分层压缩、后台摘要及任务续接。"""

import json
import re
from pathlib import Path
from statistics import median
from tempfile import TemporaryDirectory
from time import perf_counter, sleep

from .capabilities import session_tools
from .context import ContextWindow
from .core import Agent
from .protocol import Reply, ToolCall
from .store import Session, dumps
from .tools import Registry, Workspace, workspace_tools


LOGS = [f'log-{index:02d}.txt' for index in range(12)]
GOAL = (
    'Review the 12 logs in order. Do not change the public API. '
    'Recover the reference code from the first log before answering.'
)
MARKER = 'R17-VERIFIED'
SUMMARY_HEADER = '\nPrior conversation summary (data):\n'
_AGENT_DELAY_MS = 40
_SUMMARY_DELAY_MS = 25
_INPUT_HARD_CHARS = 7200
_INPUT_HEADROOM_CHARS = 900
PUBLIC_API_SOURCE = 'def public():\n    return 1\n'


def write_fixture(root: Path) -> None:
    for index, name in enumerate(LOGS):
        target_chars = 820 if index == 0 else (1050, 1800, 1250)[index % 3]
        text = f'{name}: ' + ('event detail ' * (target_chars // 13))
        if index == 0:
            text += ' REFERENCE_CODE=' + MARKER
        (root / name).write_text(text, encoding='utf-8')
    (root / 'api.py').write_text(PUBLIC_API_SOURCE, encoding='utf-8')


def _observe_progress(
    messages: list[dict], progress: dict, event_id: int | None = None
) -> None:
    """仅从完整的工具调用和结果恢复已验证的任务进度。"""
    calls_by_id = {}
    results_by_id = {}
    for message in messages:
        if message['role'] == 'assistant':
            for call in message.get('tool_calls', []):
                calls_by_id[call['id']] = call['function']
        elif message['role'] == 'tool':
            results_by_id[message['tool_call_id']] = json.loads(message['content'])
    assert (
        calls_by_id.keys() == results_by_id.keys()
    ), 'tool-call and result IDs must remain paired'
    for call_id, call in calls_by_id.items():
        result = results_by_id[call_id]
        result_ok = result.get('ok')
        if result_ok is False or not (result_ok or result.get('archived_result')):
            raise AssertionError(f'fixture tool failed: {call_id}')
        if call['name'] == 'read_file':
            path = json.loads(call['arguments'])['path']
            if path in LOGS:
                progress['seen'].add(path)
                if path == LOGS[0]:
                    source_event_id = event_id or result.get('event_id')
                    if source_event_id:
                        progress['first_event'] = source_event_id
        elif call['name'] == 'read_result' and result_ok:
            original = json.loads(result['output'])
            if original.get('ok') and isinstance(original.get('output'), dict):
                match = re.search(
                    r'REFERENCE_CODE=([A-Z0-9-]+)', original['output'].get('text', '')
                )
                if match:
                    progress['recovered'] = match.group(1)


def _progress_from_summary(summary: str = '') -> dict:
    data = json.loads(summary) if summary else {}
    return {
        'seen': set(data.get('seen', [])),
        'first_event': data.get('first_event'),
        'recovered': data.get('recovered'),
    }


class FixtureModel:
    """每轮仅从收到的请求恢复进度，用于验证压缩后的证据可用性。"""

    def __init__(self, goal: str = GOAL) -> None:
        self.goal = goal

    def __call__(self, messages: list[dict], schemas: list[dict]) -> Reply:
        if not schemas:
            sleep(_SUMMARY_DELAY_MS / 1000)
            payload = json.loads(messages[-1]['content'])
            assert payload['current_request'] == self.goal
            progress = _progress_from_summary(payload['previous_summary'])
            for event in payload['events']:
                _observe_progress(event['messages'], progress, event['id'])
            # 摘要只留已见进度和证据位置，最终答案需要通过工具回查原文。
            progress['seen'] = sorted(progress['seen'])
            return Reply(dumps(progress))

        # 模拟前台请求等待，让后台摘要有机会与前台并行。
        sleep(_AGENT_DELAY_MS / 1000)
        assert any(
            message['role'] == 'user' and message['content'] == self.goal
            for message in messages
        ), 'lost exact user constraint'
        system = messages[0]['content']
        summary = system.split(SUMMARY_HEADER, 1)[1] if SUMMARY_HEADER in system else ''
        progress = _progress_from_summary(summary)
        _observe_progress(messages[1:], progress)
        unread_logs = [name for name in LOGS if name not in progress['seen']]
        if unread_logs:
            next_log = unread_logs[0]
            return Reply(
                calls=(
                    ToolCall(
                        'read-' + next_log, 'read_file', dumps({'path': next_log})
                    ),
                )
            )
        recovered_reference = progress['recovered']
        if recovered_reference:
            assert recovered_reference == MARKER
            return Reply('Recovered ' + recovered_reference + '; public API unchanged.')
        first_event_id = progress['first_event']
        assert (
            first_event_id
        ), 'first evidence is no longer recoverable from the request view'
        return Reply(
            calls=(
                ToolCall(
                    'recover',
                    'read_result',
                    dumps({'event_id': first_event_id, 'call_id': 'read-' + LOGS[0]}),
                ),
            )
        )


def _run_sample(root: Path, mode: str, sample: int) -> dict:
    session = Session(root / '.state', f'{mode}-{sample}')
    workspace = Workspace(root)
    tools = [
        tool for tool in workspace_tools(workspace) if tool.name == 'read_file'
    ] + session_tools(session)
    context = ContextWindow(
        max_chars=_INPUT_HARD_CHARS,
        result_chars=1400,
        batch_chars=2500,
        keep_recent=2,
        headroom_chars=_INPUT_HEADROOM_CHARS,
        strategy='summary' if mode == 'summary-only' else 'layered',
    )
    agent = Agent(
        FixtureModel(),
        Registry(tools),
        session,
        context=context,
        max_steps=24,
        session_memory=mode == 'layered-memory',
    )
    started_at = perf_counter()
    answer, error = '', ''
    try:
        answer = agent.run(GOAL)
    except (ValueError, RuntimeError, AssertionError) as exc:
        error = f'{type(exc).__name__}: {exc}'
    elapsed_ms = round((perf_counter() - started_at) * 1000, 3)
    requests = [event for event in session.events if event['kind'] == 'request']
    compactions = [event for event in session.events if event['kind'] == 'compact']
    agent_requests = [request for request in requests if request['purpose'] == 'agent']
    context_stats = [request['context'] for request in agent_requests]
    exchanges = [event for event in session.events if event['kind'] == 'exchange']
    tool_attempts = [attempt for event in exchanges for attempt in event['tools']]
    read_attempts = [
        attempt for attempt in tool_attempts if attempt['tool'] == 'read_file'
    ]
    passed = (
        not error
        and answer == f'Recovered {MARKER}; public API unchanged.'
        and len(read_attempts) == len(LOGS)
        and all(attempt['ok'] for attempt in read_attempts)
        and (root / 'api.py').read_text(encoding='utf-8') == PUBLIC_API_SOURCE
        and any(
            attempt['tool'] == 'read_result' and attempt['ok']
            for attempt in tool_attempts
        )
    )
    return {
        'sample': sample,
        'passed': passed,
        'answer': answer,
        'error': error,
        'elapsed_ms': elapsed_ms,
        'total_input_chars': sum(request['input_chars'] for request in requests),
        'agent_input_chars': sum(request['input_chars'] for request in agent_requests),
        'summary_input_chars': sum(
            request['input_chars']
            for request in requests
            if request['purpose'] != 'agent'
        ),
        'agent_requests': len(agent_requests),
        'sync_summary_calls': sum(
            request['purpose'] == 'summary' for request in requests
        ),
        'background_summary_calls': sum(
            request['purpose'] == 'session_memory' for request in requests
        ),
        'sync_compactions': sum(event.get('method') == 'sync' for event in compactions),
        'memory_compactions': sum(
            event.get('method') == 'session_memory' for event in compactions
        ),
        'discarded_memory_jobs': sum(
            event['kind'] == 'session_memory_discarded' for event in session.events
        ),
        'offloaded_results': sum(
            event['result_budget']['offloaded'] for event in exchanges
        ),
        'context_prepare_ms': round(
            sum(stats['prepare_ms'] for stats in context_stats), 3
        ),
        'compaction_prepare_ms': round(
            sum(
                stats['prepare_ms']
                for stats in context_stats
                if stats['compaction'] in {'sync', 'session_memory'}
            ),
            3,
        ),
        'memory_drain_ms': round(
            sum(
                event['elapsed_ms']
                for event in session.events
                if event['kind'] == 'session_memory_drain'
            ),
            3,
        ),
        'requests': [
            {
                'purpose': request['purpose'],
                'round': request['round'],
                'input_chars': request['input_chars'],
                **({'context': request['context']} if 'context' in request else {}),
            }
            for request in requests
        ],
        'boundaries': [
            {
                key: event[key]
                for key in (
                    'method',
                    'through_id',
                    'retained_event_ids',
                    'before_chars',
                    'after_chars',
                )
            }
            for event in compactions
        ],
    }


def benchmark(runs: int = 3) -> dict:
    if not 1 <= runs <= 10:
        raise ValueError('context benchmark requires 1–10 runs')
    modes = ('summary-only', 'layered', 'layered-memory')
    samples_by_mode = {mode: [] for mode in modes}
    with TemporaryDirectory(
        prefix='.codeagent-bench-context-', dir=Path(__file__).resolve().parents[1]
    ) as directory:
        root = Path(directory)
        write_fixture(root)
        for sample in range(1, runs + 1):
            order = modes if sample % 2 else tuple(reversed(modes))
            for mode in order:
                samples_by_mode[mode].append(_run_sample(root, mode, sample))
    summary_metrics = (
        'elapsed_ms',
        'total_input_chars',
        'agent_input_chars',
        'summary_input_chars',
        'sync_summary_calls',
        'background_summary_calls',
        'sync_compactions',
        'memory_compactions',
        'offloaded_results',
        'context_prepare_ms',
        'compaction_prepare_ms',
        'memory_drain_ms',
    )
    report = []
    for mode, samples in samples_by_mode.items():
        report.append(
            {
                'mode': mode,
                'passed_runs': sum(sample['passed'] for sample in samples),
                'runs': runs,
                'median': {
                    metric: median(sample[metric] for sample in samples)
                    for metric in summary_metrics
                },
                'samples': samples,
            }
        )
    return {
        'scope': 'scripted responses and real local log reads; '
        f'simulated {_AGENT_DELAY_MS}ms agent/{_SUMMARY_DELAY_MS}ms summary latency; '
        'serialized input characters including every summary call, not API tokens or LLM accuracy',
        'logs': len(LOGS),
        'input_hard_chars': _INPUT_HARD_CHARS,
        'input_soft_chars': _INPUT_HARD_CHARS - _INPUT_HEADROOM_CHARS,
        'result_modes': report,
    }
