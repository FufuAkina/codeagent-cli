import argparse
import json
import sys
from collections.abc import Sequence
from contextlib import ExitStack
from dataclasses import asdict
from pathlib import Path

from .bench_cache import benchmark as benchmark_cache
from .bench_cache import probe as probe_cache
from .bench_context import benchmark as benchmark_context
from .bench_schedule import benchmark
from .bench_tool_search import benchmark as benchmark_search
from .context import ContextWindow
from .core import Agent
from .demo import run_demo, run_memory_demo, run_search_demo
from .harness import Harness, state_directory
from .mcp import StdioMCP
from .memory import Memory
from .protocol import AgentError
from .providers import DeepSeek
from .store import Session, valid_id
from .tool_search import DEFAULT_THRESHOLD_PERCENT
from .tools import Tool, Workspace, command_argv


def _print_exchange(event: dict, prefix: str, request_link: str) -> None:
    results_by_call_id = {
        message['tool_call_id']: json.loads(message['content'])
        for message in event['messages']
        if message['role'] == 'tool'
    }
    tool_summaries = []
    for attempt in event['tools']:
        status = 'ok' if attempt['ok'] else 'error'
        if not attempt['ok'] and (code := attempt.get('error_code')):
            status = f'error[{code}]'
        output = results_by_call_id[attempt['call_id']].get('output')
        if isinstance(output, dict) and {'exit_code', 'passed'} <= output.keys():
            status = 'passed' if output['passed'] else 'failed-tests'
        tool_summaries.append(f'{attempt["tool"]}:{status} {attempt["elapsed_ms"]}ms')
    print(f'{prefix}: {", ".join(tool_summaries)}{request_link}')
    if event.get('discovered_tools'):
        print('    discovered: ' + ', '.join(event['discovered_tools']))
    if result_budget := event.get('result_budget'):
        print(
            f'    result budget: {result_budget["before_chars"]}->{result_budget["after_chars"]} chars; '
            f'offloaded={result_budget["offloaded"]}'
        )
    if schedule := event.get('schedule'):
        group_labels = []
        for group in schedule['groups']:
            call_ids = ' '.join(group['call_ids'])
            mode = 'parallel' if group['parallel'] else 'serial'
            group_labels.append(f'[{call_ids}]({mode})')
        groups = ' -> '.join(group_labels)
        completed_attempts = sorted(
            event['tools'], key=lambda attempt: attempt.get('completion_order', 0)
        )
        completion_order = ' '.join(
            attempt['call_id'] for attempt in completed_attempts
        )
        print(
            f'    schedule: {groups}; peak slots={schedule["peak_inflight"]}; '
            f'{schedule["elapsed_ms"]}ms; completion order={completion_order}'
        )


def _print_request(event: dict, prefix: str) -> None:
    line = (
        f'{prefix}: {event["purpose"]} turn={event["turn_id"]} round={event["round"]} '
        f'{event["message_count"]} messages, {len(event["tool_names"])} tools, {event["input_chars"]} chars'
    )
    if 'schema_chars' in event:
        line += f' (schemas={event["schema_chars"]} chars)'
    print(line)
    if context_stats := event.get('context'):
        print(
            f'    context: {context_stats["raw_chars"]}->{context_stats["micro_chars"]}->'
            f'{context_stats["final_chars"]} chars; {context_stats["compaction"]}; '
            f'budget soft={context_stats["soft_limit_chars"]} hard={context_stats["hard_limit_chars"]}'
        )
        if context_stats.get('micro_policy') == 'budget':
            boundary = context_stats['micro_through_id']
            trigger = context_stats.get('micro_trigger', 'reuse' if boundary else 'unchanged')
            print(f'    L2: {trigger}, through={boundary}')
        if tool_search := context_stats.get('tool_search'):
            print(
                f'    tool search: {tool_search["configured_mode"]}'
                f' -> {tool_search["effective_mode"]}'
            )
            if 'deferred_budget_chars' in tool_search:
                print(
                    f'    discovered schemas: {tool_search["declared_discovered"]}/'
                    f'{tool_search["history_discovered"]} history, '
                    f'{tool_search["declared_deferred_chars"]}/'
                    f'{tool_search["deferred_budget_chars"]} chars'
                )
        if context_stats.get('build_retries'):
            print(
                f'    request rebuilt {context_stats["build_retries"]} time(s); '
                f'tool pool v{context_stats["tool_pool_version"]}'
            )
    if cache := event.get('cache'):
        changes = ', '.join(cache['changes']) or 'append-only'
        tools_prefix = ''
        if 'previous_tools' in cache:
            tools_prefix = (
                f'; {cache["shared_prefix_tools"]}/{cache["previous_tools"]} tool schemas'
            )
        print(
            f'    cache prefix: {cache["shared_prefix_messages"]}/'
            f'{cache["previous_messages"]} messages; {changes}{tools_prefix}'
        )
        if 'common_system_prefix_chars' in cache and 'first_request' not in cache['changes']:
            detail = f'    system prefix: {cache["common_system_prefix_chars"]} chars'
            if (index := cache['first_changed_message']) is not None:
                detail += f'; first changed message index: {index}'
            print(detail)
    if memory := event.get('memory'):
        labels = []
        for note in memory['notes']:
            label = f'{note["name"]}@v{note["version"]} ({note["representation"]})'
            if source := note['source']:
                label += f' from {source["session_id"]}#{source["event_id"]}'
            labels.append(label)
        notes = ', '.join(labels) or 'none'
        print(f'    memory: {notes}, injected={memory["injected_chars"]} chars')


def print_trace(session: Session) -> None:
    for event in session.events:
        prefix = f'{event["id"]:03d} {event["kind"]}'
        link = f' request={event["request_id"]}' if 'request_id' in event else ''
        if event['kind'] == 'exchange':
            _print_exchange(event, prefix, link)
        elif event['kind'] == 'request':
            _print_request(event, prefix)
        elif event['kind'] == 'model':
            print(
                f'{prefix}: {event["purpose"]}{link} {event["elapsed_ms"]}ms, usage={event["usage"]}'
            )
        elif event['kind'] == 'model_error':
            print(
                f'{prefix}: {event["purpose"]}{link} {event["elapsed_ms"]}ms, {event["error"]}'
            )
        elif event['kind'] == 'tool_batch_error':
            print(f'{prefix}:{link} {event["error"]}')
        elif event['kind'] == 'memory_rule':
            print(f'{prefix}: {event["fact_key"]} (confirmed project rule)')
        elif event['kind'] == 'compact':
            print(
                f'{prefix}: {event.get("method", "sync")} through={event["through_id"]} '
                f'{event["before_chars"]}->{event["after_chars"]} chars'
            )
        elif event['kind'].startswith('session_memory_'):
            print(
                f'{prefix}: through={event.get("through_id")} '
                f'{event.get("reason", "")} {event.get("elapsed_ms", "")}'
            )
        else:
            print(prefix + link)


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog='codeagent', description='A minimal coding agent harness.'
    )
    commands = parser.add_subparsers(dest='command', required=True)
    demo = commands.add_parser(
        'demo', help='run a deterministic demo without an API key'
    )
    demo.add_argument(
        '--full',
        action='store_true',
        help='also exercise MCP, team, memory, cron and context',
    )
    commands.add_parser(
        'demo-search', help='discover and invoke a local MCP tool without an API key'
    )
    commands.add_parser(
        'demo-memory', help='verify evidence-backed project memory across sessions'
    )
    memory = commands.add_parser(
        'memory', help='record and review durable project rules'
    )
    memory_actions = memory.add_subparsers(dest='memory_action', required=True)
    for action, help_text in (
        ('record', 'record a user-confirmed rule as session evidence'),
        ('review', 'publish confirmed rules from one evidence session'),
        ('history', 'inspect the versions and sources of one rule'),
    ):
        action_parser = memory_actions.add_parser(action, help=help_text)
        action_parser.add_argument('--workspace', required=True, type=Path)
        if action in {'record', 'review'}:
            action_parser.add_argument('--session', required=True)
        if action in {'record', 'history'}:
            action_parser.add_argument('fact_key')
        if action == 'record':
            action_parser.add_argument('content', help='confirmed durable rule text')
    bench = commands.add_parser(
        'bench-schedule', help='compare serial and bounded scheduling on simulated I/O'
    )
    bench.add_argument('--workers', type=int, default=4)
    bench.add_argument('--runs', type=int, default=7)
    commands.add_parser(
        'bench-search',
        help='compare tool retrieval and request characters on a synthetic catalog',
    )
    context_bench = commands.add_parser(
        'bench-context', help='compare summary, layered context and session memory'
    )
    context_bench.add_argument('--runs', type=int, default=3)
    cache_bench = commands.add_parser(
        'bench-cache', help='compare eager and budget-triggered old-result compaction'
    )
    cache_mode = cache_bench.add_mutually_exclusive_group()
    cache_mode.add_argument(
        '--live', action='store_true', help='run both policies with DeepSeek'
    )
    cache_mode.add_argument(
        '--probe', action='store_true', help='send four synthetic cache probes'
    )
    cache_bench.add_argument('--runs', type=int, default=1, help='samples per policy (1–5)')
    cache_bench.add_argument('--model', help='override DEEPSEEK_MODEL for live requests')
    cache_bench.add_argument(
        '--input-prices',
        type=float,
        nargs=2,
        metavar=('HIT', 'MISS'),
        help='estimate live A/B cost using USD input prices per million tokens',
    )
    for command in ('run', 'chat', 'trace'):
        command_parser = commands.add_parser(command)
        command_parser.add_argument('--workspace', required=True, type=Path)
        command_parser.add_argument('--session', default='main')
        if command == 'trace':
            continue
        if command == 'run':
            command_parser.add_argument('prompt')
        command_parser.add_argument('--model', help='override DEEPSEEK_MODEL')
        command_parser.add_argument('--context-chars', type=int, default=32_000)
        command_parser.add_argument(
            '--deferred-schema-chars',
            type=int,
            help='maximum characters for discovered tool schemas (default: 20%% of context)',
        )
        command_parser.add_argument(
            '--context-headroom',
            type=int,
            help='reserve input characters before the hard local request limit',
        )
        command_parser.add_argument(
            '--context-strategy',
            choices=('layered', 'summary'),
            default='layered',
            help='layered result/old-result/summary management or summary-only baseline',
        )
        command_parser.add_argument(
            '--cache-aware',
            action='store_true',
            help='keep the previously sent layered history view until the soft limit',
        )
        command_parser.add_argument(
            '--session-memory',
            action='store_true',
            help='allow extra background model requests to summarize stable session prefixes',
        )
        command_parser.add_argument('--max-steps', type=int, default=12)
        command_parser.add_argument(
            '--tool-concurrency',
            type=int,
            choices=range(1, 17),
            default=4,
            help='max in-flight safe calls for a batch (1 = serial)',
        )
        tool_search = command_parser.add_mutually_exclusive_group()
        tool_search.add_argument(
            '--tool-search',
            action='store_const',
            const='on',
            dest='tool_search',
            help='enable deferred tool schemas (alias for --tool-search-mode on)',
        )
        tool_search.add_argument(
            '--tool-search-mode',
            choices=('off', 'on', 'auto'),
            dest='tool_search',
            help='select full, deferred, or threshold-based tool declarations (default: auto)',
        )
        command_parser.set_defaults(tool_search='auto')
        command_parser.add_argument(
            '--tool-search-threshold',
            type=int,
            choices=range(101),
            default=DEFAULT_THRESHOLD_PERCENT,
            metavar='PERCENT',
            help='minimum share of the context character budget used by deferred schemas',
        )
        command_parser.add_argument(
            '--allow-write',
            action='store_true',
            help='allow updating visible workspace files',
        )
        command_parser.add_argument(
            '--allow-memory-write',
            action='store_true',
            help='allow saving project notes and reviewing confirmed rules',
        )
        command_parser.add_argument(
            '--test-command',
            help='trusted fixed test argv as JSON, e.g. ["python","-m","unittest"]',
        )
        command_parser.add_argument(
            '--mcp',
            type=Path,
            help='explicit JSON config for one trusted local stdio MCP server',
        )
    return parser


def _load_mcp_tools(config_path: Path, root: Path, stack: ExitStack) -> list[Tool]:
    config = json.loads(config_path.read_text(encoding='utf-8'))
    if not isinstance(config, dict) or not isinstance(config.get('name'), str):
        raise ValueError('MCP config requires a name and command array')
    always_load = config.get('alwaysLoad', False)
    parallel_reads = config.get('parallelReads', True)
    if type(always_load) is not bool or type(parallel_reads) is not bool:
        raise ValueError('MCP alwaysLoad and parallelReads must be booleans')
    server = stack.enter_context(
        StdioMCP(
            config['name'],
            command_argv(config.get('command')),
            root,
            always_load=always_load,
            parallel_reads=parallel_reads,
        )
    )
    tools = server.tools()
    print(
        'Enabled MCP tools: ' + ', '.join(tool.name for tool in tools), file=sys.stderr
    )
    return tools


def _run_memory_command(args: argparse.Namespace, workspace: Workspace) -> None:
    memory = Memory(state_directory(workspace) / 'memory.json')
    if args.memory_action == 'record':
        result = asdict(memory.record_rule(args.session, args.fact_key, args.content))
    elif args.memory_action == 'review':
        result = memory.review(args.session)
    else:
        result = memory.history(args.fact_key)
    print(json.dumps(result, indent=2, ensure_ascii=False))


def _run_chat(agent: Agent) -> None:
    print('CodeAgent. Use /exit to quit, /trace to inspect this session.')
    while True:
        try:
            prompt = input('You> ').strip()
        except EOFError:
            return
        if prompt == '/exit':
            return
        if prompt == '/trace':
            print_trace(agent.session)
            continue
        if not prompt:
            continue
        try:
            print(agent.run(prompt))
        except (AgentError, OSError, ValueError) as exc:
            print(f'CodeAgent: {exc}', file=sys.stderr)


def main(argv: Sequence[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    try:
        if args.command == 'demo':
            run_demo(full=args.full, trace=print_trace)
            return 0
        if args.command == 'demo-search':
            run_search_demo(print_trace)
            return 0
        if args.command == 'demo-memory':
            run_memory_demo(print_trace)
            return 0
        if args.command == 'bench-schedule':
            print(
                json.dumps(
                    {
                        'workload': 'simulated blocking I/O; not a model/task benchmark',
                        'python': sys.version.split()[0],
                        'platform': sys.platform,
                        'results': benchmark(args.workers, args.runs),
                    },
                    indent=2,
                )
            )
            return 0
        if args.command == 'bench-search':
            print(json.dumps(benchmark_search(), indent=2, ensure_ascii=False))
            return 0
        if args.command == 'bench-context':
            print(
                json.dumps(benchmark_context(args.runs), indent=2, ensure_ascii=False)
            )
            return 0
        if args.command == 'bench-cache':
            model = DeepSeek.from_env(args.model) if args.live or args.probe else None
            if args.probe:
                if args.input_prices is not None or args.runs != 1:
                    raise ValueError('--runs and --input-prices apply to the A/B benchmark')
                report = probe_cache(model)
            else:
                prices = tuple(args.input_prices) if args.input_prices else None
                report = benchmark_cache(args.runs, model=model, input_prices=prices)
            if model is not None:
                report['model'] = model.model
            print(json.dumps(report, indent=2, ensure_ascii=False))
            return 0
        workspace = Workspace(args.workspace)
        if args.command == 'memory':
            _run_memory_command(args, workspace)
            return 0
        if not valid_id(args.session):
            raise ValueError('invalid session ID')
        if args.command == 'trace':
            state = state_directory(workspace)
            if not (state / 'sessions' / args.session / 'events.jsonl').is_file():
                raise ValueError('session has no trace')
            print_trace(Session(state, args.session))
            return 0
        context = ContextWindow(
            args.context_chars,
            headroom_chars=args.context_headroom,
            strategy=args.context_strategy,
            cache_aware=args.cache_aware,
            deferred_schema_chars=args.deferred_schema_chars,
        )
        model = DeepSeek.from_env(args.model)
        test_command = (
            command_argv(json.loads(args.test_command)) if args.test_command else None
        )
        with ExitStack() as stack:
            mcp_tools = (
                _load_mcp_tools(args.mcp, workspace.root, stack) if args.mcp else []
            )
            harness = stack.enter_context(
                Harness(
                    workspace.root,
                    model,
                    allow_write=args.allow_write,
                    allow_memory_write=args.allow_memory_write,
                    test_command=test_command,
                    mcp_tools=mcp_tools,
                    context=context,
                    max_steps=args.max_steps,
                    tool_concurrency=args.tool_concurrency,
                    tool_search=args.tool_search,
                    tool_search_threshold=args.tool_search_threshold,
                    session_memory=args.session_memory,
                )
            )
            agent = harness.agent(args.session)
            if args.command == 'run':
                print(agent.run(args.prompt))
            else:
                _run_chat(agent)
        return 0
    except KeyboardInterrupt:
        print('\nInterrupted.', file=sys.stderr)
        return 130
    except (AgentError, OSError, ValueError, KeyError) as exc:
        print(f'CodeAgent: {exc}', file=sys.stderr)
        return 1
