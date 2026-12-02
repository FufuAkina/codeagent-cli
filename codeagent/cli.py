import argparse
import json
import sys
from collections.abc import Sequence
from contextlib import ExitStack
from pathlib import Path

from .context import ContextWindow
from .core import Agent
from .demo import run_demo
from .harness import Harness, state_directory
from .mcp import StdioMCP
from .protocol import AgentError
from .providers import DeepSeek
from .store import Session, valid_id
from .tools import Tool, Workspace


def _argv(value: object) -> list[str]:
    if (
        not isinstance(value, list)
        or not value
        or any(not isinstance(part, str) or not part for part in value)
    ):
        raise ValueError('expected a JSON array of executable and argument strings')
    if Path(value[0]).suffix.lower() in {'.bat', '.cmd'}:
        raise ValueError('select a native executable or Python, not a shell script')
    return value


def _print_exchange(event: dict, prefix: str, request_link: str) -> None:
    results_by_call_id = {
        message['tool_call_id']: json.loads(message['content'])
        for message in event['messages']
        if message['role'] == 'tool'
    }
    tool_summaries = []
    for tool in event['tools']:
        status = 'ok' if tool['ok'] else 'error'
        output = results_by_call_id[tool['call_id']].get('output')
        if isinstance(output, dict) and {'exit_code', 'passed'} <= output.keys():
            status = 'passed' if output['passed'] else 'failed-tests'
        tool_summaries.append(f'{tool["tool"]}:{status} {tool["elapsed_ms"]}ms')
    print(f'{prefix}: {", ".join(tool_summaries)}{request_link}')


def _print_request(event: dict, prefix: str) -> None:
    line = (
        f'{prefix}: {event["purpose"]} turn={event["turn_id"]} round={event["round"]} '
        f'{event["message_count"]} messages, {len(event["tool_names"])} tools, {event["input_chars"]} chars'
    )
    print(line)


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
        elif event['kind'] == 'compact':
            print(
                f'{prefix}: {event.get("method", "sync")} through={event["through_id"]} '
                f'{event["before_chars"]}->{event["after_chars"]} chars'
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
        command_parser.add_argument('--max-steps', type=int, default=12)
        command_parser.add_argument(
            '--allow-write',
            action='store_true',
            help='allow updating visible workspace files',
        )
        command_parser.add_argument(
            '--allow-memory-write',
            action='store_true',
            help='allow saving durable project notes',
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
    server = stack.enter_context(
        StdioMCP(config['name'], _argv(config.get('command')), root)
    )
    tools = server.tools()
    print(
        'Enabled MCP tools: ' + ', '.join(tool.name for tool in tools), file=sys.stderr
    )
    return tools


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
        workspace = Workspace(args.workspace)
        if not valid_id(args.session):
            raise ValueError('invalid session ID')
        if args.command == 'trace':
            state = state_directory(workspace)
            if not (state / 'sessions' / args.session / 'events.jsonl').is_file():
                raise ValueError('session has no trace')
            print_trace(Session(state, args.session))
            return 0
        model = DeepSeek.from_env(args.model)
        test_command = (
            _argv(json.loads(args.test_command)) if args.test_command else None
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
                    context=ContextWindow(args.context_chars),
                    max_steps=args.max_steps,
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
