import json
import sys
from collections.abc import Callable
from contextlib import ExitStack
from dataclasses import replace
from datetime import datetime
from pathlib import Path
from tempfile import TemporaryDirectory

from .context import ContextWindow
from .harness import Harness
from .mcp import StdioMCP
from .memory import TEST_COMMAND_RULE, EvidenceRef, MemoryProposal
from .protocol import AgentError, Reply, ToolCall
from .store import Session, dumps


FOLLOW_UP = 'How should we verify parser whitespace changes?'


def _fixture_workspace(root: Path) -> None:
    (root / 'cleaner.py').write_text(
        'def normalize(text):\n    return text\n', encoding='utf-8'
    )
    tests_directory = root / 'checks'
    tests_directory.mkdir()
    (tests_directory / 'test_cleaner.py').write_text(
        'import unittest\nfrom cleaner import normalize\n\n'
        'class ParserTest(unittest.TestCase):\n'
        '    def test_whitespace(self):\n'
        '        self.assertEqual(normalize("  hello  "), "hello")\n',
        encoding='utf-8',
    )
    skill = root / 'skills' / 'parser_review'
    skill.mkdir(parents=True)
    (skill / 'SKILL.md').write_text(
        '# Parser review\nVerify the public function signature is unchanged.\n',
        encoding='utf-8',
    )
    (root / 'diagnostics.log').write_text(
        'p' * 6700 + 'ASSERTION: expected "hello"\n', encoding='utf-8'
    )


class ScriptedDemo:
    """用脚本替代模型决策，文件、测试进程和任务状态按正常入口执行。"""

    def __init__(self, full: bool) -> None:
        self.full = full
        self.index = 0
        self.check_passed = False
        self.check_failed_first = False
        self.artifact = None
        self.evidence_read = False
        self.report = None
        self.seen_cron = False

    def __call__(self, messages: list[dict], schemas: list[dict]) -> Reply:
        if not schemas:
            return Reply(
                'Goal: fix whitespace without changing the API. Preserve test and review evidence.'
            )
        if 'read-only teammate' in messages[0]['content']:
            return self._child(messages, schemas)
        if any(m['role'] == 'user' and m['content'] == FOLLOW_UP for m in messages):
            if 'Run the parser whitespace unittest' not in messages[0]['content']:
                raise AgentError('cross-session memory was not recalled')
            return Reply(
                'The new session recalled: run the parser whitespace unittest.'
            )

        self.seen_cron |= any(
            m['role'] == 'user'
            and 'C1' in m['content']
            and m['content'].startswith('Runtime notices')
            for m in messages
        )
        self._observe_latest_results(messages)
        stages = self._full_stages() if self.full else self._basic_stages()
        if self.index == len(stages):
            if (
                not self.check_passed
                or not self.check_failed_first
                or (self.full and not (self.seen_cron and self.evidence_read))
            ):
                raise AgentError('demo did not observe all required evidence')
            return Reply(
                'Whitespace fix verified by unittest; the public function name and parameters are unchanged.'
            )
        stage_actions = stages[self.index]
        self.index += 1
        return Reply(
            calls=tuple(
                ToolCall(f'demo-{self.index}-{index}', name, dumps(arguments))
                for index, (name, arguments) in enumerate(stage_actions)
            )
        )

    def _observe_latest_results(self, messages: list[dict]) -> None:
        for message in reversed(messages):
            if message.get('tool_calls'):
                break
            if message['role'] != 'tool':
                continue
            result = json.loads(message['content'])
            if result.get('ok') is False:
                raise AgentError('scripted tool failed: ' + result['error'])
            if result.get('artifact_id'):
                self.artifact = result['artifact_id']
            output = result.get('output')
            if not isinstance(output, dict):
                continue
            if 'exit_code' in output:
                self.check_failed_first |= not output['passed']
                self.check_passed = output['passed']
            if output.get('label') == 'team:reviewer':
                self.report = output.get('result', {}).get('answer')
            if 'ASSERTION: expected' in str(output.get('text', '')):
                self.evidence_read = True

    @staticmethod
    def _child(messages: list[dict], schemas: list[dict]) -> Reply:
        if any(m['role'] == 'tool' for m in messages):
            return Reply(
                'Inspected cleaner.py; the public signature is normalize(text).'
            )
        calls = [ToolCall('child-read', 'read_file', '{"path":"cleaner.py"}')]
        if any(s['function']['name'] == 'team_send' for s in schemas):
            calls.append(
                ToolCall(
                    'child-msg',
                    'team_send',
                    dumps(
                        {
                            'recipient': 'lead',
                            'message': 'Reviewing the public signature.',
                        }
                    ),
                )
            )
        return Reply(calls=tuple(calls))

    @staticmethod
    def _basic_stages() -> list[list[tuple[str, dict]]]:
        return [
            [('read_file', {'path': 'cleaner.py'}), ('run_check', {})],
            [
                (
                    'edit_file',
                    {
                        'path': 'cleaner.py',
                        'old': 'return text',
                        'new': 'return text.strip()',
                    },
                )
            ],
            [('run_check', {})],
        ]

    def _full_stages(self) -> list[list[tuple[str, dict]]]:
        read_and_check, edit, verify = self._basic_stages()
        return [
            [
                (
                    'todo_write',
                    {
                        'items': [
                            {
                                'text': 'Fix whitespace and verify',
                                'status': 'in_progress',
                            }
                        ]
                    },
                ),
                ('task_add', {'title': 'Implement and test the whitespace fix'}),
                ('skill_list', {}),
                ('skill_load', {'name': 'parser_review'}),
                (
                    'cron_add',
                    {
                        'expression': '* * * * *',
                        'message': 'Check progress after verification.',
                    },
                ),
                ('mcp__notes__lookup', {'topic': 'pytest'}),
            ],
            [
                ('task_claim', {'task_id': 'T1'}),
                *read_and_check,
                ('subagent', {'prompt': 'Inspect the public signature in cleaner.py.'}),
                ('background_search', {'query': 'normalize'}),
            ],
            [*edit, *verify, ('read_file', {'path': 'diagnostics.log'})],
            [
                (
                    'task_finish',
                    {
                        'task_id': 'T1',
                        'passed': self.check_passed,
                        'detail': 'Observed unittest exit status.',
                    },
                ),
                (
                    'task_add',
                    {'title': 'Review public signature', 'depends_on': ['T1']},
                ),
                ('job_status', {'job_id': 'J1', 'wait_ms': 3000}),
                ('read_artifact', {'artifact_id': self.artifact, 'start': 6500}),
            ],
            [('team_spawn', {'task_id': 'T2', 'name': 'reviewer'})],
            [
                ('job_status', {'job_id': 'J2', 'wait_ms': 3000}),
                (
                    'remember',
                    {
                        'name': 'parser-check',
                        'content': 'Run the parser whitespace unittest after parser changes.',
                    },
                ),
            ],
            [
                (
                    'task_review',
                    {
                        'task_id': 'T2',
                        'passed': self.report is not None
                        and 'normalize(text)' in self.report,
                        'detail': 'Checked the reviewer report for the unchanged signature.',
                    },
                ),
                (
                    'todo_write',
                    {
                        'items': [
                            {'text': 'Fix whitespace and verify', 'status': 'completed'}
                        ]
                    },
                ),
            ],
        ]


def run_demo(*, full: bool, trace: Callable[[Session], object]) -> None:
    # 在临时工作区执行真实工具，退出时清理演示文件。
    with ExitStack() as stack:
        root = Path(
            stack.enter_context(
                TemporaryDirectory(prefix='.codeagent-demo-', dir=Path.cwd())
            )
        )
        _fixture_workspace(root)
        model = ScriptedDemo(full)
        mcp_tools = []
        if full:
            project = Path(__file__).resolve().parents[1]
            server = stack.enter_context(
                StdioMCP(
                    'notes', [sys.executable, '-m', 'codeagent.example_mcp'], project
                )
            )
            mcp_tools = server.tools()

        def poll_fixture_clock(name: str, ok: bool) -> None:
            if name == 'cron_add' and ok:
                # 固定时钟让新建的定时通知在演示中立即触发。
                runtime.scheduler.tick(datetime(2026, 11, 27, 10, 0))

        runtime = stack.enter_context(
            Harness(
                root,
                model,
                allow_write=True,
                allow_memory_write=full,
                mcp_tools=mcp_tools,
                start_clock=False,
                context=ContextWindow(max_chars=14_000 if full else 32_000),
                after=(poll_fixture_clock,),
                test_command=[
                    sys.executable,
                    '-m',
                    'unittest',
                    'discover',
                    '-s',
                    'checks',
                ],
            )
        )
        agent = runtime.agent('demo')
        request = 'Fix whitespace handling in cleaner.py. Do not change the public API.'
        if full:
            request += ' Remember the verified parser check for future sessions.'
        answer = agent.run(request)
        if full:
            if runtime.board.list_tasks()['T2']['status'] != 'done':
                raise AgentError('team review was not accepted')
            if not any(event['kind'] == 'compact' for event in agent.session.events):
                raise AgentError('full demo did not exercise context compaction')
            print(runtime.agent('new-session').run(FOLLOW_UP))
        print(answer)
        print('\nTrace (offline scripted model):')
        trace(agent.session)


def run_search_demo(trace: Callable[[Session], object]) -> None:
    """在离线演示中发现本地 MCP 工具，并在下一轮调用。"""
    with ExitStack() as stack:
        root = Path(
            stack.enter_context(
                TemporaryDirectory(prefix='.codeagent-search-', dir=Path.cwd())
            )
        )
        project = Path(__file__).resolve().parents[1]
        server = stack.enter_context(
            StdioMCP('notes', [sys.executable, '-m', 'codeagent.example_mcp'], project)
        )
        target_tool_name = 'mcp__notes__lookup'
        round_number = 0

        def model(messages: list[dict], schemas: list[dict]) -> Reply:
            nonlocal round_number
            visible_tool_names = {schema['function']['name'] for schema in schemas}
            round_number += 1
            if round_number == 1:
                assert target_tool_name not in visible_tool_names
                assert 'tool_search' in visible_tool_names
                return Reply(
                    calls=(
                        ToolCall(
                            'discover', 'tool_search', dumps({'query': '+notes lookup'})
                        ),
                    )
                )
            if round_number == 2:
                assert target_tool_name in visible_tool_names
                assert (
                    target_tool_name
                    in json.loads(messages[-1]['content'])['output']['matches']
                )
                return Reply(
                    calls=(
                        ToolCall(
                            'lookup', target_tool_name, dumps({'topic': 'pytest'})
                        ),
                    )
                )
            result = json.loads(messages[-1]['content'])
            assert result['ok'] and messages[-1]['tool_call_id'] == 'lookup'
            return Reply(result['output']['text'][0])

        harness = stack.enter_context(
            Harness(
                root,
                model,
                mcp_tools=server.tools(),
                start_clock=False,
                tool_search=True,
            )
        )
        agent = harness.agent('demo-search')
        print(agent.run('Find the parser testing note.'))
        print('\nTrace (offline scripted model, real local MCP):')
        trace(agent.session)


def run_memory_demo(trace: Callable[[Session], object]) -> None:
    """对照一次成功验证与长期确认，再检查新会话的实际执行。"""
    with TemporaryDirectory(
        prefix='.codeagent-demo-memory-', dir=Path.cwd()
    ) as directory:
        root = Path(directory)
        test_command = [sys.executable, '-c', 'print("verified unit check")']
        rule_content = dumps(test_command)
        follow_up_prompt = 'Run the project tests using the current rule.'

        def model(messages: list[dict], schemas: list[dict]) -> Reply:
            if messages[-1]['role'] == 'tool':
                result = json.loads(messages[-1]['content'])
                assert result['ok'] and result['output']['passed']
                return Reply('Test command completed.')
            if messages[-1]['content'] == follow_up_prompt:
                assert dumps(rule_content) in messages[0]['content']
            return Reply(calls=(ToolCall('check', 'run_check', '{}'),))

        with Harness(
            root,
            model,
            allow_memory_write=True,
            test_command=test_command,
            start_clock=False,
        ) as runtime:
            memory = runtime.memory
            memory.remember(TEST_COMMAND_RULE, 'pytest')
            once = runtime.agent('once')
            once.run('Run the tests using this temporary command once.')
            exchange = next(
                event for event in once.session.events if event['kind'] == 'exchange'
            )
            temporary = MemoryProposal(
                repo_id=memory.repo_id,
                proposal_id='temporary-run',
                fact_key=TEST_COMMAND_RULE,
                base_version=1,
                content=rule_content,
                source=EvidenceRef('once', exchange['id']),
            )
            rejected = memory.publish(temporary)
            assert rejected['status'] == 'invalid_evidence'
            assert memory.history(TEST_COMMAND_RULE)['active_version'] == 1
            print('One-off successful test: invalid_evidence, active version v1.')

            evidence = memory.record_rule(
                'confirmation', TEST_COMMAND_RULE, rule_content
            )
            proposal = memory.proposals(evidence.session_id)[0]
            maintenance = runtime.agent('maintenance')
            job = maintenance.tools.execute(
                'memory_review', dumps({'session_id': evidence.session_id})
            ).payload
            assert job['ok']
            status = runtime.jobs.status(job['output']['job_id'], wait_ms=3000)
            assert status['status'] == 'done'
            assert status['result'][0]['status'] == 'applied'
            print(
                f'Confirmed rule: applied v2 from {evidence.session_id}#{evidence.event_id}.'
            )
            retry = memory.publish(proposal)
            stale = memory.publish(replace(proposal, proposal_id='stale-worker'))
            assert retry['status'] == 'already_applied' and retry['version'] == 2
            assert stale == {'status': 'stale_proposal', 'active_version': 2}
            print(
                'Retry: already_applied. Different proposal based on v1: stale_proposal.'
            )

            follow_up = runtime.agent('follow-up')
            follow_up.run(follow_up_prompt)
            request = next(
                event
                for event in follow_up.session.events
                if event['kind'] == 'request'
            )
            assert request['memory']['notes'][0]['version'] == 2
            exchange = next(
                event
                for event in follow_up.session.events
                if event['kind'] == 'exchange'
            )
            outcome = json.loads(follow_up.session.result_at(exchange['id'], 'check'))
            assert outcome['output']['argv'] == test_command
            assert outcome['output']['memory_rule']['version'] == 2
            print('New session: recalled v2 and verified the executed argv.')
            trace(follow_up.session)
