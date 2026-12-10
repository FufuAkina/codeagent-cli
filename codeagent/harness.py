import json
import os
import subprocess
from collections.abc import Callable, Iterable
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryFile
from typing import Self
from uuid import uuid4

from .capabilities import (
    job_status_tool,
    mail_tool,
    memory_read_tool,
    memory_review_tool,
    memory_search_tool,
    memory_write_tool,
    scheduler_tools,
    session_tools,
    skill_tools,
    task_tools,
    todo_tools,
)
from .context import ContextWindow
from .core import SYSTEM, Agent
from .knowledge import Skills
from .memory import TEST_COMMAND_RULE, Memory
from .protocol import AgentError, Model
from .schedule import Scheduler
from .store import Session
from .tasks import Jobs, Mailboxes, TaskBoard
from .tool_search import DEFAULT_THRESHOLD_PERCENT, SearchMode
from .tools import (
    TEXT,
    Registry,
    Tool,
    ToolError,
    Workspace,
    child_env,
    object_schema,
    workspace_tools,
)


# 保持常用能力可直接调用，专项工具由模型按需搜索。
RESIDENT_TOOLS = frozenset(
    {
        'list_files',
        'read_file',
        'search_text',
        'edit_file',
        'create_file',
        'read_artifact',
        'read_result',
        'todo_write',
        'todo_list',
        'run_check',
        'job_status',
    }
)
_CHECK_OUTPUT_TAIL_BYTES = 64_000
_CHECK_TIMEOUT_SECONDS = 45


def state_directory(workspace: Workspace) -> Path:
    directory = workspace.root / '.codeagent'
    if directory.resolve() != directory:
        raise ToolError(
            'the application state directory cannot be a symlink or junction'
        )
    return directory


class Harness:
    """组装统一 Agent 的各项能力，避免在主循环中堆积业务分支。"""

    def __init__(
        self,
        root: Path,
        model: Model,
        *,
        allow_write: bool = False,
        allow_memory_write: bool = False,
        test_command: Iterable[str] | None = None,
        mcp_tools: Iterable[Tool] = (),
        context: ContextWindow | None = None,
        max_steps: int = 12,
        before: Iterable[Callable[[Tool, dict], dict | None]] = (),
        after: Iterable[Callable[[str, bool], object]] = (),
        on_submit: Callable[[str], object] | None = None,
        on_stop: Callable[[str], object] | None = None,
        start_clock: bool = True,
        tool_concurrency: int = 4,
        tool_search: SearchMode | bool = False,
        tool_search_threshold: int = DEFAULT_THRESHOLD_PERCENT,
        session_memory: bool = False,
    ) -> None:
        self.workspace = Workspace(root)
        self.state = state_directory(self.workspace)
        self.state.mkdir(exist_ok=True)
        self.model = model
        self.context = context or ContextWindow()
        self.max_steps = max_steps
        self.tool_concurrency = tool_concurrency
        self.tool_search = tool_search
        self.tool_search_threshold = tool_search_threshold
        self.session_memory = session_memory
        self.memory = Memory(self.state / 'memory.json')
        self.skills = Skills(self.workspace)
        self.board = TaskBoard(self.state / 'tasks.json')
        self.scheduler = Scheduler(self.state / 'schedules.json')
        self.jobs = Jobs()
        self.mail = Mailboxes()
        self.allowed = ['read', 'state']
        if allow_write:
            self.allowed.append('write')
        if allow_memory_write:
            self.allowed.append('memory_write')
        self.mcp_tools = tuple(mcp_tools)
        if self.mcp_tools:
            self.allowed.append('mcp')
        self.test_command = tuple(test_command or ())
        if self.test_command:
            self.allowed.append('test')
        self.before, self.after = before, after
        self.on_submit, self.on_stop = on_submit, on_stop
        if start_clock:
            self.scheduler.start()

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *exception: object) -> None:
        self.scheduler.close()
        self.jobs.close()

    def _shared_tools(self, session: Session) -> list[Tool]:
        return [
            *workspace_tools(self.workspace),
            *session_tools(session),
            *skill_tools(self.skills),
            memory_search_tool(self.memory),
            memory_read_tool(self.memory),
        ]

    def _build_registry(
        self, tools: Iterable[Tool], allowed: Iterable[str]
    ) -> Registry:
        # 用副本标记延迟声明，避免不同 Agent 的注册过程改动共享工具定义。
        registered_tools = [
            replace(tool, deferred=True)
            if tool.permission != 'mcp' and tool.name not in RESIDENT_TOOLS
            else tool
            for tool in tools
        ]
        return Registry(
            registered_tools, allowed=allowed, before=self.before, after=self.after
        )

    def _run_child(self, prompt: str, *, actor: str | None = None) -> dict[str, str]:
        if not 1 <= len(prompt.strip()) <= 4000:
            raise ToolError('delegate a concrete task in 1–4000 characters')
        session = Session(self.state, f'child-{uuid4().hex[:16]}')
        tools = self._shared_tools(session) + todo_tools(session)
        if actor:
            tools.append(mail_tool(self.mail, actor))
        child = Agent(
            self.model,
            self._build_registry(tools, ('read', 'state')),
            session,
            context=self.context,
            max_steps=min(self.max_steps, 6),
            project_memory=self.memory,
            notices=(lambda: self.mail.drain(actor)) if actor else None,
            system=SYSTEM
            + '\nYou are a read-only teammate. Report evidence to the lead; do not edit.',
            tool_concurrency=self.tool_concurrency,
            tool_search=self.tool_search,
            tool_search_threshold=self.tool_search_threshold,
        )
        return {'answer': child.run(prompt)[:3000], 'session': session.directory.name}

    def _delegate(self, prompt: str) -> dict[str, str]:
        try:
            return self._run_child(prompt)
        except AgentError as exc:
            raise ToolError(f'subagent did not finish: {exc}') from exc

    def _spawn_teammate(self, name: str, task_id: str) -> dict[str, str]:
        self.jobs.ensure_capacity()
        self.mail.register(name)
        try:
            task = self.board.claim(task_id, name)
        except (OSError, ValueError):
            self.mail.discard(name)
            raise

        def run_assignment() -> dict[str, str]:
            try:
                result = self._run_child(
                    f'Board task {task_id}: {task["title"]}', actor=name
                )
            except Exception as exc:
                self.board.finish(task_id, name, False, str(exc))
                raise
            self.board.report(task_id, name, result['answer'])
            return {'task_id': task_id, **result}

        return {
            'task_id': task_id,
            'teammate': name,
            **self.jobs.start(f'team:{name}', run_assignment),
        }

    def _run_check(self) -> dict:
        if not self.test_command:
            raise ToolError('no user-approved test command is configured')
        with TemporaryFile(dir=self.state) as output:
            # 模型见到的记忆可能已经过期。真正启动命令前读取当前生效规则。
            rule = self.memory.read(TEST_COMMAND_RULE)
            confirmed_rule = rule if rule is not None and rule['source'] else None
            if confirmed_rule is not None:
                rule_argv = tuple(json.loads(confirmed_rule['content']))
                if self.test_command != rule_argv:
                    raise ToolError(
                        'approved test command differs from the active test-command rule; '
                        'configure --test-command with the confirmed argv'
                    )
            try:
                process = subprocess.run(
                    self.test_command,
                    cwd=self.workspace.root,
                    env=child_env(),
                    stdout=output,
                    stderr=subprocess.STDOUT,
                    timeout=_CHECK_TIMEOUT_SECONDS,
                    check=False,
                )
            except subprocess.TimeoutExpired as exc:
                raise ToolError(
                    f'test command exceeded {_CHECK_TIMEOUT_SECONDS} seconds'
                ) from exc
            output_size_bytes = output.seek(0, os.SEEK_END)
            output.seek(max(0, output_size_bytes - _CHECK_OUTPUT_TAIL_BYTES))
            result = {
                'exit_code': process.returncode,
                'passed': process.returncode == 0,
                'output_tail': output.read().decode('utf-8', errors='replace'),
                'truncated': output_size_bytes > _CHECK_OUTPUT_TAIL_BYTES,
            }
            if confirmed_rule is not None:
                result['argv'] = list(self.test_command)
                result['memory_rule'] = {
                    'name': confirmed_rule['name'],
                    'version': confirmed_rule['version'],
                    'source': confirmed_rule['source'],
                }
            return result

    def agent(self, session_id: str) -> Agent:
        session = Session(self.state, session_id)

        def search_in_background(query: str) -> dict[str, str]:
            return self.jobs.start('search', lambda: self.workspace.search_text(query))

        def check_in_background() -> dict[str, str]:
            return self.jobs.start('check', self._run_check)

        def collect_notices() -> list[dict]:
            return [
                *self.scheduler.drain(),
                *self.jobs.notices(),
                *self.mail.drain('lead'),
            ]

        main_tools = [
            *self._shared_tools(session),
            *todo_tools(session),
            memory_write_tool(self.memory),
            memory_review_tool(self.memory, self.jobs),
            Tool(
                'subagent',
                'Delegate one investigation to a read-only agent with a fresh history.',
                object_schema({'prompt': TEXT}, ('prompt',)),
                self._delegate,
                permission='state',
                search_hint='independent context research delegate',
            ),
            *task_tools(self.board, 'lead'),
            Tool(
                'background_search',
                'Start a background workspace text search; returns a job ID.',
                object_schema({'query': TEXT}, ('query',)),
                search_in_background,
                permission='state',
            ),
            job_status_tool(self.jobs),
            *scheduler_tools(self.scheduler),
            Tool(
                'team_spawn',
                'Assign a ready task to a named read-only teammate.',
                object_schema({'name': TEXT, 'task_id': TEXT}, ('name', 'task_id')),
                self._spawn_teammate,
                permission='state',
            ),
            mail_tool(self.mail, 'lead'),
            Tool(
                'run_check',
                'Run the exact test command approved by the user.',
                object_schema(),
                self._run_check,
                permission='test',
            ),
            Tool(
                'background_check',
                'Run the approved test command as a background job.',
                object_schema(),
                check_in_background,
                permission='test',
            ),
            *self.mcp_tools,
        ]
        return Agent(
            self.model,
            self._build_registry(main_tools, self.allowed),
            session,
            context=self.context,
            max_steps=self.max_steps,
            project_memory=self.memory,
            notices=collect_notices,
            on_submit=self.on_submit,
            on_stop=self.on_stop,
            tool_concurrency=self.tool_concurrency,
            tool_search=self.tool_search,
            tool_search_threshold=self.tool_search_threshold,
            session_memory=self.session_memory,
        )
