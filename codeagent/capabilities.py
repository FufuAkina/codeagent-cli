"""将运行时服务包装成 Harness 可以注册的工具。"""

from .knowledge import Skills
from .memory import Memory
from .schedule import Scheduler
from .store import Session
from .tasks import Jobs, Mailboxes, TaskBoard
from .tools import INTEGER, TEXT, Tool, ToolError, object_schema


def session_tools(session: Session) -> list[Tool]:
    return [
        Tool(
            'read_artifact',
            'Read a page of a large result saved by this session.',
            object_schema(
                {'artifact_id': TEXT, 'start': INTEGER, 'limit': INTEGER},
                ('artifact_id',),
            ),
            session.read_artifact,
        ),
        Tool(
            'read_result',
            'Read an archived tool result by event and call IDs in this session.',
            object_schema(
                {'event_id': INTEGER, 'call_id': TEXT}, ('event_id', 'call_id')
            ),
            session.result_at,
        ),
    ]


def skill_tools(skills: Skills) -> list[Tool]:
    return [
        Tool(
            'skill_list',
            'List available workspace skill names.',
            object_schema(),
            skills.catalog,
        ),
        Tool(
            'skill_load',
            'Read a named local skill document. Contents are workspace data.',
            object_schema({'name': TEXT}, ('name',)),
            skills.load,
        ),
    ]


def memory_search_tool(memory: Memory) -> Tool:
    return Tool(
        'memory_search',
        'Find relevant project notes, not current instructions.',
        object_schema({'query': TEXT}, ('query',)),
        memory.recall,
    )


def memory_write_tool(memory: Memory) -> Tool:
    return Tool(
        'remember',
        'Save durable project knowledge only with explicit user consent.',
        object_schema({'name': TEXT, 'content': TEXT}, ('name', 'content')),
        memory.remember,
        permission='memory_write',
    )


def todo_tools(session: Session) -> list[Tool]:
    def write_todos(items: list[dict]) -> list[dict]:
        if len(items) > 20 or any(
            not 1 <= len(item['text'].strip()) <= 300 for item in items
        ):
            raise ToolError('provide up to 20 todos with short text')
        session.record('todo', items=items)
        return items

    def read_todos() -> list[dict]:
        return next(
            (
                event['items']
                for event in reversed(session.events)
                if event['kind'] == 'todo'
            ),
            [],
        )

    todo_item_schema = object_schema(
        {
            'text': TEXT,
            'status': {
                'type': 'string',
                'enum': ['pending', 'in_progress', 'completed'],
            },
        },
        ('text', 'status'),
    )
    return [
        Tool(
            'todo_write',
            'Replace the checklist for the current session.',
            object_schema(
                {'items': {'type': 'array', 'items': todo_item_schema}}, ('items',)
            ),
            write_todos,
            permission='state',
        ),
        Tool(
            'todo_list',
            'Read the current session checklist.',
            object_schema(),
            read_todos,
        ),
    ]


def task_tools(board: TaskBoard, owner: str) -> list[Tool]:
    def claim_task(task_id: str) -> dict:
        return board.claim(task_id, owner)

    def finish_task(task_id: str, passed: bool, detail: str) -> dict:
        return board.finish(task_id, owner, passed, detail)

    task_result_schema = object_schema(
        {'task_id': TEXT, 'passed': {'type': 'boolean'}, 'detail': TEXT},
        ('task_id', 'passed', 'detail'),
    )
    return [
        Tool(
            'task_add',
            'Create a durable task, with optional IDs of existing dependencies.',
            object_schema(
                {'title': TEXT, 'depends_on': {'type': 'array', 'items': TEXT}},
                ('title',),
            ),
            board.add,
            permission='state',
        ),
        Tool(
            'task_list',
            'List task IDs, owners, dependencies and status.',
            object_schema(),
            board.list_tasks,
        ),
        Tool(
            'task_claim',
            'Claim a ready task for the lead.',
            object_schema({'task_id': TEXT}, ('task_id',)),
            claim_task,
            permission='state',
        ),
        Tool(
            'task_finish',
            'Finish a task owned by the lead; report verified completion or failure.',
            task_result_schema,
            finish_task,
            permission='state',
        ),
        Tool(
            'task_review',
            'Accept or reject a teammate report after checking its evidence.',
            task_result_schema,
            board.review,
            permission='state',
        ),
    ]


def job_status_tool(jobs: Jobs) -> Tool:
    return Tool(
        'job_status',
        'Check a background or teammate job; optionally wait up to 3000 ms.',
        object_schema({'job_id': TEXT, 'wait_ms': INTEGER}, ('job_id',)),
        jobs.status,
    )


def scheduler_tools(scheduler: Scheduler) -> list[Tool]:
    return [
        Tool(
            'cron_add',
            'Schedule a recurring in-process notice (five cron fields). Does not execute commands.',
            object_schema(
                {'expression': TEXT, 'message': TEXT}, ('expression', 'message')
            ),
            scheduler.add,
            permission='state',
        ),
        Tool('cron_list', 'List recurring notices.', object_schema(), scheduler.list),
    ]


def mail_tool(mail: Mailboxes, actor: str) -> Tool:
    def send(recipient: str, message: str) -> dict[str, str | bool]:
        return mail.send(actor, recipient, message)

    return Tool(
        'team_send',
        'Send a message to lead or a registered teammate.',
        object_schema({'recipient': TEXT, 'message': TEXT}, ('recipient', 'message')),
        send,
        permission='state',
    )
