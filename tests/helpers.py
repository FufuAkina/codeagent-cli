from pathlib import Path
from tempfile import TemporaryDirectory

from codeagent.protocol import ToolCall
from codeagent.store import Session, dumps


def temporary_workspace():
    return TemporaryDirectory(
        prefix='.codeagent-test-', dir=Path(__file__).resolve().parents[1]
    )


def record_read_exchange(session: Session, name: str, size: int = 400) -> int:
    call = ToolCall(name, 'read_file', dumps({'path': name + '.txt'}))
    return session.record(
        'exchange',
        messages=[
            {'role': 'assistant', 'content': None, 'tool_calls': [call.to_message()]},
            {
                'role': 'tool',
                'tool_call_id': name,
                'content': dumps({'ok': True, 'output': 'x' * size}),
            },
        ],
    )
