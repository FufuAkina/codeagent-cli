import json
import os
import re
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Any
from uuid import uuid4


def dumps(value: object) -> str:
    return json.dumps(value, ensure_ascii=False, separators=(',', ':'), allow_nan=False)


def valid_id(value: object) -> bool:
    return (
        isinstance(value, str)
        and re.fullmatch(r'[A-Za-z0-9_-]{1,64}', value) is not None
    )


def read_json(path: Path, default: object) -> Any:
    try:
        return json.loads(path.read_text(encoding='utf-8'))
    except FileNotFoundError:
        return default


def replace_text(path: Path, text: str, *, mode: int | None = None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(
        'w', encoding='utf-8', newline='', dir=path.parent, delete=False
    ) as file:
        temporary = Path(file.name)
        try:
            file.write(text)
            # Windows 上替换前需要释放临时文件句柄。
            file.close()
            if mode is not None:
                temporary.chmod(mode & 0o777)
            os.replace(temporary, path)
        finally:
            file.close()
            temporary.unlink(missing_ok=True)


def write_json(path: Path, value: object) -> None:
    replace_text(path, dumps(value) + '\n')


class Session:
    """每个会话只有一个写者，按完整批次保存工具调用与结果。"""

    def __init__(self, state: Path, session_id: str):
        if not valid_id(session_id):
            raise ValueError(
                'session ID must be 1–64 ASCII letters, digits, underscores or dashes'
            )
        self.directory = state / 'sessions' / session_id
        self.directory.mkdir(parents=True, exist_ok=True)
        self.log = self.directory / 'events.jsonl'
        self.events: list[dict] = []
        if not self.log.is_file():
            return
        with self.log.open(encoding='utf-8') as file:
            for line_number, line in enumerate(file, 1):
                try:
                    event = json.loads(line)
                    if event['id'] != line_number:
                        raise ValueError('non-sequential event ID')
                except (ValueError, TypeError, KeyError) as exc:
                    raise ValueError(
                        f'invalid session record at line {line_number}; inspect {self.log}'
                    ) from exc
                self.events.append(event)

    def record(self, kind: str, **data: object) -> int:
        event = {
            'id': len(self.events) + 1,
            'kind': kind,
            **data,
        }

        with self.log.open('a', encoding='utf-8', newline='\n') as file:
            file.write(dumps(event) + '\n')
        self.events.append(event)
        return event['id']

    def save_artifact(self, text: str) -> str:
        artifact_id = uuid4().hex
        replace_text(self.directory / 'artifacts' / f'{artifact_id}.json', text)
        return artifact_id

    def read_artifact(
        self, artifact_id: str, start: int = 0, limit: int = 2000
    ) -> dict[str, str | int | None]:
        if (
            not re.fullmatch(r'[a-f0-9]{32}', artifact_id)
            or start < 0
            or not 1 <= limit <= 4000
        ):
            raise ValueError('invalid artifact ID or page bounds')
        with (self.directory / 'artifacts' / f'{artifact_id}.json').open(
            encoding='utf-8'
        ) as file:
            file.seek(0)
            for skipped_chars in range(0, start, 4096):
                skip_chars = min(4096, start - skipped_chars)
                if len(file.read(skip_chars)) < skip_chars:
                    return {'text': '', 'next_start': None}
            page_text = file.read(limit + 1)
        return {
            'text': page_text[:limit],
            'next_start': start + limit if len(page_text) > limit else None,
        }

    def result_at(self, event_id: int, call_id: str) -> str:
        if not 1 <= event_id <= len(self.events):
            raise ValueError('event does not exist in this session')
        for message in self.events[event_id - 1].get('messages', []):
            if message['role'] == 'tool' and message['tool_call_id'] == call_id:
                return message['content']
        raise ValueError('no matching tool result in this event')
