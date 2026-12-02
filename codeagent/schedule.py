from __future__ import annotations

from datetime import datetime
from pathlib import Path
from threading import Event, RLock, Thread

from .store import read_json, write_json

_MAX_PENDING_NOTICES = 32


def _field(expression: str, minimum: int, maximum: int) -> frozenset[int]:
    if expression == '*':
        return frozenset(range(minimum, maximum + 1))
    if expression.startswith('*/'):
        step_text = expression[2:]
        if step_text.isascii() and step_text.isdigit():
            step = int(step_text)
            if 1 <= step <= maximum - minimum + 1:
                return frozenset(range(minimum, maximum + 1, step))
    if expression.isascii() and expression.isdigit():
        value = int(expression)
        if minimum <= value <= maximum:
            return frozenset((value,))
    raise ValueError(
        f'invalid cron field {expression!r}; use *, */step or an integer {minimum}–{maximum}'
    )


def _parse(expression: str) -> tuple[list[str], list[frozenset[int]]]:
    fields = expression.split()
    if len(fields) != 5:
        raise ValueError('cron requires five fields: minute hour day month weekday')
    limits = ((0, 59), (0, 23), (1, 31), (1, 12), (0, 6))
    return fields, [_field(field, *bounds) for field, bounds in zip(fields, limits)]


def cron_matches(expression: str, now: datetime) -> bool:
    fields, (minutes, hours, days_of_month, months, weekdays) = _parse(expression)
    day_of_month_matches = now.day in days_of_month
    weekday_matches = (now.weekday() + 1) % 7 in weekdays
    # 当日和星期都写成非通配条件时，满足任一即可触发。
    day_matches = (
        day_of_month_matches and weekday_matches
        if fields[2].startswith('*') or fields[4].startswith('*')
        else day_of_month_matches or weekday_matches
    )
    return (
        now.minute in minutes
        and now.hour in hours
        and now.month in months
        and day_matches
    )


class Scheduler:
    """进程内定时器，只产生通知，不自动调用模型或工具。"""

    def __init__(self, path: Path):
        self.path = path
        self._lock = RLock()
        self._pending: list[dict[str, str]] = []
        self._stop = Event()
        self._thread: Thread | None = None

    def add(self, expression: str, message: str) -> dict[str, str]:
        _parse(expression)
        if not 1 <= len(message.strip()) <= 500:
            raise ValueError('scheduled message must contain 1–500 characters')
        with self._lock:
            schedules = self.list()
            if len(schedules) >= 16:
                raise ValueError('schedule limit reached')
            schedule = {
                'id': f'C{len(schedules) + 1}',
                'expression': expression,
                'message': message,
                'last': '',
            }
            write_json(self.path, [*schedules, schedule])
            return schedule

    def list(self) -> list[dict[str, str]]:
        with self._lock:
            return read_json(self.path, [])

    def tick(self, now: datetime) -> None:
        minute_key = now.replace(second=0, microsecond=0).isoformat()
        with self._lock:
            schedules = self.list()
            due = []
            for schedule in schedules:
                if schedule['last'] == minute_key:
                    continue
                if not cron_matches(schedule['expression'], now):
                    continue
                schedule['last'] = minute_key
                due.append(
                    {
                        'cron_id': schedule['id'],
                        'message': schedule['message'],
                        'minute': minute_key,
                    }
                )
            if due:
                write_json(self.path, schedules)
                self._pending = [*self._pending, *due][-_MAX_PENDING_NOTICES:]

    def drain(self) -> list[dict[str, str]]:
        with self._lock:
            pending, self._pending = self._pending, []
            return pending

    def start(self) -> None:
        def poll_clock() -> None:
            while not self._stop.wait(1):
                try:
                    self.tick(datetime.now().astimezone())
                except (OSError, ValueError) as exc:
                    with self._lock:
                        self._pending = [
                            *self._pending,
                            {'cron_error': str(exc)[:200]},
                        ][-_MAX_PENDING_NOTICES:]
                    break

        self._thread = Thread(
            target=poll_clock, daemon=True, name='codeagent-scheduler'
        )
        self._thread.start()

    def close(self) -> None:
        self._stop.set()
        if self._thread:
            self._thread.join()
