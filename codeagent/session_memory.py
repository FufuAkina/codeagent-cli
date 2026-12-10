"""提前生成会话摘要，由 Agent 主线程收回结果并发布快照。"""

import json
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass, replace
from time import perf_counter
from typing import Self

from .context import ContextOverflow, ContextWindow, SummaryPlan
from .protocol import Model, ModelRequest
from .store import Session, read_json, write_json


@dataclass
class SummaryWork:
    summary: str | None
    calls: list[dict]
    elapsed_ms: float
    error: str = ''


def _summarize_snapshot(
    window: ContextWindow, plan: SummaryPlan, model: Model
) -> SummaryWork:
    """后台线程读取冻结的计划，返回摘要及模型调用记录。"""
    call_records: list[dict] = []
    started_at = perf_counter()

    def summarize(messages: list[dict]) -> str:
        request = ModelRequest(messages, [])
        call_record = {'request': request.trace_metadata()}
        call_records.append(call_record)
        call_started_at = perf_counter()
        try:
            reply = model(messages, [])
            call_record['usage'] = reply.usage
        except Exception as exc:
            call_record['error'] = f'{type(exc).__name__}: {str(exc)[:200]}'
            raise
        finally:
            call_record['elapsed_ms'] = round(
                (perf_counter() - call_started_at) * 1000, 3
            )
        if reply.calls or not reply.text.strip():
            raise ContextOverflow('session memory model must return a plain summary')
        return reply.text

    try:
        summary, _ = window.summarize_plan(plan, summarize)
        error = ''
    except Exception as exc:
        summary = None
        error = f'{type(exc).__name__}: {str(exc)[:200]}'
    return SummaryWork(
        summary, call_records, round((perf_counter() - started_at) * 1000, 3), error
    )


class SessionMemory:
    """每个用户轮最多同时运行一个摘要任务，快照使用前要检查覆盖边界。"""

    def __init__(
        self, session: Session, window: ContextWindow, model: Model, turn_id: int
    ) -> None:
        self.session = session
        self.window = window
        self.model = model
        self.turn_id = turn_id
        self.path = session.directory / 'session-memory.json'
        self.pool = ThreadPoolExecutor(
            max_workers=1, thread_name_prefix='session-memory'
        )
        self.pending: tuple[Future[SummaryWork], SummaryPlan, int, int] | None = None
        self.last_attempt: tuple[int, int] | None = None

    @property
    def trigger_chars(self) -> int:
        return int(self.window.soft_limit * 0.65)

    @property
    def min_update_chars(self) -> int:
        return max(256, min(3000, self.window.soft_limit // 10))

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *exception: object) -> None:
        # 用户轮结束时仍要收完已经启动的模型调用，才能完整记录其用量。
        started_at = perf_counter()
        had_pending = self.pending is not None
        self.pool.shutdown(wait=True)
        self.poll()
        if had_pending:
            self.session.record(
                'session_memory_drain',
                turn_id=self.turn_id,
                elapsed_ms=round((perf_counter() - started_at) * 1000, 3),
            )

    def _load_snapshot(self, base_through_id: int) -> tuple[dict | None, str]:
        try:
            snapshot = read_json(self.path, None)
        except (OSError, ValueError):
            return None, 'invalid_snapshot'
        if snapshot is None:
            return None, 'not_ready' if self.pending else 'missing'
        if not isinstance(snapshot, dict) or snapshot.get('version') != 1:
            return None, 'invalid_snapshot'
        through_id = snapshot.get('through_id')
        summary = snapshot.get('summary')
        if (
            snapshot.get('session_id') != self.session.directory.name
            or type(through_id) is not int
            or not 0 < through_id <= len(self.session.events)
            or 'messages' not in self.session.events[through_id - 1]
            or not isinstance(summary, str)
            or not summary.strip()
            or len(summary) > self.window.summary_limit
        ):
            return None, 'invalid_snapshot'
        if type(snapshot.get('base_through_id')) is not int:
            return None, 'invalid_snapshot'
        # 只有基于当前压缩边界且覆盖更远的快照才可用于续接。
        if (
            snapshot['base_through_id'] != base_through_id
            or through_id <= base_through_id
        ):
            return None, 'stale_snapshot'
        return snapshot, 'ready'

    def candidate(self, base: int, max_through_id: int) -> tuple[dict | None, str]:
        self.poll()
        snapshot, reason = self._load_snapshot(base)
        if snapshot and snapshot['through_id'] > max_through_id:
            return None, 'would_cover_retained_tail'
        return snapshot, reason

    def start(self, plan: SummaryPlan, round_number: int) -> bool:
        self.poll()
        attempt_range = (plan.base_through_id, plan.through_id)
        if self.pending is not None or self.last_attempt == attempt_range:
            return False
        snapshot, _ = self._load_snapshot(plan.base_through_id)
        source_through_id = plan.base_through_id
        if snapshot:
            source_through_id = snapshot['through_id']
            if source_through_id >= plan.through_id:
                return False
            new_entries = tuple(
                entry
                for entry in plan.entries
                if json.loads(entry)['id'] > source_through_id
            )
            # 小幅增长时沿用现有快照，预算不足时仍可走前台摘要。
            if len(new_entries) < 2:
                return False
            new_entry_chars = sum(len(entry) for entry in new_entries)
            if new_entry_chars < self.min_update_chars:
                return False
            plan = replace(
                plan, previous_summary=snapshot['summary'], entries=new_entries
            )
        job_id = self.session.record(
            'session_memory_start',
            turn_id=self.turn_id,
            round=round_number,
            base_through_id=plan.base_through_id,
            through_id=plan.through_id,
            source_through_id=source_through_id,
            events=len(plan.entries),
        )
        future = self.pool.submit(_summarize_snapshot, self.window, plan, self.model)
        self.pending = (future, plan, job_id, round_number)
        self.last_attempt = attempt_range
        return True

    def poll(self) -> None:
        pending = self.pending
        if pending is None:
            return
        future, plan, job_id, round_number = pending
        if not future.done():
            return
        self.pending = None
        work = future.result()
        self._record_model_calls(work.calls, job_id, round_number)

        metadata = {
            'turn_id': self.turn_id,
            'memory_job_id': job_id,
            'through_id': plan.through_id,
            'elapsed_ms': work.elapsed_ms,
            'summary_calls': len(work.calls),
        }
        if work.summary is None:
            self.session.record('session_memory_error', reason=work.error, **metadata)
            return
        current_through_id = self.window.checkpoint(self.session).get('through_id', 0)
        snapshot, _ = self._load_snapshot(current_through_id)
        # 后台任务可能晚于前台压缩完成，发布前重新核对当前覆盖边界。
        if current_through_id != plan.base_through_id or (
            snapshot and snapshot['through_id'] >= plan.through_id
        ):
            self.session.record(
                'session_memory_discarded',
                reason='stale or already covered',
                **metadata,
            )
            return
        try:
            write_json(
                self.path,
                {
                    'version': 1,
                    'session_id': self.session.directory.name,
                    'base_through_id': current_through_id,
                    'through_id': plan.through_id,
                    'summary': work.summary,
                    'memory_job_id': job_id,
                },
            )
        except OSError as exc:
            self.session.record(
                'session_memory_error',
                reason=f'publish failed: {str(exc)[:160]}',
                **metadata,
            )
            return
        self.session.record('session_memory_published', **metadata)

    def _record_model_calls(
        self, call_records: list[dict], job_id: int, round_number: int
    ) -> None:
        # 主线程按收回顺序分配事件 ID，即使快照被丢弃也要保留已发生的模型调用。
        for call_record in call_records:
            request_id = self.session.record(
                'request',
                purpose='session_memory',
                turn_id=self.turn_id,
                round=round_number,
                memory_job_id=job_id,
                **call_record['request'],
            )
            if 'error' in call_record:
                self.session.record(
                    'model_error',
                    purpose='session_memory',
                    turn_id=self.turn_id,
                    request_id=request_id,
                    error=call_record['error'],
                    elapsed_ms=call_record['elapsed_ms'],
                )
                continue
            self.session.record(
                'model',
                purpose='session_memory',
                turn_id=self.turn_id,
                request_id=request_id,
                usage=call_record['usage'],
                elapsed_ms=call_record['elapsed_ms'],
            )
