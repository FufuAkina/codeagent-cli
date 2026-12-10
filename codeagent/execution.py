"""连续的安全调用组内限流并发，其他调用独占执行。"""

from collections.abc import Collection
from concurrent.futures import FIRST_COMPLETED, Future, ThreadPoolExecutor, wait
from dataclasses import dataclass
from time import perf_counter_ns

from .protocol import AgentError, ToolCall
from .store import dumps
from .tools import Registry


@dataclass
class CallGroup:
    safe: bool
    calls: list[ToolCall]


@dataclass
class BatchResult:
    messages: list[dict]
    attempts: list[dict]
    schedule: dict


class ToolExecutor:
    def __init__(self, registry: Registry, max_concurrency: int = 4) -> None:
        if not 1 <= max_concurrency <= 16:
            raise ValueError('tool concurrency must be 1–16')
        self.registry = registry
        self.max_concurrency = max_concurrency

    @staticmethod
    def _validate_batch(calls: tuple[ToolCall, ...]) -> None:
        call_ids = [call.id for call in calls]
        if (
            not call_ids
            or len(call_ids) > 16
            or len(set(call_ids)) != len(call_ids)
            or not all(call_ids)
        ):
            raise AgentError(
                'invalid or oversized tool-call batch; no tools were executed'
            )

    def partition(
        self,
        calls: tuple[ToolCall, ...],
        *,
        visible_names: Collection[str] | None = None,
    ) -> list[CallGroup]:
        """连续的安全调用可以同组，独占调用切断前后两组。"""
        self._validate_batch(calls)
        groups: list[CallGroup] = []
        for call in calls:
            is_visible = visible_names is None or call.name in visible_names
            safe_for_parallel = is_visible and self.registry.is_concurrency_safe(
                call.name, call.arguments
            )
            if safe_for_parallel and groups and groups[-1].safe:
                groups[-1].calls.append(call)
            else:
                groups.append(CallGroup(safe_for_parallel, [call]))
        return groups

    def _run_one(
        self,
        call: ToolCall,
        batch_started_ns: int,
        group_id: int,
        visible_names: Collection[str] | None,
    ) -> tuple[dict, dict]:
        started_ns = perf_counter_ns()
        outcome = self.registry.execute(
            call.name, call.arguments, visible_names=visible_names
        )
        message = {
            'role': 'tool',
            'tool_call_id': call.id,
            'content': dumps(outcome.payload),
        }
        finished_ns = perf_counter_ns()
        attempt = {
            'call_id': call.id,
            'tool': call.name,
            'ok': outcome.payload['ok'],
            'elapsed_ms': outcome.elapsed_ms,
            'group': group_id,
            'start_ms': (started_ns - batch_started_ns) / 1_000_000,
            'finish_ms': (finished_ns - batch_started_ns) / 1_000_000,
        }
        if not outcome.payload['ok']:
            attempt['error_code'] = outcome.payload['error_code']
        return message, attempt

    def _run_parallel(
        self,
        pool: ThreadPoolExecutor,
        calls: list[ToolCall],
        batch_started_ns: int,
        group_id: int,
        visible_names: Collection[str] | None,
    ) -> tuple[list[tuple[dict, dict]], int]:
        pending_call_indexes: dict[Future[tuple[dict, dict]], int] = {}
        results_by_call_index: dict[int, tuple[dict, dict]] = {}
        call_count = len(calls)
        next_call_index = 0
        peak_inflight = 0
        while pending_call_indexes or next_call_index < call_count:
            # 槽位统计已提交且尚未收回的 Future。收回任一结果后即可补位。
            while (
                len(pending_call_indexes) < self.max_concurrency
                and next_call_index < call_count
            ):
                future = pool.submit(
                    self._run_one,
                    calls[next_call_index],
                    batch_started_ns,
                    group_id,
                    visible_names,
                )
                pending_call_indexes[future] = next_call_index
                next_call_index += 1
            peak_inflight = max(peak_inflight, len(pending_call_indexes))
            completed_futures, _ = wait(
                pending_call_indexes, return_when=FIRST_COMPLETED
            )
            for future in completed_futures:
                call_index = pending_call_indexes.pop(future)
                # 普通工具错误以结果返回，未处理的异常会终止后续调度。
                results_by_call_index[call_index] = future.result()
        ordered_results = [results_by_call_index[index] for index in range(call_count)]
        return ordered_results, peak_inflight

    def execute(
        self,
        calls: tuple[ToolCall, ...],
        *,
        visible_names: Collection[str] | None = None,
    ) -> BatchResult:
        batch_started_ns = perf_counter_ns()
        groups = self.partition(calls, visible_names=visible_names)
        messages = []
        attempts = []
        schedule_groups = []
        peak_inflight = 0
        # 批次异常退出时，线程池也会等待已启动的调用。
        with ThreadPoolExecutor(max_workers=self.max_concurrency) as pool:
            for group_id, group in enumerate(groups, 1):
                run_in_parallel = (
                    group.safe and len(group.calls) > 1 and self.max_concurrency > 1
                )
                if run_in_parallel:
                    group_results, group_peak = self._run_parallel(
                        pool, group.calls, batch_started_ns, group_id, visible_names
                    )
                else:
                    group_results = [
                        self._run_one(call, batch_started_ns, group_id, visible_names)
                        for call in group.calls
                    ]
                    group_peak = 1
                peak_inflight = max(peak_inflight, group_peak)
                schedule_groups.append(
                    {
                        'id': group_id,
                        'safe': group.safe,
                        'parallel': run_in_parallel,
                        'call_ids': [call.id for call in group.calls],
                    }
                )
                for message, attempt in group_results:
                    messages.append(message)
                    attempts.append(attempt)
        # 完成顺序用于 Trace，模型消息仍保持原始调用顺序。
        for rank, attempt in enumerate(
            sorted(attempts, key=lambda attempt: attempt['finish_ms']), 1
        ):
            attempt['completion_order'] = rank
        schedule = {
            'groups': schedule_groups,
            'max_concurrency': self.max_concurrency,
            'peak_inflight': peak_inflight,
            'elapsed_ms': round((perf_counter_ns() - batch_started_ns) / 1_000_000, 3),
        }
        return BatchResult(messages, attempts, schedule)
