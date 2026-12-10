"""用模拟阻塞 I/O 比较串行和有界并发的耗时及结果一致性。"""

from statistics import median
from threading import Lock
from time import sleep

from .execution import BatchResult, ToolExecutor
from .protocol import ToolCall
from .store import dumps
from .tools import INTEGER, TEXT, Registry, Tool, object_schema


_READS = [('read', delay) for delay in (60, 20, 45, 25, 35, 15, 50, 30)]
_MIXED = [
    ('read', 60),
    ('read', 20),
    ('read', 45),
    ('edit', 30),
    ('read', 50),
    ('read', 20),
    ('edit', 30),
    ('read', 40),
    ('read', 15),
]
_SCHEMA = object_schema({'name': TEXT, 'delay_ms': INTEGER}, ('name', 'delay_ms'))


class _SharedValueFixture:
    def __init__(self) -> None:
        self.lock = Lock()
        self.active_readers = 0
        self.write_in_progress = False
        self.value = 0

    def read(self, name: str, delay_ms: int) -> dict[str, str | int]:
        with self.lock:
            assert not self.write_in_progress, 'read overlapped an exclusive write'
            self.active_readers += 1
            snapshot = self.value
        try:
            # 等待期间释放锁，让测试真正检验调度器能否隔开读组与写操作。
            sleep(delay_ms / 1000)
            with self.lock:
                assert self.value == snapshot, 'read crossed a write barrier'
            return {'name': name, 'value': snapshot}
        finally:
            with self.lock:
                self.active_readers -= 1

    def edit(self, name: str, delay_ms: int) -> dict[str, str | int]:
        with self.lock:
            assert (
                not self.active_readers and not self.write_in_progress
            ), 'write overlapped another call'
            self.write_in_progress = True
        try:
            sleep(delay_ms / 1000)
            with self.lock:
                self.value += 1
                return {'name': name, 'value': self.value}
        finally:
            with self.lock:
                self.write_in_progress = False


def _run_trial(calls: tuple[ToolCall, ...], workers: int) -> BatchResult:
    fixture = _SharedValueFixture()
    registry = Registry(
        [
            Tool(
                'read',
                'Simulate a blocking read.',
                _SCHEMA,
                fixture.read,
                concurrency_safe=True,
            ),
            Tool('edit', 'Simulate an exclusive edit.', _SCHEMA, fixture.edit, 'write'),
        ],
        allowed=('read', 'write'),
    )
    batch = ToolExecutor(registry, max_concurrency=workers).execute(calls)
    assert all(attempt['ok'] for attempt in batch.attempts), 'fixture call failed'
    return batch


def benchmark(workers: int = 4, runs: int = 7) -> list[dict]:
    if not 2 <= workers <= 16 or not 1 <= runs <= 100:
        raise ValueError('benchmark requires 2–16 workers and 1–100 runs')
    report = []
    for case_name, workload in (('read-only', _READS), ('mixed', _MIXED)):
        calls = tuple(
            ToolCall(
                str(index), tool_name, dumps({'name': str(index), 'delay_ms': delay_ms})
            )
            for index, (tool_name, delay_ms) in enumerate(workload, 1)
        )
        serial_samples_ms = []
        parallel_samples_ms = []
        peak_slots_by_trial = []
        for trial_index in range(runs):
            # 交替安排串行与并发的先后次序，减少预热对对照组的偏差。
            worker_order = (1, workers) if trial_index % 2 == 0 else (workers, 1)
            results_by_workers = {
                count: _run_trial(calls, count) for count in worker_order
            }
            serial = results_by_workers[1]
            parallel = results_by_workers[workers]
            assert (
                serial.messages == parallel.messages
            ), 'parallel results differ from serial baseline'
            serial_samples_ms.append(serial.schedule['elapsed_ms'])
            parallel_samples_ms.append(parallel.schedule['elapsed_ms'])
            peak_slots_by_trial.append(parallel.schedule['peak_inflight'])
        serial_p50_ms = median(serial_samples_ms)
        parallel_p50_ms = median(parallel_samples_ms)
        report.append(
            {
                'case': case_name,
                'calls': len(calls),
                'runs': runs,
                'workers': workers,
                'serial_p50_ms': round(serial_p50_ms, 3),
                'parallel_p50_ms': round(parallel_p50_ms, 3),
                'reduction_pct': round(100 * (1 - parallel_p50_ms / serial_p50_ms), 1),
                'peak_slots': max(peak_slots_by_trial),
                'matching_runs': runs,
                'serial_samples_ms': serial_samples_ms,
                'parallel_samples_ms': parallel_samples_ms,
            }
        )
    return report
