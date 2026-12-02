from collections.abc import Callable
from concurrent.futures import Future, ThreadPoolExecutor, TimeoutError
from dataclasses import dataclass
from pathlib import Path
from threading import RLock

from .store import read_json, valid_id, write_json


class TaskBoard:
    """任务独立于模型上下文持久保存，由单个运行时管理。"""

    def __init__(self, path: Path):
        self.path = path
        # 更新任务时，持锁的调用方还会通过 list_tasks 读取快照。
        self._lock = RLock()

    def list_tasks(self) -> dict[str, dict]:
        with self._lock:
            return read_json(self.path, {})

    def add(self, title: str, depends_on: list[str] | None = None) -> dict:
        if not 1 <= len(title.strip()) <= 600:
            raise ValueError('task title must contain 1–600 characters')
        with self._lock:
            tasks = self.list_tasks()
            dependencies = list(dict.fromkeys(depends_on or []))
            if any(dependency not in tasks for dependency in dependencies):
                raise ValueError('dependencies must be existing tasks')
            if len(tasks) >= 100:
                raise ValueError('task board is full')
            task_id = f'T{len(tasks) + 1}'
            task = {
                'id': task_id,
                'title': title.strip(),
                'depends_on': dependencies,
                'status': 'pending',
                'owner': None,
            }
            tasks[task_id] = task
            write_json(self.path, tasks)
            return task

    def claim(self, task_id: str, owner: str) -> dict:
        with self._lock:
            tasks = self.list_tasks()
            task = tasks.get(task_id)
            if not task or task['status'] != 'pending':
                raise ValueError('task is missing or not pending')
            if any(tasks[dep]['status'] != 'done' for dep in task['depends_on']):
                raise ValueError('task is blocked by an unfinished dependency')
            task.update(status='running', owner=owner)
            write_json(self.path, tasks)
            return task

    def finish(self, task_id: str, owner: str, ok: bool, detail: str) -> dict:
        with self._lock:
            tasks = self.list_tasks()
            task = tasks.get(task_id)
            if not task or task['status'] != 'running' or task['owner'] != owner:
                raise ValueError('only the running task owner can finish it')
            task.update(status='done' if ok else 'failed', detail=detail[:3000])
            write_json(self.path, tasks)
            return task

    def report(self, task_id: str, owner: str, detail: str) -> dict:
        with self._lock:
            tasks = self.list_tasks()
            task = tasks.get(task_id)
            if not task or task['status'] != 'running' or task['owner'] != owner:
                raise ValueError('only the running task owner can report on it')
            task.update(status='review', detail=detail[:3000])
            write_json(self.path, tasks)
            return task

    def review(self, task_id: str, passed: bool, detail: str) -> dict:
        with self._lock:
            tasks = self.list_tasks()
            task = tasks.get(task_id)
            if not task or task['status'] != 'review':
                raise ValueError('task is not awaiting review')
            task.update(status='done' if passed else 'failed', review=detail[:3000])
            write_json(self.path, tasks)
            return task


@dataclass
class Job:
    label: str
    future: Future[object]
    delivered: bool = False


class Jobs:
    def __init__(self):
        self._pool = ThreadPoolExecutor(max_workers=4, thread_name_prefix='codeagent')
        self._jobs: dict[str, Job] = {}

    def ensure_capacity(self) -> None:
        if len(self._jobs) >= 32:
            raise ValueError('job limit reached (32 per invocation)')

    def start(self, label: str, fn: Callable[[], object]) -> dict[str, str]:
        self.ensure_capacity()
        job_id = f'J{len(self._jobs) + 1}'
        self._jobs[job_id] = Job(label, self._pool.submit(fn))
        return {'job_id': job_id, 'status': 'scheduled'}

    def status(self, job_id: str, wait_ms: int = 0) -> dict:
        if job_id not in self._jobs or not 0 <= wait_ms <= 3000:
            raise ValueError('unknown job ID or wait_ms outside 0–3000')
        job = self._jobs[job_id]
        if not job.future.done() and wait_ms == 0:
            return {'job_id': job_id, 'label': job.label, 'status': 'running'}
        try:
            result = job.future.result(timeout=wait_ms / 1000)
            return {
                'job_id': job_id,
                'label': job.label,
                'status': 'done',
                'result': result,
            }
        except Exception as exc:
            # 等待超时后仍可查询。任务本身抛出 TimeoutError 时应报告失败。
            if isinstance(exc, TimeoutError) and (
                not job.future.done()
                or not isinstance(job.future.exception(), TimeoutError)
            ):
                return {'job_id': job_id, 'label': job.label, 'status': 'running'}
            return {
                'job_id': job_id,
                'label': job.label,
                'status': 'failed',
                'error': str(exc)[:400],
            }

    def notices(self) -> list[dict[str, str]]:
        notices = []
        for job_id, job in self._jobs.items():
            if not job.future.done() or job.delivered:
                continue
            job.delivered = True
            status = self.status(job_id)
            notices.append({key: status[key] for key in ('job_id', 'label', 'status')})
        return notices

    def close(self) -> None:
        self._pool.shutdown(wait=True)


class Mailboxes:
    def __init__(self):
        self._inboxes: dict[str, list[dict[str, str]]] = {'lead': []}
        self._lock = RLock()

    def register(self, name: str) -> None:
        with self._lock:
            if not valid_id(name) or name in self._inboxes or len(self._inboxes) >= 9:
                raise ValueError('invalid or duplicate teammate name, or team is full')
            self._inboxes[name] = []

    def send(self, sender: str, recipient: str, message: str) -> dict[str, str | bool]:
        with self._lock:
            if sender not in self._inboxes or recipient not in self._inboxes:
                raise ValueError('unknown teammate')
            inbox = self._inboxes[recipient]
            if not 1 <= len(message.strip()) <= 1000 or len(inbox) >= 16:
                raise ValueError('message is empty/too long or mailbox is full')
            inbox.append({'from': sender, 'message': message})
            return {'sent': True, 'recipient': recipient}

    def discard(self, name: str) -> None:
        with self._lock:
            del self._inboxes[name]

    def drain(self, name: str) -> list[dict[str, str]]:
        with self._lock:
            messages = self._inboxes[name]
            self._inboxes[name] = []
            return messages
