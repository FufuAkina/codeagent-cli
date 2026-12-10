import json
from pathlib import Path
from threading import Event, Lock
from unittest import TestCase

from codeagent.core import Agent
from codeagent.execution import ToolExecutor
from codeagent.protocol import Reply, ToolCall
from codeagent.store import Session, dumps
from codeagent.tools import (
    Registry,
    Tool,
    ToolError,
    Workspace,
    object_schema,
    workspace_tools,
)
from tests.helpers import temporary_workspace


ARGUMENT = object_schema({'name': {'type': 'string'}}, ('name',))


def call(call_id, tool, name):
    return ToolCall(call_id, tool, dumps({'name': name}))


class SchedulingTests(TestCase):
    def test_grouping_is_conservative_and_argument_dependent(self):
        def safe(name):
            return name

        registry = Registry(
            [
                Tool(
                    'inspect',
                    'Inspect an item.',
                    ARGUMENT,
                    safe,
                    concurrency_safe=lambda args: args['name'] != 'exclusive',
                ),
                Tool('edit', 'Update an item.', ARGUMENT, safe, 'write'),
            ],
            allowed=('read', 'write'),
        )
        calls = (
            call('a', 'inspect', 'A'),
            call('b', 'inspect', 'B'),
            call('c', 'inspect', 'exclusive'),
            call('d', 'inspect', 'D'),
            ToolCall('e', 'inspect', '{'),
            call('f', 'missing', 'F'),
            call('g', 'inspect', 'G'),
            call('h', 'edit', 'H'),
        )
        groups = ToolExecutor(registry, max_concurrency=2).partition(calls)
        self.assertEqual(
            [[item.id for item in group.calls] for group in groups],
            [['a', 'b'], ['c'], ['d'], ['e'], ['f'], ['g'], ['h']],
        )
        self.assertEqual(
            [group.safe for group in groups],
            [True, False, True, False, False, True, False],
        )

    def test_refills_slot_without_waiting_for_whole_wave_and_respects_write_barrier(
        self,
    ):
        a_started, c_started = Event(), Event()
        lock = Lock()
        started, finished = [], []
        active = 0
        peak = 0
        value = 1

        def inspect(name):
            nonlocal active, peak
            with lock:
                active += 1
                peak = max(peak, active)
                started.append(name)
            try:
                if name == 'A':
                    a_started.set()
                    self.assertTrue(
                        c_started.wait(3),
                        'C must refill the slot released by B while A is still running',
                    )
                elif name == 'B':
                    self.assertTrue(a_started.wait(3))
                elif name == 'C':
                    with lock:
                        self.assertIn('B', finished)
                        self.assertNotIn('A', finished)
                    c_started.set()
                elif name == 'E':
                    self.assertEqual(value, 2)
                return value
            finally:
                with lock:
                    active -= 1
                    finished.append(name)

        def edit(name):
            nonlocal value
            with lock:
                self.assertEqual(set(finished), {'A', 'B', 'C'})
                self.assertEqual(active, 0)
                self.assertNotIn('E', started)
                value = 2
            return value

        registry = Registry(
            [
                Tool(
                    'read',
                    'Read the shared value.',
                    ARGUMENT,
                    inspect,
                    concurrency_safe=True,
                ),
                Tool('edit', 'Change the value.', ARGUMENT, edit, 'write'),
            ],
            allowed=('read', 'write'),
        )
        calls = (
            call('a', 'read', 'A'),
            call('b', 'read', 'B'),
            call('c', 'read', 'C'),
            call('d', 'edit', 'D'),
            call('e', 'read', 'E'),
        )
        batch = ToolExecutor(registry, max_concurrency=2).execute(calls)
        self.assertEqual(peak, 2)
        self.assertEqual(batch.schedule['peak_inflight'], 2)
        self.assertEqual(
            [m['tool_call_id'] for m in batch.messages], ['a', 'b', 'c', 'd', 'e']
        )
        self.assertEqual(
            [json.loads(m['content'])['output'] for m in batch.messages],
            [1, 1, 1, 2, 2],
        )
        ranks = {item['call_id']: item['completion_order'] for item in batch.attempts}
        self.assertLess(ranks['b'], ranks['a'])
        self.assertEqual(
            [group['call_ids'] for group in batch.schedule['groups']],
            [['a', 'b', 'c'], ['d'], ['e']],
        )

    def test_expected_error_does_not_cancel_siblings_or_drop_result(self):
        observed = []

        def read(name):
            if name == 'missing':
                raise ToolError('not found')
            return name

        registry = Registry(
            [
                Tool('read', 'Read an item.', ARGUMENT, read, concurrency_safe=True),
                Tool(
                    'edit',
                    'Write an item.',
                    ARGUMENT,
                    lambda name: observed.append(name),
                    'write',
                ),
            ],
            allowed=('read', 'write'),
        )
        batch = ToolExecutor(registry, max_concurrency=2).execute(
            (
                call('a', 'read', 'missing'),
                call('b', 'read', 'ok'),
                call('c', 'edit', 'done'),
            )
        )
        self.assertEqual(observed, ['done'])
        self.assertEqual([m['tool_call_id'] for m in batch.messages], ['a', 'b', 'c'])
        self.assertEqual(
            [json.loads(m['content'])['ok'] for m in batch.messages],
            [False, True, True],
        )

    def test_unreviewed_hooks_disable_parallel_scheduling(self):
        observed = []
        tool = Tool(
            'read', 'Read an item.', ARGUMENT, lambda name: name, concurrency_safe=True
        )

        def hook(definition, arguments):
            observed.append(arguments['name'])
            return {**arguments, 'name': arguments['name'] + '!'}

        for registry in (
            Registry([tool], before=(hook,)),
            Registry([tool], after=(lambda *_: None,)),
        ):
            calls = (call('a', 'read', 'A'), call('b', 'read', 'B'))
            executor = ToolExecutor(registry, max_concurrency=4)
            self.assertTrue(all(not group.safe for group in executor.partition(calls)))
            batch = executor.execute(calls)
            self.assertEqual(batch.schedule['peak_inflight'], 1)
        self.assertEqual(observed, ['A', 'B'])

    def test_classifier_failure_and_permission_denial_are_not_parallel(self):
        def bad_check(args):
            raise RuntimeError('classifier failed')

        registry = Registry(
            [
                Tool(
                    'read',
                    'Read an item.',
                    ARGUMENT,
                    lambda name: name,
                    concurrency_safe=bad_check,
                ),
                Tool(
                    'restricted',
                    'Restricted item.',
                    ARGUMENT,
                    lambda name: name,
                    'write',
                    concurrency_safe=True,
                ),
            ]
        )
        executor = ToolExecutor(registry)
        self.assertFalse(executor.partition((call('a', 'read', 'A'),))[0].safe)
        self.assertFalse(executor.partition((call('b', 'restricted', 'B'),))[0].safe)
        self.assertTrue(
            json.loads(
                executor.execute((call('a', 'read', 'A'),)).messages[0]['content']
            )['ok']
        )
        write_allowed = Registry(registry.tools.values(), allowed=('read', 'write'))
        self.assertFalse(
            write_allowed.is_concurrency_safe('restricted', '{"name":"B"}')
        )

    def test_fatal_worker_failure_stops_later_groups(self):
        started, completed = [], []

        def read(name):
            started.append(name)
            if name == 'fatal':
                raise RuntimeError('internal worker error')
            return name

        registry = Registry(
            [
                Tool('read', 'Read an item.', ARGUMENT, read, concurrency_safe=True),
                Tool(
                    'edit',
                    'Write an item.',
                    ARGUMENT,
                    lambda name: completed.append(name),
                    'write',
                ),
            ],
            allowed=('read', 'write'),
        )
        executor = ToolExecutor(registry, max_concurrency=2)
        with self.assertRaisesRegex(RuntimeError, 'internal worker error'):
            executor.execute(
                (
                    call('a', 'read', 'fatal'),
                    call('b', 'read', 'ok'),
                    call('c', 'edit', 'later'),
                )
            )
        self.assertEqual(completed, [])
        self.assertIn('fatal', started)

    def test_internal_worker_failure_is_traced_without_fabricating_an_exchange(self):
        with temporary_workspace() as directory:
            session = Session(Path(directory), 'failed')
            calls = []

            def fail(name):
                raise RuntimeError('worker failed')

            registry = Registry(
                [
                    Tool(
                        'read', 'Read an item.', ARGUMENT, fail, concurrency_safe=True
                    ),
                    Tool(
                        'edit',
                        'Edit an item.',
                        ARGUMENT,
                        lambda name: calls.append(name),
                        'write',
                    ),
                ],
                allowed=('read', 'write'),
            )
            reply = Reply(
                calls=(
                    call('a', 'read', 'A'),
                    call('b', 'read', 'B'),
                    call('c', 'edit', 'C'),
                )
            )
            agent = Agent(lambda *_: reply, registry, session, tool_concurrency=2)
            with self.assertRaisesRegex(RuntimeError, 'worker failed'):
                agent.run('Try to read first.')
            self.assertEqual(calls, [])
            self.assertEqual(session.events[-1]['kind'], 'tool_batch_error')
            self.assertFalse(
                any(event['kind'] == 'exchange' for event in session.events)
            )
            request = next(
                event for event in session.events if event['kind'] == 'request'
            )
            self.assertEqual(session.events[-1]['request_id'], request['id'])

    def test_concurrency_metadata_is_host_only(self):
        handler = lambda name: name
        serial = Tool('read', 'Read an item.', ARGUMENT, handler)
        parallel = Tool(
            'read', 'Read an item.', ARGUMENT, handler, concurrency_safe=True
        )
        self.assertEqual(serial.declaration(), parallel.declaration())

    def test_serial_baseline_and_integrated_schedule_trace(self):
        with temporary_workspace() as directory:
            root = Path(directory)
            (root / 'a.txt').write_text('one', encoding='utf-8')
            (root / 'b.txt').write_text('two', encoding='utf-8')
            registry = Registry(workspace_tools(Workspace(root)))
            calls = (
                ToolCall('a', 'read_file', '{"path":"a.txt"}'),
                ToolCall('b', 'read_file', '{"path":"b.txt"}'),
            )
            serial = ToolExecutor(registry, max_concurrency=1).execute(calls)
            parallel = ToolExecutor(registry, max_concurrency=2).execute(calls)
            self.assertEqual(serial.messages, parallel.messages)
            self.assertEqual(serial.schedule['peak_inflight'], 1)
            self.assertTrue(parallel.schedule['groups'][0]['parallel'])
            replies = iter((Reply(calls=calls), Reply('done')))
            session = Session(root / '.codeagent', 'schedule')
            agent = Agent(
                lambda *_: next(replies), registry, session, tool_concurrency=2
            )
            self.assertEqual(agent.run('Read files.'), 'done')
            exchange = next(
                event for event in session.events if event['kind'] == 'exchange'
            )
            self.assertEqual(exchange['schedule']['groups'][0]['call_ids'], ['a', 'b'])
            self.assertEqual(exchange['schedule']['max_concurrency'], 2)

    def test_real_workspace_read_write_read_preserves_visible_file_version(self):
        with temporary_workspace() as directory:
            root = Path(directory)
            (root / 'a.txt').write_text('before', encoding='utf-8')
            (root / 'b.txt').write_text('another', encoding='utf-8')
            registry = Registry(
                workspace_tools(Workspace(root)), allowed=('read', 'write')
            )
            calls = (
                ToolCall('a', 'read_file', '{"path":"a.txt"}'),
                ToolCall('b', 'read_file', '{"path":"b.txt"}'),
                ToolCall(
                    'edit', 'edit_file', '{"path":"a.txt","old":"before","new":"after"}'
                ),
                ToolCall('last', 'read_file', '{"path":"a.txt"}'),
            )
            batch = ToolExecutor(registry, max_concurrency=4).execute(calls)
            outputs = [
                json.loads(message['content'])['output'] for message in batch.messages
            ]
            self.assertEqual(outputs[0]['text'], 'before')
            self.assertEqual(outputs[-1]['text'], 'after')
            self.assertEqual((root / 'a.txt').read_text(encoding='utf-8'), 'after')
            self.assertLessEqual(
                max(row['finish_ms'] for row in batch.attempts[:2]),
                batch.attempts[2]['start_ms'],
            )
            self.assertLessEqual(
                batch.attempts[2]['finish_ms'], batch.attempts[3]['start_ms']
            )
