import json
from pathlib import Path
from threading import Event
from unittest import TestCase

from codeagent.context import ContextWindow
from codeagent.core import Agent, Reply, ToolCall
from codeagent.session_memory import SessionMemory
from codeagent.store import Session, dumps, read_json, write_json
from codeagent.tools import Registry, Tool, object_schema
from tests.helpers import record_read_exchange, temporary_workspace


def user_event(session):
    session.record(
        'user', messages=[{'role': 'user', 'content': 'Do not change the public API.'}]
    )
    return session.events[-1]


def answer(session, content):
    session.record('answer', messages=[{'role': 'assistant', 'content': content}])
    return session.events[-1]


def collect(memory):
    memory.pending[0].result(timeout=3)
    memory.poll()


class SessionMemoryTests(TestCase):
    def test_proactive_snapshot_reused_after_growth_preserves_uncovered_raw_tail(self):
        with temporary_workspace() as directory:
            state = Path(directory)
            session = Session(state, 'reuse')
            user = user_event(session)
            answer(session, 'old analysis ' * 35)
            older = answer(session, 'verified progress ' * 24)
            first = record_read_exchange(session, 'first', 190)
            window = ContextWindow(max_chars=2300, keep_recent=1, headroom_chars=300)
            model = lambda *_: Reply(
                'Goal: preserve public API; earlier analysis verified.',
                usage={'prompt_tokens': 123},
            )
            with SessionMemory(session, window, model, user['id']) as memory:
                stats = {}
                window.prepare(
                    session,
                    'system',
                    [],
                    lambda _: self.fail('too early for sync'),
                    memory=memory,
                    stats=stats,
                    round_number=1,
                )
                self.assertTrue(stats['memory_started'])
                collect(memory)
                snapshot = read_json(memory.path, {})
                self.assertEqual(snapshot['through_id'], older['id'])
                latest = record_read_exchange(session, 'latest', 750)
                stats = {}
                view = window.prepare(
                    session,
                    'system',
                    [],
                    lambda _: self.fail('reuse should avoid sync'),
                    memory=memory,
                    stats=stats,
                    round_number=2,
                )
                self.assertEqual(stats['compaction'], 'session_memory')
                compact = next(e for e in session.events if e['kind'] == 'compact')
                self.assertEqual(compact['through_id'], older['id'])
                self.assertEqual(compact['retained_event_ids'], [first, latest])
                self.assertIn(
                    'Do not change the public API.', [m.get('content') for m in view]
                )
                for event_id, call_id in ((first, 'first'), (latest, 'latest')):
                    self.assertEqual(
                        next(
                            m['content']
                            for m in view
                            if m.get('tool_call_id') == call_id
                        ),
                        session.result_at(event_id, call_id),
                    )
                self.assertEqual(
                    sum(
                        e['usage']['prompt_tokens']
                        for e in session.events
                        if e['kind'] == 'model' and e['purpose'] == 'session_memory'
                    ),
                    123,
                )
            reloaded = Session(state, 'reuse')
            self.assertEqual(
                window.prepare(
                    reloaded, 'system', [], lambda _: self.fail('checkpoint fits')
                ),
                view,
            )

    def test_background_update_uses_latest_snapshot_and_only_new_events(self):
        with temporary_workspace() as directory:
            session = Session(Path(directory), 'incremental')
            user = user_event(session)
            first = answer(session, 'first')
            window = ContextWindow()
            observed = []

            def model(messages, schemas):
                payload = json.loads(messages[-1]['content'])
                observed.append(payload)
                return Reply('summary ' + str(len(observed)))

            with SessionMemory(session, window, model, user['id']) as memory:
                self.assertTrue(
                    memory.start(window.make_plan([user, first], 0, '', user), 1)
                )
                collect(memory)
                second = answer(session, 'second')
                self.assertFalse(
                    memory.start(
                        window.make_plan([user, first, second], 0, '', user), 2
                    )
                )
                third = answer(session, 'new progress ' * 240)
                self.assertTrue(
                    memory.start(
                        window.make_plan([user, first, second, third], 0, '', user), 3
                    )
                )
                collect(memory)
                self.assertEqual(observed[1]['previous_summary'], 'summary 1')
                self.assertEqual(
                    [e['id'] for e in observed[1]['events']],
                    [second['id'], third['id']],
                )
                self.assertEqual(read_json(memory.path, {})['through_id'], third['id'])
                self.assertFalse(
                    memory.start(window.make_plan([user, first], 0, '', user), 3)
                )

    def test_pending_worker_cannot_publish_after_foreground_compaction_advanced(self):
        with temporary_workspace() as directory:
            session = Session(Path(directory), 'stale')
            user = user_event(session)
            older = [answer(session, 'detail ' * 75) for _ in range(5)]
            record_read_exchange(session, 'latest', 150)
            start, release = Event(), Event()

            def model(messages, schemas):
                start.set()
                if not release.wait(3):
                    raise RuntimeError('test timed out')
                return Reply('older summary', usage={'prompt_tokens': 5})

            window = ContextWindow(max_chars=1800, keep_recent=1)
            with SessionMemory(session, window, model, user['id']) as memory:
                try:
                    memory.start(window.make_plan([user, older[0]], 0, '', user), 1)
                    self.assertTrue(start.wait(3))
                    self.assertFalse(
                        memory.start(window.make_plan([user, *older], 0, '', user), 2)
                    )
                    stats = {}
                    window.prepare(
                        session,
                        'system',
                        [],
                        lambda _: 'foreground summary',
                        memory=memory,
                        stats=stats,
                    )
                    self.assertEqual(stats['compaction'], 'sync')
                finally:
                    release.set()
                collect(memory)
                self.assertFalse(memory.path.exists())
                self.assertTrue(
                    any(e['kind'] == 'session_memory_discarded' for e in session.events)
                )
                self.assertTrue(
                    any(
                        e['kind'] == 'model' and e['purpose'] == 'session_memory'
                        for e in session.events
                    )
                )

    def test_invalid_or_insufficient_snapshot_falls_back_to_sync(self):
        for case in ('invalid', 'insufficient', 'would_cover_retained_tail'):
            with self.subTest(case=case), temporary_workspace() as directory:
                session = Session(Path(directory), 'fallback')
                user = user_event(session)
                first = answer(session, 'early')
                for _ in range(5):
                    answer(session, 'detail ' * 75)
                latest = record_read_exchange(session, 'latest', 150)
                window = ContextWindow(max_chars=1800, keep_recent=1)
                with SessionMemory(
                    session, window, lambda *_: self.fail('no background'), user['id']
                ) as memory:
                    if case == 'invalid':
                        write_json(
                            memory.path,
                            {
                                'version': 1,
                                'session_id': 'fallback',
                                'base_through_id': 0,
                                'through_id': 999,
                                'summary': 'unknown coverage',
                            },
                        )
                    else:
                        through = first['id'] if case == 'insufficient' else latest
                        write_json(
                            memory.path,
                            {
                                'version': 1,
                                'session_id': 'fallback',
                                'base_through_id': 0,
                                'through_id': through,
                                'summary': 'older summary',
                            },
                        )
                    stats = {}
                    window.prepare(
                        session,
                        'system',
                        [],
                        lambda _: 'safe summary',
                        memory=memory,
                        stats=stats,
                    )
                    self.assertEqual(stats['compaction'], 'sync')
                    expected = {
                        'invalid': 'invalid_snapshot',
                        'insufficient': 'insufficient_budget',
                        'would_cover_retained_tail': 'would_cover_retained_tail',
                    }
                    self.assertEqual(stats['memory_status'], expected[case])

    def test_background_failure_is_traced_without_replacing_existing_snapshot(self):
        with temporary_workspace() as directory:
            session = Session(Path(directory), 'bad-summary')
            user = user_event(session)
            first = answer(session, 'first')
            second = answer(session, 'second')
            third = answer(session, 'additional evidence ' * 175)
            window = ContextWindow()
            with SessionMemory(
                session,
                window,
                lambda *_: Reply(
                    calls=(ToolCall('x', 'bad', '{}'),), usage={'prompt_tokens': 4}
                ),
                user['id'],
            ) as memory:
                saved = {
                    'version': 1,
                    'session_id': 'bad-summary',
                    'base_through_id': 0,
                    'through_id': first['id'],
                    'summary': 'valid previous snapshot',
                }
                write_json(memory.path, saved)
                self.assertTrue(
                    memory.start(
                        window.make_plan([user, first, second, third], 0, '', user), 2
                    )
                )
                collect(memory)
                self.assertEqual(read_json(memory.path, {}), saved)
                self.assertTrue(
                    any(e['kind'] == 'session_memory_error' for e in session.events)
                )
                self.assertTrue(
                    any(
                        e['kind'] == 'model' and e['usage'].get('prompt_tokens') == 4
                        for e in session.events
                    )
                )

    def test_snapshot_can_be_reused_after_session_reopen(self):
        with temporary_workspace() as directory:
            state = Path(directory)
            session = Session(state, 'reload')
            user = user_event(session)
            older = [answer(session, 'detail ' * 65) for _ in range(4)]
            window = ContextWindow(max_chars=1800, keep_recent=1)
            with SessionMemory(
                session, window, lambda *_: Reply('goal retained'), user['id']
            ) as memory:
                memory.start(window.make_plan([user, *older], 0, '', user), 1)
            reloaded = Session(state, 'reload')
            latest = record_read_exchange(reloaded, 'newest', 200)
            with SessionMemory(
                reloaded, window, lambda *_: self.fail('no new model call'), user['id']
            ) as memory:
                stats = {}
                view = window.prepare(
                    reloaded,
                    'system',
                    [],
                    lambda _: self.fail('saved snapshot should fit'),
                    memory=memory,
                    stats=stats,
                )
                self.assertEqual(stats['compaction'], 'session_memory')
                self.assertEqual(reloaded.events[-1]['retained_event_ids'], [latest])
                self.assertIn(
                    'Do not change the public API.', [m['content'] for m in view]
                )

    def test_agent_trace_links_background_usage_and_keeps_main_loop_single_writer(self):
        with temporary_workspace() as directory:
            session = Session(Path(directory), 'integrated')
            user_event(session)
            for _ in range(3):
                answer(session, 'older analysis ' * 23)
            registry = Registry(
                [Tool('peek', 'Read a value.', object_schema(), lambda: 'ok')]
            )

            def model(messages, schemas):
                if not schemas:
                    return Reply('Older work retained.', usage={'prompt_tokens': 11})
                return Reply('Done.', usage={'prompt_tokens': 7})

            agent = Agent(
                model,
                registry,
                session,
                context=ContextWindow(
                    max_chars=2800, headroom_chars=200, cache_aware=True
                ),
                session_memory=True,
            )
            self.assertEqual(agent.run('Continue.'), 'Done.')
            reloaded = Session(Path(directory), 'integrated')
            requests = [e for e in reloaded.events if e['kind'] == 'request']
            background = [e for e in requests if e['purpose'] == 'session_memory']
            self.assertTrue(background)
            self.assertTrue(all(e['tool_names'] == [] for e in background))
            self.assertTrue(all(e['memory_job_id'] < e['id'] for e in background))
            self.assertTrue(
                any(e['kind'] == 'session_memory_published' for e in reloaded.events)
            )
