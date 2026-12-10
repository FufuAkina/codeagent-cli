import json
from pathlib import Path
from unittest import TestCase
from unittest.mock import patch

from codeagent.context import ContextOverflow, ContextWindow
from codeagent.protocol import ToolCall, request_chars
from codeagent.store import Session, dumps
from tests.helpers import record_read_exchange, temporary_workspace


class LayeredContextTests(TestCase):
    def test_micro_reference_preserves_known_failure_without_changing_history(self):
        with temporary_workspace() as directory:
            session = Session(Path(directory), 'status')
            call = ToolCall('failed', 'read_file', '{}')
            error = dumps({'ok': False, 'error': 'missing evidence ' * 40})
            old = session.record(
                'exchange',
                messages=[
                    {
                        'role': 'assistant',
                        'content': None,
                        'tool_calls': [call.to_message()],
                    },
                    {'role': 'tool', 'tool_call_id': call.id, 'content': error},
                ],
            )
            record_read_exchange(session, 'recent', 100)
            view = ContextWindow(keep_recent=1).prepare(
                session, 'system', [], lambda _: self.fail('no summary needed')
            )
            reference = json.loads(view[2]['content'])
            self.assertTrue(reference['archived_result'])
            self.assertIs(reference['ok'], False)
            self.assertEqual(reference['event_id'], old)
            self.assertEqual(reference['call_id'], call.id)
            self.assertEqual(session.result_at(old, call.id), error)

    def test_failed_artifact_write_keeps_the_original_evidence(self):
        with temporary_workspace() as directory:
            session = Session(Path(directory), 'write-failed')
            result = {
                'role': 'tool',
                'tool_call_id': 'a',
                'content': dumps({'ok': True, 'output': 'x' * 6000}),
            }
            with patch.object(
                session, 'save_artifact', side_effect=OSError('disk unavailable')
            ):
                self.assertEqual(
                    ContextWindow().bound_results(session, [result]), [result]
                )

    def test_soft_threshold_can_defer_without_dropping_the_user_request(self):
        with temporary_workspace() as directory:
            session = Session(Path(directory), 'soft')
            request = 'x' * 900
            session.record('user', messages=[{'role': 'user', 'content': request}])
            stats = {}
            window = ContextWindow(max_chars=1500, headroom_chars=600)
            view = window.prepare(
                session,
                'system',
                [],
                lambda _: self.fail('no older events'),
                stats=stats,
            )
            self.assertEqual(stats['compaction'], 'deferred')
            self.assertGreater(stats['final_chars'], window.soft_limit)
            self.assertLessEqual(stats['final_chars'], window.max_chars)
            self.assertEqual(view[-1]['content'], request)
            self.assertFalse(any(e['kind'] == 'compact' for e in session.events))

    def test_recent_multi_call_exchange_is_retained_as_one_complete_event(self):
        with temporary_workspace() as directory:
            session = Session(Path(directory), 'paired')
            session.record(
                'user', messages=[{'role': 'user', 'content': 'Keep API stable.'}]
            )
            for _ in range(6):
                session.record(
                    'answer',
                    messages=[{'role': 'assistant', 'content': 'detail ' * 70}],
                )
            calls = [ToolCall(name, 'read_file', '{}') for name in ('a', 'b')]
            batch = [
                {
                    'role': 'assistant',
                    'content': None,
                    'tool_calls': [call.to_message() for call in calls],
                }
            ]
            batch += [
                {
                    'role': 'tool',
                    'tool_call_id': call.id,
                    'content': dumps({'ok': True, 'output': call.id}),
                }
                for call in calls
            ]
            latest = session.record('exchange', messages=batch)
            window = ContextWindow(max_chars=1600)
            view = window.prepare(session, 'system', [], lambda _: 'Earlier work.')
            self.assertEqual(view[-3:], batch)
            self.assertLess(session.events[-1]['through_id'], latest)

    def test_batch_budget_offloads_largest_results_even_below_individual_threshold(
        self,
    ):
        with temporary_workspace() as directory:
            session = Session(Path(directory), 'batch')
            results = [
                {
                    'role': 'tool',
                    'tool_call_id': name,
                    'content': dumps({'ok': True, 'output': name * size}),
                }
                for name, size in [('a', 900), ('b', 600), ('c', 300)]
            ]
            window = ContextWindow(result_chars=1000, batch_chars=1250)
            bounded = window.bound_results(session, results)
            self.assertEqual([m['tool_call_id'] for m in bounded], ['a', 'b', 'c'])
            self.assertLessEqual(sum(len(m['content']) for m in bounded), 1250)
            reference = json.loads(bounded[0]['content'])
            self.assertEqual(
                session.read_artifact(reference['artifact_id'])['text'],
                results[0]['content'],
            )
            self.assertEqual(bounded[1:], results[1:])

    def test_soft_threshold_and_micro_layer_avoid_summary(self):
        with temporary_workspace() as directory:
            session = Session(Path(directory), 'layers')
            for i in range(4):
                record_read_exchange(session, str(i), 950)
            stats = {}
            window = ContextWindow(max_chars=3500, keep_recent=1, headroom_chars=300)
            view = window.prepare(
                session,
                'system',
                [],
                lambda _: self.fail('unneeded summary'),
                stats=stats,
            )
            self.assertGreater(stats['raw_chars'], stats['micro_chars'])
            self.assertEqual(stats['micro_replaced'], 3)
            self.assertEqual(stats['compaction'], 'none')
            self.assertLessEqual(request_chars(view, []), 3200)
            self.assertIn('archived_result', view[2]['content'])
            self.assertEqual(len(json.loads(session.result_at(1, '0'))['output']), 950)

    def test_summary_only_does_not_offload_or_micro_trim(self):
        with temporary_workspace() as directory:
            session = Session(Path(directory), 'baseline')
            results = [
                {
                    'role': 'tool',
                    'tool_call_id': 'x',
                    'content': dumps({'ok': True, 'output': 'a' * 6000}),
                }
            ]
            self.assertEqual(
                ContextWindow(strategy='summary').bound_results(session, results),
                results,
            )
            record_read_exchange(session, 'a', 500)
            record_read_exchange(session, 'b', 500)
            stats = {}
            ContextWindow(strategy='summary', keep_recent=1).prepare(
                session, 'system', [], lambda _: '', stats=stats
            )
            self.assertEqual(stats['micro_replaced'], 0)

    def test_incremental_summary_covers_every_selected_event_and_preserves_latest_exchange(
        self,
    ):
        with temporary_workspace() as directory:
            session = Session(Path(directory), 'coverage')
            user_id = session.record(
                'user', messages=[{'role': 'user', 'content': 'Keep API unchanged.'}]
            )
            older = [
                session.record(
                    'answer',
                    messages=[{'role': 'assistant', 'content': 'detail ' * 70}],
                )
                for _ in range(8)
            ]
            latest = record_read_exchange(session, 'last', 120)
            # 后续通知占用预算时，仍需保留最近一次工具调用及其完整结果。
            session.record('notice', messages=[{'role': 'user', 'content': 'a notice'}])
            observed = []
            window = ContextWindow(max_chars=1800, keep_recent=1)

            def summarize(messages):
                self.assertLessEqual(request_chars(messages, []), window.max_chars)
                payload = json.loads(messages[-1]['content'])
                observed.extend(event['id'] for event in payload['events'])
                return 'Keep API unchanged.'

            view = window.prepare(session, 'system', [], summarize)
            compact = session.events[-1]
            self.assertGreater(compact['summary_calls'], 1)
            self.assertEqual(observed, [user_id, *older])
            self.assertEqual(compact['through_id'], older[-1])
            self.assertFalse(compact['input_truncated'])
            self.assertTrue(any(m.get('tool_call_id') == 'last' for m in view))
            self.assertTrue(
                any(
                    m.get('content') == 'Keep API unchanged.' and m['role'] == 'user'
                    for m in view
                )
            )
            restored = Session(Path(directory), 'coverage')
            self.assertEqual(
                window.prepare(
                    restored, 'system', [], lambda _: self.fail('already compacted')
                ),
                view,
            )
            self.assertEqual(
                restored.result_at(latest, 'last'), session.result_at(latest, 'last')
            )

    def test_failed_summary_does_not_publish_checkpoint(self):
        with temporary_workspace() as directory:
            session = Session(Path(directory), 'failure')
            session.record(
                'user', messages=[{'role': 'user', 'content': 'Keep the public API.'}]
            )
            for _ in range(6):
                session.record(
                    'answer',
                    messages=[{'role': 'assistant', 'content': 'history ' * 70}],
                )
            record_read_exchange(session, 'last', 100)
            with self.assertRaises(ContextOverflow):
                ContextWindow(max_chars=1600).prepare(
                    session, 'system', [], lambda _: 'x' * 50_000
                )
            self.assertFalse(any(e['kind'] == 'compact' for e in session.events))

    def test_cannot_fit_current_request_or_latest_exchange_fails_without_dropping_it(
        self,
    ):
        with temporary_workspace() as directory:
            session = Session(Path(directory), 'too-large')
            session.record(
                'user', messages=[{'role': 'user', 'content': 'Keep API stable.'}]
            )
            record_read_exchange(session, 'latest', 2200)
            with self.assertRaises(ContextOverflow):
                ContextWindow(max_chars=1500).prepare(
                    session, 'system', [], lambda _: self.fail('tail cannot fit')
                )
            self.assertFalse(any(e['kind'] == 'compact' for e in session.events))

    def test_old_truncated_or_invalid_boundary_is_not_trusted(self):
        with temporary_workspace() as directory:
            session = Session(Path(directory), 'legacy')
            first = session.record(
                'user', messages=[{'role': 'user', 'content': 'Keep API stable.'}]
            )
            session.record(
                'compact', through_id=first, summary='truncated', input_truncated=True
            )
            session.record('compact', through_id=10000, summary='bad boundary')
            messages = ContextWindow().prepare(
                session, 'system', [], lambda _: self.fail('still fits')
            )
            self.assertNotIn('bad boundary', messages[0]['content'])
            self.assertNotIn('truncated', messages[0]['content'])
            self.assertEqual(messages[-1]['content'], 'Keep API stable.')
