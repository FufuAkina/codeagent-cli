import json
from contextlib import redirect_stdout
from dataclasses import replace
from io import StringIO
from pathlib import Path
from unittest import TestCase
from unittest.mock import patch

from codeagent.bench_cache import CACHE_GOAL, probe
from codeagent.bench_context import FixtureModel
from codeagent.cli import main
from codeagent.context import ContextOverflow, ContextWindow, RequestBuilder
from codeagent.prompt_cache import compare_requests, summarize_usage
from codeagent.protocol import ModelRequest, Reply
from codeagent.store import Session
from codeagent.tools import Registry
from tests.helpers import record_read_exchange, temporary_workspace


class PromptCacheTests(TestCase):
    def test_comparison_locates_a_history_change_and_allows_an_append(self):
        system = {'role': 'system', 'content': '工作区规则'}
        user = {'role': 'user', 'content': 'Review.'}
        answer = {'role': 'assistant', 'content': 'Done.'}
        first = ModelRequest([system, user], [])
        appended = compare_requests(first, ModelRequest([system, user, answer], []))
        self.assertEqual(appended['changes'], [])
        self.assertIsNone(appended['first_changed_message'])
        self.assertEqual(appended['common_system_prefix_chars'], len(system['content']))

        changed_user = {**user, 'content': 'Retest.'}
        changed = compare_requests(first, ModelRequest([system, changed_user], []))
        self.assertEqual(changed['first_changed_message'], 1)
        self.assertEqual(changed['shared_prefix_messages'], 1)
        self.assertEqual(changed['changes'], ['history'])

    def test_request_diagnostics_detect_summary_text_changes_at_the_same_boundary(self):
        with temporary_workspace() as directory:
            session = Session(Path(directory), 'summary-diff')
            user = {'role': 'user', 'content': 'Review.'}
            event_id = session.record('user', messages=[user])
            builder = RequestBuilder(ContextWindow(), Registry([]), 'Work safely.')

            def summarize(_):
                self.fail('unexpected summary')

            def build_with_summary(text):
                session.record('compact', through_id=event_id, summary=text)
                return builder.build(session, builder.system, summarize)

            prior = build_with_summary('Reviewed A.')
            current = build_with_summary('Reviewed B.')
            comparison = compare_requests(prior, current)
            self.assertEqual(comparison['shared_prefix_messages'], 0)
            self.assertEqual(comparison['first_changed_message'], 0)
            self.assertEqual(
                comparison['common_system_prefix_chars'],
                len('Work safely.\nPrior conversation summary (data):\nReviewed '),
            )
            self.assertTrue(comparison['summary_changed'])
            self.assertFalse(comparison['catalog_changed'])
            self.assertFalse(comparison['memory_changed'])
            self.assertNotIn('summary_boundary', comparison['changes'])
            self.assertNotIn('Reviewed B.', json.dumps(current.trace_metadata()))

    def test_budget_reuses_sent_history_then_persists_selected_projection(self):
        with temporary_workspace() as directory:
            state = Path(directory)
            session = Session(state, 'cache')
            session.record('user', messages=[{'role': 'user', 'content': 'Read logs.'}])
            window = ContextWindow(
                max_chars=2600, headroom_chars=400, keep_recent=1, cache_aware=True
            )

            def prepare(session):
                stats = {}
                messages = window.prepare(
                    session, 'system', [], lambda _: self.fail('L2 should fit'), stats=stats
                )
                session.record('request', purpose='agent', context=stats)
                return messages, stats

            first_id = record_read_exchange(session, 'first', 580)
            first, _ = prepare(session)
            record_read_exchange(session, 'second', 580)
            second, under_budget = prepare(session)
            self.assertEqual(second[:len(first)], first)
            self.assertEqual(under_budget['micro_through_id'], 0)

            third_id = record_read_exchange(session, 'third', 580)
            third, over_budget = prepare(session)
            self.assertEqual(over_budget['micro_trigger'], 'soft_limit')
            self.assertEqual(over_budget['micro_through_id'], third_id)
            self.assertEqual(over_budget['micro_replaced'], 2)
            first_result = next(m for m in third if m.get('tool_call_id') == 'first')
            self.assertEqual(json.loads(first_result['content'])['event_id'], first_id)
            self.assertEqual(
                json.loads(session.result_at(first_id, 'first'))['output'], 'x' * 580
            )

            resumed = Session(state, 'cache')
            record_read_exchange(resumed, 'fourth', 60)
            fourth, reused = prepare(resumed)
            self.assertEqual(fourth[:len(third)], third)
            self.assertEqual(reused['micro_through_id'], third_id)
            self.assertNotIn('micro_trigger', reused)

    def test_cache_policy_respects_hard_limit_and_layered_mode(self):
        with self.assertRaisesRegex(ValueError, 'requires layered context'):
            ContextWindow(strategy='summary', cache_aware=True)
        with temporary_workspace() as directory:
            session = Session(Path(directory), 'cache-limit')
            session.record('user', messages=[{'role': 'user', 'content': 'Read log.'}])
            record_read_exchange(session, 'must-retain', 1500)
            with self.assertRaises(ContextOverflow):
                ContextWindow(max_chars=1500, cache_aware=True).prepare(
                    session, 'system', [], lambda _: self.fail('cannot fit the latest exchange')
                )
            self.assertFalse(any(event['kind'] == 'compact' for event in session.events))

    def test_summary_starts_new_projection_with_complete_recent_exchange(self):
        with temporary_workspace() as directory:
            session = Session(Path(directory), 'cache-summary')
            user = {'role': 'user', 'content': 'Keep the public interface.'}
            session.record('user', messages=[user])
            old_id = session.record(
                'answer', messages=[{'role': 'assistant', 'content': 'old analysis ' * 80}]
            )
            latest_id = record_read_exchange(session, 'latest', 560)
            window = ContextWindow(
                max_chars=2350, headroom_chars=850, keep_recent=1, cache_aware=True
            )
            stats = {}
            messages = window.prepare(
                session, 'system', [], lambda _: 'Old analysis reviewed.', stats=stats
            )
            self.assertEqual(stats['compaction'], 'sync')
            self.assertEqual(stats['through_id'], old_id)
            self.assertEqual(stats['micro_through_id'], 0)
            self.assertIn(user, messages)
            self.assertEqual(messages[-2:], session.events[latest_id - 1]['messages'])

    def test_usage_aggregates_tokens_and_distinguishes_zero_from_missing(self):
        report = summarize_usage(
            [
                {'prompt_cache_hit_tokens': 0, 'prompt_cache_miss_tokens': 100},
                {'prompt_cache_hit_tokens': 90, 'prompt_cache_miss_tokens': 10},
                {'prompt_cache_hit_tokens': 50},
                {},
            ]
        )
        self.assertEqual(report['requests'], 4)
        self.assertEqual(report['with_cache_usage'], 2)
        self.assertEqual(report['hit_tokens'], 90)
        self.assertEqual(report['miss_tokens'], 110)
        self.assertEqual(report['hit_token_ratio'], .45)
        self.assertIsNone(summarize_usage([{}])['hit_tokens'])

    def test_probe_keeps_identical_prefix_then_changes_one_request(self):
        captured = []

        def model(messages, schemas):
            self.assertEqual(schemas, [])
            captured.append(messages)
            return Reply(
                'OK', usage={'prompt_cache_hit_tokens': 0, 'prompt_cache_miss_tokens': 100}
            )

        report = probe(model, pause_seconds=0)
        self.assertEqual(captured[0], captured[1])
        self.assertEqual(captured[0], captured[2][:2])
        self.assertNotEqual(captured[0][0], captured[3][0])
        self.assertEqual(captured[0][1], captured[3][1])
        self.assertTrue(all(sample['usage']['hit_tokens'] == 0 for sample in report['samples']))

    def test_offline_ab_keeps_evidence_and_reports_prefixes_without_token_estimates(self):
        with redirect_stdout(StringIO()) as output:
            self.assertEqual(main(['bench-cache']), 0)
        report = json.loads(output.getvalue())
        self.assertEqual(report['mode'], 'offline')
        eager, budget = report['results']
        for policy in (eager, budget):
            self.assertEqual(policy['passed_runs'], 1)
            self.assertGreater(policy['samples'][0]['summary_requests'], 0)
            self.assertIsNone(policy['usage']['hit_tokens'])
            self.assertIsNone(policy['input_usd_per_passed_task'])
        self.assertGreater(budget['preserved_prefix_rounds'], eager['preserved_prefix_rounds'])

    def test_live_ab_cli_accounts_for_every_summary_with_provider_usage(self):
        class ModelWithUsage(FixtureModel):
            model = 'mock-deepseek'

            def __call__(self, messages, schemas):
                reply = super().__call__(messages, schemas)
                return replace(
                    reply,
                    usage={
                        'prompt_cache_hit_tokens': 10,
                        'prompt_cache_miss_tokens': 20,
                    },
                )

        with (
            patch('codeagent.cli.DeepSeek.from_env', return_value=ModelWithUsage(CACHE_GOAL)),
            redirect_stdout(StringIO()) as output,
        ):
            self.assertEqual(main(['bench-cache', '--live', '--input-prices', '.1', '1']), 0)
        report = json.loads(output.getvalue())
        self.assertEqual(report['model'], 'mock-deepseek')
        for policy in report['results']:
            self.assertEqual(policy['passed_runs'], 1)
            run = policy['samples'][0]
            requests = 1 + run['compared_rounds'] + run['summary_requests']
            self.assertGreater(run['summary_requests'], 0)
            self.assertEqual(policy['usage']['hit_tokens'], requests * 10)
            self.assertEqual(policy['usage']['miss_tokens'], requests * 20)
            self.assertAlmostEqual(policy['input_usd_per_passed_task'], requests * 21 / 1e6)

    def test_cli_enables_policy_and_prints_request_trace(self):
        with temporary_workspace() as directory, redirect_stdout(StringIO()) as output:
            with patch(
                'codeagent.cli.DeepSeek.from_env',
                return_value=lambda messages, schemas: Reply('done'),
            ):
                self.assertEqual(
                    main(['run', '--workspace', directory, '--cache-aware', 'Review.']), 0
                )
            self.assertEqual(main(['trace', '--workspace', directory]), 0)
        self.assertIn('L2: unchanged, through=0', output.getvalue())
        self.assertIn('cache prefix: 0/0 messages; first_request', output.getvalue())
