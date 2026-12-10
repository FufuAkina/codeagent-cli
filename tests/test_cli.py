import json
from contextlib import redirect_stdout
from io import StringIO
from unittest import TestCase
from unittest.mock import patch

from codeagent.cli import main
from codeagent.core import ToolCall
from codeagent.protocol import AgentError
from codeagent.providers import DeepSeek


class CLITests(TestCase):
    def test_context_benchmark_preserves_evidence_and_counts_background_requests(self):
        with redirect_stdout(StringIO()) as buffer:
            self.assertEqual(main(['bench-context', '--runs', '1']), 0)
        report = json.loads(buffer.getvalue())
        self.assertEqual(len(report['result_modes']), 3)
        for mode in report['result_modes']:
            row = mode['samples'][0]
            self.assertTrue(row['passed'], row['error'])
            self.assertEqual(
                row['total_input_chars'],
                sum(request['input_chars'] for request in row['requests']),
            )
            self.assertTrue(
                all(
                    request['input_chars'] <= report['input_hard_chars']
                    for request in row['requests']
                )
            )
            self.assertEqual(
                row['total_input_chars'],
                row['agent_input_chars'] + row['summary_input_chars'],
            )
        self.assertGreater(
            report['result_modes'][2]['samples'][0]['background_summary_calls'], 0
        )

    def test_search_benchmark_counts_all_model_requests_and_matching_outputs(self):
        with redirect_stdout(StringIO()) as buffer:
            self.assertEqual(main(['bench-search']), 0)
        report = json.loads(buffer.getvalue())
        self.assertEqual(report['deferred_tools'], 100)
        self.assertEqual(
            report['retrieval']['query_count'], len(report['retrieval']['queries'])
        )
        for case in report['request_volume']:
            self.assertEqual(case['full']['answer'], case['lazy']['answer'])
            for mode in ('full', 'lazy'):
                rows = case[mode]['requests']
                self.assertEqual(case[mode]['model_requests'], len(rows))
                self.assertEqual(
                    case[mode]['total_input_chars'],
                    sum(row['input_chars'] for row in rows),
                )
            self.assertEqual(
                case['extra_model_requests'], int(case['case'] != 'resident-only')
            )

    def test_search_demo_loads_real_local_mcp_next_round(self):
        with redirect_stdout(StringIO()) as buffer:
            self.assertEqual(main(['demo-search']), 0)
        output = buffer.getvalue()
        for marker in (
            'tool_search:ok',
            'discovered: mcp__notes__lookup',
            'mcp__notes__lookup:ok',
            'Run focused parser tests',
            'schemas=',
        ):
            self.assertIn(marker, output)

    def test_full_demo_includes_verification_compaction_and_new_session(self):
        with redirect_stdout(StringIO()) as buffer:
            self.assertEqual(main(['demo', '--full']), 0)
        output = buffer.getvalue()
        for marker in (
            'run_check:failed-tests',
            'run_check:passed',
            'read_artifact:ok',
            'mcp__notes__lookup:ok',
            'compact:',
            'new session recalled',
        ):
            self.assertIn(marker, output)

    @patch('codeagent.providers.build_opener')
    def test_deepseek_wire_contract_preserves_call_id_and_usage(self, opener):
        body = {
            'choices': [
                {
                    'finish_reason': 'tool_calls',
                    'message': {
                        'content': None,
                        'tool_calls': [
                            {
                                'id': 'api_call_1',
                                'function': {
                                    'name': 'read_file',
                                    'arguments': '{"path":"a.py"}',
                                },
                            }
                        ],
                    },
                }
            ],
            'usage': {
                'prompt_tokens': 83,
                'prompt_cache_hit_tokens': 10,
                'completion_tokens': 6,
            },
        }
        opener.return_value.open.return_value.__enter__.return_value.read.return_value = json.dumps(
            body
        ).encode()
        reply = DeepSeek('test-key')(
            [{'role': 'user', 'content': 'read a.py'}], [{'type': 'function'}]
        )
        request = opener.return_value.open.call_args.args[0]
        self.assertEqual(json.loads(request.data)['thinking'], {'type': 'disabled'})
        self.assertEqual(
            reply.calls, (ToolCall('api_call_1', 'read_file', '{"path":"a.py"}'),)
        )
        self.assertEqual(reply.usage['prompt_cache_hit_tokens'], 10)

    @patch('codeagent.providers.build_opener')
    def test_malformed_deepseek_response_is_an_agent_error(self, opener):
        completion = {'finish_reason': 'stop', 'message': {'content': 'done'}}
        malformed = (
            {'choices': [[]]},
            {'choices': [{**completion, 'message': []}]},
            {'choices': [{**completion, 'message': {'content': False}}]},
            {'choices': [{**completion, 'message': {'tool_calls': {}}}]},
            {'choices': [completion], 'usage': [42]},
        )
        response = opener.return_value.open.return_value.__enter__.return_value
        for payload in malformed:
            with self.subTest(payload=payload):
                response.read.return_value = json.dumps(payload).encode()
                with self.assertRaisesRegex(AgentError, 'invalid completion'):
                    DeepSeek('test-key')([], [])
