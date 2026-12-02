from contextlib import redirect_stdout
from io import StringIO
import json
from unittest import TestCase
from unittest.mock import patch

from codeagent.cli import main
from codeagent.core import ToolCall
from codeagent.providers import DeepSeek


class CLITests(TestCase):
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
