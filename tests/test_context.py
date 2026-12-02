import json
from pathlib import Path
import unittest

from codeagent.context import ContextWindow
from codeagent.core import Agent, Reply, ToolCall
from codeagent.store import Session
from codeagent.tools import Registry, Workspace, workspace_tools
from tests.helpers import temporary_workspace


class ContextTests(unittest.TestCase):
    def test_large_result_is_recoverable_without_rewriting_call_id(self):
        with temporary_workspace() as directory:
            root = Path(directory)
            original = 'a' * 6000 + 'end-of-evidence'
            (root / 'large.txt').write_text(original, encoding='utf-8')
            session = Session(root / '.codeagent', 'large')

            def model(messages, schemas):
                if messages[-1]['role'] == 'user':
                    return Reply(
                        calls=(ToolCall('large1', 'read_file', '{"path":"large.txt"}'),)
                    )
                result = messages[-1]
                self.assertEqual(result['tool_call_id'], 'large1')
                reference = json.loads(result['content'])
                artifact = session.read_artifact(reference['artifact_id'], 5900)
                self.assertIn('end-of-evidence', artifact['text'])
                return Reply('found evidence')

            agent = Agent(model, Registry(workspace_tools(Workspace(root))), session)
            self.assertEqual(agent.run('Read large.txt.'), 'found evidence')

    def test_summary_keeps_current_user_and_complete_latest_batch_across_reload(self):
        with temporary_workspace() as directory:
            state = Path(directory)
            session = Session(state, 'compact')
            session.record(
                'user',
                messages=[{'role': 'user', 'content': 'Do not change the public API.'}],
            )
            for _ in range(4):
                session.record(
                    'answer',
                    messages=[{'role': 'assistant', 'content': 'old analysis ' * 31}],
                )
            call = ToolCall('last', 'read_file', '{"path":"answer.txt"}')
            latest = [
                {
                    'role': 'assistant',
                    'content': None,
                    'tool_calls': [call.to_message()],
                },
                {'role': 'tool', 'tool_call_id': 'last', 'content': 'fresh evidence'},
            ]
            tail_id = session.record('exchange', messages=latest)
            context = ContextWindow(max_chars=1850, keep_recent=3)
            messages = context.prepare(
                session, 'system', [], lambda _: 'Prior work verified; continue.'
            )
            checkpoint = session.events[-1]
            self.assertEqual(checkpoint['kind'], 'compact')
            self.assertLess(checkpoint['through_id'], tail_id)
            self.assertEqual(messages[-2:], latest)
            self.assertIn(
                'Do not change the public API.', [m['content'] for m in messages]
            )

            def unexpected_summary(_):
                self.fail('a previously published checkpoint should be reused')

            self.assertEqual(
                context.prepare(
                    Session(state, 'compact'), 'system', [], unexpected_summary
                ),
                messages,
            )
            self.assertEqual(session.result_at(tail_id, 'last'), 'fresh evidence')

    def test_micro_trim_changes_only_request_view(self):
        with temporary_workspace() as directory:
            session = Session(Path(directory), 'micro')
            for i in range(3):
                call = ToolCall(str(i), 'read_file', '{}')
                session.record(
                    'exchange',
                    messages=[
                        {
                            'role': 'assistant',
                            'content': None,
                            'tool_calls': [call.to_message()],
                        },
                        {
                            'role': 'tool',
                            'tool_call_id': str(i),
                            'content': 'data-' * 100,
                        },
                    ],
                )
            view = ContextWindow().prepare(
                session, 'system', [], lambda _: self.fail('unexpected summary')
            )
            self.assertEqual(view[2]['tool_call_id'], '0')
            self.assertIn('archived_result', view[2]['content'])
            self.assertEqual(session.result_at(1, '0'), 'data-' * 100)
