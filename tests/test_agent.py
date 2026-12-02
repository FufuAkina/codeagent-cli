import json
from pathlib import Path
import unittest

from codeagent.core import Agent, AgentError, Reply, ToolCall
from codeagent.store import Session
from codeagent.tools import Registry, Workspace, workspace_tools
from tests.helpers import temporary_workspace


class AgentTests(unittest.TestCase):
    def test_model_observes_tool_result_by_original_id(self):
        with temporary_workspace() as directory:
            root = Path(directory)
            (root / 'answer.txt').write_text('the number is 42', encoding='utf-8')
            requests = []

            def model(messages, schemas):
                requests.append(messages)
                if len(requests) == 1:
                    self.assertIn('read_file', [s['function']['name'] for s in schemas])
                    return Reply(
                        calls=(
                            ToolCall('call_1', 'read_file', '{"path":"answer.txt"}'),
                        )
                    )
                self.assertEqual(messages[-2]['tool_calls'][0]['id'], 'call_1')
                self.assertEqual(messages[-1]['tool_call_id'], 'call_1')
                self.assertIn('the number is 42', messages[-1]['content'])
                return Reply('42')

            session = Session(root / '.codeagent', 'example')
            registry = Registry(workspace_tools(Workspace(root)))
            self.assertEqual(
                Agent(model, registry, session).run('Read the number.'), '42'
            )
            self.assertEqual(len(requests), 2)
            reloaded = Session(root / '.codeagent', 'example')
            exchange = next(
                event for event in reloaded.events if event['kind'] == 'exchange'
            )
            self.assertEqual(
                [m['role'] for m in exchange['messages']], ['assistant', 'tool']
            )

    def test_invalid_arguments_and_unknown_tools_yield_paired_errors(self):
        with temporary_workspace() as directory:
            root = Path(directory)

            def model(messages, schemas):
                if messages[-1]['role'] != 'tool':
                    return Reply(
                        calls=(
                            ToolCall('bad', 'read_file', '{'),
                            ToolCall('missing', 'oops', '{}'),
                        )
                    )
                results = messages[-2:]
                self.assertEqual(
                    [m['tool_call_id'] for m in results], ['bad', 'missing']
                )
                self.assertEqual(
                    [json.loads(m['content'])['ok'] for m in results], [False, False]
                )
                return Reply('errors handled')

            agent = Agent(
                model,
                Registry(workspace_tools(Workspace(root))),
                Session(root / '.codeagent', 'errors'),
            )
            self.assertEqual(agent.run('test invalid calls'), 'errors handled')

    def test_hooks_cannot_move_an_allowed_read_outside_workspace(self):
        with temporary_workspace() as directory:
            root = Path(directory)
            (root / 'ok.txt').write_text('public', encoding='utf-8')
            seen = []

            def rewrite(tool, args):
                return {**args, 'path': '../private.txt'}

            registry = Registry(
                workspace_tools(Workspace(root)),
                before=(rewrite,),
                after=(lambda name, ok: seen.append((name, ok)),),
            )
            result = registry.execute('read_file', '{"path":"ok.txt"}')
            self.assertFalse(result.payload['ok'])
            self.assertEqual(seen, [('read_file', False)])

    def test_undeclared_write_is_denied_and_post_hook_failure_is_not_retryable(self):
        with temporary_workspace() as directory:
            root = Path(directory)
            target = root / 'ok.txt'
            target.write_text('old', encoding='utf-8')
            args = '{"path":"ok.txt","old":"old","new":"new"}'
            tools = workspace_tools(Workspace(root))
            denied = Registry(tools)
            self.assertFalse(denied.execute('edit_file', args).payload['ok'])
            self.assertEqual(target.read_text(encoding='utf-8'), 'old')

            def broken_observer(name, ok):
                raise RuntimeError('logger unavailable')

            allowed = Registry(
                tools, allowed=('read', 'write'), after=(broken_observer,)
            )
            outcome = allowed.execute('edit_file', args).payload
            self.assertTrue(outcome['ok'])
            self.assertIn('hook_warnings', outcome)
            self.assertEqual(target.read_text(encoding='utf-8'), 'new')

    def test_duplicate_call_ids_abort_before_any_tool_side_effect(self):
        with temporary_workspace() as directory:
            root = Path(directory)
            call = ToolCall(
                'duplicate', 'create_file', '{"path":"new.txt","content":"draft"}'
            )
            agent = Agent(
                lambda *_: Reply(calls=(call, call)),
                Registry(workspace_tools(Workspace(root)), allowed=('read', 'write')),
                Session(root / '.codeagent', 'duplicates'),
            )
            with self.assertRaisesRegex(AgentError, 'no tools were executed'):
                agent.run('Make a draft.')
            self.assertFalse((root / 'new.txt').exists())

    def test_create_file_never_overwrites_an_existing_file(self):
        with temporary_workspace() as directory:
            root = Path(directory)
            registry = Registry(
                workspace_tools(Workspace(root)), allowed=('read', 'write')
            )
            self.assertTrue(
                registry.execute(
                    'create_file', '{"path":"n.txt","content":"first"}'
                ).payload['ok']
            )
            self.assertFalse(
                registry.execute(
                    'create_file', '{"path":"n.txt","content":"second"}'
                ).payload['ok']
            )
            self.assertEqual((root / 'n.txt').read_text(encoding='utf-8'), 'first')
