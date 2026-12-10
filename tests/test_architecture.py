from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from unittest import TestCase

from codeagent.cli import print_trace
from codeagent.context import ContextWindow
from codeagent.core import Agent, AgentError, Reply, ToolCall
from codeagent.execution import ToolExecutor
from codeagent.store import Session, dumps
from codeagent.tools import Registry, Tool, object_schema
from tests.helpers import temporary_workspace


class ArchitectureTests(TestCase):
    def test_old_session_can_be_resumed_and_printed_without_migration(self):
        with temporary_workspace() as directory:
            state = Path(directory)
            old = Session(state, 'old')
            old.record(
                'user', messages=[{'role': 'user', 'content': 'An earlier request.'}]
            )
            old.record('model', purpose='agent', elapsed_ms=1.0, usage={})
            old.record(
                'answer', messages=[{'role': 'assistant', 'content': 'Earlier answer.'}]
            )

            def model(messages, schemas):
                self.assertIn(
                    'Earlier answer.', [message.get('content') for message in messages]
                )
                return Reply('Continued.')

            session = Session(state, 'old')
            self.assertEqual(
                Agent(model, Registry([]), session).run('Continue.'), 'Continued.'
            )
            with redirect_stdout(StringIO()) as buffer:
                print_trace(session)
            self.assertIn('002 model: agent 1.0ms', buffer.getvalue())
            self.assertIn('request: agent', buffer.getvalue())

    def test_executor_is_serial_and_pairs_errors_without_a_model_or_session(self):
        completed = []

        def mark(value):
            completed.append(value)
            return value

        schema = object_schema({'value': {'type': 'string'}}, ('value',))
        executor = ToolExecutor(
            Registry([Tool('mark', 'Record an item.', schema, mark)])
        )
        result = executor.execute(
            (
                ToolCall('a', 'mark', '{"value":"first"}'),
                ToolCall('b', 'unknown', '{}'),
                ToolCall('c', 'mark', '{"value":"last"}'),
            )
        )
        self.assertEqual(completed, ['first', 'last'])
        self.assertEqual(
            [message['tool_call_id'] for message in result.messages], ['a', 'b', 'c']
        )
        self.assertEqual(
            [entry['ok'] for entry in result.attempts], [True, False, True]
        )

    def test_final_model_round_does_not_execute_an_unreportable_batch(self):
        with temporary_workspace() as directory:
            session = Session(Path(directory), 'limit')
            completed = []
            registry = Registry(
                [
                    Tool(
                        'mark',
                        'Record an item.',
                        object_schema(),
                        lambda: completed.append(1),
                    )
                ]
            )
            model = lambda *_: Reply(calls=(ToolCall('a', 'mark', '{}'),))
            agent = Agent(model, registry, session, max_steps=1)
            with self.assertRaisesRegex(AgentError, 'round budget'):
                agent.run('Mark once.')
            self.assertEqual(completed, [])
            self.assertTrue(any(event['kind'] == 'request' for event in session.events))
            self.assertFalse(
                any(event['kind'] == 'exchange' for event in session.events)
            )

    def test_links_actual_request_to_usage_and_exchange(self):
        with temporary_workspace() as directory:
            session = Session(Path(directory), 'links')
            registry = Registry(
                [Tool('example', 'Return a number.', object_schema(), lambda: 42)]
            )
            observed = []
            recalls = []

            def model(messages, schemas):
                observed.append((messages, schemas))
                if len(observed) == 1:
                    return Reply(
                        calls=(ToolCall('call_1', 'example', '{}'),),
                        usage={'prompt_tokens': 12},
                    )
                return Reply('42', usage={'prompt_tokens': 22})

            agent = Agent(
                model,
                registry,
                session,
                knowledge=lambda prompt: recalls.append(prompt) or [],
            )
            self.assertEqual(agent.run('Get the number.'), '42')
            self.assertEqual(recalls, ['Get the number.'])

            requests = [e for e in session.events if e['kind'] == 'request']
            replies = [e for e in session.events if e['kind'] == 'model']
            self.assertEqual(len(requests), 2)
            self.assertEqual([request['round'] for request in requests], [1, 2])
            for event, (messages, schemas), reply in zip(requests, observed, replies):
                self.assertEqual(event['tool_names'], ['example'])
                self.assertEqual(event['message_count'], len(messages))
                self.assertEqual(
                    event['input_chars'],
                    len(dumps({'messages': messages, 'tools': schemas})),
                )
                self.assertEqual(reply['request_id'], event['id'])
                self.assertEqual(reply['turn_id'], requests[0]['turn_id'])
            exchange = next(e for e in session.events if e['kind'] == 'exchange')
            self.assertEqual(exchange['request_id'], requests[0]['id'])
            self.assertEqual(session.events[-1]['request_id'], requests[-1]['id'])

    def test_failed_model_request_has_trace_but_no_exchange(self):
        with temporary_workspace() as directory:
            session = Session(Path(directory), 'failure')

            def fail_model(messages, schemas):
                raise AgentError('simulated model failure')

            agent = Agent(fail_model, Registry([]), session)
            with self.assertRaisesRegex(AgentError, 'simulated'):
                agent.run('Start work.')
            request = next(e for e in session.events if e['kind'] == 'request')
            self.assertEqual(session.events[-1]['kind'], 'model_error')
            self.assertEqual(session.events[-1]['request_id'], request['id'])
            self.assertFalse(any(e['kind'] == 'exchange' for e in session.events))

    def test_summary_calls_are_linked_to_same_turn_and_counted_separately(self):
        with temporary_workspace() as directory:
            session = Session(Path(directory), 'summary')
            session.record(
                'user', messages=[{'role': 'user', 'content': 'Earlier work.'}]
            )
            for _ in range(6):
                session.record(
                    'answer',
                    messages=[{'role': 'assistant', 'content': 'old analysis ' * 45}],
                )
            registry = Registry(
                [Tool('example', 'Return a number.', object_schema(), lambda: 42)]
            )

            def model(messages, schemas):
                if not schemas:
                    return Reply('Earlier work completed.', usage={'prompt_tokens': 70})
                self.assertIn('Preserve the API.', [m.get('content') for m in messages])
                return Reply('Done.', usage={'prompt_tokens': 30})

            agent = Agent(
                model, registry, session, context=ContextWindow(max_chars=2000)
            )
            self.assertEqual(agent.run('Preserve the API.'), 'Done.')
            requests = [e for e in session.events if e['kind'] == 'request']
            # 每批摘要覆盖完整事件，各次模型调用都应计入同一个用户轮。
            summaries = requests[:-1]
            self.assertGreater(len(summaries), 1)
            self.assertTrue(
                all(
                    e['purpose'] == 'summary' and e['tool_names'] == []
                    for e in summaries
                )
            )
            self.assertTrue(
                all(e['turn_id'] == requests[-1]['turn_id'] for e in summaries)
            )
            self.assertEqual(requests[-1]['purpose'], 'agent')
            self.assertEqual(requests[-1]['tool_names'], ['example'])
            self.assertEqual(
                sum(
                    e['usage']['prompt_tokens']
                    for e in session.events
                    if e['kind'] == 'model'
                ),
                70 * len(summaries) + 30,
            )
