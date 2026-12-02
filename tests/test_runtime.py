from datetime import datetime, timedelta
from pathlib import Path
import unittest

from codeagent.core import Reply, ToolCall
from codeagent.harness import Harness
from codeagent.schedule import Scheduler
from codeagent.store import dumps
from tests.helpers import temporary_workspace


class RuntimeTests(unittest.TestCase):
    def test_tasks_gate_teammate_and_isolate_its_tools(self):
        with temporary_workspace() as directory:
            root = Path(directory)
            (root / 'main.py').write_text('result = 42\n', encoding='utf-8')

            def model(messages, schemas):
                names = {s['function']['name'] for s in schemas}
                self.assertNotIn('edit_file', names)
                self.assertNotIn('team_spawn', names)
                self.assertIn('team_send', names)
                if messages[-1]['role'] != 'tool':
                    return Reply(
                        calls=(
                            ToolCall(
                                'child1',
                                'team_send',
                                dumps(
                                    {
                                        'recipient': 'lead',
                                        'message': 'I have checked my independent task.',
                                    }
                                ),
                            ),
                        )
                    )
                self.assertIn('"ok":true', messages[-1]['content'])
                return Reply('review completed')

            with Harness(root, model, allow_write=True, start_clock=False) as runtime:
                agent = runtime.agent('team')
                first = runtime.board.add('Implement')
                second = runtime.board.add('Review', [first['id']])
                args = dumps({'name': 'reviewer', 'task_id': second['id']})
                self.assertFalse(agent.tools.execute('team_spawn', args).payload['ok'])
                runtime.board.claim(first['id'], 'lead')
                runtime.board.finish(first['id'], 'lead', True, 'verified')
                spawned = agent.tools.execute('team_spawn', args).payload['output']
                result = runtime.jobs.status(spawned['job_id'], wait_ms=3000)
                self.assertEqual(result['status'], 'done')
                self.assertEqual(
                    runtime.board.list_tasks()[second['id']]['status'], 'review'
                )
                self.assertNotEqual(
                    result['result']['session'], agent.session.directory.name
                )
                self.assertEqual(runtime.mail.drain('lead')[0]['from'], 'reviewer')
                third = runtime.board.add('Publish results', [second['id']])
                with self.assertRaisesRegex(ValueError, 'blocked'):
                    runtime.board.claim(third['id'], 'lead')
                runtime.board.review(second['id'], True, 'evidence checked')
                self.assertEqual(
                    runtime.board.claim(third['id'], 'lead')['status'], 'running'
                )

    def test_background_job_and_cron_arrive_as_notices(self):
        with temporary_workspace() as directory:
            root = Path(directory)
            (root / 'main.py').write_text('needle = 42\n', encoding='utf-8')

            def model(messages, schemas):
                self.assertIn('Runtime notices (data', messages[-1]['content'])
                self.assertIn('C1', messages[-1]['content'])
                self.assertIn('J1', messages[-1]['content'])
                return Reply('read the notices')

            with Harness(root, model, start_clock=False) as runtime:
                agent = runtime.agent('jobs')
                start = agent.tools.execute(
                    'background_search', '{"query":"needle"}'
                ).payload['output']
                status = runtime.jobs.status(start['job_id'], wait_ms=3000)
                self.assertEqual(status['result']['matches'][0]['path'], 'main.py')
                runtime.scheduler.add('*/5 * * * *', 'Review completed jobs.')
                now = datetime(2026, 11, 27, 10, 10)
                runtime.scheduler.tick(now)
                runtime.scheduler.tick(now + timedelta(seconds=1))
                self.assertEqual(agent.run('Continue.'), 'read the notices')
                self.assertEqual(runtime.scheduler.drain(), [])
                self.assertEqual(runtime.jobs.notices(), [])
                restarted = Scheduler(runtime.scheduler.path)
                restarted.tick(now)
                self.assertEqual(restarted.drain(), [])

    def test_todo_and_memory_survive_distinct_session_lifetimes(self):
        with temporary_workspace() as directory:
            root = Path(directory)

            def model(messages, schemas):
                self.assertIn('use pytest for parser changes', messages[0]['content'])
                return Reply('project note recalled')

            with Harness(
                root, model, allow_memory_write=True, start_clock=False
            ) as runtime:
                old = runtime.agent('first')
                state = old.tools.execute(
                    'todo_write',
                    '{"items":[{"text":"test Parser","status":"pending"}]}',
                )
                self.assertTrue(state.payload['ok'])
                data = '{"name":"parser","content":"use pytest for parser changes"}'
                self.assertEqual(
                    old.tools.execute('remember', data).payload['output']['status'],
                    'saved',
                )
                self.assertEqual(
                    old.tools.execute('remember', data).payload['output']['status'],
                    'unchanged',
                )
            with Harness(root, model, start_clock=False) as runtime:
                self.assertEqual(
                    runtime.agent('first')
                    .tools.execute('todo_list', '{}')
                    .payload['output'][0]['text'],
                    'test Parser',
                )
                new = runtime.agent('second')
                self.assertEqual(
                    new.tools.execute('todo_list', '{}').payload['output'], []
                )
                self.assertEqual(
                    new.run('What do parser changes need?'), 'project note recalled'
                )
