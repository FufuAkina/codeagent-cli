import json
import sqlite3
import sys
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing, redirect_stdout
from dataclasses import replace
from io import StringIO
from pathlib import Path
from subprocess import CompletedProcess
from threading import Barrier
from unittest import TestCase
from unittest.mock import patch

from codeagent.cli import main
from codeagent.context import ContextWindow
from codeagent.core import Agent
from codeagent.harness import Harness
from codeagent.memory import TEST_COMMAND_RULE, EvidenceRef, Memory, MemoryProposal
from codeagent.protocol import Reply, ToolCall
from codeagent.store import Session, dumps, read_json, write_json
from codeagent.tools import Registry
from tests.helpers import temporary_workspace


def confirmed_proposal(
    memory: Memory, session_id: str, fact_key: str, content: str
) -> MemoryProposal:
    memory.record_rule(session_id, fact_key, content)
    return memory.proposals(session_id)[0]


class MemoryTests(TestCase):
    def test_legacy_notes_migrate_once_and_keep_an_empty_evidence_source(self):
        with temporary_workspace() as directory:
            path = Path(directory) / 'memory.json'
            legacy = {'parser-check': 'use pytest for parser changes'}
            write_json(path, legacy)
            memory = Memory(path)
            self.assertEqual(
                memory.recall('parser'),
                [{
                    'name': 'parser-check',
                    'version': 1,
                    'source': None,
                    'representation': 'full',
                    'content': legacy['parser-check'],
                }],
            )
            self.assertEqual(memory.read('parser-check')['version'], 1)
            self.assertIsNone(memory.read('parser-check')['source'])
            self.assertEqual(
                memory.remember('alias', legacy['parser-check']),
                {'status': 'unchanged'},
            )
            self.assertEqual(read_json(path, {}), legacy)
            memory.remember('style', 'keep function names descriptive')
            restarted = Memory(path)
            self.assertEqual(
                restarted.read('parser-check'), memory.read('parser-check')
            )
            self.assertIsNotNone(restarted.read('style'))

    def test_temporary_request_successful_tool_and_forged_event_are_not_evidence(self):
        with temporary_workspace() as directory:
            state = Path(directory)
            memory = Memory(state / 'memory.json')
            memory.remember(TEST_COMMAND_RULE, 'pytest')
            session = Session(state, 'work')
            temporary = session.record(
                'user', messages=[{'role': 'user', 'content': 'Only this run: use uv.'}]
            )
            content = '["uv","run","pytest","-m","unit"]'
            tool = ToolCall('check', 'run_check', '{}')
            passed = session.record(
                'exchange',
                messages=[
                    Reply(calls=(tool,)).assistant_message(),
                    {'role': 'tool', 'tool_call_id': tool.id, 'content': '{"ok":true}'},
                ],
            )
            forged = session.record(
                'memory_rule',
                scope='project',
                fact_key=TEST_COMMAND_RULE,
                content=content,
            )
            for event_id in (temporary, passed, forged):
                proposal = MemoryProposal(
                    memory.repo_id,
                    f'proposal-{event_id}',
                    TEST_COMMAND_RULE,
                    1,
                    content,
                    EvidenceRef('work', event_id),
                )
                self.assertEqual(memory.publish(proposal)['status'], 'invalid_evidence')
            self.assertEqual(memory.review('work'), [])
            self.assertEqual(memory.history(TEST_COMMAND_RULE)['active_version'], 1)

    def test_evidence_must_match_workspace_key_value_and_original_event(self):
        with temporary_workspace() as directory:
            memory = Memory(Path(directory) / 'memory.json')
            proposal = confirmed_proposal(
                memory, 'approval', 'api-style', 'Keep the public API stable.'
            )
            for other in (
                replace(proposal, repo_id='different-workspace'),
                replace(proposal, fact_key='build-style'),
                replace(proposal, content='Change the public API.'),
            ):
                self.assertEqual(memory.publish(other)['status'], 'invalid_evidence')
            log = Session(memory.state, 'approval').log
            log.write_text(
                log.read_text(encoding='utf-8').replace('Keep the', 'Change the'),
                encoding='utf-8',
            )
            self.assertEqual(memory.publish(proposal)['status'], 'invalid_evidence')
            self.assertIsNone(memory.read('api-style'))

    def test_idempotent_retry_precedes_version_check_and_old_evidence_cannot_win(self):
        with temporary_workspace() as directory:
            memory = Memory(Path(directory) / 'memory.json')
            memory.remember('api-style', 'Preserve API v1.')
            first = confirmed_proposal(memory, 'first', 'api-style', 'Preserve API v2.')
            self.assertEqual(memory.publish(first), {'status': 'applied', 'version': 2})
            second = confirmed_proposal(
                memory, 'later', 'api-style', 'Preserve API v3.'
            )
            self.assertEqual(
                memory.publish(second), {'status': 'applied', 'version': 3}
            )
            self.assertEqual(
                memory.publish(first), {'status': 'already_applied', 'version': 2}
            )
            self.assertEqual(
                memory.publish(replace(first, content='Another value.'))['status'],
                'proposal_conflict',
            )
            self.assertEqual(
                memory.publish(replace(first, proposal_id='older-worker'))['status'],
                'stale_proposal',
            )
            self.assertEqual(
                memory.publish(
                    replace(first, proposal_id='rebased-old', base_version=3)
                )['status'],
                'stale_evidence',
            )
            history = memory.history('api-style')
            self.assertEqual(history['active_version'], 3)
            self.assertEqual(
                [version['version'] for version in history['versions']], [1, 2, 3]
            )
            self.assertEqual(first.source.event_id, second.source.event_id)
            self.assertLess(
                history['versions'][1]['source']['sequence'],
                history['versions'][2]['source']['sequence'],
            )

    def test_concurrent_publishers_compare_version_inside_the_write_transaction(self):
        with temporary_workspace() as directory:
            path = Path(directory) / 'memory.json'
            first_store = Memory(path)
            second_store = Memory(path)
            first_store.remember('api-style', 'Old API rule.')
            first = confirmed_proposal(
                first_store, 'approval', 'api-style', 'New API rule.'
            )
            second = replace(first, proposal_id='second-review')
            ready = Barrier(2, timeout=3)

            def publish(store: Memory, proposal: MemoryProposal) -> str:
                ready.wait()
                return store.publish(proposal)['status']

            with ThreadPoolExecutor(max_workers=2) as workers:
                futures = (
                    workers.submit(publish, first_store, first),
                    workers.submit(publish, second_store, second),
                )
                statuses = [future.result(timeout=6) for future in futures]
            self.assertCountEqual(statuses, ['applied', 'stale_proposal'])
            self.assertEqual(len(first_store.history('api-style')['versions']), 2)

    def test_failed_head_update_rolls_back_the_version_and_allows_retry(self):
        with temporary_workspace() as directory:
            memory = Memory(Path(directory) / 'memory.json')
            memory.remember('api-style', 'Old API rule.')
            proposal = confirmed_proposal(
                memory, 'approval', 'api-style', 'New API rule.'
            )
            with closing(sqlite3.connect(memory.database)) as connection:
                connection.execute(
                    '''
                    CREATE TRIGGER fail_head_update BEFORE UPDATE ON memory_heads
                    BEGIN SELECT RAISE(ABORT, 'simulated head write failure'); END
                    '''
                )
                with self.assertRaisesRegex(OSError, 'simulated head write failure'):
                    memory.publish(proposal)
                history = memory.history('api-style')
                self.assertEqual(history['active_version'], 1)
                self.assertEqual(len(history['versions']), 1)
                connection.execute('DROP TRIGGER fail_head_update')
            self.assertEqual(
                memory.publish(proposal), {'status': 'applied', 'version': 2}
            )

    def test_recall_only_injects_active_notes_within_its_serialized_budget(self):
        with temporary_workspace() as directory, Harness(
            Path(directory), lambda *_: Reply('ok'), start_clock=False
        ) as runtime:
            memory = runtime.memory
            memory.remember('style-guide', 'Old formatting.')
            content = 'Format with four spaces. ' * 40
            proposal = confirmed_proposal(memory, 'approval', 'style-guide', content)
            memory.publish(proposal)
            recall = memory.select('style', max_chars=220)
            self.assertLessEqual(len(recall.prompt_suffix), 220)
            self.assertNotIn('Old formatting', recall.prompt_suffix)
            self.assertNotIn(content.strip(), recall.prompt_suffix)
            note = recall.metadata['notes'][0]
            self.assertEqual(note['representation'], 'reference')
            self.assertEqual(note['version'], 2)
            self.assertEqual(note['source']['event_id'], proposal.source.event_id)
            tools = runtime.agent('new').tools
            search = tools.execute('memory_search', '{"query":"style"}').payload
            (search_entry,) = search['output']
            (prompt_entry,) = json.loads(recall.prompt_suffix.split('\n', 2)[-1])
            self.assertEqual(search_entry, prompt_entry)
            self.assertIn('expected_version', search_entry['content'])
            self.assertNotIn('Format with four spaces', search_entry['content'])
            self.assertNotIn('content', note)

            result = tools.execute('memory_read', '{"name":"style-guide"}').payload
            self.assertEqual(result['output']['content'], content.strip())
            self.assertEqual(result['output']['version'], 2)
            matching = tools.execute(
                'memory_read', '{"name":"style-guide","expected_version":2}'
            ).payload
            self.assertEqual(matching, result)

            updated = confirmed_proposal(memory, 'later', 'style-guide', 'Use tabs.')
            memory.publish(updated)
            changed = tools.execute(
                'memory_read', '{"name":"style-guide","expected_version":2}'
            ).payload
            self.assertTrue(changed['ok'])
            self.assertEqual(changed['output']['status'], 'version_changed')
            self.assertEqual(changed['output']['expected_version'], 2)
            self.assertEqual(changed['output']['version'], 3)
            self.assertEqual(changed['output']['content'], 'Use tabs.')
            self.assertEqual(changed['output']['source']['event_id'], updated.source.event_id)
            self.assertFalse(tools.execute('memory_read', '{"name":"missing"}').payload['ok'])
            invalid = tools.execute(
                'memory_read', '{"name":"style-guide","expected_version":"2"}'
            ).payload
            self.assertFalse(invalid['ok'])

    def test_relevance_selects_notes_but_fact_key_orders_the_injection(self):
        with temporary_workspace() as directory:
            memory = Memory(Path(directory) / 'memory.json')
            memory.remember('alpha', 'shared guidance about APIs')
            memory.remember('beta', 'shared guidance about tests')
            memory.remember('gamma', 'shared guidance about formatting')
            memory.remember('delta', 'guidance about documentation')

            for query, top_hit in [('shared alpha', 'alpha'), ('shared gamma', 'gamma')]:
                with self.subTest(query=query):
                    self.assertEqual(memory.recall(query)[0]['name'], top_hit)
            first = memory.select('shared alpha')
            second = memory.select('shared gamma')
            self.assertEqual(first.prompt_suffix, second.prompt_suffix)
            self.assertEqual(first.metadata, second.metadata)
            self.assertEqual(
                [note['name'] for note in first.metadata['notes']], ['alpha', 'beta', 'gamma']
            )
            self.assertIn('delta', memory.select('shared delta').prompt_suffix)

    def test_background_review_requires_memory_write_permission(self):
        with temporary_workspace() as directory, Harness(
            Path(directory), lambda *_: Reply('ok'), start_clock=False
        ) as runtime:
            proposal = confirmed_proposal(
                runtime.memory, 'approval', 'style-guide', 'Use four spaces.'
            )
            agent = runtime.agent('task')
            self.assertNotIn(
                'memory_review', [tool.name for tool in agent.tools.available()]
            )
            result = agent.tools.execute('memory_review', '{"session_id":"approval"}')
            self.assertFalse(result.payload['ok'])
            self.assertIsNone(runtime.memory.read(proposal.fact_key))

    def test_request_is_rebuilt_if_recalled_version_changes_during_preparation(self):
        with temporary_workspace() as directory:
            state = Path(directory)
            memory = Memory(state / 'memory.json')
            memory.remember('parser-style', 'Old parser rule.')
            correction = confirmed_proposal(
                memory, 'approval', 'parser-style', 'New parser rule.'
            )
            session = Session(state, 'follow-up')
            prepared = []
            original_prepare = ContextWindow.prepare

            def prepare(window, *args, **kwargs):
                messages = original_prepare(window, *args, **kwargs)
                prepared.append(messages[0]['content'])
                if len(prepared) == 1:
                    memory.publish(correction)
                return messages

            def model(messages: list[dict], schemas: list[dict]) -> Reply:
                self.assertIn('New parser rule.', messages[0]['content'])
                self.assertNotIn('Old parser rule.', messages[0]['content'])
                return Reply('new rule seen')

            agent = Agent(model, Registry([]), session, project_memory=memory)
            with patch.object(ContextWindow, 'prepare', new=prepare):
                self.assertEqual(agent.run('Check parser style.'), 'new rule seen')
            self.assertEqual(len(prepared), 2)
            self.assertIn('Old parser rule.', prepared[0])
            requests = [event for event in session.events if event['kind'] == 'request']
            self.assertEqual(len(requests), 1)
            self.assertEqual(requests[0]['memory']['notes'][0]['version'], 2)

    def test_check_reloads_rule_after_a_request_with_the_old_version(self):
        with temporary_workspace() as directory:
            root = Path(directory)
            old_argv = [sys.executable, '-c', 'print("old")']
            new_argv = [sys.executable, '-c', 'print("new")']

            def model(messages: list[dict], schemas: list[dict]) -> Reply:
                if messages[-1]['role'] == 'tool':
                    payload = json.loads(messages[-1]['content'])
                    self.assertFalse(payload['ok'])
                    self.assertIn('active test-command rule', payload['error'])
                    return Reply('blocked old command')
                self.assertIn(dumps(dumps(old_argv)), messages[0]['content'])
                runtime.memory.publish(correction)
                return Reply(calls=(ToolCall('check', 'run_check', '{}'),))

            with Harness(
                root,
                model,
                test_command=old_argv,
                start_clock=False,
                context=ContextWindow(cache_aware=True),
            ) as runtime:
                first = confirmed_proposal(
                    runtime.memory, 'old', TEST_COMMAND_RULE, dumps(old_argv)
                )
                runtime.memory.publish(first)
                correction = confirmed_proposal(
                    runtime.memory, 'new', TEST_COMMAND_RULE, dumps(new_argv)
                )
                agent = runtime.agent('task')
                with patch('codeagent.harness.subprocess.run') as process:
                    self.assertEqual(
                        agent.run('Run the project tests.'), 'blocked old command'
                    )
                    process.assert_not_called()
                requests = [e for e in agent.session.events if e['kind'] == 'request']
                self.assertEqual(
                    [e['memory']['notes'][0]['version'] for e in requests], [1, 2]
                )
                self.assertIn('memory', requests[1]['cache']['changes'])
                self.assertTrue(requests[1]['cache']['memory_changed'])
                self.assertFalse(requests[1]['cache']['summary_changed'])
                self.assertGreater(requests[1]['cache']['common_system_prefix_chars'], 0)
            with Harness(
                root, model, test_command=new_argv, start_clock=False
            ) as updated:
                with patch(
                    'codeagent.harness.subprocess.run',
                    return_value=CompletedProcess(new_argv, 0),
                ) as process:
                    result = (
                        updated.agent('fresh').tools.execute('run_check', '{}').payload
                    )
                    self.assertEqual(process.call_args.args[0], tuple(new_argv))
                self.assertEqual(result['output']['argv'], new_argv)
                self.assertEqual(result['output']['memory_rule']['version'], 2)

    def test_memory_cli_records_reviews_and_replays_without_a_provider(self):
        with temporary_workspace() as directory:

            def memory_command(action: str, *arguments: str) -> object:
                with redirect_stdout(StringIO()) as output:
                    self.assertEqual(
                        main(['memory', action, '--workspace', directory, *arguments]),
                        0,
                    )
                return json.loads(output.getvalue())

            reference = memory_command(
                'record', '--session', 'approval', 'project-style', 'Use four spaces.'
            )
            self.assertEqual(reference, {'session_id': 'approval', 'event_id': 1})
            applied = memory_command('review', '--session', 'approval')
            self.assertEqual(
                applied,
                [{'fact_key': 'project-style', 'status': 'applied', 'version': 1}],
            )
            retried = memory_command('review', '--session', 'approval')
            self.assertEqual(retried[0]['status'], 'already_applied')
            history = memory_command('history', 'project-style')
            self.assertEqual(history['versions'][0]['source']['session_id'], 'approval')
