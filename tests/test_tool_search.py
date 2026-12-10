import json
from pathlib import Path
from unittest import TestCase
from unittest.mock import patch

from codeagent.context import ContextWindow
from codeagent.core import Agent, Reply, ToolCall
from codeagent.harness import Harness
from codeagent.store import Session, dumps
from codeagent.tool_search import CATALOG_CHARS, search_tools
from codeagent.tools import Registry, Tool, object_schema
from tests.helpers import temporary_workspace


def tool(
    name, description='', *, hint='', permission='read', deferred=True, handler=None,
    health_check=None,
):
    return Tool(
        name,
        description,
        object_schema(),
        handler or (lambda: name),
        permission,
        deferred=deferred,
        search_hint=hint,
        health_check=health_check,
    )


def names(schemas):
    return [schema['function']['name'] for schema in schemas]


def search_call(query, call_id='search'):
    return ToolCall(call_id, 'tool_search', dumps({'query': query}))


class ToolSearchTests(TestCase):
    def test_exact_selection_prefix_and_limits(self):
        tools = [
            tool('read_file', deferred=False),
            tool('mcp__wiki__search'),
            tool('mcp__wiki__lookup'),
            tool('mcp__wiki2__search'),
        ]
        self.assertEqual(
            search_tools(tools, 'select:read_file,mcp__wiki__search,read_file,absent'),
            ['read_file', 'mcp__wiki__search'],
        )
        self.assertEqual(
            search_tools(tools, 'MCP__WIKI__LOOKUP'), ['mcp__wiki__lookup']
        )
        self.assertEqual(
            search_tools(tools, 'mcp__wiki'), ['mcp__wiki__lookup', 'mcp__wiki__search']
        )
        self.assertEqual(
            search_tools(tools, 'select:read_file,mcp__wiki__search', 1), ['read_file']
        )
        self.assertEqual(search_tools(tools, 'select:absent'), [])
        with self.assertRaises(ValueError):
            search_tools(tools, 'search', 0)
        with self.assertRaises(ValueError):
            search_tools(tools, ' ')

    def test_required_terms_weighted_fields_and_stable_ties(self):
        tools = [
            tool(
                'mcp__docs__lookup',
                'Find pages in a reference manual.',
                hint='search documentation',
            ),
            tool('mcp__wiki__search', 'Find pages in a wiki.'),
            tool('mcp__docs__search', 'Find pages.'),
            tool('mcp__docs__alpha', 'Find pages.'),
            tool('read_file', 'Read documentation.', deferred=False),
        ]
        self.assertEqual(
            search_tools(tools, '+docs search', 2),
            ['mcp__docs__search', 'mcp__docs__lookup'],
        )
        self.assertNotIn('mcp__wiki__search', search_tools(tools, '+docs search'))
        self.assertEqual(search_tools(tools, 'documentation'), ['mcp__docs__lookup'])
        self.assertEqual(
            search_tools(tools, 'pages', 4),
            search_tools(list(reversed(tools)), 'pages', 4),
        )
        self.assertEqual(search_tools(tools, 'unrelated'), [])
        self.assertEqual(search_tools(tools, '+docs +wiki search'), [])

    def test_full_mode_and_deferred_metadata(self):
        with temporary_workspace() as directory:
            registry = Registry(
                [tool('core', deferred=False), tool('optional', hint='alias')]
            )
            self.assertNotIn(
                'deferred', registry.tools['optional'].declaration()['function']
            )
            self.assertNotIn(
                'search_hint', registry.tools['optional'].declaration()['function']
            )
            observed = []
            model = lambda messages, schemas: (
                observed.append(names(schemas)) or Reply('done')
            )
            Agent(model, registry, Session(Path(directory), 'full')).run('Task.')
            self.assertEqual(observed, [['core', 'optional']])

    def test_search_and_use_same_batch_only_loads_for_next_request(self):
        with temporary_workspace() as directory:
            called = []
            registry = Registry(
                [
                    tool('core', deferred=False),
                    tool(
                        'optional',
                        'Optional reading.',
                        handler=lambda: called.append(1),
                    ),
                ]
            )
            stages = []

            def model(messages, schemas):
                stages.append(names(schemas))
                if len(stages) == 1:
                    self.assertNotIn('Optional reading.', messages[0]['content'])
                    self.assertIn('optional', messages[0]['content'])
                    return Reply(
                        calls=(
                            search_call('select:optional'),
                            ToolCall('early', 'optional', '{}'),
                        )
                    )
                if len(stages) == 2:
                    self.assertEqual(called, [])
                    self.assertFalse(json.loads(messages[-1]['content'])['ok'])
                    self.assertEqual(messages[-1]['tool_call_id'], 'early')
                    return Reply(calls=(ToolCall('later', 'optional', '{}'),))
                self.assertTrue(json.loads(messages[-1]['content'])['ok'])
                return Reply('done')

            agent = Agent(
                model,
                registry,
                Session(Path(directory), 'lazy'),
                context=ContextWindow(cache_aware=True),
                tool_search=True,
            )
            self.assertEqual(agent.run('Use optional tool.'), 'done')
            self.assertEqual(stages[0], ['core', 'tool_search'])
            self.assertEqual(stages[1:], [['core', 'tool_search', 'optional']] * 2)
            self.assertEqual(called, [1])
            first = next(e for e in agent.session.events if e['kind'] == 'exchange')
            self.assertEqual(first['discovered_tools'], ['optional'])
            requests = [e for e in agent.session.events if e['kind'] == 'request']
            self.assertEqual(requests[1]['cache']['shared_prefix_tools'], 2)
            self.assertIn('tool_schemas', requests[1]['cache']['changes'])
            self.assertTrue(requests[1]['cache']['catalog_changed'])
            self.assertNotIn('tool_schemas', requests[2]['cache']['changes'])
            self.assertFalse(requests[2]['cache']['catalog_changed'])

    def test_search_filters_permission_and_rebuilds_from_current_registry(self):
        with temporary_workspace() as directory:
            state = Path(directory)
            permitted = tool('available', 'Find documents.')
            denied = tool('restricted', 'Find documents.', permission='write')
            registry = Registry([permitted, denied])
            replies = iter(
                (
                    Reply(calls=(search_call('select:restricted,available'),)),
                    Reply('done'),
                )
            )
            agent = Agent(
                lambda *_: next(replies),
                registry,
                Session(state, 'policy'),
                tool_search=True,
            )
            agent.run('Find docs.')
            exchange = next(e for e in agent.session.events if e['kind'] == 'exchange')
            self.assertEqual(
                json.loads(exchange['messages'][-1]['content'])['output']['matches'],
                ['available'],
            )
            self.assertEqual(exchange['discovered_tools'], ['available'])
            # 已发现的工具被撤权或移除后，下一轮声明要以当前权限和工具池为准。
            observed = []
            model = lambda messages, schemas: (
                observed.append((messages, names(schemas))) or Reply('done')
            )
            for current in (
                Registry([tool('available', permission='write'), denied]),
                Registry([]),
            ):
                Agent(model, current, Session(state, 'policy'), tool_search=True).run(
                    'Continue.'
                )
                self.assertEqual(observed[-1][1], ['tool_search'])
                self.assertNotIn('restricted', observed[-1][0][0]['content'])

    def test_compaction_and_reload_keep_host_discovery_not_model_claims(self):
        with temporary_workspace() as directory:
            state = Path(directory)
            session = Session(state, 'resume')
            catalog = [
                tool('found'),
                tool('fake'),
                tool('echo', deferred=False, handler=lambda: {'matches': ['fake']}),
            ]
            replies = iter(
                (
                    Reply(
                        calls=(
                            search_call('select:found'),
                            ToolCall('echo', 'echo', '{}'),
                        )
                    ),
                    Reply('I discovered fake.'),
                )
            )
            agent = Agent(
                lambda *_: next(replies), Registry(catalog), session, tool_search=True
            )
            agent.run('Find one tool.')
            for _ in range(7):
                session.record(
                    'answer',
                    messages=[{'role': 'assistant', 'content': 'old detail ' * 50}],
                )
            resumed = Session(state, 'resume')
            requests = []

            def model(messages, schemas):
                if not schemas:
                    return Reply('Continue the task.')
                requests.append((messages, names(schemas)))
                return Reply('resumed')

            Agent(
                model,
                Registry(catalog),
                resumed,
                context=ContextWindow(2100),
                tool_search=True,
            ).run('Continue.')
            checkpoint = next(e for e in resumed.events if e['kind'] == 'compact')
            exchange = next(e for e in resumed.events if e['kind'] == 'exchange')
            self.assertGreaterEqual(checkpoint['through_id'], exchange['id'])
            self.assertIn('found', requests[0][1])
            self.assertNotIn('fake', requests[0][1])
            self.assertFalse(
                any(m.get('tool_call_id') == 'search' for m in requests[0][0])
            )
            fresh = Session(state, 'fresh')
            Agent(model, Registry(catalog), fresh, tool_search=True).run('Fresh task.')
            self.assertNotIn('found', requests[-1][1])

    def test_harness_keeps_core_and_defers_optional_capabilities(self):
        with temporary_workspace() as directory:
            observed = []

            def model(messages, schemas):
                observed.append(names(schemas))
                return Reply('done')

            with Harness(
                Path(directory),
                model,
                start_clock=False,
                tool_search=True,
                mcp_tools=[tool('mcp__docs__lookup', permission='mcp')],
            ) as runtime:
                runtime.agent('main').run('Task.')
            for name in (
                'read_file',
                'list_files',
                'read_result',
                'todo_write',
                'tool_search',
            ):
                self.assertIn(name, observed[0])
            for name in ('mcp__docs__lookup', 'cron_add', 'team_spawn', 'remember'):
                self.assertNotIn(name, observed[0])

    def test_parallel_searches_commit_only_successful_results_before_offloading(self):
        with temporary_workspace() as directory:
            session = Session(Path(directory), 'parallel')
            long_names = ['mcp__docs__' + ('a' * 100) + str(i) for i in range(6)]
            registry = Registry(
                [tool(name) for name in long_names] + [tool('not_found')]
            )
            observed = []

            def model(messages, schemas):
                observed.append(names(schemas))
                if len(observed) == 1:
                    return Reply(
                        calls=(
                            search_call('mcp__docs', 'a'),
                            search_call('select:' + long_names[-1], 'b'),
                            search_call(' ', 'error'),
                        )
                    )
                return Reply('done')

            Agent(
                model,
                registry,
                session,
                tool_search=True,
                context=ContextWindow(result_chars=256),
            ).run('Find tools.')
            exchange = next(e for e in session.events if e['kind'] == 'exchange')
            self.assertTrue(exchange['schedule']['groups'][0]['parallel'])
            self.assertIn('artifact_id', json.loads(exchange['messages'][1]['content']))
            self.assertFalse(json.loads(exchange['messages'][-1]['content'])['ok'])
            self.assertEqual(exchange['discovered_tools'], long_names)
            self.assertEqual(observed[-1], ['tool_search', *long_names])

    def test_auto_uses_threshold_and_checks_catalog_overhead(self):
        with temporary_workspace() as directory:
            cases = (
                ('small', 'tiny', 0, ['optional']),
                ('large', 'description ' * 450, 10, ['tool_search']),
                ('higher_threshold', 'description ' * 450, 30, ['optional']),
            )
            for name, description, threshold, expected in cases:
                with self.subTest(case=name):
                    session = Session(Path(directory), name)
                    agent = Agent(
                        lambda *_: Reply('done'),
                        Registry([tool('optional', description)]),
                        session,
                        tool_search='auto',
                        tool_search_threshold=threshold,
                    )
                    agent.run('Task.')
                    request = next(event for event in session.events if event['kind'] == 'request')
                    self.assertEqual(request['tool_names'], expected)
                    self.assertEqual(
                        request['context']['tool_search']['effective_mode'],
                        'on' if expected == ['tool_search'] else 'off',
                    )

    def test_order_is_stable_and_mcp_always_load_survives_harness_registration(self):
        with temporary_workspace() as directory:
            with Harness(
                Path(directory),
                lambda *_: Reply('done'),
                mcp_tools=[
                    tool('mcp__z__pin', permission='mcp', deferred=False),
                    tool('mcp__a__pin', permission='mcp', deferred=False),
                    tool('mcp__a__search', permission='mcp'),
                ],
                tool_search='on',
            ) as harness:
                agent = harness.agent('ordered')
                agent.run('Task.')
            request = next(event for event in agent.session.events if event['kind'] == 'request')
            tools = request['tool_names']
            self.assertEqual(tools[-2:], ['mcp__a__pin', 'mcp__z__pin'])
            self.assertEqual(tools[:-2], sorted(tools[:-2]))
            self.assertNotIn('mcp__a__search', tools)

    def test_disconnect_between_declaration_and_call_removes_prior_discovery(self):
        with temporary_workspace() as directory:
            live = True
            name = 'mcp__wiki__lookup'
            observed = []
            registry = Registry(
                [tool(name, permission='mcp', health_check=lambda: live)],
                allowed=('read', 'mcp'),
            )

            def model(messages, schemas):
                nonlocal live
                observed.append(names(schemas))
                if len(observed) == 1:
                    return Reply(calls=(search_call(name),))
                if len(observed) == 2:
                    live = False
                    return Reply(calls=(ToolCall('unavailable', name, '{}'),))
                error = json.loads(messages[-1]['content'])
                self.assertEqual(error['error_code'], 'tool_unavailable')
                return Reply('done')

            agent = Agent(model, registry, Session(Path(directory), 'disconnected'), tool_search=True)
            agent.run('Find a tool.')
            self.assertEqual(observed, [['tool_search'], ['tool_search', name], ['tool_search']])
            self.assertEqual(agent.search.search(name)['matches'], [])

    def test_request_rechecks_tool_availability_after_context_preparation(self):
        with temporary_workspace() as directory:
            live = True
            prepare = ContextWindow.prepare
            seen = []

            def becomes_unavailable(window, *args, **kwargs):
                nonlocal live
                messages = prepare(window, *args, **kwargs)
                live = False
                return messages

            registry = Registry(
                [tool('external', permission='mcp', health_check=lambda: live)],
                allowed=('mcp',),
            )
            agent = Agent(
                lambda _, schemas: seen.append(names(schemas)) or Reply('done'),
                registry,
                Session(Path(directory), 'rebuild'),
            )
            with patch.object(ContextWindow, 'prepare', becomes_unavailable):
                agent.run('Task.')
            self.assertEqual(seen, [[]])
            request = next(event for event in agent.session.events if event['kind'] == 'request')
            self.assertEqual(request['context']['build_retries'], 1)

    def test_pool_version_rebuilds_when_same_name_schema_changes(self):
        with temporary_workspace() as directory:
            registry = Registry([tool('reader', 'Old declaration.', deferred=False)])
            before = registry.snapshot().version
            session = Session(Path(directory), 'same-name')
            for _ in range(7):
                session.record(
                    'answer', messages=[{'role': 'assistant', 'content': 'old detail ' * 50}]
                )
            sent = []

            def model(messages, schemas):
                if not schemas:
                    registry.replace(tool('reader', 'Updated declaration.', deferred=False))
                    return Reply('Previous work was investigated.')
                sent.append(schemas[0]['function']['description'])
                return Reply('done')

            Agent(model, registry, session, context=ContextWindow(2100)).run('Task.')
            self.assertEqual(sent, ['Updated declaration.'])
            self.assertTrue(any(event['kind'] == 'compact' for event in session.events))
            request = next(
                event for event in session.events
                if event['kind'] == 'request' and event['purpose'] == 'agent'
            )
            self.assertGreater(request['context']['tool_pool_version'], before)
            self.assertEqual(request['context']['build_retries'], 1)

    def test_pool_version_detects_schema_content_changes_on_same_tool_object(self):
        registry = Registry([tool('reader', deferred=False)])
        original = registry.snapshot()
        declaration = original.tools[0].declaration()
        registry.tools['reader'].schema['properties']['path'] = {'type': 'string'}
        updated = registry.snapshot()
        self.assertIs(updated.tools[0], original.tools[0])
        self.assertGreater(updated.version, original.version)
        self.assertEqual(registry.snapshot().version, updated.version)
        self.assertEqual(declaration['function']['parameters']['properties'], {})

    def test_budget_keeps_history_and_allows_searching_evicted_tools_again(self):
        with temporary_workspace() as directory:
            state = Path(directory)
            candidates = [
                tool('index_api', 'Index public API documentation.'),
                tool('inspect_sql', 'Inspect database SQL statements.'),
                tool('rank_pages', 'Rank search pages.'),
            ]
            budget = max(len(dumps(candidate.declaration())) + 1 for candidate in candidates)
            session = Session(state, 'budget')
            previous = session.record(
                'exchange',
                discovered_tools=['index_api', 'inspect_sql', 'rank_pages'],
                tools=[{'tool': 'inspect_sql', 'ok': True}],
            )
            session.record(
                'compact', through_id=previous, summary='Earlier work.', method='sync'
            )
            resumed = Session(state, 'budget')
            visible = []

            def model(messages, schemas):
                visible.append(names(schemas))
                if len(visible) == 1:
                    self.assertIn('inspect_sql', messages[0]['content'])
                    return Reply(
                        calls=(
                            search_call('select:inspect_sql'),
                            ToolCall('too-early', 'inspect_sql', '{}'),
                        )
                    )
                if len(visible) == 2:
                    error = json.loads(messages[-1]['content'])
                    self.assertEqual(error['error_code'], 'not_declared')
                    return Reply(calls=(ToolCall('next-round', 'inspect_sql', '{}'),))
                self.assertTrue(json.loads(messages[-1]['content'])['ok'])
                return Reply('done')

            Agent(
                model, Registry(candidates), resumed, tool_search='on',
                context=ContextWindow(deferred_schema_chars=budget),
            ).run('Look up public API documentation.')
            self.assertEqual(visible, [
                ['tool_search', 'index_api'],
                ['tool_search', 'inspect_sql'],
                ['tool_search', 'inspect_sql'],
            ])
            reload = Session(state, 'budget')
            self.assertEqual(
                reload.events[0]['discovered_tools'],
                ['index_api', 'inspect_sql', 'rank_pages'],
            )
            request = next(event for event in reload.events if event['kind'] == 'request')
            stats = request['context']['tool_search']
            self.assertEqual(stats['history_discovered'], 3)
            self.assertEqual(stats['declared_discovered'], 1)
            self.assertLessEqual(stats['declared_deferred_chars'], budget)

    def test_recent_success_breaks_relevance_ties_and_large_schemas_are_skipped(self):
        with temporary_workspace() as directory:
            session = Session(Path(directory), 'recency')
            candidates = [tool('alpha'), tool('bravo'), tool('huge', 'padding ' * 120)]
            budget = len(dumps(candidates[1].declaration())) + 1
            session.record(
                'exchange',
                discovered_tools=['alpha', 'bravo', 'huge'],
                tools=[{'tool': 'bravo', 'ok': True}],
            )
            session.record(
                'exchange', discovered_tools=['huge'], tools=[{'tool': 'alpha', 'ok': False}],
            )
            presented = []
            Agent(
                lambda _, schemas: presented.append(names(schemas)) or Reply('done'),
                Registry(candidates),
                session,
                tool_search='on',
                context=ContextWindow(deferred_schema_chars=budget),
            ).run('Continue.')
            self.assertEqual(presented, [['tool_search', 'bravo']])

    def test_permission_is_rechecked_at_execution_even_when_declared(self):
        with temporary_workspace() as directory:
            state = Path(directory)
            calls = []
            registry = Registry(
                [
                    tool(
                        'optional',
                        permission='write',
                        deferred=False,
                        handler=lambda: calls.append('called'),
                    )
                ],
                allowed=('read', 'write'),
            )

            def model(messages, schemas):
                if messages[-1]['role'] == 'user':
                    self.assertIn('optional', names(schemas))
                    registry.allowed = frozenset(('read',))
                    return Reply(calls=(ToolCall('deny', 'optional', '{}'),))
                self.assertIn(
                    'permission denied', json.loads(messages[-1]['content'])['error']
                )
                return Reply('done')

            Agent(model, registry, Session(state, 'revoked'), tool_search=True).run(
                'Try optional.'
            )
            self.assertEqual(calls, [])

    def test_large_name_directory_is_bounded_but_unlisted_tools_are_searchable(self):
        with temporary_workspace() as directory:
            tools = [tool('mcp__docs__' + 'x' * 85 + f'{i:03d}') for i in range(60)]
            target = tools[-1].name
            observed = []

            def model(messages, schemas):
                observed.append(messages[0]['content'])
                if len(observed) == 1:
                    self.assertNotIn(target, observed[0])
                    self.assertIn('more; use keyword search', observed[0])
                    self.assertLessEqual(len(observed[0]), CATALOG_CHARS)
                    return Reply(calls=(search_call('select:' + target),))
                self.assertIn(target, names(schemas))
                return Reply('done')

            Agent(
                model,
                Registry(tools),
                Session(Path(directory), 'large-catalog'),
                system='',
                tool_search=True,
            ).run('Find a reference.')
