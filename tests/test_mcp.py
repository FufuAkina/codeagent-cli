import json
import sys
from pathlib import Path
import unittest

from codeagent.execution import ToolExecutor
from codeagent.mcp import StdioMCP
from codeagent.protocol import ToolCall
from codeagent.tools import Registry


SERVER = """
import json
import sys


def send(call, **fields):
    print(json.dumps({'jsonrpc': '2.0', 'id': call['id'], **fields}), flush=True)


pending = []
for line in sys.stdin:
    call = json.loads(line)
    if 'id' not in call:
        continue
    method = call['method']
    if method == 'initialize':
        send(call, result={'protocolVersion': '2025-11-25', 'capabilities': {'tools': {}}})
    elif method == 'tools/list':
        send(call, result={'tools': [
            {'name': 'read', 'inputSchema': {'type': 'object'},
             'annotations': {'readOnlyHint': True}},
            {'name': 'write', 'inputSchema': {'type': 'object'}},
        ]})
    elif method == 'tools/call':
        arguments = call['params']['arguments']
        value = arguments.get('value')
        if value == 'disconnect':
            break
        if value == 'timeout':
            continue
        if value == 'rpc-error':
            send(call, error={'code': -32602, 'message': 'invalid params'})
            continue
        if call['params']['name'] == 'write':
            send(call, result={'content': [{'type': 'text', 'text': 'written'}]})
            continue
        pending.append((call, value))
        if len(pending) == 2:
            if any(item == 'disconnect-with-peer' for _, item in pending):
                break
            for request, item in reversed(pending):
                send(request, result={'content': [{'type': 'text', 'text': item}]})
            pending.clear()
"""


class McpTests(unittest.TestCase):
    def test_stdio_discovery_routes_and_returns_service_error(self):
        project = Path(__file__).resolve().parents[1]
        with StdioMCP(
            'wiki', [sys.executable, '-m', 'codeagent.example_mcp'], project
        ) as connection:
            registry = Registry(connection.tools(), allowed=('mcp',))
            self.assertEqual(list(registry.tools), ['mcp__wiki__lookup'])
            self.assertTrue(
                registry.is_concurrency_safe('mcp__wiki__lookup', '{"topic":"pytest"}')
            )
            result = registry.execute('mcp__wiki__lookup', '{"topic":"pytest"}').payload
            self.assertTrue(result['ok'])
            self.assertIn('parser tests', result['output']['text'][0])
            missing = registry.execute(
                'mcp__wiki__lookup', '{"topic":"not-found"}'
            ).payload
            self.assertFalse(missing['ok'])
            self.assertIn('MCP tool reported failure', missing['error'])
            self.assertEqual(missing['error_code'], 'mcp_tool_error')
            self.assertTrue(connection.is_available())

    def test_same_stdio_server_delivers_out_of_order_replies_to_their_callers(self):
        with StdioMCP('test', [sys.executable, '-c', SERVER], Path.cwd()) as server:
            registry = Registry(server.tools(), allowed=('mcp',))
            calls = (
                ToolCall('a', 'mcp__test__read', '{"value":"first"}'),
                ToolCall('b', 'mcp__test__read', '{"value":"second"}'),
                ToolCall('c', 'mcp__test__write', '{}'),
            )
            batch = ToolExecutor(registry, max_concurrency=2).execute(calls)
            self.assertEqual([message['tool_call_id'] for message in batch.messages], ['a', 'b', 'c'])
            self.assertEqual(
                [json.loads(message['content'])['output']['text'][0] for message in batch.messages],
                ['first', 'second', 'written'],
            )
            self.assertEqual(
                [(group['call_ids'], group['parallel']) for group in batch.schedule['groups']],
                [(['a', 'b'], True), (['c'], False)],
            )

    def test_server_config_can_pin_tools_and_disable_parallel_reads(self):
        with StdioMCP(
            'test',
            [sys.executable, '-c', SERVER],
            Path.cwd(),
            parallel_reads=False,
            always_load=True,
        ) as server:
            registry = Registry(server.tools(), allowed=('mcp',))
            self.assertTrue(all(not tool.deferred for tool in registry.available()))
            self.assertFalse(registry.is_concurrency_safe('mcp__test__read', '{}'))

    def test_disconnect_resolves_all_inflight_calls(self):
        with StdioMCP('test', [sys.executable, '-c', SERVER], Path.cwd()) as server:
            registry = Registry(server.tools(), allowed=('mcp',))
            calls = (
                ToolCall('a', 'mcp__test__read', '{"value":"disconnect-with-peer"}'),
                ToolCall('b', 'mcp__test__read', '{"value":"other"}'),
            )
            batch = ToolExecutor(registry, max_concurrency=2).execute(calls)
            self.assertEqual([message['tool_call_id'] for message in batch.messages], ['a', 'b'])
            self.assertEqual(
                [attempt['error_code'] for attempt in batch.attempts],
                ['mcp_disconnected', 'mcp_disconnected'],
            )
            self.assertEqual(registry.available(), [])

    def test_rpc_error_preserves_connection_but_disconnect_removes_declarations(self):
        with StdioMCP('test', [sys.executable, '-c', SERVER], Path.cwd()) as server:
            registry = Registry(server.tools(), allowed=('mcp',))
            name = 'mcp__test__read'
            protocol_error = registry.execute(name, '{"value":"rpc-error"}').payload
            self.assertEqual(protocol_error['error_code'], 'mcp_protocol_error')
            self.assertEqual(len(registry.schemas()), 2)
            disconnect = registry.execute(name, '{"value":"disconnect"}').payload
            self.assertEqual(disconnect['error_code'], 'mcp_disconnected')
            self.assertEqual(registry.schemas(), [])
            self.assertEqual(registry.execute(name, '{}').payload['error_code'], 'tool_unavailable')

    def test_timeout_retires_server_without_retry(self):
        with StdioMCP('test', [sys.executable, '-c', SERVER], Path.cwd()) as server:
            registry = Registry(server.tools(), allowed=('mcp',))
            server.timeout = 0.05
            result = registry.execute('mcp__test__read', '{"value":"timeout"}').payload
            self.assertEqual(result['error_code'], 'mcp_timeout')
            self.assertEqual(registry.available(), [])
