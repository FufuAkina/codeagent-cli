import sys
from pathlib import Path
import unittest

from codeagent.mcp import StdioMCP
from codeagent.tools import Registry


class McpTests(unittest.TestCase):
    def test_stdio_discovery_routes_and_returns_service_error(self):
        project = Path(__file__).resolve().parents[1]
        with StdioMCP(
            'wiki', [sys.executable, '-m', 'codeagent.example_mcp'], project
        ) as connection:
            registry = Registry(connection.tools(), allowed=('mcp',))
            self.assertEqual(list(registry.tools), ['mcp__wiki__lookup'])
            self.assertEqual(
                registry.schemas()[0]['function']['name'], 'mcp__wiki__lookup'
            )
            result = registry.execute('mcp__wiki__lookup', '{"topic":"pytest"}').payload
            self.assertTrue(result['ok'])
            self.assertIn('parser tests', result['output']['text'][0])
            missing = registry.execute(
                'mcp__wiki__lookup', '{"topic":"not-found"}'
            ).payload
            self.assertFalse(missing['ok'])
            self.assertIn('MCP tool reported failure', missing['error'])
