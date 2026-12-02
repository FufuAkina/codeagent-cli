import json
import os
import re
import subprocess
from functools import partial
from pathlib import Path
from queue import Empty, Full, Queue
from threading import Event, Lock, Thread
from time import monotonic
from typing import Self

from .store import dumps
from .tools import Tool, ToolError, child_env


PROTOCOL = '2025-11-25'
MAX_FRAME = 512_000


class StdioMCP:
    """连接显式配置且受信任的 stdio MCP 工具服务。"""

    def __init__(
        self, name: str, argv: list[str], cwd: Path, *, timeout: float = 8.0
    ) -> None:
        if not re.fullmatch(r'[a-zA-Z0-9_-]{1,32}', name):
            raise ValueError(
                'MCP server name must be 1–32 ASCII letters, digits, underscores or dashes'
            )
        self.name, self.argv, self.cwd, self.timeout = name, argv, cwd, timeout
        self._incoming: Queue[object] = Queue(maxsize=32)
        self._closed, self._lock = Event(), Lock()
        self._next_id = 0
        self._process = None
        self._reader = None

    def __enter__(self) -> Self:
        self._process = subprocess.Popen(
            self.argv,
            cwd=self.cwd,
            env=child_env(),
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            creationflags=subprocess.CREATE_NO_WINDOW if os.name == 'nt' else 0,
        )
        self._reader = Thread(
            target=self._receive, daemon=True, name=f'mcp-{self.name}'
        )
        self._reader.start()
        try:
            reply = self.request(
                'initialize',
                {
                    'protocolVersion': PROTOCOL,
                    'capabilities': {},
                    'clientInfo': {'name': 'CodeAgent', 'version': '0.1.0'},
                },
            )
            if reply.get('protocolVersion') not in {
                PROTOCOL,
                '2025-06-18',
            } or 'tools' not in reply.get('capabilities', {}):
                raise ToolError(
                    'unsupported MCP protocol version or server has no tools capability'
                )
            self._send({'method': 'notifications/initialized'})
        except BaseException:
            self.close()
            raise
        return self

    def __exit__(self, *exception: object) -> None:
        self.close()

    def _receive(self) -> None:
        while not self._closed.is_set():
            try:
                frame = self._process.stdout.readline(MAX_FRAME + 1)
                packet = (
                    json.loads(frame)
                    if frame.endswith(b'\n') and len(frame) <= MAX_FRAME
                    else None
                )
            except (OSError, ValueError):
                packet = None
            try:
                self._incoming.put(packet, timeout=0.1)
            except Full:
                break
            if packet is None:
                break

    def _send(self, packet: dict) -> None:
        if (
            self._closed.is_set()
            or not self._process
            or self._process.poll() is not None
        ):
            raise ToolError('MCP server is disconnected')
        try:
            frame = (dumps({'jsonrpc': '2.0', **packet}) + '\n').encode('utf-8')
            self._process.stdin.write(frame)
            self._process.stdin.flush()
        except OSError as exc:
            raise ToolError(
                'MCP connection dropped; execution status may be unknown'
            ) from exc

    def _handle_server_message(self, packet: dict) -> None:
        if 'id' not in packet:
            return
        # 客户端只响应 ping，不向服务端开放采样等能力。
        if packet['method'] == 'ping':
            self._send({'id': packet['id'], 'result': {}})
            return
        self._send(
            {
                'id': packet['id'],
                'error': {
                    'code': -32601,
                    'message': 'client callback not supported',
                },
            }
        )

    def request(self, method: str, params: dict | None = None) -> dict:
        with self._lock:
            self._next_id += 1
            request_id = self._next_id
            self._send({'id': request_id, 'method': method, 'params': params or {}})
            deadline = monotonic() + self.timeout
            while True:
                try:
                    remaining_seconds = deadline - monotonic()
                    if remaining_seconds <= 0:
                        raise Empty
                    packet = self._incoming.get(timeout=remaining_seconds)
                except Empty as exc:
                    self.close()
                    raise ToolError(
                        f'MCP {method} timed out; execution status is unknown, not retried'
                    ) from exc
                if not isinstance(packet, dict) or packet.get('jsonrpc') != '2.0':
                    self.close()
                    raise ToolError('MCP server disconnected or sent an invalid frame')
                if 'method' in packet:
                    self._handle_server_message(packet)
                    continue
                if packet.get('id') != request_id:
                    continue
                if 'error' in packet:
                    raise ToolError(f'MCP protocol error: {str(packet["error"])[:500]}')
                if not isinstance(packet.get('result'), dict):
                    raise ToolError('MCP result should be an object')
                return packet['result']

    def tools(self) -> list[Tool]:
        tools = []
        cursor = None
        for _ in range(8):
            page = self.request('tools/list', {'cursor': cursor} if cursor else None)
            for spec in page.get('tools', []):
                server_tool_name = spec.get('name') if isinstance(spec, dict) else None
                if (
                    not isinstance(server_tool_name, str)
                    or not server_tool_name
                    or not isinstance(spec.get('inputSchema'), dict)
                ):
                    raise ToolError('MCP tool description is not valid for this client')
                normalized_name = re.sub(r'[^a-zA-Z0-9_-]', '_', server_tool_name)
                registry_name = f'mcp__{self.name}__{normalized_name}'
                if len(registry_name) > 128 or any(
                    tool.name == registry_name for tool in tools
                ):
                    raise ToolError('normalized MCP tool name is too long or collides')
                tools.append(
                    Tool(
                        registry_name,
                        str(spec.get('description', server_tool_name))[:800],
                        spec['inputSchema'],
                        partial(self.call, server_tool_name),
                        permission='mcp',
                    )
                )
                if len(tools) > 32:
                    raise ToolError('MCP tool limit reached (32 per server)')
            cursor = page.get('nextCursor')
            if not cursor:
                return tools
        raise ToolError('MCP tools/list pagination limit reached')

    def call(self, tool_name: str, /, **arguments: object) -> dict:
        reply = self.request('tools/call', {'name': tool_name, 'arguments': arguments})
        text_items = [
            item.get('text', '')
            for item in reply.get('content', [])
            if item.get('type') == 'text'
        ]
        if reply.get('isError'):
            raise ToolError('MCP tool reported failure: ' + '\n'.join(text_items)[:800])
        return {'text': text_items, 'structured': reply.get('structuredContent')}

    def close(self) -> None:
        if self._closed.is_set():
            return
        self._closed.set()
        process = self._process
        if not process:
            return
        try:
            process.stdin.close()
        except OSError:
            pass
        try:
            process.wait(0.5)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait()
        if self._reader:
            self._reader.join(0.5)
        process.stdout.close()
