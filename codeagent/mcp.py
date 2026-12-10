import json
import os
import re
import subprocess
from concurrent.futures import Future
from functools import partial
from pathlib import Path
from threading import Lock, Thread
from typing import Self

from .store import dumps
from .tools import Tool, ToolError, child_env


PROTOCOL = '2025-11-25'
MAX_FRAME = 512_000


class StdioMCP:
    """连接显式配置且受信任的 stdio MCP 工具服务。"""

    def __init__(
        self,
        name: str,
        argv: list[str],
        cwd: Path,
        *,
        timeout: float = 8.0,
        parallel_reads: bool = True,
        always_load: bool = False,
    ) -> None:
        if not re.fullmatch(r'[a-zA-Z0-9_-]{1,32}', name):
            raise ValueError(
                'MCP server name must be 1–32 ASCII letters, digits, underscores or dashes'
            )
        self.name, self.argv, self.cwd, self.timeout = name, argv, cwd, timeout
        self.parallel_reads, self.always_load = parallel_reads, always_load
        self._state_lock, self._write_lock, self._close_lock = Lock(), Lock(), Lock()
        self._pending: dict[int, Future[dict]] = {}
        self._failure: str | None = None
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
            capabilities = reply.get('capabilities')
            if reply.get('protocolVersion') not in {
                PROTOCOL,
                '2025-06-18',
            } or not isinstance(capabilities, dict) or 'tools' not in capabilities:
                raise ToolError(
                    'unsupported MCP protocol version or server has no tools capability',
                    code='mcp_protocol_error',
                )
            self._send({'method': 'notifications/initialized'})
        except BaseException:
            self.close()
            raise
        return self

    def __exit__(self, *exception: object) -> None:
        self.close()

    def is_available(self) -> bool:
        with self._state_lock:
            process = self._process
            return (
                self._failure is None and process is not None and process.poll() is None
            )

    def _disconnect(self, reason: str) -> None:
        with self._state_lock:
            if self._failure is not None:
                return
            self._failure = reason
            pending, self._pending = self._pending, {}
        for future in pending.values():
            future.set_exception(ToolError(reason, code='mcp_disconnected'))

    def _receive(self) -> None:
        stdout = self._process.stdout
        try:
            while frame := stdout.readline(MAX_FRAME + 1):
                if not frame.endswith(b'\n') or len(frame) > MAX_FRAME:
                    raise ValueError('incomplete or oversized MCP frame')
                packet = json.loads(frame)
                if not isinstance(packet, dict) or packet.get('jsonrpc') != '2.0':
                    raise ValueError('invalid JSON-RPC frame')
                if 'method' in packet:
                    self._handle_server_message(packet)
                    continue
                response_id = packet.get('id')
                if type(response_id) is not int:
                    continue
                # 一个读线程按请求 ID 分发，返回顺序可以与发送顺序不同。
                with self._state_lock:
                    future = self._pending.pop(response_id, None)
                if future is not None:
                    future.set_result(packet)
        except (OSError, ValueError, RecursionError):
            self._disconnect('MCP connection failed or sent an invalid frame')
        finally:
            self._disconnect('MCP server disconnected; pending execution status is unknown')

    def _send(self, packet: dict) -> None:
        frame = (dumps({'jsonrpc': '2.0', **packet}) + '\n').encode('utf-8')
        with self._write_lock:
            process = self._process
            if not self.is_available():
                raise ToolError('MCP server is disconnected', code='mcp_disconnected')
            try:
                process.stdin.write(frame)
                process.stdin.flush()
            except (OSError, ValueError) as exc:
                reason = 'MCP connection dropped; execution status may be unknown'
                self._disconnect(reason)
                raise ToolError(reason, code='mcp_disconnected') from exc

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
        future: Future[dict] = Future()
        with self._state_lock:
            if self._failure is not None:
                raise ToolError(self._failure, code='mcp_disconnected')
            self._next_id += 1
            request_id = self._next_id
            self._pending[request_id] = future
        try:
            self._send({'id': request_id, 'method': method, 'params': params or {}})
            packet = future.result(timeout=self.timeout)
        except TimeoutError as exc:
            self.close()
            raise ToolError(
                f'MCP {method} timed out; execution status is unknown, not retried',
                code='mcp_timeout',
            ) from exc
        finally:
            with self._state_lock:
                self._pending.pop(request_id, None)
        if 'error' in packet:
            raise ToolError(
                f'MCP protocol error: {str(packet["error"])[:500]}',
                code='mcp_protocol_error',
            )
        if not isinstance(packet.get('result'), dict):
            raise ToolError('MCP result should be an object', code='mcp_protocol_error')
        return packet['result']

    def tools(self) -> list[Tool]:
        tools = []
        cursor = None
        for _ in range(8):
            page = self.request('tools/list', {'cursor': cursor} if cursor else None)
            entries = page.get('tools')
            if not isinstance(entries, list):
                raise ToolError('invalid MCP tools/list result', code='mcp_protocol_error')
            for spec in entries:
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
                annotations = spec.get('annotations')
                safe_to_parallelize = (
                    self.parallel_reads
                    and isinstance(annotations, dict)
                    and annotations.get('readOnlyHint') is True
                )
                tools.append(
                    Tool(
                        registry_name,
                        str(spec.get('description', server_tool_name))[:800],
                        # 固定嵌套字段的序列化顺序，同一 Schema 不因服务端字段顺序变化。
                        json.loads(json.dumps(spec['inputSchema'], sort_keys=True)),
                        partial(self.call, server_tool_name),
                        permission='mcp',
                        concurrency_safe=safe_to_parallelize,
                        deferred=not self.always_load,
                        health_check=self.is_available,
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
        content = reply.get('content', [])
        if not isinstance(content, list):
            raise ToolError('invalid MCP tool content', code='mcp_protocol_error')
        text_items = []
        for item in content:
            if not isinstance(item, dict):
                raise ToolError('invalid MCP content item', code='mcp_protocol_error')
            if item.get('type') == 'text':
                if not isinstance(item.get('text'), str):
                    raise ToolError('invalid MCP text content', code='mcp_protocol_error')
                text_items.append(item['text'])
        if reply.get('isError'):
            raise ToolError(
                'MCP tool reported failure: ' + '\n'.join(text_items)[:800],
                code='mcp_tool_error',
            )
        return {'text': text_items, 'structured': reply.get('structuredContent')}

    def close(self) -> None:
        self._disconnect('MCP server closed; pending execution status is unknown')
        with self._close_lock:
            process = self._process
            if process is None:
                return
            if self._write_lock.acquire(timeout=0.2):
                try:
                    process.stdin.close()
                except OSError:
                    pass
                finally:
                    self._write_lock.release()
            else:
                # 服务器不读 stdin 时，终止进程可释放卡在写入的线程。
                process.terminate()
            try:
                process.wait(0.5)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait()
            if self._reader:
                self._reader.join(0.5)
            process.stdin.close()
            process.stdout.close()
            self._process = None
