import json
import os
from collections.abc import Callable, Collection, Iterable, Iterator
from copy import deepcopy
from dataclasses import dataclass
from itertools import islice
from pathlib import Path, PureWindowsPath
from threading import Lock
from time import perf_counter

from .store import dumps, replace_text


class ToolError(ValueError):
    """可返回给模型、由模型尝试恢复的预期工具错误。"""

    def __init__(self, message: str, *, code: str = 'tool_error') -> None:
        super().__init__(message)
        self.code = code


def command_argv(value: object) -> list[str]:
    if (
        not isinstance(value, list)
        or not value
        or any(not isinstance(part, str) or not part for part in value)
    ):
        raise ValueError('expected a JSON array of executable and argument strings')
    if Path(value[0]).suffix.lower() in {'.bat', '.cmd'}:
        raise ValueError('select a native executable or Python, not a shell script')
    return value


def object_schema(properties: dict | None = None, required: Iterable[str] = ()) -> dict:
    return {
        'type': 'object',
        'properties': properties or {},
        'required': list(required),
        'additionalProperties': False,
    }


TEXT = {'type': 'string'}
INTEGER = {'type': 'integer'}

_SCHEMA_TYPE_CHECKS: dict[str, Callable[[object], bool]] = {
    'object': lambda value: isinstance(value, dict),
    'array': lambda value: isinstance(value, list),
    'string': lambda value: isinstance(value, str),
    # Python 的 bool 是 int 的子类，Schema 将它们视为不同类型。
    'integer': lambda value: type(value) is int,
    'number': lambda value: type(value) in (int, float),
    'boolean': lambda value: type(value) is bool,
    'null': lambda value: value is None,
}


def child_env() -> dict[str, str]:
    # 外部进程不应继承模型 API 凭据。
    allowed_keys = {
        'PATH',
        'SYSTEMROOT',
        'WINDIR',
        'SYSTEMDRIVE',
        'TEMP',
        'TMP',
        'TMPDIR',
        'USERPROFILE',
        'HOME',
        'LANG',
        'LC_ALL',
        'PATHEXT',
        'COMSPEC',
    }
    return {
        key: value for key, value in os.environ.items() if key.upper() in allowed_keys
    }


def validate(schema: dict, value: object, path: str = 'arguments') -> None:
    """校验本项目使用的 Schema 子集，MCP 服务自行校验完整参数规范。"""
    expected_type = schema.get('type')
    type_check = (
        _SCHEMA_TYPE_CHECKS.get(expected_type)
        if isinstance(expected_type, str)
        else None
    )
    if type_check is not None and not type_check(value):
        raise ToolError(f'{path} must be {expected_type}')
    if 'enum' in schema and value not in schema['enum']:
        raise ToolError(f'{path} is not an allowed value')
    if isinstance(value, dict):
        properties = schema.get('properties', {})
        missing = set(schema.get('required', ())) - value.keys()
        if missing:
            raise ToolError(f'{path} is missing: {", ".join(sorted(missing))}')
        if schema.get('additionalProperties') is False:
            unknown_keys = value.keys() - properties.keys()
            if unknown_keys:
                raise ToolError(
                    f'{path} contains unknown keys: {", ".join(sorted(unknown_keys))}'
                )
        for key in value.keys() & properties.keys():
            validate(properties[key], value[key], f'{path}.{key}')
    if isinstance(value, list):
        item_schema = schema.get('items')
        if isinstance(item_schema, dict):
            for index, item in enumerate(value):
                validate(item_schema, item, f'{path}[{index}]')


@dataclass(frozen=True)
class Tool:
    """工具声明、执行函数和供宿主调度使用的元数据。"""

    name: str
    description: str
    schema: dict
    handler: Callable[..., object]
    permission: str = 'read'
    concurrency_safe: bool | Callable[[dict], bool] = False
    deferred: bool = False
    search_hint: str = ''
    health_check: Callable[[], bool] | None = None

    def is_available(self) -> bool:
        return self.health_check is None or self.health_check()

    def is_concurrency_safe(self, arguments: dict) -> bool:
        policy = self.concurrency_safe
        if callable(policy):
            return bool(policy(arguments))
        return bool(policy)

    def declaration(self) -> dict:
        return {
            'type': 'function',
            'function': {
                'name': self.name,
                'description': self.description,
                'parameters': deepcopy(self.schema),
            },
        }


@dataclass(frozen=True)
class Outcome:
    payload: dict
    elapsed_ms: float


@dataclass(frozen=True)
class ToolPoolSnapshot:
    version: int
    tools: tuple[Tool, ...]


class Registry:
    def __init__(
        self,
        tools: Iterable[Tool],
        *,
        allowed: Iterable[str] = ('read',),
        before: Iterable[Callable[[Tool, dict], dict | None]] = (),
        after: Iterable[Callable[[str, bool], object]] = (),
    ) -> None:
        self.tools: dict[str, Tool] = {}
        self._pool_lock = Lock()
        self._pool_version = 0
        self._pool_signature: tuple[frozenset[str], tuple[tuple[int, str], ...]] | None = None
        for tool in tools:
            self.add(tool)
        self.allowed = frozenset(allowed)
        self.before, self.after = tuple(before), tuple(after)

    def add(self, tool: Tool) -> None:
        with self._pool_lock:
            if tool.name in self.tools:
                raise ValueError(f'duplicate tool name: {tool.name}')
            self.tools[tool.name] = tool

    def replace(self, tool: Tool) -> None:
        with self._pool_lock:
            if tool.name not in self.tools:
                raise ValueError(f'unknown tool: {tool.name}')
            self.tools[tool.name] = tool

    def _available(self, allowed: Collection[str]) -> list[Tool]:
        return sorted(
            (
                tool
                for tool in self.tools.values()
                if tool.permission in allowed and tool.is_available()
            ),
            key=lambda tool: (tool.permission == 'mcp', tool.name),
        )

    def available(self) -> list[Tool]:
        with self._pool_lock:
            return self._available(self.allowed)

    def snapshot(self) -> ToolPoolSnapshot:
        with self._pool_lock:
            allowed = frozenset(self.allowed)
            available = tuple(self._available(allowed))
            # 身份覆盖 handler 更新，序列化内容也捕获同名 Schema 的原地修改。
            signature = (
                allowed,
                tuple((id(tool), dumps(tool.schema)) for tool in available),
            )
            if signature != self._pool_signature:
                self._pool_version += 1
                self._pool_signature = signature
            return ToolPoolSnapshot(self._pool_version, available)

    def schemas(self) -> list[dict]:
        # 声明阶段过滤工具，执行时仍需检查权限。
        return [tool.declaration() for tool in self.available()]

    @staticmethod
    def _parse_arguments(tool: Tool, raw_arguments: str) -> dict:
        if len(raw_arguments) > 64_000:
            raise ToolError(
                'tool arguments exceed the size limit', code='invalid_arguments'
            )
        try:
            arguments = json.loads(raw_arguments)
        except (ValueError, RecursionError) as exc:
            raise ToolError('invalid tool arguments JSON', code='invalid_arguments') from exc
        Registry._validate_arguments(tool, arguments)
        return arguments

    @staticmethod
    def _validate_arguments(tool: Tool, arguments: object) -> None:
        if not isinstance(arguments, dict):
            raise ToolError('tool arguments must be an object', code='invalid_arguments')
        try:
            validate(tool.schema, arguments)
        except (ToolError, RecursionError) as exc:
            raise ToolError(str(exc), code='invalid_arguments') from exc

    def is_concurrency_safe(self, name: str, raw_arguments: str) -> bool:
        # 钩子可能修改参数或共享状态，启用时退回串行调度。
        if self.before or self.after:
            return False
        try:
            tool = self.tools[name]
            if (
                tool.permission not in {'read', 'mcp'}
                or tool.permission not in self.allowed
                or not tool.is_available()
            ):
                return False
            return tool.is_concurrency_safe(self._parse_arguments(tool, raw_arguments))
        except Exception:
            # 预判失败的调用独占调度，执行阶段仍负责生成配对的错误结果。
            return False

    def execute(
        self,
        name: str,
        raw_arguments: str,
        *,
        visible_names: Collection[str] | None = None,
    ) -> Outcome:
        started_at = perf_counter()
        try:
            tool = self.tools.get(name)
            if tool is None:
                raise ToolError(f'unknown tool: {name}', code='unknown_tool')
            if not tool.is_available():
                raise ToolError(f'tool is unavailable: {name}', code='tool_unavailable')
            if visible_names is not None and name not in visible_names:
                raise ToolError(
                    'tool was not declared in this request; use tool_search if available '
                    'and wait for the next request',
                    code='not_declared',
                )
            arguments = self._parse_arguments(tool, raw_arguments)
            for hook in self.before:
                rewritten_arguments = hook(tool, arguments)
                if rewritten_arguments is not None:
                    arguments = rewritten_arguments
            # 前置钩子可以改写参数，执行前要验证最终值。
            self._validate_arguments(tool, arguments)
            # 可见名单只反映本轮声明，实际调用仍要核对当前权限。
            if tool.permission not in self.allowed:
                raise ToolError(
                    f'permission denied: {tool.permission}', code='permission_denied'
                )
            if not tool.is_available():
                raise ToolError(f'tool is unavailable: {name}', code='tool_unavailable')
            payload = {'ok': True, 'output': tool.handler(**arguments)}
            try:
                dumps(payload)
            except (ValueError, TypeError, RecursionError) as exc:
                raise ToolError(
                    'tool result cannot be serialized as JSON', code='invalid_result'
                ) from exc
        except ToolError as exc:
            payload = {'ok': False, 'error': str(exc)[:1000], 'error_code': exc.code}
        except (ValueError, OSError, TypeError, RecursionError) as exc:
            payload = {'ok': False, 'error': str(exc)[:1000], 'error_code': 'tool_error'}
        hook_warnings = []
        for hook in self.after:
            try:
                hook(name, payload['ok'])
            except Exception as exc:
                # 工具可能已产生副作用，观察钩子的错误不能触发重试。
                hook_warnings.append(f'{type(exc).__name__}: {str(exc)[:200]}')
        if hook_warnings:
            payload['hook_warnings'] = hook_warnings
        return Outcome(payload, round(1000 * (perf_counter() - started_at), 1))


MAX_FILE_BYTES = 256_000


class Workspace:
    """限定工作区的文本文件操作，不等同于操作系统级沙盒。"""

    def __init__(self, root: Path) -> None:
        self.root = root.resolve(strict=True)
        if not self.root.is_dir():
            raise ToolError('workspace must be a directory')

    @staticmethod
    def _visible(name: str) -> bool:
        lower = name.lower()
        return (
            not lower.startswith('.')
            and lower not in {'node_modules', '__pycache__', 'venv'}
            and lower not in {'credentials.json', 'secrets.json'}
            and not lower.endswith(('.pem', '.key', '.p12', '.pfx'))
        )

    def path(self, relative: str) -> Path:
        parts = relative.replace('\\', '/').split('/')
        if (
            PureWindowsPath(relative).drive
            or ':' in relative
            or '\0' in relative
            or any(not part or not self._visible(part) for part in parts)
        ):
            raise ToolError('use a visible, workspace-relative path')
        resolved = self.root.joinpath(*parts).resolve()
        if not resolved.is_relative_to(self.root):
            raise ToolError('path escapes the workspace')
        if any(
            not self._visible(part) for part in resolved.relative_to(self.root).parts
        ):
            raise ToolError('resolved path is not accessible')
        return resolved

    @staticmethod
    def _read(path: Path) -> str:
        if not path.is_file():
            raise ToolError('expected an existing text file')
        with path.open('rb') as file:
            raw_bytes = file.read(MAX_FILE_BYTES + 1)
        if len(raw_bytes) > MAX_FILE_BYTES or b'\0' in raw_bytes:
            raise ToolError('file is too large or is not text')
        return raw_bytes.decode('utf-8')

    def read_file(
        self, path: str, start: int = 1, lines: int = 100
    ) -> dict[str, str | int | None]:
        if start < 1 or not 1 <= lines <= 200:
            raise ToolError('start must be positive; lines must be 1–200')
        file_lines = self._read(self.path(path)).splitlines(keepends=True)
        start_index = start - 1
        end_index = start_index + lines
        return {
            'path': path,
            'text': ''.join(file_lines[start_index:end_index]),
            'next_start': end_index + 1 if end_index < len(file_lines) else None,
        }

    def _files(self) -> Iterator[str]:
        for directory, directory_names, file_names in os.walk(
            self.root, followlinks=False
        ):
            parent = Path(directory)
            # 原地裁掉子目录，os.walk 才会跳过它们。
            directory_names[:] = sorted(
                name
                for name in directory_names
                if self._visible(name) and (parent / name).resolve() == parent / name
            )
            for name in sorted(file_names):
                if self._visible(name):
                    yield (parent / name).relative_to(self.root).as_posix()

    def list_files(self, limit: int = 80) -> dict[str, list[str] | bool]:
        if not 1 <= limit <= 300:
            raise ToolError('limit must be 1–300')
        paths = list(islice(self._files(), limit + 1))
        return {'paths': paths[:limit], 'truncated': len(paths) > limit}

    def search_text(self, query: str, limit: int = 20) -> dict:
        if not query.strip() or not 1 <= limit <= 50:
            raise ToolError('non-empty query and limit 1–50 required')
        folded_query = query.casefold()
        matches = []
        for file_index, relative_path in enumerate(self._files()):
            if file_index == 400:
                return {'matches': matches, 'truncated': True}
            try:
                text = self._read(self.path(relative_path))
            except (OSError, ValueError):
                continue
            for line_number, line in enumerate(text.splitlines(), 1):
                if folded_query not in line.casefold():
                    continue
                matches.append(
                    {'path': relative_path, 'line': line_number, 'text': line[:300]}
                )
                if len(matches) >= limit:
                    return {'matches': matches, 'truncated': True}
        return {'matches': matches, 'truncated': False}

    def edit_file(self, path: str, old: str, new: str) -> dict[str, str | bool]:
        target = self.path(path)
        text = self._read(target)
        index = text.find(old)
        if not old or index < 0 or text.find(old, index + 1) >= 0:
            raise ToolError('old text must occur exactly once')
        mode = target.stat().st_mode
        updated = text[:index] + new + text[index + len(old) :]
        if len(updated.encode('utf-8')) > MAX_FILE_BYTES:
            raise ToolError('updated file exceeds the text size limit')
        replace_text(target, updated, mode=mode)
        return {'path': path, 'edited': True}

    def create_file(self, path: str, content: str) -> dict[str, str | bool]:
        target = self.path(path)
        # 独占创建文件，不覆盖已有文件。
        with target.open('x', encoding='utf-8', newline='') as file:
            file.write(content)
        return {'path': path, 'created': True}


def workspace_tools(workspace: Workspace) -> list[Tool]:
    return [
        Tool(
            'list_files',
            'List visible files in the workspace.',
            object_schema({'limit': INTEGER}),
            workspace.list_files,
            concurrency_safe=True,
        ),
        Tool(
            'read_file',
            'Read a page of a UTF-8 file. start is a 1-based line number.',
            object_schema(
                {'path': TEXT, 'start': INTEGER, 'lines': INTEGER}, ('path',)
            ),
            workspace.read_file,
            concurrency_safe=True,
        ),
        Tool(
            'search_text',
            'Find literal text in workspace files.',
            object_schema({'query': TEXT, 'limit': INTEGER}, ('query',)),
            workspace.search_text,
            concurrency_safe=True,
        ),
        Tool(
            'edit_file',
            'Replace exactly one occurrence of old text in a workspace file.',
            object_schema(
                {'path': TEXT, 'old': TEXT, 'new': TEXT}, ('path', 'old', 'new')
            ),
            workspace.edit_file,
            permission='write',
        ),
        Tool(
            'create_file',
            'Create a new UTF-8 file inside an existing directory. Never overwrites.',
            object_schema({'path': TEXT, 'content': TEXT}, ('path', 'content')),
            workspace.create_file,
            permission='write',
        ),
    ]
