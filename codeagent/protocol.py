"""主循环、模型适配器和工具执行器共享的消息契约。

内部消息采用 Chat Completions 结构，其他供应商协议在适配边界转换。
"""

from dataclasses import dataclass, field
from typing import Protocol

from .store import dumps


class AgentError(RuntimeError):
    pass


def request_chars(messages: list[dict], tools: list[dict]) -> int:
    """用序列化字符数估计请求体积，供预算检查与 Trace 使用。"""
    return len(dumps({'messages': messages, 'tools': tools}))


@dataclass(frozen=True)
class ModelRequest:
    messages: list[dict]
    tools: list[dict]
    context_stats: dict = field(default_factory=dict)
    memory_stats: dict = field(default_factory=dict)

    def trace_metadata(self) -> dict:
        # Trace 只保存请求的结构和大小，避免重复写入正文。
        metadata: dict = {
            'message_count': len(self.messages),
            'tool_names': [schema['function']['name'] for schema in self.tools],
            'schema_chars': len(dumps(self.tools)),
            'input_chars': request_chars(self.messages, self.tools),
        }
        if self.context_stats:
            metadata['context'] = self.context_stats
        if self.memory_stats:
            metadata['memory'] = self.memory_stats
        return metadata


@dataclass(frozen=True)
class ToolCall:
    id: str
    name: str
    arguments: str

    def to_message(self) -> dict:
        return {
            'id': self.id,
            'type': 'function',
            'function': {'name': self.name, 'arguments': self.arguments},
        }


@dataclass(frozen=True)
class Reply:
    text: str = ''
    calls: tuple[ToolCall, ...] = ()
    usage: dict[str, int] = field(default_factory=dict)

    def assistant_message(self) -> dict:
        message: dict = {'role': 'assistant', 'content': self.text}
        if self.calls:
            message['content'] = self.text or None
            message['tool_calls'] = [call.to_message() for call in self.calls]
        return message


class Model(Protocol):
    def __call__(
        self,
        messages: list[dict],
        tools: list[dict],
    ) -> Reply:
        ...
