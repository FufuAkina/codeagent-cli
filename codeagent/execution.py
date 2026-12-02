"""按模型给出的顺序校验并执行一批工具调用。"""

from dataclasses import dataclass

from .protocol import AgentError, ToolCall
from .store import dumps
from .tools import Registry


@dataclass
class BatchResult:
    messages: list[dict]
    attempts: list[dict]


class ToolExecutor:
    def __init__(self, registry: Registry) -> None:
        self.registry = registry

    def execute(self, calls: tuple[ToolCall, ...]) -> BatchResult:
        self._validate_batch(calls)
        messages = []
        attempts = []
        for call in calls:
            outcome = self.registry.execute(call.name, call.arguments)
            messages.append(
                {
                    'role': 'tool',
                    'tool_call_id': call.id,
                    'content': dumps(outcome.payload),
                }
            )
            attempts.append(
                {
                    'call_id': call.id,
                    'tool': call.name,
                    'ok': outcome.payload['ok'],
                    'elapsed_ms': outcome.elapsed_ms,
                }
            )
        return BatchResult(messages, attempts)

    @staticmethod
    def _validate_batch(calls: tuple[ToolCall, ...]) -> None:
        call_ids = [call.id for call in calls]
        if (
            not call_ids
            or len(call_ids) > 16
            or len(set(call_ids)) != len(call_ids)
            or not all(call_ids)
        ):
            raise AgentError(
                'invalid or oversized tool-call batch; no tools were executed'
            )
