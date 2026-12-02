import json
import os
from dataclasses import dataclass, field
from typing import Self
from urllib.error import HTTPError, URLError
from urllib.request import HTTPRedirectHandler, Request, build_opener

from .protocol import AgentError, Reply, ToolCall
from .store import dumps

_MAX_RESPONSE_BYTES = 2_000_000


class NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None  # 禁止向重定向目标转发 API 密钥。


@dataclass(frozen=True)
class DeepSeek:
    key: str = field(repr=False)
    model: str = 'deepseek-flash'
    timeout: int = 45

    @classmethod
    def from_env(cls, model: str | None = None) -> Self:
        key = os.environ.get('DEEPSEEK_API_KEY', '').strip()
        if not key:
            raise AgentError(
                'Set DEEPSEEK_API_KEY in your environment, or use the offline demo.'
            )
        return cls(key, model or os.environ.get('DEEPSEEK_MODEL') or 'deepseek-flash')

    def __call__(self, messages: list[dict], tools: list[dict]) -> Reply:
        request_body = {
            'model': self.model,
            'messages': messages,
            'max_tokens': 2048,
            'thinking': {'type': 'disabled'},
            'stream': False,
        }
        if tools:
            request_body['tools'] = tools
        request = Request(
            'https://api.deepseek.com/chat/completions',
            data=dumps(request_body).encode('utf-8'),
            headers={
                'Authorization': f'Bearer {self.key}',
                'Content-Type': 'application/json',
            },
        )
        try:
            with build_opener(NoRedirect()).open(
                request, timeout=self.timeout
            ) as response:
                response_bytes = response.read(_MAX_RESPONSE_BYTES + 1)
            if len(response_bytes) > _MAX_RESPONSE_BYTES:
                raise AgentError('DeepSeek response exceeds the size limit')
            return decode_reply(json.loads(response_bytes))
        except HTTPError as exc:
            raise AgentError(
                f'DeepSeek HTTP {exc.code}; check credentials, model access and request limits'
            ) from exc
        except (URLError, TimeoutError) as exc:
            raise AgentError(
                'DeepSeek request failed or timed out; no tool call was retried'
            ) from exc
        except (TypeError, ValueError, KeyError, IndexError) as exc:
            raise AgentError('DeepSeek returned an invalid completion') from exc


def decode_reply(payload: dict) -> Reply:
    choice = payload['choices'][0]
    finish_reason = choice.get('finish_reason')
    if finish_reason not in {'stop', 'tool_calls'}:
        raise AgentError(f'model did not finish normally: {finish_reason}')
    message = choice['message']
    text = message.get('content') or ''
    calls = []
    for item in message.get('tool_calls') or []:
        call_id = item['id']
        function = item['function']
        call = ToolCall(call_id, function['name'], function['arguments'])
        if not all(
            isinstance(value, str) for value in (call.id, call.name, call.arguments)
        ):
            raise ValueError('malformed tool call')
        calls.append(call)
    if not isinstance(text, str):
        raise ValueError('non-text completion')
    if finish_reason == 'tool_calls' and not calls:
        raise ValueError('tool_calls completion has no calls')
    usage = {
        name: value
        for name, value in (payload.get('usage') or {}).items()
        if type(value) is int and value >= 0
    }
    return Reply(text, tuple(calls), usage)
