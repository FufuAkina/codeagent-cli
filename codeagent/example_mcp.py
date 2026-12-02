"""离线演示用的 MCP 笔记目录。"""

import json
import sys

from .mcp import PROTOCOL


NOTES = {'pytest': 'Run focused parser tests after changing parser behavior.'}


def respond(method: str, params: dict) -> dict:
    if method == 'initialize':
        return {
            'protocolVersion': PROTOCOL,
            'capabilities': {'tools': {}},
            'serverInfo': {'name': 'Example Notes', 'version': '1.0'},
        }
    if method == 'tools/list':
        return {
            'tools': [
                {
                    'name': 'lookup',
                    'description': 'Look up a note in the demo catalog.',
                    'inputSchema': {
                        'type': 'object',
                        'properties': {'topic': {'type': 'string'}},
                        'required': ['topic'],
                        'additionalProperties': False,
                    },
                    'annotations': {'readOnlyHint': True},
                }
            ]
        }
    if method == 'tools/call' and params.get('name') == 'lookup':
        note = NOTES.get(params.get('arguments', {}).get('topic'))
        return {
            'content': [{'type': 'text', 'text': note or 'topic not found'}],
            'isError': note is None,
        }
    raise ValueError('method not found')


def main() -> None:
    for frame in sys.stdin.buffer:
        request = json.loads(frame)
        if 'id' not in request:
            continue
        response = {'jsonrpc': '2.0', 'id': request['id']}
        try:
            response['result'] = respond(request['method'], request.get('params', {}))
        except ValueError as exc:
            response['error'] = {'code': -32601, 'message': str(exc)}
        print(json.dumps(response, ensure_ascii=True), flush=True)


if __name__ == '__main__':
    main()
