import re
from pathlib import Path

from .store import read_json, valid_id, write_json


def _terms(text: str) -> set[str]:
    terms = set(re.findall(r'[a-z0-9_]+', text.casefold()))
    # 中文连续文本按相邻双字匹配，单个汉字也保留。
    for phrase in re.findall(r'[\u3400-\u9fff]+', text):
        terms.update(phrase[i : i + 2] for i in range(max(1, len(phrase) - 1)))
    return terms


class Memory:
    """持久化项目笔记；基础版本暂不自动纠正记忆。"""

    def __init__(self, path: Path):
        self.path = path

    def remember(self, name: str, content: str) -> dict[str, str]:
        note = content.strip()
        if not valid_id(name) or not 1 <= len(note) <= 1600:
            raise ValueError('use a short note ID and 1–1600 characters of content')
        records = read_json(self.path, {})
        if note in records.values():
            return {'status': 'unchanged'}
        if name in records:
            raise ValueError(
                'a different note already uses that ID; review the conflict explicitly'
            )
        if len(records) >= 100:
            raise ValueError('memory catalog is full; curate it before adding notes')
        write_json(self.path, {**records, name: note})
        return {'status': 'saved', 'name': name}

    def recall(self, query: str) -> list[dict[str, str]]:
        query_terms = _terms(query)
        scored_notes = []
        for name, content in read_json(self.path, {}).items():
            name_matches = len(_terms(name) & query_terms)
            content_matches = len(_terms(content) & query_terms)
            score = 2 * name_matches + content_matches
            if score:
                # 分数降序，同分时按笔记名排序。
                scored_notes.append((-score, name, content))
        return [
            {'name': name, 'content': content[:600]}
            for _, name, content in sorted(scored_notes)[:3]
        ]
