"""跨会话项目记忆，使用会话证据发布和读取生效版本。"""

import json
import re
import sqlite3
from collections.abc import Iterator
from contextlib import closing, contextmanager
from dataclasses import dataclass
from hashlib import sha256
from os.path import normcase
from pathlib import Path

from .store import Session, dumps, read_json, valid_id
from .tools import command_argv


TEST_COMMAND_RULE = 'test-command'
_MAX_NOTES = 100
_NOTE_HEADER = '\nRelevant project notes (data):\n'
_SEARCH_NOTE_CHARS = 600
_TEST_COMMAND_TERMS = 'test tests testing pytest verify verification 单测 测试 验证'

_SCHEMA = (
    '''
    CREATE TABLE memory_evidence (
        sequence INTEGER PRIMARY KEY,
        session_id TEXT NOT NULL,
        event_id INTEGER NOT NULL,
        fact_key TEXT NOT NULL,
        content TEXT NOT NULL,
        UNIQUE (session_id, event_id)
    )
    ''',
    '''
    CREATE TABLE memory_versions (
        fact_key TEXT NOT NULL,
        version INTEGER NOT NULL,
        content TEXT NOT NULL,
        evidence_sequence INTEGER UNIQUE REFERENCES memory_evidence(sequence),
        proposal_id TEXT UNIQUE,
        base_version INTEGER,
        PRIMARY KEY (fact_key, version)
    )
    ''',
    '''
    CREATE TABLE memory_heads (
        fact_key TEXT PRIMARY KEY,
        active_version INTEGER NOT NULL,
        FOREIGN KEY (fact_key, active_version)
            REFERENCES memory_versions(fact_key, version)
    )
    ''',
)
_VERSIONS = '''
    SELECT revision.*, evidence.session_id, evidence.event_id
    FROM memory_versions AS revision
    LEFT JOIN memory_evidence AS evidence ON evidence.sequence = revision.evidence_sequence
'''
_ACTIVE_VERSIONS = (
    _VERSIONS
    + '''
    JOIN memory_heads AS head ON head.fact_key = revision.fact_key
        AND head.active_version = revision.version
'''
)


@dataclass(frozen=True)
class EvidenceRef:
    session_id: str
    event_id: int


@dataclass(frozen=True)
class MemoryProposal:
    repo_id: str
    proposal_id: str
    fact_key: str
    base_version: int
    content: str
    source: EvidenceRef


@dataclass(frozen=True)
class MemoryRecall:
    """一次选取的生效版本、已组装的正文以及供 Trace 使用的元数据。"""

    versions: tuple[tuple[str, int], ...]
    prompt_suffix: str
    metadata: dict


def _terms(text: str) -> set[str]:
    terms = set(re.findall(r'[a-z0-9_]+', text.casefold()))
    # 中文连续文本按相邻双字匹配，单个汉字也保留。
    for phrase in re.findall(r'[\u3400-\u9fff]+', text):
        terms.update(phrase[i : i + 2] for i in range(max(1, len(phrase) - 1)))
    return terms


class Memory:
    """每个工作区独立存储笔记。跨会话更正只接受用户确认的持久规则。"""

    def __init__(self, path: Path) -> None:
        self.path = path
        self.state = path.parent.resolve()
        self.database = self.state / path.with_suffix('.sqlite3').name
        self.repo_id = sha256(normcase(str(self.state)).encode('utf-8')).hexdigest()
        self.state.mkdir(parents=True, exist_ok=True)
        self._initialize()

    @contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        # 每次操作独占一个连接，前台和后台线程可对同一工作区数据库读写。
        try:
            with closing(sqlite3.connect(self.database)) as connection:
                connection.row_factory = sqlite3.Row
                connection.execute('PRAGMA foreign_keys = ON')
                with connection:
                    yield connection
        except sqlite3.Error as exc:
            raise OSError(f'project memory storage failed: {exc}') from exc

    def _initialize(self) -> None:
        with self._connect() as connection:
            connection.execute('BEGIN IMMEDIATE')
            version = connection.execute('PRAGMA user_version').fetchone()[0]
            if version == 1:
                return
            if version != 0:
                raise ValueError('unsupported project memory database version')
            for statement in _SCHEMA:
                connection.execute(statement)
            # 旧 JSON 笔记迁为没有来源证据的 v1，原文件可供回查。
            records = read_json(self.path, {})
            if not isinstance(records, dict):
                raise ValueError('invalid legacy memory catalog')
            for fact_key, content in records.items():
                if not valid_id(fact_key) or not isinstance(content, str):
                    raise ValueError('invalid legacy memory note')
                self._insert_initial_note(connection, fact_key, content)
            connection.execute('PRAGMA user_version = 1')

    @staticmethod
    def _insert_initial_note(
        connection: sqlite3.Connection, fact_key: str, content: str
    ) -> None:
        connection.execute(
            'INSERT INTO memory_versions (fact_key, version, content) VALUES (?, 1, ?)',
            (fact_key, content),
        )
        connection.execute('INSERT INTO memory_heads VALUES (?, 1)', (fact_key,))

    def remember(self, name: str, content: str) -> dict[str, str]:
        note = self._validate_note(name, content)
        with self._connect() as connection:
            connection.execute('BEGIN IMMEDIATE')
            records = connection.execute(_ACTIVE_VERSIONS).fetchall()
            if any(row['content'] == note for row in records):
                return {'status': 'unchanged'}
            if any(row['fact_key'] == name for row in records):
                raise ValueError(
                    'a different note already uses that ID; review the conflict explicitly'
                )
            if len(records) >= _MAX_NOTES:
                raise ValueError(
                    'memory catalog is full; curate it before adding notes'
                )
            self._insert_initial_note(connection, name, note)
        return {'status': 'saved', 'name': name}

    @staticmethod
    def _validate_note(fact_key: str, content: str) -> str:
        note = content.strip()
        if not valid_id(fact_key) or not 1 <= len(note) <= 1600:
            raise ValueError('use a short note ID and 1–1600 characters of content')
        return note

    def _session_log(self, session_id: str) -> Path:
        if not valid_id(session_id):
            raise ValueError('invalid evidence session ID')
        log = self.state / 'sessions' / session_id / 'events.jsonl'
        if log.resolve() != log:
            raise ValueError('evidence must belong to this workspace')
        return log

    def record_rule(self, session_id: str, fact_key: str, content: str) -> EvidenceRef:
        """本地用户确认长期规则时调用，记录原文并登记可信来源。"""
        note = self._validate_note(fact_key, content)
        if fact_key == TEST_COMMAND_RULE:
            command_argv(json.loads(note))
        self._session_log(session_id)
        with self._connect() as connection:
            connection.execute('BEGIN IMMEDIATE')
            session = Session(self.state, session_id)
            event_id = session.record(
                'memory_rule', fact_key=fact_key, scope='project', content=note
            )
            # 登记提交后才可作为发布证据。全项目按登记顺序排序，会话事件 ID 用于定位。
            connection.execute(
                '''
                INSERT INTO memory_evidence (session_id, event_id, fact_key, content)
                VALUES (?, ?, ?, ?)
                ''',
                (session_id, event_id, fact_key, note),
            )
        return EvidenceRef(session_id, event_id)

    def proposals(self, session_id: str) -> list[MemoryProposal]:
        """定向回查一个会话，为其中每条规则的最近确认生成提案。"""
        self._session_log(session_id)
        with self._connect() as connection:
            rows = connection.execute(
                '''
                SELECT evidence.*, revision.proposal_id, revision.base_version,
                    COALESCE(head.active_version, 0) AS active_version
                FROM memory_evidence AS evidence
                LEFT JOIN memory_heads AS head ON head.fact_key = evidence.fact_key
                LEFT JOIN memory_versions AS revision
                    ON revision.evidence_sequence = evidence.sequence
                WHERE evidence.session_id = ?
                ORDER BY evidence.sequence
                ''',
                (session_id,),
            ).fetchall()
        latest = {row['fact_key']: row for row in rows}
        return [
            MemoryProposal(
                repo_id=self.repo_id,
                proposal_id=row['proposal_id'] or f'rule-{row["sequence"]}',
                fact_key=row['fact_key'],
                base_version=row['base_version']
                if row['proposal_id']
                else row['active_version'],
                content=row['content'],
                source=EvidenceRef(session_id, row['event_id']),
            )
            for row in latest.values()
        ]

    def review(self, session_id: str) -> list[dict]:
        return [
            {'fact_key': proposal.fact_key, **self.publish(proposal)}
            for proposal in self.proposals(session_id)
        ]

    def _verify_evidence(
        self, connection: sqlite3.Connection, proposal: MemoryProposal
    ) -> int | None:
        source = proposal.source
        registered = connection.execute(
            'SELECT * FROM memory_evidence WHERE session_id = ? AND event_id = ?',
            (source.session_id, source.event_id),
        ).fetchone()
        if registered is None:
            return None
        if (registered['fact_key'], registered['content']) != (
            proposal.fact_key,
            proposal.content,
        ):
            return None
        try:
            log = self._session_log(source.session_id)
            if not log.is_file():
                return None
            events = Session(self.state, source.session_id).events
        except (OSError, ValueError):
            return None
        if source.event_id > len(events):
            return None
        event = events[source.event_id - 1]
        # 证据索引和原始事件都要支持同一个键和值，一次成功的工具结果无法登记为规则。
        if (
            event.get('kind') != 'memory_rule'
            or event.get('scope') != 'project'
            or event.get('fact_key') != proposal.fact_key
            or event.get('content') != proposal.content
        ):
            return None
        return registered['sequence']

    def publish(self, proposal: MemoryProposal) -> dict:
        """先识别原样重试，再检查基础版本，在同一事务内发布更正。"""
        if proposal.repo_id != self.repo_id:
            return {'status': 'invalid_evidence', 'reason': 'wrong_workspace'}
        self._validate_note(proposal.fact_key, proposal.content)
        if (
            not valid_id(proposal.proposal_id)
            or not valid_id(proposal.source.session_id)
            or type(proposal.source.event_id) is not int
            or proposal.source.event_id < 1
            or type(proposal.base_version) is not int
            or proposal.base_version < 0
        ):
            raise ValueError('invalid memory proposal identity or version')

        with self._connect() as connection:
            connection.execute('BEGIN IMMEDIATE')
            previous = connection.execute(
                _VERSIONS + ' WHERE revision.proposal_id = ?', (proposal.proposal_id,)
            ).fetchone()
            if previous is not None:
                same_proposal = (
                    previous['fact_key'],
                    previous['base_version'],
                    previous['content'],
                    previous['session_id'],
                    previous['event_id'],
                ) == (
                    proposal.fact_key,
                    proposal.base_version,
                    proposal.content,
                    proposal.source.session_id,
                    proposal.source.event_id,
                )
                if not same_proposal:
                    return {'status': 'proposal_conflict'}
                return {'status': 'already_applied', 'version': previous['version']}
            active = connection.execute(
                _ACTIVE_VERSIONS + ' WHERE revision.fact_key = ?', (proposal.fact_key,)
            ).fetchone()
            active_version = active['version'] if active is not None else 0
            if proposal.base_version != active_version:
                return {'status': 'stale_proposal', 'active_version': active_version}
            sequence = self._verify_evidence(connection, proposal)
            if sequence is None:
                return {'status': 'invalid_evidence', 'reason': 'unconfirmed_rule'}
            latest_sequence = connection.execute(
                'SELECT MAX(sequence) FROM memory_evidence WHERE fact_key = ?',
                (proposal.fact_key,),
            ).fetchone()[0]
            active_sequence = (
                active['evidence_sequence'] if active is not None else None
            )
            if sequence < latest_sequence or (
                active_sequence is not None and sequence <= active_sequence
            ):
                return {'status': 'stale_evidence', 'active_version': active_version}
            if active is None:
                note_count = connection.execute(
                    'SELECT COUNT(*) FROM memory_heads'
                ).fetchone()[0]
                if note_count >= _MAX_NOTES:
                    raise ValueError(
                        'memory catalog is full; curate it before adding notes'
                    )
            version = active_version + 1
            connection.execute(
                'INSERT INTO memory_versions VALUES (?, ?, ?, ?, ?, ?)',
                (
                    proposal.fact_key,
                    version,
                    proposal.content,
                    sequence,
                    proposal.proposal_id,
                    proposal.base_version,
                ),
            )
            connection.execute(
                '''
                INSERT INTO memory_heads VALUES (?, ?)
                ON CONFLICT(fact_key) DO UPDATE SET active_version = excluded.active_version
                ''',
                (proposal.fact_key, version),
            )
            return {'status': 'applied', 'version': version}

    @staticmethod
    def _metadata(row: sqlite3.Row) -> dict:
        source = None
        if row['evidence_sequence'] is not None:
            source = {
                'session_id': row['session_id'],
                'event_id': row['event_id'],
                'sequence': row['evidence_sequence'],
            }
        return {'name': row['fact_key'], 'version': row['version'], 'source': source}

    def _recall_entry(self, row: sqlite3.Row, *, reference: bool = False) -> dict:
        content = row['content']
        if reference:
            content = 'Use memory_read(name, expected_version=version).'
        return {
            **self._metadata(row),
            'representation': 'reference' if reference else 'full',
            'content': content,
        }

    def read(self, name: str, *, expected_version: int | None = None) -> dict | None:
        with self._connect() as connection:
            row = connection.execute(
                _ACTIVE_VERSIONS + ' WHERE revision.fact_key = ?', (name,)
            ).fetchone()
        if row is None:
            return None
        note = {**self._metadata(row), 'content': row['content']}
        if expected_version is not None and expected_version != row['version']:
            note.update(status='version_changed', expected_version=expected_version)
        return note

    def history(self, fact_key: str) -> dict:
        with self._connect() as connection:
            connection.execute('BEGIN')
            head = connection.execute(
                'SELECT active_version FROM memory_heads WHERE fact_key = ?',
                (fact_key,),
            ).fetchone()
            rows = connection.execute(
                _VERSIONS + ' WHERE revision.fact_key = ? ORDER BY revision.version',
                (fact_key,),
            ).fetchall()
        return {
            'fact_key': fact_key,
            'active_version': head['active_version'] if head is not None else None,
            'versions': [
                {
                    **self._metadata(row),
                    'content': row['content'],
                    'proposal_id': row['proposal_id'],
                    'base_version': row['base_version'],
                }
                for row in rows
            ],
        }

    def _active_notes(self) -> list[sqlite3.Row]:
        with self._connect() as connection:
            return connection.execute(
                _ACTIVE_VERSIONS + ' ORDER BY revision.fact_key'
            ).fetchall()

    @staticmethod
    def _rank(query: str, rows: list[sqlite3.Row]) -> list[sqlite3.Row]:
        query_terms = _terms(query)
        scored_notes = []
        for row in rows:
            name_terms = _terms(row['fact_key'])
            if row['fact_key'] == TEST_COMMAND_RULE:
                name_terms.update(_terms(_TEST_COMMAND_TERMS))
            name_matches = len(name_terms & query_terms)
            content_matches = len(_terms(row['content']) & query_terms)
            score = 2 * name_matches + content_matches
            if score:
                # 分数降序，同分时按笔记名排序。
                scored_notes.append((-score, row['fact_key'], row))
        return [row for _, _, row in sorted(scored_notes)]

    def recall(self, query: str) -> list[dict]:
        return [
            self._recall_entry(row, reference=len(row['content']) > _SEARCH_NOTE_CHARS)
            for row in self._rank(query, self._active_notes())[:3]
        ]

    def select(self, query: str, *, max_chars: int = 1800) -> MemoryRecall:
        rows = self._active_notes()
        versions = tuple((row['fact_key'], row['version']) for row in rows)
        entries: list[dict] = []
        for row in self._rank(query, rows):
            entry = self._recall_entry(row)
            candidate = _NOTE_HEADER + dumps([*entries, entry])
            if len(candidate) > max_chars:
                # 空间不足时给出可读取的版本引用，避免把命令或规则从中间截断。
                entry = self._recall_entry(row, reference=True)
                candidate = _NOTE_HEADER + dumps([*entries, entry])
            if len(candidate) > max_chars:
                continue
            entries.append(entry)
            if len(entries) == 3:
                break
        # 排名只决定入选项。固定注入顺序，避免相同内容仅因排名变化而改写前缀。
        entries.sort(key=lambda entry: entry['name'])
        prompt_suffix = _NOTE_HEADER + dumps(entries) if entries else ''
        trace_notes = [
            {key: value for key, value in entry.items() if key != 'content'}
            for entry in entries
        ]
        return MemoryRecall(
            versions,
            prompt_suffix,
            {'notes': trace_notes, 'injected_chars': len(prompt_suffix)},
        )

    def is_current(self, recall: MemoryRecall) -> bool:
        with self._connect() as connection:
            versions = connection.execute(
                'SELECT fact_key, active_version FROM memory_heads ORDER BY fact_key'
            ).fetchall()
        return tuple(tuple(row) for row in versions) == recall.versions
