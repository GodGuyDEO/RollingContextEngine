"""RCE core: immutable token blocks and a SQLite/FTS5 archive.

Engine-agnostic. A block is a chunk of one message with a token range and a role;
the archive is the cold tier, the hot list is the live context.
"""

from __future__ import annotations

import json
import re
import sqlite3
import time
import uuid
from contextlib import closing
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


def estimate_tokens(text: str) -> int:
    """chars/4. A documented estimate, not a tokenizer."""
    return max(1, len(text) // 4) if text and text.strip() else 0


def new_id() -> str:
    return uuid.uuid4().hex[:16]


@dataclass
class Block:
    id: str
    session: str
    seq: int
    start: int
    end: int
    role: str
    text: str
    tier: str = "cold"
    meta: dict = field(default_factory=dict)

    @property
    def tokens(self) -> int:
        return estimate_tokens(self.text)

    def as_message(self, prefix: str = "") -> dict:
        return {"role": self.role, "content": prefix + self.text}


_SCHEMA = """
CREATE TABLE IF NOT EXISTS blocks (
    id TEXT PRIMARY KEY,
    session TEXT NOT NULL,
    seq INTEGER NOT NULL,
    start INTEGER NOT NULL,
    end INTEGER NOT NULL,
    role TEXT NOT NULL,
    text TEXT NOT NULL,
    tier TEXT NOT NULL DEFAULT 'cold',
    tokens INTEGER NOT NULL,
    created_at REAL NOT NULL,
    meta TEXT NOT NULL DEFAULT '{}'
);
CREATE INDEX IF NOT EXISTS idx_blocks_session ON blocks(session, seq);
CREATE VIRTUAL TABLE IF NOT EXISTS blocks_fts USING fts5(
    text, content='blocks', content_rowid='rowid', tokenize='unicode61'
);
CREATE TRIGGER IF NOT EXISTS blocks_ai AFTER INSERT ON blocks BEGIN
    INSERT INTO blocks_fts(rowid, text) VALUES (new.rowid, new.text);
END;
CREATE TRIGGER IF NOT EXISTS blocks_ad AFTER DELETE ON blocks BEGIN
    INSERT INTO blocks_fts(blocks_fts, rowid, text) VALUES ('delete', old.rowid, old.text);
END;
"""


def _split(text: str, block_tokens: int) -> list[str]:
    if not text or not text.strip():
        return []
    max_chars = max(256, block_tokens * 4)
    chunks: list[str] = []
    current = ""
    for line in text.splitlines(keepends=True):
        if len(current) + len(line) <= max_chars:
            current += line
        else:
            if current.strip():
                chunks.append(current.strip())
            while len(line) > max_chars:
                chunks.append(line[:max_chars].strip())
                line = line[max_chars:]
            current = line
    if current.strip():
        chunks.append(current.strip())
    return [c for c in chunks if c]


def _like_escape(text: str) -> str:
    return text.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_")


class BlockStore:
    def __init__(self, path: str | Path):
        self.path = str(path)
        if self.path != ":memory:":
            Path(self.path).parent.mkdir(parents=True, exist_ok=True)
        with closing(self._connect()) as conn, conn:
            conn.execute("PRAGMA journal_mode=WAL")
            conn.executescript(_SCHEMA)

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.path, timeout=30)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA busy_timeout=30000")
        return conn

    def append(
        self,
        session: str,
        role: str,
        text: str,
        block_tokens: int = 256,
        meta: dict | None = None,
    ) -> list[Block]:
        chunks = _split(text, block_tokens)
        if not chunks:
            return []
        with closing(self._connect()) as conn, conn:
            row = conn.execute(
                "SELECT COALESCE(MAX(seq), -1) + 1 AS next_seq, COALESCE(SUM(tokens), 0) AS total "
                "FROM blocks WHERE session = ?",
                (session,),
            ).fetchone()
            next_seq, total = row["next_seq"], row["total"]
            now = time.time()
            out: list[Block] = []
            for i, chunk in enumerate(chunks):
                start = total + sum(estimate_tokens(c) for c in chunks[:i])
                end = start + estimate_tokens(chunk)
                b = Block(
                    id=new_id(),
                    session=session,
                    seq=next_seq + i,
                    start=start,
                    end=end,
                    role=role,
                    text=chunk,
                    tier="cold",
                    meta=meta or {},
                )
                conn.execute(
                    "INSERT INTO blocks (id, session, seq, start, end, role, text, tier, tokens, created_at, meta) "
                    "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                    (b.id, b.session, b.seq, b.start, b.end, b.role, b.text, b.tier, b.tokens, now, json.dumps(b.meta)),
                )
                out.append(b)
        return out

    def get(self, block_id: str) -> Block | None:
        with closing(self._connect()) as conn:
            row = conn.execute("SELECT * FROM blocks WHERE id = ?", (block_id,)).fetchone()
        if row is None:
            return None
        return Block(
            id=row["id"], session=row["session"], seq=row["seq"], start=row["start"], end=row["end"],
            role=row["role"], text=row["text"], tier=row["tier"], meta=json.loads(row["meta"]),
        )

    def session_blocks(self, session: str) -> list[Block]:
        with closing(self._connect()) as conn:
            rows = conn.execute(
                "SELECT * FROM blocks WHERE session = ? ORDER BY seq", (session,)
            ).fetchall()
        return [
            Block(
                id=r["id"], session=r["session"], seq=r["seq"], start=r["start"], end=r["end"],
                role=r["role"], text=r["text"], tier=r["tier"], meta=json.loads(r["meta"]),
            )
            for r in rows
        ]

    def set_tier(self, block_id: str, tier: str) -> None:
        with closing(self._connect()) as conn, conn:
            conn.execute("UPDATE blocks SET tier = ? WHERE id = ?", (tier, block_id))

    def search(
        self,
        query: str,
        limit: int = 5,
        session: str | None = None,
        exclude_ids: tuple[str, ...] = (),
    ) -> list[dict]:
        limit = max(1, min(int(limit), 50))
        tokens = re.findall(r"\w+", query or "", flags=re.UNICODE)
        if not tokens:
            return []

        where = ["1=1"]
        where_params: list[Any] = []
        if session:
            where.append("b.session = ?")
            where_params.append(session)
        if exclude_ids:
            marks = ",".join("?" * len(exclude_ids))
            where.append(f"b.id NOT IN ({marks})")
            where_params.extend(exclude_ids)

        def run(match: str, allow_like: bool):
            sql = f"""
                SELECT b.id, b.session, b.seq, b.start, b.end, b.role, b.tier, b.tokens,
                       bm25(blocks_fts) AS rank,
                       snippet(blocks_fts, 0, '«', '»', '…', 12) AS snippet
                FROM blocks_fts JOIN blocks b ON b.rowid = blocks_fts.rowid
                WHERE blocks_fts MATCH ? AND {' AND '.join(where)}
                ORDER BY rank LIMIT ?
            """
            with closing(self._connect()) as conn:
                rows = conn.execute(sql, [match, *where_params, limit]).fetchall()
                if rows or not allow_like:
                    return rows
                like = "%" + _like_escape(query.strip()) + "%"
                lsql = f"""
                    SELECT id, session, seq, start, end, role, tier, tokens,
                           NULL AS rank, text AS snippet
                    FROM blocks b
                    WHERE b.text LIKE ? ESCAPE '\\' AND {' AND '.join(where)}
                    ORDER BY b.seq LIMIT ?
                """
                return conn.execute(lsql, [like, *where_params, limit]).fetchall()

        combinations = ["AND", "OR"] if len(tokens) > 1 else ["AND"]
        rows: list[sqlite3.Row] = []
        for i, combine in enumerate(combinations):
            rows = run(f" {combine} ".join(f'"{t}"' for t in tokens[:16]), allow_like=(i == len(combinations) - 1))
            if rows:
                break
        return [dict(r) for r in rows]

    def stats(self) -> dict:
        with closing(self._connect()) as conn:
            r = conn.execute("SELECT COUNT(*) AS n, COALESCE(SUM(tokens), 0) AS t FROM blocks").fetchone()
        return {"blocks": r["n"], "tokens": r["t"], "path": self.path}