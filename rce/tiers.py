"""Tier ladder: Hot -> Warm -> Cold -> Long Term, with access/recency movement.

This is the text-tier testbed for the ladder. Block IDs are the stable handles; the
backends are pluggable. Hot/Warm/Cold default to separate SQLite files; Long Term is
an append-only JSONL. A MemoryBackend is available for a volatile Hot tier. The KV
tier later maps these handles to engine blocks; the policy transfers, the block
semantics do not.
"""

from __future__ import annotations

import json
import re
import sqlite3
import time
from collections.abc import Iterator
from dataclasses import dataclass, field, replace
from pathlib import Path

from .blocks import Block, _split, estimate_tokens, new_id
from .policy import CostModel

TIERS = ("hot", "warm", "cold", "long_term")

_INDEX_SCHEMA = """
CREATE TABLE IF NOT EXISTS tier_index (
    block_id TEXT PRIMARY KEY,
    tier TEXT NOT NULL,
    last_access REAL NOT NULL,
    access_count INTEGER NOT NULL DEFAULT 0,
    created_at REAL NOT NULL,
    tokens INTEGER NOT NULL,
    session TEXT NOT NULL,
    seq INTEGER NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_tier_lookup ON tier_index(tier, session, seq);
CREATE TABLE IF NOT EXISTS session_state (
    session TEXT PRIMARY KEY,
    next_seq INTEGER NOT NULL,
    total_tokens INTEGER NOT NULL
);
"""

_BACKEND_SCHEMA = """
CREATE TABLE IF NOT EXISTS blocks (
    id TEXT PRIMARY KEY,
    session TEXT NOT NULL,
    seq INTEGER NOT NULL,
    start INTEGER NOT NULL,
    end INTEGER NOT NULL,
    role TEXT NOT NULL,
    text TEXT NOT NULL,
    tokens INTEGER NOT NULL,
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


def _like_escape(text: str) -> str:
    return text.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_")


class MemoryBackend:
    """Volatile Hot tier."""

    tier = "hot"

    def __init__(self):
        self._blocks: dict[str, Block] = {}

    def put(self, block: Block) -> None:
        self._blocks[block.id] = block

    def get(self, block_id: str) -> Block | None:
        return self._blocks.get(block_id)

    def delete(self, block_id: str) -> bool:
        return self._blocks.pop(block_id, None) is not None

    def search(self, query, limit=5, session=None, exclude_ids=()):
        tokens = set(re.findall(r"\w+", (query or "").lower()))
        if not tokens:
            return []
        scored = []
        for block in self._blocks.values():
            if session and block.session != session:
                continue
            if block.id in exclude_ids:
                continue
            words = set(re.findall(r"\w+", block.text.lower()))
            score = len(tokens & words)
            if score:
                scored.append((score, block.seq, block))
        scored.sort(key=lambda item: (-item[0], item[1]))
        return [block for _, _, block in scored[:limit]]

    def __len__(self):
        return len(self._blocks)

    def stats(self):
        return {"tier": self.tier, "blocks": len(self._blocks)}

    def close(self):
        self._blocks.clear()


class SqliteBackend:
    """Durable Hot/Warm/Cold backend with FTS5."""

    def __init__(self, path, tier: str):
        self.path = str(path)
        Path(self.path).parent.mkdir(parents=True, exist_ok=True)
        self.tier = tier
        self.conn = sqlite3.connect(self.path, timeout=30)
        self.conn.row_factory = sqlite3.Row
        self.conn.execute("PRAGMA journal_mode=WAL")
        self.conn.execute("PRAGMA busy_timeout=30000")
        self.conn.executescript(_BACKEND_SCHEMA)
        self.conn.commit()

    def _row_to_block(self, row) -> Block:
        return Block(
            id=row["id"], session=row["session"], seq=row["seq"], start=row["start"], end=row["end"],
            role=row["role"], text=row["text"], tier=self.tier, meta=json.loads(row["meta"]),
        )

    def put(self, block: Block) -> None:
        with self.conn:
            self.conn.execute(
                "INSERT OR REPLACE INTO blocks (id, session, seq, start, end, role, text, tokens, meta) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (block.id, block.session, block.seq, block.start, block.end, block.role, block.text,
                 block.tokens, json.dumps(block.meta)),
            )

    def get(self, block_id: str) -> Block | None:
        row = self.conn.execute("SELECT * FROM blocks WHERE id = ?", (block_id,)).fetchone()
        return self._row_to_block(row) if row is not None else None

    def delete(self, block_id: str) -> bool:
        with self.conn:
            cur = self.conn.execute("DELETE FROM blocks WHERE id = ?", (block_id,))
        return cur.rowcount > 0

    def search(self, query, limit=5, session=None, exclude_ids=()):
        limit = max(1, min(int(limit), 50))
        tokens = re.findall(r"\w+", query or "", flags=re.UNICODE)
        if not tokens:
            return []
        where = ["1=1"]
        params: list = []
        if session:
            where.append("b.session = ?")
            params.append(session)
        if exclude_ids:
            marks = ",".join("?" * len(exclude_ids))
            where.append(f"b.id NOT IN ({marks})")
            params.extend(exclude_ids)

        def run(match: str, allow_like: bool):
            sql = f"""
                SELECT b.id, b.session, b.seq, b.start, b.end, b.role, b.text, b.tokens, b.meta
                FROM blocks_fts JOIN blocks b ON b.rowid = blocks_fts.rowid
                WHERE blocks_fts MATCH ? AND {' AND '.join(where)}
                ORDER BY bm25(blocks_fts) LIMIT ?
            """
            rows = self.conn.execute(sql, [match, *params, limit]).fetchall()
            if rows or not allow_like:
                return rows
            like = "%" + _like_escape(query.strip()) + "%"
            lsql = f"""
                SELECT id, session, seq, start, end, role, text, tokens, meta
                FROM blocks b
                WHERE b.text LIKE ? ESCAPE '\\' AND {' AND '.join(where)}
                ORDER BY b.seq LIMIT ?
            """
            return self.conn.execute(lsql, [like, *params, limit]).fetchall()

        combinations = ["AND", "OR"] if len(tokens) > 1 else ["AND"]
        rows = []
        for i, combine in enumerate(combinations):
            rows = run(f" {combine} ".join(f'"{t}"' for t in tokens[:16]), allow_like=(i == len(combinations) - 1))
            if rows:
                break
        return [self._row_to_block(row) for row in rows]

    def stats(self):
        row = self.conn.execute("SELECT COUNT(*) AS n, COALESCE(SUM(tokens), 0) AS t FROM blocks").fetchone()
        return {"tier": self.tier, "blocks": row["n"], "tokens": row["t"], "path": self.path}

    def close(self):
        self.conn.close()


class JsonlBackend:
    """Append-only Long Term backend: one JSON object per block per line."""

    def __init__(self, path, tier: str = "long_term"):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.tier = tier

    def _iter(self) -> Iterator[Block]:
        if not self.path.exists():
            return
        with self.path.open() as handle:
            for line in handle:
                line = line.strip()
                if not line:
                    continue
                try:
                    yield Block(**json.loads(line))
                except (json.JSONDecodeError, TypeError):
                    continue

    def _write(self, blocks: list[Block]) -> None:
        tmp = self.path.with_name(self.path.name + ".tmp")
        with tmp.open("w") as handle:
            for block in blocks:
                handle.write(json.dumps({
                    "id": block.id, "session": block.session, "seq": block.seq,
                    "start": block.start, "end": block.end, "role": block.role,
                    "text": block.text, "tier": block.tier, "meta": block.meta,
                }) + "\n")
        tmp.replace(self.path)

    def put(self, block: Block) -> None:
        rows = [existing for existing in self._iter() if existing.id != block.id]
        rows.append(block)
        self._write(rows)

    def get(self, block_id: str) -> Block | None:
        for block in self._iter():
            if block.id == block_id:
                return block
        return None

    def delete(self, block_id: str) -> bool:
        if self.get(block_id) is None:
            return False
        self._write([block for block in self._iter() if block.id != block_id])
        return True

    def search(self, query, limit=5, session=None, exclude_ids=()):
        tokens = set(re.findall(r"\w+", (query or "").lower()))
        if not tokens:
            return []
        scored = []
        for block in self._iter():
            if session and block.session != session:
                continue
            if block.id in exclude_ids:
                continue
            words = set(re.findall(r"\w+", block.text.lower()))
            score = len(tokens & words)
            if score:
                scored.append((score, block.seq, block))
        scored.sort(key=lambda item: (-item[0], item[1]))
        return [block for _, _, block in scored[:limit]]

    def __len__(self):
        return sum(1 for _ in self._iter())

    def stats(self):
        return {"tier": self.tier, "blocks": len(self), "path": str(self.path)}

    def close(self):
        pass


@dataclass
class TierPolicy:
    block_tokens: int = 64
    hot_tokens: int = 256
    warm_tokens: int = 1024
    cold_tokens: int = 4096
    recent_tail_tokens: int = 120
    recall_blocks: int = 3
    promote_after_access: int = 2
    costs: CostModel = field(default_factory=CostModel)
    use_cost_break_even: bool = True


class TierStore:
    def __init__(self, root, policy: TierPolicy | None = None, *, hot_backend=None,
                 warm_backend=None, cold_backend=None, long_term_backend=None):
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        self.policy = policy or TierPolicy()
        self.control = sqlite3.connect(self.root / "control.db", timeout=30)
        self.control.row_factory = sqlite3.Row
        self.control.execute("PRAGMA journal_mode=WAL")
        self.control.execute("PRAGMA busy_timeout=30000")
        self.control.executescript(_INDEX_SCHEMA)
        self.control.commit()
        self.hot = hot_backend or SqliteBackend(self.root / "hot.db", "hot")
        self.warm = warm_backend or SqliteBackend(self.root / "warm.db", "warm")
        self.cold = cold_backend or SqliteBackend(self.root / "cold.db", "cold")
        self.long_term = long_term_backend or JsonlBackend(self.root / "long_term.jsonl", "long_term")

    def _backend_for(self, tier: str):
        try:
            return {"hot": self.hot, "warm": self.warm, "cold": self.cold,
                    "long_term": self.long_term}[tier]
        except KeyError:
            raise ValueError(f"unknown tier: {tier}") from None

    def _index_block(self, block: Block, tier: str, now: float) -> None:
        self.control.execute(
            "INSERT INTO tier_index(block_id, tier, last_access, access_count, created_at, tokens, session, seq) "
            "VALUES (?, ?, ?, 0, ?, ?, ?, ?)",
            (block.id, tier, now, now, block.tokens, block.session, block.seq),
        )

    def append(self, session: str, role: str, text: str, block_tokens: int = 256,
               tier: str = "hot") -> list[Block]:
        chunks = _split(text, block_tokens)
        if not chunks:
            return []
        now = time.time()
        out: list[Block] = []
        with self.control:
            row = self.control.execute(
                "SELECT next_seq, total_tokens FROM session_state WHERE session = ?", (session,)
            ).fetchone()
            next_seq, total = (row["next_seq"], row["total_tokens"]) if row is not None else (0, 0)
            for i, chunk in enumerate(chunks):
                tokens = estimate_tokens(chunk)
                start = total + sum(estimate_tokens(c) for c in chunks[:i])
                block = Block(
                    id=new_id(), session=session, seq=next_seq, start=start, end=start + tokens,
                    role=role, text=chunk, tier=tier, meta={},
                )
                self._backend_for(tier).put(block)
                self._index_block(block, tier, now)
                out.append(block)
                next_seq += 1
                total += tokens
            self.control.execute(
                "INSERT INTO session_state(session, next_seq, total_tokens) VALUES (?, ?, ?) "
                "ON CONFLICT(session) DO UPDATE SET next_seq=excluded.next_seq, "
                "total_tokens=excluded.total_tokens",
                (session, next_seq, total),
            )
        return out

    def move(self, block_id: str, target_tier: str) -> Block | None:
        if target_tier not in TIERS:
            raise ValueError(f"unknown tier: {target_tier}")
        row = self.control.execute("SELECT tier FROM tier_index WHERE block_id = ?", (block_id,)).fetchone()
        if row is None:
            return None
        source_tier = row["tier"]
        if source_tier == target_tier:
            block = self._backend_for(source_tier).get(block_id)
            if block is not None:
                block.tier = target_tier
            return block
        block = self._backend_for(source_tier).get(block_id)
        if block is None:
            with self.control:
                self.control.execute("DELETE FROM tier_index WHERE block_id = ?", (block_id,))
            return None
        moved = replace(block, tier=target_tier)
        self._backend_for(target_tier).put(moved)
        self._backend_for(source_tier).delete(block_id)
        with self.control:
            self.control.execute("UPDATE tier_index SET tier = ? WHERE block_id = ?", (target_tier, block_id))
        return moved

    def get(self, block_id: str, touch: bool = True) -> Block | None:
        row = self.control.execute(
            "SELECT tier, access_count FROM tier_index WHERE block_id = ?", (block_id,)
        ).fetchone()
        if row is None:
            return None
        tier = row["tier"]
        block = self._backend_for(tier).get(block_id)
        if block is None:
            return None
        if not touch:
            return block
        count = row["access_count"] + 1
        now = time.time()
        if tier != "hot" and count >= self.policy.promote_after_access:
            target = "hot" if self._tokens_in_tier("hot") + block.tokens <= self.policy.hot_tokens else "warm"
            moved = self.move(block_id, target)
            if moved is not None:
                with self.control:
                    self.control.execute(
                        "UPDATE tier_index SET last_access = ?, access_count = ? WHERE block_id = ?",
                        (now, count, block_id),
                    )
                return moved
        with self.control:
            self.control.execute(
                "UPDATE tier_index SET last_access = ?, access_count = ? WHERE block_id = ?",
                (now, count, block_id),
            )
        return block

    def search(self, query, limit=5, session=None, exclude_ids=()) -> list[Block]:
        exclude = set(exclude_ids)
        candidates: list[Block] = []
        per_tier = max(limit * 4, limit)
        for tier in ("warm", "cold", "long_term"):
            backend = self._backend_for(tier)
            try:
                hits = backend.search(query, limit=per_tier, session=session, exclude_ids=tuple(exclude))
            except Exception:
                continue
            candidates.extend(hits)
        query_tokens = set(re.findall(r"\w+", (query or "").lower()))
        scored = []
        seen: set[str] = set()
        for block in candidates:
            if block.id in exclude or block.id in seen:
                continue
            seen.add(block.id)
            words = set(re.findall(r"\w+", block.text.lower()))
            score = len(query_tokens & words)
            scored.append((score, block.seq, block))
        scored.sort(key=lambda item: (-item[0], item[1]))
        return [block for _, _, block in scored[:limit]]

    def hot_blocks(self, session: str | None = None) -> list[Block]:
        return self.blocks_in_tier("hot", session)

    def blocks_in_tier(self, tier: str, session: str | None = None) -> list[Block]:
        if session:
            rows = self.control.execute(
                "SELECT block_id FROM tier_index WHERE tier = ? AND session = ? ORDER BY seq",
                (tier, session),
            ).fetchall()
        else:
            rows = self.control.execute(
                "SELECT block_id FROM tier_index WHERE tier = ? ORDER BY session, seq", (tier,)
            ).fetchall()
        backend = self._backend_for(tier)
        out: list[Block] = []
        for row in rows:
            block = backend.get(row["block_id"])
            if block is not None:
                out.append(block)
        return out

    def tier_of(self, block_id: str) -> str | None:
        row = self.control.execute("SELECT tier FROM tier_index WHERE block_id = ?", (block_id,)).fetchone()
        return row["tier"] if row is not None else None

    def stats(self) -> dict:
        rows = self.control.execute(
            "SELECT tier, COUNT(*) AS n, COALESCE(SUM(tokens), 0) AS t FROM tier_index GROUP BY tier"
        ).fetchall()
        counts = {row["tier"]: {"blocks": row["n"], "tokens": row["t"]} for row in rows}
        for tier in TIERS:
            counts.setdefault(tier, {"blocks": 0, "tokens": 0})
        return {
            "tiers": counts,
            "total_blocks": sum(v["blocks"] for v in counts.values()),
            "total_tokens": sum(v["tokens"] for v in counts.values()),
        }

    def _tokens_in_tier(self, tier: str) -> float:
        row = self.control.execute(
            "SELECT COALESCE(SUM(tokens), 0) AS t FROM tier_index WHERE tier = ?", (tier,)
        ).fetchone()
        return row["t"]

    def _value(self, block: Block, last_access: float, access_count: int) -> float:
        age = max(0.0, time.time() - last_access)
        recency = 1.0 / (1.0 + age / 60.0)
        return access_count * recency + (1000.0 if block.meta.get("pinned") else 0.0)

    def _demotion_key(self, block: Block, last_access: float, access_count: int):
        value = self._value(block, last_access, access_count)
        cost = self.policy.costs.break_even_steps(block.tokens) if self.policy.use_cost_break_even else 0.0
        return (value, cost)

    def evict_hot(self, hot_tokens: int | None = None, recent_tail_tokens: int | None = None) -> list[Block]:
        policy = self.policy
        hot_tokens = policy.hot_tokens if hot_tokens is None else hot_tokens
        recent = policy.recent_tail_tokens if recent_tail_tokens is None else recent_tail_tokens
        hot = self.hot_blocks()
        total = sum(block.tokens for block in hot)
        if total <= hot_tokens:
            return []
        protected: set[str] = set()
        tail = 0
        for block in reversed(hot):
            protected.add(block.id)
            tail += block.tokens
            if tail >= recent:
                break
        meta = {
            row["block_id"]: (row["last_access"], row["access_count"])
            for row in self.control.execute(
                "SELECT block_id, last_access, access_count FROM tier_index WHERE tier = 'hot'"
            )
        }
        candidates = []
        for block in hot:
            if block.id in protected or block.meta.get("pinned"):
                continue
            last_access, access_count = meta.get(block.id, (0.0, 0))
            candidates.append((self._demotion_key(block, last_access, access_count), block))
        moved: list[Block] = []
        for _, block in sorted(candidates, key=lambda item: item[0]):
            if total <= hot_tokens:
                break
            if self.move(block.id, "warm") is not None:
                moved.append(block)
                total -= block.tokens
        if moved:
            self.enforce_capacity(policy)
        return moved

    def enforce_capacity(self, policy: TierPolicy | None = None) -> list[Block]:
        policy = policy or self.policy
        moved: list[Block] = []
        moved.extend(self._demote_to_fit("warm", policy.warm_tokens, "cold"))
        moved.extend(self._demote_to_fit("cold", policy.cold_tokens, "long_term"))
        return moved

    def _demote_to_fit(self, tier: str, budget: int, target: str) -> list[Block]:
        moved: list[Block] = []
        while True:
            blocks = self.blocks_in_tier(tier)
            total = sum(block.tokens for block in blocks)
            if total <= budget:
                break
            meta = {
                row["block_id"]: (row["last_access"], row["access_count"])
                for row in self.control.execute(
                    "SELECT block_id, last_access, access_count FROM tier_index WHERE tier = ?", (tier,)
                )
            }
            candidates = []
            for block in blocks:
                if block.meta.get("pinned"):
                    continue
                last_access, access_count = meta.get(block.id, (0.0, 0))
                candidates.append((self._demotion_key(block, last_access, access_count), block))
            if not candidates:
                break
            _, block = min(candidates, key=lambda item: item[0])
            if self.move(block.id, target) is None:
                break
            moved.append(block)
        return moved

    def pin(self, block_id: str) -> bool:
        block = self.get(block_id, touch=False)
        if block is None:
            return False
        block.meta["pinned"] = True
        self._backend_for(block.tier).put(block)
        return True

    def close(self):
        for backend in (self.hot, self.warm, self.cold):
            backend.close()
        self.control.close()

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        self.close()
        return False


class TieredRCE:
    """RCE session backed by a TierStore instead of a flat hot list + one archive."""

    def __init__(self, store: TierStore, adapter, session: str = "s1",
                 system: str = "You are a helpful assistant.", policy: TierPolicy | None = None):
        self.store = store
        self.adapter = adapter
        self.session = session
        self.system = system
        self.policy = policy or store.policy
        self.stats = {
            "turns": 0,
            "evicted_blocks": 0,
            "recalled_blocks": 0,
            "recalled_tokens": 0,
            "last_context_tokens": 0,
        }
        self.last_recalled: list[Block] = []

    def _append(self, role: str, text: str) -> list[Block]:
        return self.store.append(
            self.session, role, text, block_tokens=self.policy.block_tokens, tier="hot"
        )

    def _maintain(self) -> None:
        evicted = self.store.evict_hot(self.policy.hot_tokens, self.policy.recent_tail_tokens)
        self.stats["evicted_blocks"] += len(evicted)

    def build_messages(self, query: str | None = None) -> tuple[list[dict], list[Block]]:
        self._maintain()
        hot = self.store.hot_blocks(self.session)
        recalled = []
        if query and self.policy.recall_blocks > 0:
            recalled = self.store.search(
                query, limit=self.policy.recall_blocks, session=self.session,
                exclude_ids={block.id for block in hot},
            )
        self.last_recalled = recalled
        messages = [{"role": "system", "content": self.system}]
        for block in recalled:
            messages.append(block.as_message("[recalled from archive] "))
        messages.extend(block.as_message() for block in hot)
        self.stats["recalled_blocks"] += len(recalled)
        self.stats["recalled_tokens"] += sum(block.tokens for block in recalled)
        self.stats["last_context_tokens"] = sum(estimate_tokens(m["content"]) for m in messages)
        return messages, recalled

    def turn(self, user_text: str) -> tuple[str, dict]:
        self._append("user", user_text)
        messages, _recalled = self.build_messages(user_text)
        reply = self.adapter.complete(messages)
        self._append("assistant", reply)
        self._maintain()
        self.stats["turns"] += 1
        return reply, dict(self.stats)