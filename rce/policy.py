"""Tier policy and the cost model that decides between eviction, prefetch, and recompute."""

from __future__ import annotations

from dataclasses import dataclass

from .blocks import Block, BlockStore


@dataclass
class CostModel:
    prefill_tps: float = 1831.0  # llama.cpp shim placeholder; NeuroWare GL is ~28.4 tok/s (see calibration.py)
    decode_tps: float = 64.0
    kv_bytes_per_token: float = 144_000.0   # ~144 KiB/token fp16, Qwen3-4B-shaped
    tier_bytes_per_sec: float = 20e9        # effective PCIe 4.0 x16

    def recompute_seconds(self, tokens: float) -> float:
        return tokens / self.prefill_tps

    def stream_seconds_per_step(self, tokens: float) -> float:
        return self.kv_bytes_per_token * tokens / self.tier_bytes_per_sec

    def break_even_steps(self, tokens: float) -> float:
        per_step = self.stream_seconds_per_step(tokens)
        return self.recompute_seconds(tokens) / per_step if per_step > 0 else float("inf")


@dataclass
class PolicyConfig:
    block_tokens: int = 256
    hot_tokens: int = 4000
    recent_tokens: int = 1200
    recall_blocks: int = 3


class Policy:
    def __init__(self, store: BlockStore, cfg: PolicyConfig | None = None, costs: CostModel | None = None):
        self.store = store
        self.cfg = cfg or PolicyConfig()
        self.costs = costs or CostModel()

    def trim(self, hot: list[Block]) -> tuple[list[Block], list[Block]]:
        """Evict oldest non-pinned blocks until the hot window fits, protecting a recent tail."""
        if not hot:
            return [], []
        total = sum(b.tokens for b in hot)
        if total <= self.cfg.hot_tokens:
            return hot, []

        tail: list[Block] = []
        tail_tokens = 0
        for b in reversed(hot):
            tail.append(b)
            tail_tokens += b.tokens
            if tail_tokens >= self.cfg.recent_tokens:
                break
        tail_ids = {b.id for b in tail}

        kept = list(hot)
        evicted: list[Block] = []
        for b in hot:
            if sum(x.tokens for x in kept) <= self.cfg.hot_tokens:
                break
            if b.id in tail_ids or b.meta.get("pinned"):
                continue
            kept.remove(b)
            evicted.append(b)
        return kept, evicted

    def recall(self, session: str, query: str, exclude_ids: set[str], k: int | None = None) -> list[Block]:
        k = self.cfg.recall_blocks if k is None else k
        if k <= 0:
            return []
        rows = self.store.search(query, limit=k * 3, session=session, exclude_ids=tuple(exclude_ids))
        out: list[Block] = []
        for row in rows:
            block = self.store.get(row["id"])
            if block is not None:
                out.append(block)
            if len(out) >= k:
                break
        return out