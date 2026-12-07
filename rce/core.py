"""RCE session: ingest turns, keep a hot block list, recall from the archive, call the engine."""

from __future__ import annotations

from .blocks import Block, BlockStore, estimate_tokens
from .policy import CostModel, Policy, PolicyConfig


class RCE:
    def __init__(
        self,
        store: BlockStore,
        adapter,
        session: str = "s1",
        system: str = "You are a helpful assistant.",
        cfg: PolicyConfig | None = None,
        costs: CostModel | None = None,
        policy: Policy | None = None,
    ):
        self.store = store
        self.adapter = adapter
        self.session = session
        self.system = system
        self.policy = policy or Policy(store, cfg=cfg, costs=costs)
        self.hot: list[Block] = []
        self.last_messages: list[dict] = []
        self.last_recalled: list[Block] = []
        self.stats = {
            "turns": 0,
            "evicted_blocks": 0,
            "recalled_blocks": 0,
            "recalled_tokens": 0,
            "last_context_tokens": 0,
        }

    def _append(self, role: str, text: str) -> list[Block]:
        blocks = self.store.append(
            self.session, role, text, block_tokens=self.policy.cfg.block_tokens
        )
        self.hot.extend(blocks)
        return blocks

    def _trim(self) -> None:
        kept, evicted = self.policy.trim(self.hot)
        for block in evicted:
            self.store.set_tier(block.id, "archive")
        self.hot = kept
        self.stats["evicted_blocks"] += len(evicted)

    def build_messages(self, query: str | None = None) -> tuple[list[dict], list[Block]]:
        self._trim()
        recalled = []
        if query:
            recalled = self.policy.recall(self.session, query, {b.id for b in self.hot})
        messages = [{"role": "system", "content": self.system}]
        # Recalled blocks go before the hot transcript so the last message is the
        # current user turn. Some engines reject two or more trailing assistant
        # messages; the hot list always ends with the current user message here.
        for block in recalled:
            messages.append(block.as_message("[recalled from archive] "))
        messages.extend(b.as_message() for b in self.hot)
        self.stats["recalled_blocks"] += len(recalled)
        self.stats["recalled_tokens"] += sum(b.tokens for b in recalled)
        self.stats["last_context_tokens"] = sum(estimate_tokens(m["content"]) for m in messages)
        self.last_messages = messages
        self.last_recalled = recalled
        return messages, recalled

    def turn(self, user_text: str) -> tuple[str, dict]:
        self._append("user", user_text)
        messages, _recalled = self.build_messages(user_text)
        reply = self.adapter.complete(messages)
        self._append("assistant", reply)
        self._trim()
        self.stats["turns"] += 1
        return reply, dict(self.stats)