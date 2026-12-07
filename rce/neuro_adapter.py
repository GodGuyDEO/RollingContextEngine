"""Real NeuroWare engine adapter for RCE.turn.

RCE passes the hot + recalled messages; the adapter tokenizes the assembled
context, resets the real engine's KV, prefills the assembly (the recall path:
the recalled blocks outside the live window are re-prefilled with the recent
tail) and generates greedily. This is the assembly-recompute path the benchmark
measured; the RCE's hot/archive/recall policy decides what goes into the prompt.
"""

from __future__ import annotations

import re

from .kv_neuroware import NeuroWareKVEngine


class NeuroWareAdapter:
    def __init__(self, engine: NeuroWareKVEngine, max_new_tokens: int = 128,
                 scripted: dict[str, str] | None = None):
        self.engine = engine
        self.max_new_tokens = int(max_new_tokens)
        self.scripted = scripted or {}
        self.last_prompt_tokens = 0
        self.log: list[int] = []

    def complete(self, messages: list[dict]) -> str:
        if messages and messages[-1].get("content") in self.scripted:
            # Count the assembly the turn would prefill; skip the forward pass.
            text = "\n\n".join(str(m.get("content", "")) for m in messages)
            ids = self.engine.encode(text)
            self.last_prompt_tokens = len(ids)
            self.log.append(self.last_prompt_tokens)
            return self.scripted[messages[-1]["content"]]
        text = "\n\n".join(str(m.get("content", "")) for m in messages)
        ids = self.engine.encode(text)
        self.engine.reset()
        out = self.engine.generate(ids, self.max_new_tokens)
        self.last_prompt_tokens = len(ids)
        self.log.append(self.last_prompt_tokens)
        return self.engine.decode(out)


class NeuroWareRollingAdapter:
    """Rolling hot-tail: the engine keeps the RCE hot window; non-recall turns
    append only the new query, recalls rebuild the assembly (target + hot tail).

    The engine window must cover the assembly (hot + recalled). After each
    non-recall turn the adapter evicts the engine blocks before the RCE hot
    start, so the slab holds exactly the recent context the RCE would send.
    """

    RECALL_PREFIX = "[recalled from archive] "

    def __init__(self, engine: NeuroWareKVEngine, hot_tokens: int, recall_blocks: int,
                 block_tokens: int, max_new_tokens: int = 64,
                 scripted: dict[str, str] | None = None):
        self.engine = engine
        self.hot_tokens = int(hot_tokens)
        self.recall_blocks = int(recall_blocks)
        self.block_tokens = int(block_tokens)
        self.max_new_tokens = int(max_new_tokens)
        # Test-harness only: reply without generating for these exact user turns,
        # so a weak model cannot poison the hot window with its own rambling.
        # The prompt tokens and the KV append are identical to a real generation.
        self.scripted = scripted or {}
        self.kv_ids: list[int] = []
        self.hot_start = 0
        self.last_prompt_tokens = 0
        self.log: list[int] = []

    def _parse(self, messages: list[dict]) -> tuple[str, list[str], list[str]]:
        system = str(messages[0].get("content", "")) if messages else ""
        recalled, hot = [], []
        for m in messages[1:]:
            content = str(m.get("content", ""))
            if content.startswith(self.RECALL_PREFIX):
                recalled.append(content[len(self.RECALL_PREFIX):])
            else:
                hot.append(content)
        return system, recalled, hot

    def _encode_seq(self, parts: list[str]) -> list[int]:
        ids: list[int] = []
        for i, part in enumerate(parts):
            if i:
                ids.extend(self.engine.encode("\n\n"))
            ids.extend(self.engine.encode(part))
        return ids

    def complete(self, messages: list[dict]) -> str:
        system, recalled, hot = self._parse(messages)
        hot_texts = hot
        hot_ids = [self.engine.encode(c) for c in hot]
        new_query = hot_ids[-1] if hot_ids else []
        hot_text = re.sub(r"\s+", "", "".join(hot_texts[:-1]))
        decoded = re.sub(r"\s+", "", self.engine.decode(self.kv_ids))
        rolling = bool(self.kv_ids) and not recalled and bool(hot_text) and decoded.endswith(hot_text)
        scripted = self.scripted.get(hot[-1]) if hot else None

        if rolling:
            out = (self.engine.encode(scripted) if scripted is not None
                   else self.engine.generate(new_query, self.max_new_tokens))
            self.kv_ids = self.kv_ids + new_query + out
            self.last_prompt_tokens = len(new_query)
            self._evict_before(self.hot_start)
        else:
            head = [system] + recalled
            head_ids = self._encode_seq(head)
            sep_ids = self.engine.encode("\n\n")
            self.hot_start = len(head_ids) + (len(sep_ids) if head_ids else 0)
            assembly = self._encode_seq([system] + recalled + hot)
            self.engine.reset()
            out = (self.engine.encode(scripted) if scripted is not None
                   else self.engine.generate(assembly, self.max_new_tokens))
            self.kv_ids = assembly + out
            self.last_prompt_tokens = len(assembly)
        self.log.append(self.last_prompt_tokens)
        return self.engine.decode(out)

    def _evict_before(self, hot_start: int) -> None:
        for start in self.engine.resident_starts():
            if start + self.engine.block_size <= hot_start:
                self.engine.evict_start(start)