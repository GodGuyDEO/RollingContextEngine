"""Deterministic test double: answers from the context it is given.

Finds the corpus paragraph most similar to the latest question and returns it only
if that paragraph is actually present in the messages. If eviction dropped it and
recall did not put it back, the answer is "I don't know." That makes the memory
loop observable without a model.
"""

from __future__ import annotations

import re

from .adapter import Capabilities

PARAGRAPHS = [
    "The throttle limit is 82 percent of nominal flow.",
    "The purge valve cycles every 47 seconds.",
    "The backup battery holds charge for 90 minutes.",
    "The coolant loop uses a 50/50 propylene glycol mix.",
    "The firmware version is 4.2.1, build 118.",
    "The maximum operating altitude is 4,200 meters.",
    "The radio beacon transmits on 243.75 megahertz.",
    "The landing gear retracts in 1.8 seconds.",
    "The motor current limit is 32 amps.",
    "The hull material is carbon fiber over aluminum foam.",
    "The emergency release is guarded by a dual-key switch.",
    "The self-test runs on every boot and takes 12 seconds.",
]

_STOP = {"what", "is", "the", "does", "was", "are", "how", "many", "much", "which", "who", "and", "of"}


def _words(text: str) -> set[str]:
    return {w for w in re.findall(r"\w+", text.lower()) if w not in _STOP}


class SimulatedAdapter:
    name = "simulated"
    capabilities = Capabilities(max_context_tokens=100_000, kv_ops="none")

    def __init__(self, paragraphs: list[str] | None = None):
        self.paragraphs = paragraphs or PARAGRAPHS
        self._spec_seen = False

    def complete(self, messages: list[dict], max_tokens: int = 512) -> str:
        users = [
            m["content"]
            for m in messages
            if m["role"] == "user" and not m["content"].startswith("[recalled from archive]")
        ]
        if not self._spec_seen and any("SPEC:" in m["content"] for m in messages if m["role"] == "user"):
            self._spec_seen = True
            return "Spec loaded."
        if not users:
            return "Understood."
        last = users[-1]
        if len(last) < 10:
            return "Understood."

        context = "\n".join(m["content"] for m in messages)
        query_words = _words(last)
        best, best_score = None, 0
        for paragraph in self.paragraphs:
            score = len(query_words & _words(paragraph))
            if score > best_score:
                best, best_score = paragraph, score
        if best is not None and best_score >= 2 and best in context:
            return best
        return "I don't know."