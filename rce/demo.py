"""Runnable demo: a long spec, filler turns, then a question whose answer was evicted.

The test double only answers if the answer paragraph is in the context it is given,
so a correct final answer proves recall, not luck.
"""

from __future__ import annotations

import os
import tempfile

from .blocks import BlockStore
from .core import RCE
from .policy import PolicyConfig
from .sim import PARAGRAPHS, SimulatedAdapter


def main() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        store = BlockStore(os.path.join(tmp, "rce.db"))
        rce = RCE(
            store,
            SimulatedAdapter(),
            cfg=PolicyConfig(block_tokens=64, hot_tokens=110, recent_tokens=60, recall_blocks=3),
        )

        print("turn 1:", rce.turn("SPEC:\n\n" + "\n\n".join(PARAGRAPHS))[0])
        for filler in ("OK.", "Got it.", "Continue.", "Thanks."):
            print(f"filler {filler!r}:", rce.turn(filler)[0])

        in_hot = any("throttle" in block.text for block in rce.hot)
        print(f"hot blocks before question: {len(rce.hot)}; throttle still hot: {in_hot}")

        reply, stats = rce.turn("What is the throttle limit?")
        print("answer:", reply)
        print("stats:", stats)
        print("store:", store.stats())


if __name__ == "__main__":
    main()