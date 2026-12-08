"""End-to-end: the real NeuroWare engine behind RCE.turn.

Runs the RCE memory loop (evict the spec blocks, recall the throttle block)
against the real shim + Qwen 2.5 1.5B, then the same with recall disabled as a
control. The recall case must answer from the recalled throttle block.
"""

from __future__ import annotations

import os
import sys
import tempfile

from .blocks import BlockStore
from .core import RCE
from .kv_neuroware import NeuroWareKVEngine
from .neuro_adapter import NeuroWareAdapter
from .policy import PolicyConfig
from .sim import PARAGRAPHS

LIB = os.environ.get("NWKV_SHIM", "/tmp/libnwkvshim.so")
MODEL = os.path.expanduser(
    os.environ.get(
        "NWKV_MODEL",
        "~/NeuroWeaver/models/qwen2.5-1.5b-instruct-q4_k_m.gguf",
    )
)


def run(engine: NeuroWareKVEngine, recall_blocks: int) -> tuple[str, dict, bool]:
    with tempfile.TemporaryDirectory() as tmp:
        store = BlockStore(os.path.join(tmp, "rce.db"))
        rce = RCE(
            store,
            NeuroWareAdapter(engine, max_new_tokens=64),
            cfg=PolicyConfig(block_tokens=64, hot_tokens=110, recent_tokens=60,
                             recall_blocks=recall_blocks),
        )
        rce.turn("SPEC:\n\n" + "\n\n".join(PARAGRAPHS) + "\n\nReply with OK.")
        in_hot = any("throttle" in block.text for block in rce.hot)
        reply, stats = rce.turn("What is the throttle limit?")
        return reply, stats, in_hot


def main() -> None:
    if not os.path.exists(LIB) or not os.path.exists(MODEL):
        raise SystemExit(f"missing shim/model: {LIB} {MODEL}")
    engine = NeuroWareKVEngine(
        LIB, MODEL, 64, 4096,
        block_mode=True, backend="gl", max_pos=4096,
    )
    try:
        for recall_blocks in (3, 0):
            reply, stats, in_hot = run(engine, recall_blocks)
            print(f"recall_blocks={recall_blocks} throttle_in_hot={in_hot} "
                  f"evicted={stats['evicted_blocks']} recalled={stats['recalled_blocks']}")
            print(f"answer: {reply!r}")
            print(f"has_82: {'82' in reply.lower()}")
            print()
    finally:
        engine.close()
    sys.stdout.flush()
    os._exit(0)


if __name__ == "__main__":
    main()