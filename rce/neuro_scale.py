"""Rolling hot-tail at scale: prefill cost per turn, recall vs miss, real model.

Runs the RCE loop with the rolling adapter (non-recall turns append only the new
query; recalls rebuild the assembly) against the assembly-reset adapter and a
no-recall control, all on the real shim + Qwen 2.5 1.5B. The prefill log is the
hot-tail evidence: non-recall turns should cost one new query, not the hot.
"""

from __future__ import annotations

import datetime
import json
import os
import tempfile

from .blocks import BlockStore
from .core import RCE
from .kv_neuroware import NeuroWareKVEngine
from .neuro_adapter import NeuroWareAdapter, NeuroWareRollingAdapter
from .policy import PolicyConfig
from .sim import PARAGRAPHS

LIB = os.environ.get("NWKV_SHIM", "/tmp/libnwkvshim.so")
MODEL = os.path.expanduser(
    os.environ.get(
        "NWKV_MODEL",
        "~/NeuroWeaver/models/qwen2.5-1.5b-instruct-q4_k_m.gguf",
    )
)
BLOCK = 64
HOT = 110
RECENT = 60
FILLERS = ("OK.", "Got it.", "Continue.", "Thanks.", "Proceed.", "Understood.")
QUESTION = "What is the throttle limit?"
SPEC_TURN = "SPEC:\n\n" + "\n\n".join(PARAGRAPHS) + "\n\nReply with OK."


def scripted_replies() -> dict[str, str]:
    """Filler/spec turns get a fixed reply so the 1.5B cannot ramble into the hot.

    Only the question turn is generated; the prefill it pays for is identical
    either way, and the e2e covers real generation.
    """
    return {SPEC_TURN: "OK.", **{f: "OK." for f in FILLERS}}
# Must cover the largest assembly the recall cases send: the hot window +
# all recalled blocks + recent margin. The recalled blocks are the ones the
# engine's contiguous slab must hold across the whole prompt.
ENGINE_WINDOW = HOT + 6 * BLOCK + RECENT + 128  # 682 for recall_blocks=6


def run(engine: NeuroWareKVEngine, recall_blocks: int, kind: str,
        scripted: dict[str, str] | None = None):
    with tempfile.TemporaryDirectory() as tmp:
        store = BlockStore(os.path.join(tmp, "rce.db"))
        if kind == "rolling":
            adapter = NeuroWareRollingAdapter(
                engine, HOT, recall_blocks, BLOCK, max_new_tokens=64, scripted=scripted
            )
        else:
            adapter = NeuroWareAdapter(engine, max_new_tokens=64, scripted=scripted)
        rce = RCE(
            store,
            adapter,
            cfg=PolicyConfig(block_tokens=BLOCK, hot_tokens=HOT, recent_tokens=RECENT,
                             recall_blocks=recall_blocks),
        )
        rce.turn(SPEC_TURN)
        for filler in FILLERS:
            rce.turn(filler)
        in_hot = any("throttle" in block.text for block in rce.hot)
        reply, stats = rce.turn(QUESTION)
        return reply, stats, adapter.log, in_hot


def main() -> None:
    if not os.path.exists(LIB) or not os.path.exists(MODEL):
        raise SystemExit(f"missing shim/model: {LIB} {MODEL}")
    engine = NeuroWareKVEngine(
        LIB, MODEL, BLOCK, ENGINE_WINDOW,
        block_mode=True, backend="gl", max_pos=4096,
    )
    scripted = scripted_replies()
    cases = []
    try:
        for kind, recall_blocks in (("rolling", 6), ("assembly", 6), ("rolling", 0)):
            reply, stats, log, in_hot = run(engine, recall_blocks, kind, scripted)
            case = {
                "kind": kind, "recall_blocks": recall_blocks,
                "throttle_in_hot": in_hot,
                "evicted_blocks": stats["evicted_blocks"],
                "recalled_blocks": stats["recalled_blocks"],
                "prefill_per_turn": log,
                "prefill_total": sum(log),
                "assembly_turns": sum(1 for x in log if x > HOT),
                "answer_has_82": "82" in reply.lower(),
                "answer": reply,
            }
            cases.append(case)
            print(f"case={kind:8s} recall_blocks={recall_blocks} throttle_in_hot={in_hot} "
                  f"evicted={stats['evicted_blocks']} recalled={stats['recalled_blocks']}")
            print(f"  prefill/turn={log}")
            print(f"  prefill_total={sum(log)} assembly_recompute_turns="
                  f"{sum(1 for x in log if x > HOT)}")
            print(f"  answer_has_82={case['answer_has_82']} answer={reply!r}")
            print()
    finally:
        engine.close()

    os.makedirs("runs", exist_ok=True)
    ts = datetime.datetime.now(datetime.timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    path = os.path.join("runs", f"neuro_scale_{ts}.json")
    with open(path, "w") as f:
        json.dump({"timestamp": ts, "lib": LIB, "model": MODEL, "block": BLOCK,
                   "hot": HOT, "recent": RECENT, "engine_window": ENGINE_WINDOW,
                   "cases": cases}, f, indent=1)
    print(f"evidence: {path}", flush=True)
    # The shim's GL backend can leave a non-daemon thread at exit; all handles
    # are closed, so exit directly like the recall benchmark does.
    os._exit(0)


if __name__ == "__main__":
    main()