"""Long-context recall benchmark: real NeuroWare block manager vs the simulator.

Runs the RCE memory loop at the KV-block level: a corpus chunked into the
engine's block size, a hot window that evicts an early target block, then either
recalls it (in-window: prefetch from the archive; tail hole: assembly recompute
of target + the blocks after it) or doesn't (the no-recall control). Correctness
is the deterministic double (it answers only from the messages it is given); the
real engine supplies the KV and the recall timing. The simulator's per-block cost
model runs on the same blocks for the predicted recompute/stream decision and
time.

Usage:
    python3 -m rce.benchmark_neuroware
Requires: /tmp/libnwkvshim.so (sh core/build.sh --all) and the Qwen model.
"""

from __future__ import annotations

import json
import os
import time
from datetime import datetime, timezone
from pathlib import Path

from rce.blocks import Block
from rce.calibration import GL_PREFILL_TPS, GL_TIER_BYTES_PER_SEC
from rce.kv import KVBlockManager, KVPolicy, SimulatedKVEngine
from rce.kv_neuroware import (NeuroWareKVBlockManager, NeuroWareKVEngine,
                                 kv_bytes_per_token_for)
from rce.sim import SimulatedAdapter

LIB = os.environ.get("NWKV_SHIM", "/tmp/libnwkvshim.so")
MODEL = os.path.expanduser(
    os.environ.get(
        "NWKV_MODEL",
        "~/NeuroWeaver/models/qwen2.5-1.5b-instruct-q4_k_m.gguf",
    )
)
BLOCK = 64
N_BLOCKS = 24
HOT_BLOCKS = 8
TARGET_BLOCK = N_BLOCKS - HOT_BLOCKS - 2  # just outside the hot window
KV_PER_TOKEN = kv_bytes_per_token_for(MODEL)
QUERY = "What is the throttle limit?"
TARGET_TEXT = "The throttle limit is 82 percent of nominal flow."
FILLER = (
    "Service note: the secondary test rig holds a nominal volume at a steady "
    "temperature with a routine maintenance interval and a calibration log."
)


class StubStore:
    def __init__(self, blocks: list[Block]):
        self._blocks = {b.id: b for b in blocks}

    def get(self, block_id, touch=True):
        return self._blocks.get(block_id)

    def close(self):
        pass


def _policy() -> KVPolicy:
    return KVPolicy(
        block_bytes=BLOCK * int(KV_PER_TOKEN),
        min_block_tokens=BLOCK,
        max_block_tokens=BLOCK,
        kv_bytes_per_token=KV_PER_TOKEN,
        hot_bytes=1024 * 1024 * 1024,
        prefill_tps=GL_PREFILL_TPS,
        tier_bytes_per_sec=GL_TIER_BYTES_PER_SEC,
    )


def _corpus_ids(engine: NeuroWareKVEngine) -> list[int]:
    filler = engine.encode(FILLER)
    target = engine.encode(TARGET_TEXT)
    head: list[int] = []
    while len(head) < TARGET_BLOCK * BLOCK:
        head.extend(filler)
    head = head[: TARGET_BLOCK * BLOCK]
    tail: list[int] = []
    while len(head) + len(target) + len(tail) < N_BLOCKS * BLOCK:
        tail.extend(filler)
    tail = tail[: N_BLOCKS * BLOCK - len(head) - len(target)]
    return head + target + tail


def _blocks(engine: NeuroWareKVEngine, ids: list[int]) -> list[Block]:
    out = []
    for i in range(0, len(ids), BLOCK):
        chunk = ids[i:i + BLOCK]
        out.append(Block(
            id=f"b{i // BLOCK}", session="s1", seq=i // BLOCK, start=i,
            end=i + len(chunk), role="user", text=engine.decode(chunk),
            tier="hot", meta={"token_ids": chunk},
        ))
    return out


def _build_blocks() -> list[Block]:
    probe = NeuroWareKVEngine(
        LIB, MODEL, BLOCK, 4096, kv_bytes_per_token=KV_PER_TOKEN,
        block_mode=True, backend="gl", max_pos=4096,
    )
    try:
        return _blocks(probe, _corpus_ids(probe))
    finally:
        probe.close()


def _recall_scenario(blocks: list[Block], *, tail_hole: bool, label: str,
                     partial_recompute: bool = False,
                     window: int | None = None) -> dict:
    if window is None:
        window = N_BLOCKS * BLOCK
    engine = NeuroWareKVEngine(
        LIB, MODEL, BLOCK, window, kv_bytes_per_token=KV_PER_TOKEN,
        block_mode=True, backend="gl", max_pos=4096,
    )
    try:
        mgr = NeuroWareKVBlockManager(StubStore(blocks), _policy(), engine=engine)
        mgr.partial_recompute = partial_recompute
        for b in blocks:
            mgr.ensure(b)
        target = blocks[TARGET_BLOCK]
        mgr.evict(target.id)  # the RCE archive holds the target
        if tail_hole:
            # An archived block after the target forces the assembly fallback:
            # prefetch is only safe when the whole tail is resident.
            mgr.evict(blocks[min(TARGET_BLOCK + 2, N_BLOCKS - 1)].id)
        pref = engine.stats["prefetched"]
        rec = engine.stats["recomputed"]
        t0 = time.perf_counter()
        recalled = mgr.recall(target.id)
        recall_s = time.perf_counter() - t0
        path = ("partial" if partial_recompute
                else "prefetch" if engine.stats["prefetched"] > pref
                else "assembly" if engine.stats["recomputed"] > rec else "unknown")
        resident = sorted(mgr.resident_text_blocks(), key=lambda b: b.start)
        messages = [{"role": "user", "content": b.text} for b in resident]
        messages.append({"role": "user", "content": QUERY})
        reply = SimulatedAdapter().complete(messages)
        return {
            "label": label,
            "recall_s": round(recall_s, 4),
            "recall_path": path,
            "target_resident": bool(recalled and recalled.state == "resident"),
            "resident_blocks": len(resident),
            "resident_tokens": sum(len(b.meta.get("token_ids", [])) for b in resident),
            "reply": reply,
            "correct": "82" in reply.lower(),
            "target_in_hot": TARGET_BLOCK >= N_BLOCKS - HOT_BLOCKS,
            "target_recalled": any(b.id == target.id for b in resident),
        }
    finally:
        engine.close()


def _real_scenario(blocks: list[Block]) -> dict:
    """In-window target: restored from the archive (milliseconds), not recomputed."""
    return _recall_scenario(blocks, tail_hole=False, label="in_window_prefetch")


def _assembly_scenario(blocks: list[Block]) -> dict:
    """Tail hole: target is in-window but its tail is not fully resident, so the
    manager falls back to the assembly recompute (the expensive path)."""
    return _recall_scenario(blocks, tail_hole=True, label="tail_hole_assembly")


def _miss_scenario(blocks: list[Block]) -> dict:
    engine = NeuroWareKVEngine(
        LIB, MODEL, BLOCK, N_BLOCKS * BLOCK, kv_bytes_per_token=KV_PER_TOKEN,
        block_mode=True, backend="gl", max_pos=4096,
    )
    try:
        mgr = NeuroWareKVBlockManager(StubStore(blocks), _policy(), engine=engine)
        for b in blocks:
            mgr.ensure(b)
        mgr.evict(blocks[TARGET_BLOCK].id)
        # No recall: only the RCE hot window reaches the model.
        hot = sorted(blocks[N_BLOCKS - HOT_BLOCKS:], key=lambda b: b.start)
        messages = [{"role": "user", "content": b.text} for b in hot]
        messages.append({"role": "user", "content": QUERY})
        reply = SimulatedAdapter().complete(messages)
        return {
            "recall_s": 0.0,
            "recall_path": "miss",
            "target_resident": False,
            "resident_blocks": len(hot),
            "resident_tokens": sum(len(b.meta.get("token_ids", [])) for b in hot),
            "reply": reply,
            "correct": "82" not in reply.lower(),
            "target_in_hot": TARGET_BLOCK >= N_BLOCKS - HOT_BLOCKS,
            "target_recalled": False,
        }
    finally:
        engine.close()


def _simulator_scenario(blocks: list[Block]) -> dict:
    policy = _policy()
    engine = SimulatedKVEngine(policy)
    mgr = KVBlockManager(StubStore(blocks), policy, engine=engine)
    for b in blocks:
        mgr.ensure(b)
    mgr.evict(blocks[TARGET_BLOCK].id)
    kv_id = mgr.by_text[blocks[TARGET_BLOCK].id]
    block = mgr.engine.get(kv_id)
    decision = mgr.cost_model.cheaper(block) if block else "stream"
    per_block_recompute = mgr.cost_model.recompute_time(block) if block else 0.0
    per_block_stream = mgr.cost_model.stream_time(block) if block else 0.0
    predicted = (
        per_block_recompute if decision == "recompute" else per_block_stream
    )
    assembly_sum = 0.0
    for b in blocks[TARGET_BLOCK:]:
        kb = mgr.engine.get(mgr.by_text[b.id])
        if kb is not None:
            assembly_sum += mgr.cost_model.recompute_time(kb)
    mgr.recall(blocks[TARGET_BLOCK].id)
    return {
        "decision": decision,
        "per_block_recompute_s": round(per_block_recompute, 4),
        "per_block_stream_s": round(per_block_stream, 4),
        "predicted_path_s": round(predicted, 4),
        "predicted_assembly_sum_s": round(assembly_sum, 4),
        "sim_recalled": mgr.engine.get(mgr.by_text[blocks[TARGET_BLOCK].id]) is not None,
    }


def main() -> None:
    if not os.path.exists(LIB) or not os.path.exists(MODEL):
        raise SystemExit(f"missing shim/model: {LIB} {MODEL}")
    blocks = _build_blocks()
    real = _real_scenario(blocks)
    partial = _recall_scenario(blocks, tail_hole=False, label="in_window_partial",
                               partial_recompute=True, window=N_BLOCKS * BLOCK + BLOCK)
    asm = _assembly_scenario(blocks)
    miss = _miss_scenario(blocks)
    sim = _simulator_scenario(blocks)

    print(f"blocks={N_BLOCKS} block={BLOCK} hot={HOT_BLOCKS} target={TARGET_BLOCK}")
    print(f"in-window recall : path={real['recall_path']} {real['recall_s']}s "
          f"resident={real['resident_blocks']} blocks/{real['resident_tokens']} tokens "
          f"correct={real['correct']}")
    print(f"in-window partial: path={partial['recall_path']} {partial['recall_s']}s "
          f"resident={partial['resident_blocks']} blocks/{partial['resident_tokens']} tokens "
          f"correct={partial['correct']}")
    print(f"tail-hole recall : path={asm['recall_path']} {asm['recall_s']}s "
          f"assembly={asm['resident_blocks']} blocks/{asm['resident_tokens']} tokens "
          f"correct={asm['correct']}")
    print(f"miss:   correct_miss={miss['correct']} target_recalled={miss['target_recalled']}")
    print(f"simulator: decision={sim['decision']} "
          f"per_block_recompute={sim['per_block_recompute_s']}s "
          f"per_block_stream={sim['per_block_stream_s']}s "
          f"assembly_sum={sim['predicted_assembly_sum_s']}s")
    print(f"assembly vs calibrated simulator assembly-sum: "
          f"{asm['recall_s'] / max(sim['predicted_assembly_sum_s'], 1e-9):.2f}x "
          f"(calibration: {GL_PREFILL_TPS} tok/s prefill, "
          f"{GL_TIER_BYTES_PER_SEC / 1e6:.0f} MB/s tier)")

    out_dir = Path(__file__).resolve().parent.parent / "runs"
    out_dir.mkdir(exist_ok=True)
    out_path = out_dir / f"neuroware_recall_{datetime.now(timezone.utc):%Y%m%dT%H%M%SZ}.json"
    out_path.write_text(json.dumps({
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "config": {
            "block": BLOCK, "n_blocks": N_BLOCKS, "hot_blocks": HOT_BLOCKS,
            "target_block": TARGET_BLOCK, "kv_per_token": KV_PER_TOKEN,
            "model": MODEL, "lib": LIB,
        },
        "recall": real, "assembly": asm, "miss": miss, "simulator": sim,
        "partial": partial,
    }, indent=2))
    print(f"wrote {out_path}", flush=True)
    # The shim's GL backend can leave a non-daemon thread at exit; the work and
    # all engine handles are already closed, so exit directly.
    os._exit(0)


if __name__ == "__main__":
    main()