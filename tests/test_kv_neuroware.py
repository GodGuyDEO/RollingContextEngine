"""Real NeuroWare block-tier integration tests (ctypes shim + GGUF).

These exercise the actual engine block KV through rce.kv_neuroware, not the
simulator: block vs FIFO generation parity, in-window evict/prefetch restore,
and the assembly-recompute recall path (target + recent tail re-prefilled).

Skipped when the shim or the real model is unavailable. The shim is built by
`sh core/build.sh --all` (libnwkvshim.so).
"""

from __future__ import annotations

import os
import time
import unittest

from rce.blocks import Block
from rce.kv import KVPolicy
from rce.kv_neuroware import (NeuroWareKVEngine, NeuroWareKVBlockManager,
                                 kv_bytes_per_token_for)

LIB = os.environ.get("NWKV_SHIM", "/tmp/libnwkvshim.so")
MODEL = os.path.expanduser(
    os.environ.get(
        "NWKV_MODEL",
        "~/NeuroWeaver/models/qwen2.5-1.5b-instruct-q4_k_m.gguf",
    )
)
BLOCK = 32
N_BLOCKS = 6
WINDOW_BLOCKS = 4
GEN_TOKENS = 12
QA = "Question: what is the throttle limit?\nAnswer:"

_PARAGRAPHS = [
    "The throttle limit for the coolant pump is 82 revolutions per minute.",
    "The cabin pressure sensor was replaced during the evening inspection.",
    "Fuel flow is measured upstream of the manifold valve and logged every second.",
    "The hydraulic accumulator holds nitrogen at two hundred bar when charged.",
    "The avionics bay cooling fan runs at a fixed schedule during climb.",
    "The main battery charger switches to float mode once the pack is full.",
    "The rudder trim servo has a redundant backup actuator on the port side.",
    "The pressurization outflow valve closes automatically above altitude thirty thousand.",
]


def _blocks(engine: NeuroWareKVEngine, ids: list[int], block_size: int) -> list[Block]:
    out = []
    for i in range(0, len(ids), block_size):
        chunk = ids[i:i + block_size]
        out.append(Block(
            id=f"b{i // block_size}", session="s1", seq=i // block_size,
            start=i, end=i + len(chunk), role="user",
            text=engine.decode(chunk), tier="hot", meta={"token_ids": chunk},
        ))
    return out


class _StubStore:
    def __init__(self, blocks: list[Block]):
        self._blocks = {b.id: b for b in blocks}

    def get(self, block_id, touch=True):
        return self._blocks.get(block_id)

    def close(self):
        pass


def _prompt_ids(engine: NeuroWareKVEngine) -> list[int]:
    text = ("\n\n".join(_PARAGRAPHS) + "\n\n") * 2
    return engine.encode(text)


def _qa_ids(engine: NeuroWareKVEngine) -> list[int]:
    return engine.encode(QA)


def _max_rel(a: list[float], b: list[float]) -> float:
    mag = max(abs(x) for x in b) or 1.0
    return max(abs(x - y) / mag for x, y in zip(a, b))


def _new_engine(block_mode: bool, window_tokens: int) -> NeuroWareKVEngine:
    return NeuroWareKVEngine(
        LIB, MODEL, BLOCK, window_tokens,
        block_mode=block_mode, backend="gl", max_pos=1024,
    )


@unittest.skipUnless(os.path.exists(LIB) and os.path.exists(MODEL),
                     "shim/model not built (sh core/build.sh --all)")
class NeuroWareBlockTierTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.probe = _new_engine(True, 1024)
        cls.prompt = _prompt_ids(cls.probe)
        cls.qa = _qa_ids(cls.probe)
        cls.blocks = _blocks(cls.probe, cls.prompt, BLOCK)
        if len(cls.blocks) < N_BLOCKS + 1:
            raise unittest.SkipTest(f"prompt produced only {len(cls.blocks)} blocks")
        cls.blocks = cls.blocks[:N_BLOCKS]
        cls.full_window = len(cls.prompt) + 64
        cls.stream_window = WINDOW_BLOCKS * BLOCK

    @classmethod
    def tearDownClass(cls):
        cls.probe.close()

    def _fill(self, engine: NeuroWareKVEngine, blocks) -> None:
        for b in blocks:
            engine.append_block(b)

    def test_block_matches_fifo_full_context(self):
        """The block tier must reproduce the FIFO tier token-for-token."""
        fifo = _new_engine(False, self.full_window)
        blk = _new_engine(True, self.full_window)
        try:
            self._fill(fifo, self.blocks)
            self._fill(blk, self.blocks)
            a = fifo.generate(self.qa, GEN_TOKENS)
            b = blk.generate(self.qa, GEN_TOKENS)
            self.assertEqual(a, b, "block tier diverged from FIFO on a full-context prompt")
        finally:
            fifo.close()
            blk.close()

    def test_in_window_evict_prefetch_restores_kv(self):
        """Evicting a resident block and prefetching it back must not change the KV."""
        base = _new_engine(True, self.full_window)
        test = _new_engine(True, self.full_window)
        try:
            self._fill(base, self.blocks)
            self._fill(test, self.blocks)

            target = self.blocks[3]
            self.assertEqual(test.get(target.id).state, "resident")
            test.evict_block(target.id)
            self.assertEqual(test.get(target.id).state, "archived")
            test.prefetch_block(target.id)
            self.assertEqual(test.get(target.id).state, "resident")
            self.assertEqual(test.position(), base.position())

            a = base.generate(self.qa, GEN_TOKENS)
            b = test.generate(self.qa, GEN_TOKENS)
            self.assertEqual(a, b, "evict+prefetch changed the KV")
        finally:
            base.close()
            test.close()

    def test_partial_recompute_preserves_kv(self):
        """Evict an in-window target with a resident tail, rebuild it in place.

        The manager's partial path must leave every logit bit-identical: the
        tail stays resident, the target is prefetched from the archive and
        rebuilt with the same resident context, and the position does not move.
        """
        eng = _new_engine(True, self.full_window)
        try:
            kv = eng.kv_bytes_per_token
            mgr = NeuroWareKVBlockManager(_StubStore(self.blocks),
                                         KVPolicy(block_bytes=BLOCK * int(kv),
                                                  min_block_tokens=BLOCK,
                                                  max_block_tokens=BLOCK,
                                                  kv_bytes_per_token=kv),
                                         engine=eng)
            mgr.partial_recompute = True
            for b in self.blocks:
                mgr.ensure(b)
            before = eng.logits()

            target = self.blocks[2]
            mgr.evict(target.id)
            self.assertEqual(eng.get(target.id).state, "archived")
            recalled = mgr.recall(target.id)
            self.assertIsNotNone(recalled)
            self.assertEqual(recalled.state, "resident")
            self.assertEqual(eng.position(), sum(len(b.meta["token_ids"]) for b in self.blocks))

            after = eng.logits()
            self.assertEqual(_max_rel(after, before), 0.0,
                             "partial recompute changed the KV")
        finally:
            eng.close()

    def test_stream_eviction_keeps_recent_resident(self):
        """With a window smaller than the prompt, the block tier archives the old blocks."""
        eng = _new_engine(True, self.stream_window)
        try:
            self._fill(eng, self.blocks)
            res = {b.block_id for b in eng.resident_blocks()}
            arch = {b.block_id for b in eng.archive_blocks()}
            self.assertTrue({b.id for b in self.blocks[-2:]} <= res, "recent blocks should be resident")
            self.assertTrue({b.id for b in self.blocks[:2]} & arch, "old blocks should be archived")
        finally:
            eng.close()

    def test_kv_bytes_per_token_matches_shim(self):
        """Default density must be the measured 1.5B figure, not the 4B default."""
        eng = _new_engine(True, 1024)
        try:
            self.assertAlmostEqual(eng.kv_bytes_per_token, kv_bytes_per_token_for(MODEL), places=3)
            self.assertAlmostEqual(eng.kv_bytes_per_token, 57_344.0, places=3)
            ids = eng.encode(" ".join(["token"] * 256))
            self._fill(eng, _blocks(eng, ids, eng.block_size))
            st = eng.stats_dict()
            self.assertEqual(st["position"], len(ids))
            measured = st["resident_bytes"] / st["position"]
            self.assertAlmostEqual(measured, 57_344.0, delta=57_344 * 0.01)
        finally:
            eng.close()

    def test_assembly_recompute_recall(self):
        """An in-window target with an archived block after it falls back to assembly."""
        eng = _new_engine(True, self.full_window)
        try:
            kv = eng.kv_bytes_per_token
            mgr = NeuroWareKVBlockManager(_StubStore(self.blocks),
                                         KVPolicy(block_bytes=BLOCK * int(kv),
                                                  min_block_tokens=BLOCK,
                                                  max_block_tokens=BLOCK,
                                                  kv_bytes_per_token=kv),
                                         engine=eng)
            for b in self.blocks:
                mgr.ensure(b)
            target = self.blocks[2]
            mgr.evict(target.id)
            mgr.evict(self.blocks[4].id)  # tail hole forces the assembly path
            self.assertEqual(eng.get(target.id).state, "archived")
            self.assertEqual(eng.get(self.blocks[4].id).state, "archived")

            recalled = mgr.recall(target.id)
            self.assertIsNotNone(recalled)
            self.assertEqual(recalled.state, "resident")
            # The assembly is blocks 2..5 (target + the recent tail).
            expected = sum(len(self.blocks[i].meta["token_ids"]) for i in range(2, len(self.blocks)))
            self.assertEqual(eng.position(), expected)

            base = _new_engine(True, self.full_window)
            try:
                self._fill(base, self.blocks[2:])
                a = base.generate(self.qa, GEN_TOKENS)
                b = eng.generate(self.qa, GEN_TOKENS)
                self.assertEqual(a, b, "assembly recompute KV diverged from a fresh prefill")
            finally:
                base.close()
        finally:
            eng.close()

    def test_in_window_recall_prefetch_uses_archive(self):
        """An in-window target is restored from the archive, not recomputed."""
        eng = _new_engine(True, self.full_window)
        try:
            kv = eng.kv_bytes_per_token
            mgr = NeuroWareKVBlockManager(_StubStore(self.blocks),
                                         KVPolicy(block_bytes=BLOCK * int(kv),
                                                  min_block_tokens=BLOCK,
                                                  max_block_tokens=BLOCK,
                                                  kv_bytes_per_token=kv),
                                         engine=eng)
            for b in self.blocks:
                mgr.ensure(b)
            target = self.blocks[2]
            mgr.evict(target.id)
            self.assertEqual(eng.get(target.id).state, "archived")

            t0 = time.perf_counter()
            recalled = mgr.recall(target.id)
            dt = time.perf_counter() - t0
            self.assertEqual(recalled.state, "resident")
            self.assertEqual(eng.stats["prefetched"], 1)
            self.assertEqual(eng.stats["recomputed"], 0)
            self.assertLess(dt, 1.0)  # archive read, not a ~22 s assembly

            base = _new_engine(True, self.full_window)
            try:
                self._fill(base, self.blocks)
                a = base.generate(self.qa, GEN_TOKENS)
                b = eng.generate(self.qa, GEN_TOKENS)
                self.assertEqual(a, b, "prefetch KV diverged from a full-context prefill")
            finally:
                base.close()
        finally:
            eng.close()


if __name__ == "__main__":
    unittest.main()