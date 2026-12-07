"""Tests for the tier ladder: backends, movement, promotion, recall, TieredRCE."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from rce.blocks import Block
from rce.sim import PARAGRAPHS, SimulatedAdapter
from rce.tiers import JsonlBackend, MemoryBackend, SqliteBackend, TierPolicy, TierStore, TieredRCE


def spec_text() -> str:
    return "SPEC:\n\n" + "\n\n".join(PARAGRAPHS)


def paragraphs(count: int, prefix: str = "Service note") -> list[str]:
    return [
        f"{prefix} {i:03d}: the secondary test rig holds {10 + i % 17} liters at "
        f"{15 + i % 17} degrees and a maintenance interval of {5 + i % 9} hours."
        for i in range(count)
    ]


class BackendTests(unittest.TestCase):
    def test_memory_backend(self):
        backend = MemoryBackend()
        block = Block(id="b1", session="s", seq=0, start=0, end=10, role="user",
                      text="alpha beta", tier="hot", meta={})
        backend.put(block)
        self.assertEqual(backend.get("b1").text, "alpha beta")
        self.assertEqual(backend.search("alpha", limit=3)[0].id, "b1")
        self.assertTrue(backend.delete("b1"))
        self.assertIsNone(backend.get("b1"))

    def test_sqlite_backend_fts(self):
        with tempfile.TemporaryDirectory() as tmp:
            backend = SqliteBackend(Path(tmp) / "b.db", "cold")
            block = Block(id="b1", session="s", seq=0, start=0, end=10, role="user",
                          text="alpha beta", tier="cold", meta={})
            backend.put(block)
            self.assertEqual(backend.get("b1").text, "alpha beta")
            self.assertEqual(backend.search("beta", limit=3)[0].id, "b1")
            self.assertTrue(backend.delete("b1"))
            self.assertIsNone(backend.get("b1"))

    def test_jsonl_put_get_delete_search(self):
        with tempfile.TemporaryDirectory() as tmp:
            backend = JsonlBackend(Path(tmp) / "long.jsonl")
            block = Block(id="b1", session="s", seq=0, start=0, end=10, role="user",
                          text="alpha beta", tier="long_term", meta={})
            backend.put(block)
            self.assertEqual(backend.get("b1").text, "alpha beta")
            self.assertEqual(backend.search("alpha", limit=3)[0].id, "b1")
            self.assertTrue(backend.delete("b1"))
            self.assertIsNone(backend.get("b1"))
            self.assertFalse(backend.delete("b1"))


class TierMovementTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.policy = TierPolicy(
            block_tokens=32, hot_tokens=120, warm_tokens=10000, cold_tokens=10000,
            recent_tail_tokens=40, promote_after_access=99, use_cost_break_even=False,
        )
        self.store = TierStore(self.root, policy=self.policy)
        self.addCleanup(self.store.close)

    def test_hot_evicts_to_warm_and_keeps_recent_tail(self):
        blocks = self.store.append("s1", "user", "\n\n".join(paragraphs(12)),
                                  block_tokens=32, tier="hot")
        self.assertGreater(len(blocks), 3)
        before = self.store.stats()
        self.assertGreater(before["tiers"]["hot"]["tokens"], self.policy.hot_tokens)
        moved = self.store.evict_hot(self.policy.hot_tokens, self.policy.recent_tail_tokens)
        self.assertGreater(len(moved), 0)
        after = self.store.stats()
        self.assertLessEqual(after["tiers"]["hot"]["tokens"], self.policy.hot_tokens)
        self.assertGreater(after["tiers"]["warm"]["blocks"], 0)
        hot = self.store.hot_blocks("s1")
        self.assertEqual(hot[-1].seq, max(block.seq for block in blocks))

    def test_seq_stays_monotonic_across_append_calls(self):
        first = self.store.append("s1", "user", "\n\n".join(paragraphs(20)),
                                 block_tokens=32, tier="hot")
        second = self.store.append("s1", "user", "the next turn", block_tokens=32, tier="hot")
        hot = self.store.hot_blocks("s1")
        seqs = [block.seq for block in hot]
        self.assertEqual(seqs, sorted(seqs))
        self.assertEqual(seqs, list(range(len(seqs))))
        self.assertEqual(hot[-1].id, second[-1].id)
        self.assertEqual({block.seq for block in first}, set(range(len(first))))

    def test_capacity_demotes_warm_to_cold_to_long_term(self):
        policy = TierPolicy(
            block_tokens=32, hot_tokens=100000, warm_tokens=160, cold_tokens=160,
            recent_tail_tokens=0, promote_after_access=99, use_cost_break_even=False,
        )
        store = TierStore(Path(self.tmp.name) / "cap", policy=policy)
        self.addCleanup(store.close)
        blocks = store.append("s1", "user", "\n\n".join(paragraphs(20)),
                             block_tokens=32, tier="hot")
        for block in list(store.hot_blocks("s1")):
            store.move(block.id, "warm")
        store.enforce_capacity(policy)
        stats = store.stats()
        self.assertLessEqual(stats["tiers"]["warm"]["tokens"], policy.warm_tokens)
        self.assertLessEqual(stats["tiers"]["cold"]["tokens"], policy.cold_tokens)
        self.assertGreater(stats["tiers"]["long_term"]["blocks"], 0)

    def test_pinned_block_stays_hot(self):
        blocks = self.store.append("s1", "user", "\n\n".join(paragraphs(12)),
                                  block_tokens=32, tier="hot")
        oldest = min(blocks, key=lambda block: block.seq)
        self.assertTrue(self.store.pin(oldest.id))
        moved = self.store.evict_hot(self.policy.hot_tokens, self.policy.recent_tail_tokens)
        self.assertIn(oldest.id, [block.id for block in self.store.hot_blocks("s1")])
        self.assertNotIn(oldest.id, [block.id for block in moved])


class TierRecallTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)

    def test_recall_cross_tiers_and_get_promotes(self):
        policy = TierPolicy(
            block_tokens=64, hot_tokens=100000, warm_tokens=100000, cold_tokens=100000,
            recent_tail_tokens=0, promote_after_access=2, use_cost_break_even=False,
        )
        store = TierStore(Path(self.tmp.name) / "recall", policy=policy)
        self.addCleanup(store.close)
        blocks = store.append("s1", "user", spec_text(), block_tokens=64, tier="hot")
        throttle = next(block for block in blocks if "throttle limit is 82" in block.text)
        motor = next(block for block in blocks if "motor current limit is 32" in block.text)
        store.move(throttle.id, "cold")
        store.move(motor.id, "warm")

        hits = store.search("throttle limit motor current limit", limit=5, session="s1", exclude_ids=())
        ids = {block.id for block in hits}
        self.assertIn(throttle.id, ids)
        self.assertIn(motor.id, ids)

        first = store.get(throttle.id)
        self.assertEqual(first.tier, "cold")
        second = store.get(throttle.id)
        self.assertEqual(second.tier, "hot")
        self.assertEqual(second.text, throttle.text)
        self.assertEqual(store.get(motor.id).tier, "warm")

    def test_persists_across_reopen(self):
        root = Path(self.tmp.name) / "persist"
        policy = TierPolicy(
            block_tokens=64, hot_tokens=100000, warm_tokens=100000, cold_tokens=100000,
            recent_tail_tokens=0, promote_after_access=99,
        )
        store = TierStore(root, policy=policy)
        blocks = store.append("s1", "user", spec_text(), block_tokens=64, tier="hot")
        target = next(block for block in blocks if "throttle limit is 82" in block.text)
        store.move(target.id, "cold")
        store.close()
        reopened = TierStore(root, policy=policy)
        self.addCleanup(reopened.close)
        self.assertEqual(reopened.tier_of(target.id), "cold")
        self.assertEqual(reopened.get(target.id).text, target.text)
        self.assertGreater(reopened.stats()["total_blocks"], 0)

    def test_search_filters_session(self):
        policy = TierPolicy(
            block_tokens=64, hot_tokens=100000, warm_tokens=100000, cold_tokens=100000,
            recent_tail_tokens=0, promote_after_access=99,
        )
        store = TierStore(Path(self.tmp.name) / "session", policy=policy)
        self.addCleanup(store.close)
        store.append("s1", "user", "the alpha valve is closed", block_tokens=64, tier="hot")
        store.append("s2", "user", "the beta pump is open", block_tokens=64, tier="hot")
        for block in store.blocks_in_tier("hot", "s1") + store.blocks_in_tier("hot", "s2"):
            store.move(block.id, "cold")

        hits = store.search("alpha", limit=5, session="s1", exclude_ids=())
        self.assertTrue(hits)
        self.assertTrue(all(block.session == "s1" for block in hits))
        self.assertFalse(any("beta" in block.text for block in hits))


class TieredRCEToolsTests(unittest.TestCase):
    def test_tiered_rce_evicts_and_recalls(self):
        with tempfile.TemporaryDirectory() as tmp:
            policy = TierPolicy(
                block_tokens=64, hot_tokens=110, warm_tokens=100000, cold_tokens=100000,
                recent_tail_tokens=60, promote_after_access=99, use_cost_break_even=False,
            )
            store = TierStore(tmp, policy=policy)
            self.addCleanup(store.close)
            rce = TieredRCE(store, SimulatedAdapter(), policy=policy)
            rce.turn(spec_text())
            for filler in ("OK.", "Got it.", "Continue.", "Thanks."):
                rce.turn(filler)
            self.assertFalse(any("throttle limit is 82" in block.text for block in store.hot_blocks("s1")))

            reply, stats = rce.turn("What is the throttle limit?")
            self.assertIn("82 percent", reply)
            self.assertGreater(stats["evicted_blocks"], 0)
            self.assertGreater(stats["recalled_blocks"], 0)