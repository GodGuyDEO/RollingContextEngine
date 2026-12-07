"""Tests for the KV block contract, the simulated engine, and block-size policy."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from rce.blocks import Block
from rce.kv import KVCostModel, KVBlock, KVBlockManager, KVPolicy, SimulatedKVEngine
from rce.policy import CostModel
from rce.sim import PARAGRAPHS, SimulatedAdapter
from rce.tiers import TierPolicy, TierStore

_SEQ = 0


def make_block(tokens: int, prefix: str = "b") -> Block:
    global _SEQ
    _SEQ += 1
    text = "x" * (4 * tokens)
    return Block(id=f"{prefix}-{_SEQ}", session="s1", seq=_SEQ, start=0, end=0,
                 role="user", text=text, tier="hot", meta={})


def kv_policy(**kwargs) -> KVPolicy:
    kwargs.setdefault("hot_bytes", 2_500_000)
    return KVPolicy(kv_bytes_per_token=1000, block_bytes=1024, min_block_tokens=1,
                   max_block_tokens=1024, **kwargs)


class BlockSizeTests(unittest.TestCase):
    def test_block_size_follows_kv_bytes_not_parameter_count(self):
        policy = KVPolicy(block_bytes=8 * 1024 * 1024, min_block_tokens=16, max_block_tokens=512)
        moe = policy.block_tokens_for(131_072)      # 1B OLMoE, 16 heads, no GQA
        qwen = policy.block_tokens_for(144_000)      # 35B with GQA
        small = policy.block_tokens_for(12_000)      # small GQA model
        self.assertEqual(moe, 64)
        self.assertEqual(qwen, 58)
        self.assertEqual(small, 512)                 # max clamp
        self.assertGreater(moe, qwen)                # KV/token, not parameter count
        self.assertGreater(small, moe)
        self.assertLessEqual(moe * 131_072, 8 * 1024 * 1024)
        self.assertLessEqual(qwen * 144_000, 8 * 1024 * 1024)


class CostModelTests(unittest.TestCase):
    def test_per_token_path_and_overhead(self):
        costs = CostModel(prefill_tps=1831.0, kv_bytes_per_token=144_000.0, tier_bytes_per_sec=20e9)
        vc = KVCostModel(costs, block_overhead_s=0.001)
        small = KVBlock(id="k1", block_id="b1", token_start=0, token_end=58, tokens=58,
                        kv_bytes=58 * 144_000)
        large = KVBlock(id="k2", block_id="b2", token_start=0, token_end=512, tokens=512,
                        kv_bytes=512 * 144_000)
        self.assertEqual(vc.per_token_path, "stream")
        self.assertEqual(vc.cheaper(small), "stream")
        self.assertEqual(vc.cheaper(large), "stream")
        self.assertLess(vc.stream_time(large) / large.tokens, vc.stream_time(small) / small.tokens)
        self.assertGreater(vc.recompute_time(small), vc.stream_time(small))
        self.assertGreater(vc.overhead_per_token(58), vc.overhead_per_token(512))


class SimulatedEngineTests(unittest.TestCase):
    def test_window_evicts_to_archive(self):
        engine = SimulatedKVEngine(kv_policy(hot_bytes=5_000_000))
        blocks = [engine.append_block(make_block(1000, f"a{i}")) for i in range(6)]
        self.assertEqual(len(engine.resident_blocks()), 5)
        self.assertEqual(len(engine.archive_blocks()), 1)
        self.assertLessEqual(sum(b.kv_bytes for b in engine.resident_blocks()), 5_000_000)
        self.assertEqual(blocks[0].state, "archived")
        self.assertEqual(blocks[-1].state, "resident")
        self.assertEqual(engine.stats["appended"], 6)
        self.assertEqual(engine.stats["evicted"], 1)
        self.assertEqual(engine.stats_dict()["archive_bytes"], 1_000_000)

    def test_prefetch_recompute_and_text_recompute(self):
        engine = SimulatedKVEngine(kv_policy())
        blocks = [engine.append_block(make_block(1000, f"p{i}")) for i in range(3)]
        self.assertEqual(len(engine.resident_blocks()), 2)
        self.assertEqual(len(engine.archive_blocks()), 1)
        self.assertEqual(blocks[0].state, "archived")

        self.assertEqual(engine.prefetch_block(blocks[0].id).state, "resident")
        self.assertEqual(engine.stats["prefetched"], 1)
        self.assertEqual(engine.stats["evicted"], 2)  # initial + one to make room
        self.assertEqual(engine.stats_dict()["resident_bytes"], 2_000_000)

        engine.evict_block(blocks[0].id)
        self.assertEqual(engine.recompute_block(blocks[0].id).state, "resident")
        self.assertEqual(engine.stats["recomputed"], 1)

        new_block = engine.recompute_text_block(make_block(700, "new"))
        self.assertIsNotNone(new_block)
        self.assertEqual(engine.stats["recomputed"], 2)
        self.assertEqual(engine.prefix_match(5000), engine.position)


class KVBlockManagerTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.store = TierStore(
            Path(self.tmp.name),
            policy=TierPolicy(block_tokens=64, hot_tokens=100000, warm_tokens=100000,
                              cold_tokens=100000, recent_tail_tokens=0, promote_after_access=99,
                              use_cost_break_even=False),
        )
        self.addCleanup(self.store.close)
        self.blocks = self.store.append("s1", "user", "\n\n".join(PARAGRAPHS),
                                      block_tokens=64, tier="hot")
        self.target = next(block for block in self.blocks if "throttle limit is 82" in block.text)
        self.kv_policy = kv_policy(hot_bytes=100_000)

    def test_recall_prefetches_archived_block_and_answers(self):
        manager = KVBlockManager(self.store, self.kv_policy)
        for block in self.blocks:
            manager.ensure(block)
        self.assertIn(self.target.id, [block.block_id for block in manager.engine.archive_blocks()])
        recalled = manager.recall(self.target.id)
        self.assertIsNotNone(recalled)
        self.assertEqual(recalled.block_id, self.target.id)
        self.assertEqual(recalled.state, "resident")
        self.assertEqual(manager.engine.stats["prefetched"], 1)

        messages = [block.as_message() for block in manager.resident_text_blocks()]
        messages.append({"role": "user", "content": "What is the throttle limit?"})
        reply = SimulatedAdapter().complete(messages)
        self.assertIn("82", reply)

    def test_recall_uses_recompute_when_cheaper(self):
        costs = CostModel(prefill_tps=1e9, kv_bytes_per_token=1000, tier_bytes_per_sec=1e3)
        vc = KVCostModel(costs, block_overhead_s=0.0)
        manager = KVBlockManager(self.store, self.kv_policy, cost_model=vc)
        for block in self.blocks:
            manager.ensure(block)
        recalled = manager.recall(self.target.id)
        self.assertIsNotNone(recalled)
        self.assertEqual(recalled.state, "resident")
        self.assertEqual(manager.engine.stats["recomputed"], 1)
        self.assertEqual(manager.engine.stats["prefetched"], 0)

    def test_recall_new_block_from_text_archive(self):
        manager = KVBlockManager(self.store, self.kv_policy)
        recalled = manager.recall(self.target.id)
        self.assertIsNotNone(recalled)
        self.assertEqual(recalled.block_id, self.target.id)
        self.assertEqual(manager.engine.stats["recomputed"], 1)

        messages = [block.as_message() for block in manager.resident_text_blocks()]
        messages.append({"role": "user", "content": "What is the throttle limit?"})
        reply = SimulatedAdapter().complete(messages)
        self.assertIn("82", reply)