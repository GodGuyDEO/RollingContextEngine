"""RCE tests: archive, policy, cost model, end-to-end recall, adapter transport."""

from __future__ import annotations

import json
import os
import tempfile
import threading
import unittest
from http.server import BaseHTTPRequestHandler, HTTPServer

from rce.blocks import BlockStore
from rce.core import RCE
from rce.policy import CostModel, Policy, PolicyConfig
from rce.sim import PARAGRAPHS, SimulatedAdapter
from rce.adapter import OpenAIAdapter


class TestBlocks(unittest.TestCase):
    def test_append_splits_and_searches(self):
        with tempfile.TemporaryDirectory() as tmp:
            store = BlockStore(os.path.join(tmp, "t.db"))
            blocks = store.append("s1", "user", "alpha\n\n" + "beta " * 200 + "\n\ngamma", block_tokens=32)
            self.assertGreater(len(blocks), 1)
            self.assertEqual(blocks[0].start, 0)
            self.assertLess(blocks[0].end, blocks[-1].end)
            results = store.search("beta", limit=5, session="s1")
            self.assertTrue(results)
            self.assertEqual(results[0]["session"], "s1")

    def test_get_and_tier(self):
        with tempfile.TemporaryDirectory() as tmp:
            store = BlockStore(os.path.join(tmp, "t.db"))
            (block,) = store.append("s1", "user", "a block with a unique marker zzz", block_tokens=64)
            fetched = store.get(block.id)
            self.assertEqual(fetched.text, block.text)
            store.set_tier(block.id, "archive")
            self.assertEqual(store.get(block.id).tier, "archive")


class TestPolicy(unittest.TestCase):
    def test_trim_evicts_oldest_and_recall_finds_it(self):
        with tempfile.TemporaryDirectory() as tmp:
            store = BlockStore(os.path.join(tmp, "t.db"))
            blocks: list = []
            for i in range(6):
                blocks += store.append(
                    "s1", "user", f"marker{i} " + "word " * 20, block_tokens=64
                )
            policy = Policy(
                store, PolicyConfig(block_tokens=64, hot_tokens=100, recent_tokens=40)
            )
            kept, evicted = policy.trim(blocks)
            self.assertGreater(len(evicted), 0)
            self.assertTrue(all(b.id not in {x.id for x in evicted} for b in kept))
            oldest = evicted[0]
            found = policy.recall("s1", "marker0", {b.id for b in kept})
            self.assertTrue(any(b.id == oldest.id for b in found))

    def test_break_even(self):
        cm = CostModel()
        # 1000 tokens: 0.546s prefill vs 0.0072s per streaming step -> ~76 steps
        self.assertAlmostEqual(cm.break_even_steps(1000), 75.8, delta=2.0)

    def test_recall_zero_returns_empty(self):
        with tempfile.TemporaryDirectory() as tmp:
            store = BlockStore(os.path.join(tmp, "t.db"))
            store.append("s1", "user", "marker0 " + "word " * 20, block_tokens=64)
            policy = Policy(store, PolicyConfig(recall_blocks=0))
            self.assertEqual(policy.recall("s1", "marker0", set()), [])


class TestE2E(unittest.TestCase):
    def test_recall_after_eviction(self):
        with tempfile.TemporaryDirectory() as tmp:
            store = BlockStore(os.path.join(tmp, "t.db"))
            rce = RCE(
                store,
                SimulatedAdapter(),
                cfg=PolicyConfig(block_tokens=64, hot_tokens=110, recent_tokens=60, recall_blocks=3),
            )
            rce.turn("SPEC:\n\n" + "\n\n".join(PARAGRAPHS))
            for filler in ("OK.", "Got it.", "Continue.", "Thanks."):
                rce.turn(filler)
            self.assertFalse(any("throttle" in block.text for block in rce.hot))

            reply, stats = rce.turn("What is the throttle limit?")
            self.assertIn("82 percent", reply)
            self.assertGreater(stats["evicted_blocks"], 0)
            self.assertGreater(stats["recalled_blocks"], 0)


class _Handler(BaseHTTPRequestHandler):
    last_body = None

    def do_POST(self):
        length = int(self.headers.get("content-length", 0))
        _Handler.last_body = json.loads(self.rfile.read(length))
        body = json.dumps({"choices": [{"message": {"content": "pong"}}]}).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *args):
        pass


class TestOpenAIAdapter(unittest.TestCase):
    def test_posts_messages(self):
        server = HTTPServer(("127.0.0.1", 0), _Handler)
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            adapter = OpenAIAdapter(f"http://127.0.0.1:{server.server_port}/v1", "test-model")
            reply = adapter.complete([{"role": "user", "content": "marker-xyz"}])
            self.assertEqual(reply, "pong")
            self.assertEqual(_Handler.last_body["model"], "test-model")
            self.assertIn("marker-xyz", _Handler.last_body["messages"][0]["content"])
        finally:
            server.shutdown()
            server.server_close()


if __name__ == "__main__":
    unittest.main()