"""Calibration pins for the measured NeuroWare 1.5B path."""

from __future__ import annotations

import unittest

from rce.calibration import (GL_KV_BYTES_PER_TOKEN, GL_PREFILL_TPS,
                            GL_TIER_BYTES_PER_SEC, measured_cost_model)


class CalibrationTests(unittest.TestCase):
    def test_measured_cost_model_matches_the_evidence(self):
        cm = measured_cost_model()
        self.assertAlmostEqual(cm.prefill_tps, GL_PREFILL_TPS)
        self.assertAlmostEqual(cm.tier_bytes_per_sec, GL_TIER_BYTES_PER_SEC)
        self.assertAlmostEqual(cm.kv_bytes_per_token, GL_KV_BYTES_PER_TOKEN)

        block = 64
        recompute = block / cm.prefill_tps
        stream = block * cm.kv_bytes_per_token / cm.tier_bytes_per_sec
        self.assertAlmostEqual(recompute, 2.25, delta=0.05)
        self.assertAlmostEqual(stream, 0.0104, delta=0.001)
        self.assertLess(stream, recompute)

    def test_benchmark_policy_uses_the_calibration(self):
        import rce.benchmark_neuroware as bench

        policy = bench._policy()
        self.assertEqual(policy.prefill_tps, GL_PREFILL_TPS)
        self.assertEqual(policy.tier_bytes_per_sec, GL_TIER_BYTES_PER_SEC)
        self.assertEqual(policy.kv_bytes_per_token, bench.KV_PER_TOKEN)


if __name__ == "__main__":
    unittest.main()