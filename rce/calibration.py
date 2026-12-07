"""Measured NeuroWare calibration for the 1.5B shim/GL.

Evidence: runs/measure_cold_path_20261207T053624Z.json (cold archive read and
the pre-fix assembly baseline) and runs/neuroware_recall_20261207T165040Z.json
(in-window prefetch vs tail-hole assembly).

* in-window recall: prefetch from the archive, 0.0007 s warm (~11 ms cold for
  the 3,670,016 B read at 353 MB/s); the manager no longer assembles an
  in-window target whose tail is resident.
* tail-hole assembly: 640 tokens in 22.6282 s (~28.3 tok/s); the calibrated
  model predicts 22.545 s (1.00x).
* archive read (old measurement): 3,670,016 B in 10.399 ms = 353.1 MB/s;
  resident dispatch is 5 us, so the call is transfer-bound.

The generic CostModel defaults in rce/policy.py stay the uncalibrated
llama.cpp/4B-shaped placeholders. Use measured_cost_model() for the 1.5B
NeuroWare path; do not apply these numbers to a different model size.
"""

from __future__ import annotations

from .policy import CostModel

GL_PREFILL_TPS = 28.4
GL_TIER_BYTES_PER_SEC = 353_000_000.0
GL_KV_BYTES_PER_TOKEN = 57_344.0


def measured_cost_model(kv_bytes_per_token: float = GL_KV_BYTES_PER_TOKEN) -> CostModel:
    return CostModel(
        prefill_tps=GL_PREFILL_TPS,
        kv_bytes_per_token=kv_bytes_per_token,
        tier_bytes_per_sec=GL_TIER_BYTES_PER_SEC,
    )