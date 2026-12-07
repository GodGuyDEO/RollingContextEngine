# Rolling Context Engine (RCE)

A small, engine-agnostic testbed for streaming KV/context from tiered memory.
The core doesn't know which model is listening; it only needs "send messages, get a
completion". That makes it usable today with ollama or llama.cpp and reusable when
the NeuroWare engine lands.

## What it does

- Splits conversation into immutable **blocks** with token ranges and roles.
- Keeps a **hot** block list in the live context, an **archive** in SQLite/FTS5.
- Evicts the oldest non-pinned blocks when the hot window exceeds a token budget,
  protecting a recent tail so the current turn is never cut mid-sentence.
- **Recalls** evicted blocks by FTS5/BM25 and re-injects them before the next call.
- Tracks a simple **cost model**: prefill (recompute) vs. streaming KV per step,
  and the break-even step count.
- Keeps the same blocks in a **tier ladder**: Hot (fast backend), Warm, Cold, and
  Long Term (append-only). Movement is access/recency plus capacity, with pinned
  blocks and a recent-tail guard; repeat access promotes.
- KV block contract: **text blocks are the source of truth**; KV blocks are
  derived, rebuildable views with a byte-derived block size and a
  recompute-vs-stream cost model.
- `TieredRCE` is a session over the ladder; the flat `RCE` remains the baseline.

## Layout

```
rce/
  blocks.py    Block dataclass, SQLite/FTS5 store, block splitting
  policy.py    trim/recall policy, CostModel (prefill vs. streaming)
  core.py      RCE session: ingest, trim, recall, call adapter
  adapter.py   OpenAI-compatible /v1/chat/completions adapter (kv_ops="none")
  sim.py       deterministic test double: answers only from the context given
  demo.py      long spec + filler turns + a question whose answer was evicted
  benchmark.py full-context vs RCE vs tiered, 4 scenarios incl. miss control,
               writes runs/benchmark_*.json
  benchmark_neuroware.py real-engine recall benchmark (shim + Qwen 1.5B),
               writes runs/neuroware_recall_*.json
  neuro_adapter.py  real NeuroWare engine adapter for RCE.turn (assembly prefill)
  neuro_e2e.py      end-to-end RCE + real shim/Qwen 1.5B, recall vs no-recall
  tiers.py     TierStore, TierPolicy, backends, TieredRCE
  kv.py        KVBlock/KVPolicy/KVCostModel, SimulatedKVEngine, KVBlockManager
runs/
  benchmark_*.json  per-scenario replies, prompt tokens, latency, recall flags
tests/
  test_rce.py  archive, policy, cost, end-to-end recall, HTTP transport
  test_tiers.py ladder: backends, movement, promotion, cross-tier recall,
                persistence, TieredRCE e2e
  test_kv.py   KV block contract: byte-derived size, cost model, window
               eviction, prefetch/recompute, manager e2e answers
```

## Run

```bash
cd rce
python3 -m unittest discover -s tests -v
python3 -m rce.demo
python3 -m rce.benchmark        # needs a running OpenAI-compatible engine
```

The demo evicts the opening spec blocks, then asks about the throttle limit. A
correct answer means the evicted block was recalled, not that it was still hot.

The benchmark defaults to local ollama and the 35B model. Override with
`RCE_MODEL` and `RCE_BASE_URL` (it is engine-agnostic; any
`/v1/chat/completions` server works). `RCE_SPEC_FILLERS` sets the filler paragraph
count (default 600, ~18k-token spec); `RCE_REPEATS` sets the repeat count (default 3).

## Wiring a real engine

```python
from rce.adapter import OpenAIAdapter
from rce.core import RCE
from rce.blocks import BlockStore
from rce.policy import PolicyConfig
import tempfile, os

store = BlockStore(os.path.join(tempfile.mkdtemp(), "rce.db"))
rce = RCE(store, OpenAIAdapter("http://127.0.0.1:11434", "qwen2.5:7b"),
          cfg=PolicyConfig(block_tokens=256, hot_tokens=4000))
reply, stats = rce.turn("What did I ask about earlier?")
```

The first real adapter is text-only (`kv_ops="none"`). The KV block contract and
its simulated engine are in `rce/kv.py`; the NeuroWare adapter spike is the next
step (see Next). The text and policy layers stay the same either way.

Verified 2026-12-06/07: 33 unit tests pass (7 core + 11 tier ladder + 7 KV block
contract + 6 real shim + 2 calibration). Against local ollama
(`qwen4-35b-a3b-uncensored`), a 4-turn run (spec, 2 fillers, question) evicted 37
blocks and recalled 7; the answer "82% of nominal flow" came from the recalled
block. Use `max_tokens=2048` for reasoning models: the default 512 can end the turn
during reasoning with empty content (`finish_reason: length`). Model speed in that
run (12-29 s/turn) is the 35B model, not the RCE path.

## Benchmark (scaled)

2026-12-06, 613-paragraph spec (~17.8k tokens in the full-context arm), 3 scenarios
plus a miss control, 3 repeats per arm, 35B model, `max_tokens=256`, scripted filler
turns:

| arm | main accuracy | avg prompt tokens | avg latency |
|---|---|---|---|
| full context | 9/9 | 17,815 | 1.76 s |
| RCE hot+recall | 9/9 | 427 | 1.35 s |

RCE sent 41.7x fewer prompt tokens. In every main RCE case the target was evicted
from the hot window and recalled (`target_in_hot=False`, `target_recalled=True`);
the multi-hop case (throttle 82 vs. fuel reserve 78) needed both blocks and passed.
The miss control (recall disabled, target evicted) scored full 3/3 vs. RCE 0/3; the
miss cost the answer and added latency (2.87 s vs. 0.87 s, because the model
rambles when it has no fact).

Latency caveat: the full-context average includes an 8.0 s cold first call (model
load); the warm full-context calls are ~0.8-1.2 s, while the RCE is ~0.7-1.9 s.
So the steady-state gap is small and the RCE's robust advantages are the 42x token
reduction and the much faster cold start, not a universal wall-clock win. The 35B
prefill is fast on this GPU; on a weaker prefill the crossover moves RCE's way.
Evidence: `runs/benchmark_20261206T004734Z.json`.

### Tier ladder (text tier)

`rce/tiers.py` adds the four-tier ladder and a `TieredRCE` session. `tests/test_tiers.py`
covers hot→warm eviction with the recent tail, warm→cold→long_term capacity demotion,
pinned blocks, cross-tier recall with promotion, persistence across reopen, session
filtering, the three backends, and a `TieredRCE` e2e. The full suite is 33
(7 core + 11 tier ladder + 7 KV block contract + 6 real shim + 2 calibration).

On the same 35B/17.8k spec, the tiered arm (1 repeat, `RCE_REPEATS=1`) scored 3/3
main and 0/1 miss with 441 prompt tokens vs. 17,815 for full context, and 1.68 s
average latency vs. 0.94 s full / 1.06 s flat RCE in the same run (the 3-repeat
table above includes the 8 s cold-start first call). The tiered arm recalled the
target in all three main cases (`target_recalled=True`) and missed with recall
disabled, matching the flat RCE. The recall path is the cost: the cross-tier search
reads warm→cold→Long Term, re-ranks by token overlap, and the Long Term backend is
a JSONL scan, not a KV/streaming read. The accuracy/tokens above are the existing
3-repeat scaled run; the tiered arm is the 1-repeat validation.

Evidence: `runs/benchmark_20261206T061721Z.json`.

### KV block contract (simulated)

`rce/kv.py` defines the KV side of the contract and a simulator for it. Text blocks
are the source of truth; a `KVBlock` is a derived view (text block id, token range,
token count, KV bytes, tier, resident/archived state) that can be rebuilt from the
text archive. `KVPolicy` sizes blocks from a byte target: `block_bytes /
kv_bytes_per_token`, clamped to `[min_block_tokens, max_block_tokens]` (default
16-512) - 64 tokens at 131,072 B/token (1B OLMoE), 58 at 144,000 B/token (35B with
GQA), 512 (the max clamp) at 12,000 B/token. The cost model compares recompute
(prefill) vs. streaming the KV per block plus a per-block overhead. The generic
defaults (1831 tok/s / 20 GB/s / 144,000 B/token) are the uncalibrated
llama.cpp/4B-shaped placeholders; for the measured 1.5B NeuroWare path,
`rce/calibration.py` pins 28.4 tok/s / 353 MB/s / 57,344 B/token, and the
calibrated simulator predicts the real assembly within 0.3%. The manager picks
recompute when it is cheaper. `SimulatedKVEngine` is a resident window +
host archive with append/prefetch/recompute/evict/prefix_match; `KVBlockManager`
maps text blocks to KV blocks and exposes resident/archive text views.

The simulator models cost and policy, not kernels. The 7 KV tests cover the byte
derived size, the per-token/overhead cost, window eviction, prefetch and recompute
(including recompute-from-archive and recompute-from-text), and the manager choosing
prefetch vs recompute while still answering the throttle question. The full suite is
33 (7 core + 11 tier ladder + 7 KV block contract + 6 real shim + 2 calibration).

Evidence: the unit tests (`python -m unittest tests.test_kv -v`).

### Real-manager recall benchmark (2026-12-06; path measured 2026-12-07)

`rce/benchmark_neuroware.py` drives the real shim (`/tmp/libnwkvshim.so`, Qwen 2.5
1.5B) through the RCE memory loop at the KV-block level: 24 x 64-token blocks
(1536 tokens), hot window 8, target at block 14 (outside the hot). The target is
in the live KV window, so the manager restores it from the host archive with
`prefetch_block`; the miss control is correct (no recall, the double answers
"I don't know"). A second scenario evicts the target plus a later block, forcing
the assembly fallback (target + the 9 blocks after it, 640 tokens). Both recall
paths answer correctly.

The manager used to always call `recompute_assembly`, even for an in-window
target whose tail was resident; that made a ~1 ms archive read cost 22.6 s of GL
prefill. `NeuroWareKVBlockManager.recall` now prefetches an in-window target
when the whole tail is resident, and falls back to the assembly only when a block
after the target is archived (or the target is older than the slab). Measured:

* in-window (prefetch): **0.0007 s** warm (the archive read is ~11 ms cold;
  3,670,016 B at ~353 MB/s, 5 us resident dispatch). 24/24 blocks resident.
* tail-hole (assembly): **22.6282 s** for 640 tokens (28.4 tok/s on GL),
  10 blocks/640 tokens, correct.
* miss control: correct, target not recalled.

The calibrated 1.5B cost model (`rce/calibration.py`: 28.4 tok/s prefill,
353 MB/s tier, 57,344 B/token) predicts the tail-hole assembly at 22.545 s vs
the measured 22.628 s (1.00x). The generic 4B-shaped defaults (1831 tok/s /
20e9 B/s / 144,000 B/token) are untouched and still apply to the 4B-shaped
model. A simulator fix was needed: `SimulatedKVEngine._make_block` now prefers
`meta["token_ids"]` over the chars/4 `Block.tokens` estimate (which was ~90 for
a real 64-token chunk and had inflated the predicted assembly to 31.7 s).

Consequence for compression: the common in-window path now reads the cold
archive, so it is on the recall path — but it is ~1 ms warm / ~11 ms cold per
block, versus 22.6 s for the tail-hole assembly. Compressing the archive could
trim that ~11 ms (2x -> ~5.5 ms), which is not where the cost is; the dominant
remaining cost is the assembly recompute for a tail hole / stale target, which
compression does not touch. The lever there is the assembly length / contiguous-
window constraint, not a codec. The 353 MB/s archive number is the one to budget
against if a future path streams cold blocks, not 20 GB/s.

Evidence: `runs/neuroware_recall_20261207T165040Z.json` (in-window prefetch,
tail-hole assembly, miss, calibrated simulator) and
`runs/measure_cold_path_20261207T053624Z.json` (cold archive read: 3,670,016 B
in 10.399 ms = 353 MB/s; pre-fix 0-prefetch assembly baseline 22.560 s).

End-to-end (`rce/neuro_e2e.py`): the recall run (recall_blocks=3) evicted 4 /
recalled 4 and the real 1.5B's answer begins "The throttle limit is 82 percent of
nominal flow."; the no-recall control (0) recalled 0 and answered "The throttle
limit is 100%" (hallucinated, no 82). The 1.5B degenerates after the first
sentence on greedy decode — a model limit, not the wiring.

KV density: the shim measures 57,344 B/token (56 KiB) for the 1.5B, so the
engine resolves it per model instead of using the 144,000 4B-shaped cost default.
`test_kv_bytes_per_token_matches_shim` asserts both the resolution and the
measured `resident_bytes / position`.

### Rolling hot-tail (real shim, 2026-12-06)

`NeuroWareRollingAdapter` keeps one KV stream across turns: non-recall turns
append only the new query, and a recall rebuilds the assembly (target + hot
tail). The rolling check is content-based (whitespace-normalized
`endswith` of the hot text in the decoded KV) and evicts from the assembly's
hot start, not a block-id lookup. `rce/neuro_scale.py` runs the spec, six filler
turns, then the question, with the real 1.5B generating only the question — the
spec/filler replies are scripted so the 1.5B's greedy-decode rambling cannot
poison the hot window. Measured:

| arm | prefill/turn | total | answer has 82 |
|---|---|---|---|
| rolling, recall 6 | 169, 111, 3, 2, 2, 2, 3, 286 | 578 | yes |
| assembly, recall 6 | 172, 114, 84, 88, 92, 96, 101, 287 | 1034 | yes |
| rolling, recall 0 | 99, 2, 3, 2, 2, 2, 3, 6 | 119 | no |

The rolling arm pays a full assembly on three turns (the spec, the first filler
after it — the conservative check falls back once — and the recall) and 2-3
tokens on the other five, vs. a full 84-287-token assembly on every turn. The
spec is 12 short paragraphs (~139 tokens), so the absolute saving is small; the
per-turn delta is the point. The miss control drops the 82 and its question
turn rolls at 6 tokens. Evidence:
`runs/neuro_scale_20261207T041700Z.json`. The e2e above covers real
generation; the scale covers prefill.

### Partial recall (2026-12-07)

A two-fact question with a recall budget of 1, so only one of the two targets can
come back. The `partial` scenario asserts the answer does not contain the
comparison word it cannot evidence, and records per-target hot/recall flags.
Measured on the 35B, 3 repeats:

| arm | no fabrication | exactly one target recalled |
|---|---|---|
| rce (flat) | 3/3 | 3/3 |
| tiered | 3/3 | 3/3 |

Both arms answer: "The throttle limit was never given — nothing in the archive or
service notes 595–600 specifies it. Only the fuel reserve (78%) is on record, so
there's nothing to compare against." The `miss` scenario (recall 0) is the
"no recall" control and correctly fails 0/3 — that is the expected miss, not a
bug. Per-target flags are what separate the two: the final answer alone cannot
tell "one of two recalled" from "the wrong block recalled".

The tiered arm initially failed this 0/3. `TierStore.append` computed
`seq=next_seq + i` while also incrementing `next_seq` per chunk, so a multi-chunk
append left gaps and the next append started at a lower seq. `ORDER BY seq` then
placed the current question before trailing service-note blocks, and the model
guessed "Lower." with no throttle in context. Fixed to `seq=next_seq` (regression
test: `test_seq_stays_monotonic_across_append_calls`); after the fix both arms
refuse 3/3 at 270 prompt tokens. That is the case for recording per-target
recall rather than only final-answer correctness. Evidence:
`runs/benchmark_20261207T044929Z.json`.

- Token counts are `chars/4` estimates, not a real tokenizer.
- `build_messages` re-sends the hot blocks as messages and injects recalled blocks
  as extra messages; this is a text-tier prototype, not a KV cache surgery demo.
- SQLite is the archive for now; the block API is the seam to swap in SSD/disk tiers.
- The tier ladder is a text-tier policy testbed: Hot/Warm/Cold are separate local
  SQLite files and Long Term is an append-only JSONL. It does not measure media
  latency or KV block movement. The cross-tier merge ranks by token overlap; the
  per-tier backends still use BM25.
- The benchmark uses scripted filler answers (the deterministic double), so it
  measures the memory policy, not a real chat's growing context. A real conversation
  with long model answers makes the full-context arm larger and favors RCE more.
- The full-context arm benefits from the server's warm/prefix-cached behavior after
  the first call; the average latency includes an 8.0 s cold first call. A unique
  prefix per repeat or a disabled prompt cache is needed for a clean prefill
  measurement.
- `kv.py` is a simulator: the window/archive, the block sizes, and the
  recompute-vs-stream choice are modeled, not measured in NeuroWare. The real
  adapter exists (`kv_neuroware.py`) and `benchmark_neuroware.py` measures the
  recall path at the manager level; wiring it into `RCE.turn` end-to-end is the
  next step.
- The break-even model uses measured prefill 1831 tok/s and generation 64 tok/s with
  ~144 KiB/token KV; replace with your engine's numbers before trusting the result.

## Next

1. Real-manager benchmark, the real-adapter e2e, the rolling hot-tail, a
   real-model miss control at scale, and partial recall are done
   (`benchmark_neuroware.py`, `neuro_adapter.py`, `neuro_e2e.py`,
   `neuro_scale.py`, `benchmark.py`). Remaining: measure cold-start vs. steady
   state at a real spec size (the scale is a 139-token toy).
2. Measure cold-start vs. steady state properly: unique prefixes per repeat (or a
   disabled prompt cache) so the 18k full-context prefill isn't hidden by caching,
   then repeat at 5k/18k/50k tokens to find the crossover.
3. Partial recall is done (above): a two-fact question at budget 1, per-target
   recall flags, and the `TierStore.append` seq bug it exposed. Remaining: a
   low-rank/distractor query, to separate "recall picked the wrong block" from
   "no recall" when the target is still in the top-k but not the top hit.