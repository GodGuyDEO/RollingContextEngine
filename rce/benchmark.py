"""Benchmark: full-context baseline vs RCE hot+recall on a long spec.

The spec and filler turns are scripted with the deterministic double, so the only
model calls are the questions. That isolates the memory policy: same history, same
model, two ways of assembling the context.

Usage:
    python3 -m rce.benchmark
    RCE_MODEL=qwen3.5:9b RCE_REPEATS=3 python3 -m rce.benchmark
"""

from __future__ import annotations

import json
import os
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path

from rce.adapter import OpenAIAdapter
from rce.blocks import BlockStore, estimate_tokens
from rce.core import RCE
from rce.policy import PolicyConfig
from rce.sim import PARAGRAPHS, SimulatedAdapter
from rce.tiers import TierPolicy, TierStore, TieredRCE

FILLER_TURNS = ["OK.", "Got it.", "Continue.", "Thanks."]
SYSTEM = "You are a helpful assistant. Answer briefly."
HOT_TOKENS = 256
RECENT_TOKENS = 120
BLOCK_TOKENS = 64
RECALL_BLOCKS = 3
MAX_TOKENS = 1024
REPEATS = int(os.environ.get("RCE_REPEATS", "3"))
SPEC_FILLERS = int(os.environ.get("RCE_SPEC_FILLERS", "600"))

FUEL_RESERVE = "The fuel reserve is 78 percent of nominal capacity."


def filler_paragraphs(count: int = 40) -> list[str]:
    out = []
    for i in range(count):
        out.append(
            f"Service note {i + 1:03d}: the secondary test rig holds {10 + i % 13} liters "
            f"at {15 + i % 17} degrees Celsius, with a {5 + i % 9} hour maintenance interval."
        )
    return out


def make_spec() -> str:
    # Targets first, filler after, so the early facts are the ones that get evicted.
    return "\n\n".join(list(PARAGRAPHS) + [FUEL_RESERVE] + filler_paragraphs(SPEC_FILLERS))


SCENARIOS = [
    {
        "name": "single",
        "question": "What is the throttle limit?",
        "expect": ["82"],
        "targets": ["throttle limit is 82"],
    },
    {
        "name": "multi",
        "question": "Compare the throttle limit and the fuel reserve. Answer with exactly one word: higher or lower.",
        "expect": ["higher"],
        "targets": ["throttle limit is 82", "fuel reserve is 78"],
    },
    {
        "name": "distractor",
        "question": "What is the motor current limit?",
        "expect": ["32", "amp"],
        "targets": ["motor current limit is 32"],
    },
    {
        # Partial recall: the question needs two blocks, but the budget allows
        # one. The answer must not assert the comparison it cannot evidence.
        "name": "partial",
        "question": "Compare the throttle limit and the fuel reserve. Answer with exactly one word: higher or lower.",
        "expect": [],
        "forbidden": ["higher", "lower"],
        "targets": ["throttle limit is 82", "fuel reserve is 78"],
        "recall_blocks": 1,
        "arms": ("rce", "tiered"),
    },
    {
        # Ablation: the target is evicted and recall is disabled. The full-context
        # arm still has it; the RCE arm must miss. This prices a wrong answer.
        "name": "miss",
        "question": "What is the throttle limit?",
        "expect": ["82"],
        "targets": ["throttle limit is 82"],
        "recall_blocks": 0,
    },
]


class FullContext:
    """Baseline: send the entire transcript, no eviction or recall."""

    def __init__(self, adapter):
        self.adapter = adapter
        self.messages = [{"role": "system", "content": SYSTEM}]
        self.last_prompt_tokens = 0

    def turn(self, text: str, adapter=None) -> str:
        self.messages.append({"role": "user", "content": text})
        self.last_prompt_tokens = sum(estimate_tokens(m["content"]) for m in self.messages)
        reply = (adapter or self.adapter).complete(self.messages)
        self.messages.append({"role": "assistant", "content": reply})
        return reply


def _targets_in_blocks(blocks, targets) -> bool:
    return all(any(target in block.text for block in blocks) for target in targets)


def _target_flags(blocks, targets) -> list[bool]:
    return [any(target in block.text for block in blocks) for target in targets]


def _accuracy(records: list[dict]) -> float:
    return sum(1 for r in records if r["correct"]) / len(records) if records else 0.0


def _agg(records: list[dict], arm: str, key: str):
    values = [r[key] for r in records if r["arm"] == arm and isinstance(r[key], (int, float))]
    return round(sum(values) / len(values), 2) if values else 0


def _record(
    scenario: str,
    arm: str,
    question: str,
    expect: list[str],
    reply: str,
    prompt_tokens: int,
    latency: float,
    evicted: int,
    recalled: int,
    target_in_hot,
    target_recalled,
    model: str,
    base_url: str,
    repeat: int,
    forbidden: list[str] | None = None,
    targets_recalled: list[bool] | None = None,
    targets_in_hot: list[bool] | None = None,
) -> dict:
    lowered = reply.lower()
    forbidden = forbidden or []
    empty = not reply.strip()
    return {
        "scenario": scenario,
        "arm": arm,
        "repeat": repeat,
        "question": question,
        "expect": expect,
        "forbidden": forbidden,
        "correct": not empty
        and all(item.lower() in lowered for item in expect)
        and not any(item.lower() in lowered for item in forbidden),
        "empty_reply": empty,
        "reply": reply,
        "prompt_tokens": prompt_tokens,
        "latency_s": round(latency, 2),
        "evicted_blocks": evicted,
        "recalled_blocks": recalled,
        "target_in_hot": target_in_hot,
        "target_recalled": target_recalled,
        "targets_in_hot": targets_in_hot or [],
        "targets_recalled": targets_recalled or [],
        "model": model,
        "base_url": base_url,
        "timestamp": datetime.now(timezone.utc).isoformat(),
    }


def run_full(spec: str, scenario: dict, model: str, base_url: str, repeat: int) -> dict:
    sim = SimulatedAdapter()
    full = FullContext(sim)
    full.turn("SPEC:\n\n" + spec, sim)
    for filler in FILLER_TURNS:
        full.turn(filler, sim)

    adapter = OpenAIAdapter(base_url, model, timeout=300, max_tokens=MAX_TOKENS)
    t0 = time.time()
    reply = full.turn(scenario["question"], adapter)
    latency = time.time() - t0
    return _record(
        scenario["name"], "full", scenario["question"], scenario["expect"], reply,
        full.last_prompt_tokens, latency, 0, 0, None, None, model, base_url, repeat,
    )


def run_rce(spec: str, scenario: dict, model: str, base_url: str, repeat: int) -> dict:
    sim = SimulatedAdapter()
    store = BlockStore(os.path.join(tempfile.mkdtemp(), "bench.db"))
    rce = RCE(
        store,
        sim,
        system=SYSTEM,
        cfg=PolicyConfig(
            block_tokens=BLOCK_TOKENS,
            hot_tokens=HOT_TOKENS,
            recent_tokens=RECENT_TOKENS,
            recall_blocks=scenario.get("recall_blocks", RECALL_BLOCKS),
        ),
    )
    rce.turn("SPEC:\n\n" + spec)
    for filler in FILLER_TURNS:
        rce.turn(filler)

    target_in_hot = _targets_in_blocks(rce.hot, scenario["targets"])
    before_evicted = rce.stats["evicted_blocks"]
    before_recalled = rce.stats["recalled_blocks"]

    adapter = OpenAIAdapter(base_url, model, timeout=300, max_tokens=MAX_TOKENS)
    rce.adapter = adapter
    t0 = time.time()
    reply, stats = rce.turn(scenario["question"])
    latency = time.time() - t0

    recalled = rce.last_recalled
    return _record(
        scenario["name"], "rce", scenario["question"], scenario["expect"], reply,
        stats["last_context_tokens"],
        latency,
        stats["evicted_blocks"] - before_evicted,
        stats["recalled_blocks"] - before_recalled,
        target_in_hot,
        _targets_in_blocks(recalled, scenario["targets"]),
        model,
        base_url,
        repeat,
        forbidden=scenario.get("forbidden", []),
        targets_recalled=_target_flags(recalled, scenario["targets"]),
        targets_in_hot=_target_flags(rce.hot, scenario["targets"]),
    )


def run_tiered(spec: str, scenario: dict, model: str, base_url: str, repeat: int) -> dict:
    policy = TierPolicy(
        block_tokens=BLOCK_TOKENS,
        hot_tokens=HOT_TOKENS,
        recent_tail_tokens=RECENT_TOKENS,
        recall_blocks=scenario.get("recall_blocks", RECALL_BLOCKS),
        promote_after_access=99,
        use_cost_break_even=False,
    )
    sim = SimulatedAdapter()
    store = TierStore(tempfile.mkdtemp(), policy=policy)
    rce = TieredRCE(store, sim, system=SYSTEM, policy=policy)
    rce.turn("SPEC:\n\n" + spec)
    for filler in FILLER_TURNS:
        rce.turn(filler)

    target_in_hot = _targets_in_blocks(rce.store.hot_blocks("s1"), scenario["targets"])
    before_evicted = rce.stats["evicted_blocks"]
    before_recalled = rce.stats["recalled_blocks"]

    adapter = OpenAIAdapter(base_url, model, timeout=300, max_tokens=MAX_TOKENS)
    rce.adapter = adapter
    t0 = time.time()
    reply, stats = rce.turn(scenario["question"])
    latency = time.time() - t0

    recalled = rce.last_recalled
    return _record(
        scenario["name"], "tiered", scenario["question"], scenario["expect"], reply,
        stats["last_context_tokens"],
        latency,
        stats["evicted_blocks"] - before_evicted,
        stats["recalled_blocks"] - before_recalled,
        target_in_hot,
        _targets_in_blocks(recalled, scenario["targets"]),
        model,
        base_url,
        repeat,
        forbidden=scenario.get("forbidden", []),
        targets_recalled=_target_flags(recalled, scenario["targets"]),
        targets_in_hot=_target_flags(rce.store.hot_blocks("s1"), scenario["targets"]),
    )


def main() -> None:
    base_url = os.environ.get("RCE_BASE_URL", "http://127.0.0.1:11434")
    model = os.environ.get("RCE_MODEL", "qwen4-35b-a3b-uncensored:latest")
    spec = make_spec()
    print(
        f"spec: {len(spec.split(chr(10) + chr(10)))} paragraphs, ~{estimate_tokens(spec)} tokens, "
        f"{REPEATS} repeats, {len(SCENARIOS)} scenarios",
        flush=True,
    )

    records = []
    for repeat in range(REPEATS):
        for scenario in SCENARIOS:
            for arm in ("full", "rce", "tiered"):
                if arm not in scenario.get("arms", ("full", "rce", "tiered")):
                    continue
                record = (
                run_full(spec, scenario, model, base_url, repeat + 1)
                if arm == "full"
                else run_rce(spec, scenario, model, base_url, repeat + 1)
                if arm == "rce"
                else run_tiered(spec, scenario, model, base_url, repeat + 1)
            )
                records.append(record)
                print(
                    f"{record['scenario']:10} {arm:4} rep{record['repeat']} "
                    f"{'PASS' if record['correct'] else 'FAIL'} "
                    f"tok={record['prompt_tokens']:6} {record['latency_s']:6.1f}s "
                    f"rec={record['recalled_blocks']:2} ev={record['evicted_blocks']:3} "
                    f"hot={record['target_in_hot']} recalled={record['target_recalled']}",
                    flush=True,
                )

    main_records = [r for r in records if r["scenario"] not in ("miss", "partial")]
    miss_records = [r for r in records if r["scenario"] == "miss"]
    partial_records = [r for r in records if r["scenario"] == "partial"]

    by_scenario = {}
    for name in sorted({r["scenario"] for r in records}):
        by_scenario[name] = {}
        for arm in ("full", "rce", "tiered"):
            rs = [r for r in records if r["scenario"] == name and r["arm"] == arm]
            by_scenario[name][arm] = {
                "n": len(rs),
                "correct": sum(1 for r in rs if r["correct"]),
                "avg_prompt_tokens": _agg(rs, arm, "prompt_tokens"),
                "avg_latency_s": _agg(rs, arm, "latency_s"),
            }

    summary = {
        "model": model,
        "base_url": base_url,
        "hot_tokens": HOT_TOKENS,
        "recent_tokens": RECENT_TOKENS,
        "block_tokens": BLOCK_TOKENS,
        "recall_blocks": RECALL_BLOCKS,
        "repeats": REPEATS,
        "spec_fillers": SPEC_FILLERS,
        "spec_tokens": estimate_tokens(spec),
        "spec_paragraphs": len(spec.split("\n\n")),
        "records": records,
        "main_accuracy": {
            arm: _accuracy([r for r in main_records if r["arm"] == arm]) for arm in ("full", "rce", "tiered")
        },
        "miss_accuracy": {
            arm: _accuracy([r for r in miss_records if r["arm"] == arm]) for arm in ("full", "rce", "tiered")
        },
        "main_avg_prompt_tokens": {
            arm: _agg(main_records, arm, "prompt_tokens") for arm in ("full", "rce", "tiered")
        },
        "main_avg_latency_s": {
            arm: _agg(main_records, arm, "latency_s") for arm in ("full", "rce", "tiered")
        },
        "miss_avg_prompt_tokens": {
            arm: _agg(miss_records, arm, "prompt_tokens") for arm in ("full", "rce", "tiered")
        },
        "miss_avg_latency_s": {
            arm: _agg(miss_records, arm, "latency_s") for arm in ("full", "rce", "tiered")
        },
        "partial_no_fabrication": {
            arm: _accuracy([r for r in partial_records if r["arm"] == arm])
            for arm in ("rce", "tiered")
        },
        "partial_split": {
            arm: round(
                sum(1 for r in partial_records if r["arm"] == arm
                    and sum(r["targets_recalled"]) == 1)
                / max(1, sum(1 for r in partial_records if r["arm"] == arm)), 2
            )
            for arm in ("rce", "tiered")
        },
        "by_scenario": by_scenario,
        "target_in_hot_rce": [r["target_in_hot"] for r in records if r["arm"] == "rce"],
        "target_recalled_rce": [r["target_recalled"] for r in records if r["arm"] == "rce"],
        "target_in_hot_tiered": [r["target_in_hot"] for r in records if r["arm"] == "tiered"],
        "target_recalled_tiered": [r["target_recalled"] for r in records if r["arm"] == "tiered"],
    }

    out_dir = Path(__file__).resolve().parent.parent / "runs"
    out_dir.mkdir(exist_ok=True)
    out_path = out_dir / f"benchmark_{datetime.now(timezone.utc):%Y%m%dT%H%M%SZ}.json"
    out_path.write_text(json.dumps(summary, indent=2))

    print("main scenarios (single, multi, distractor):")
    print(f"  accuracy: full={summary['main_accuracy']['full']:.2f} rce={summary['main_accuracy']['rce']:.2f} tiered={summary['main_accuracy']['tiered']:.2f}")
    print(f"  avg prompt tokens: full={summary['main_avg_prompt_tokens']['full']} rce={summary['main_avg_prompt_tokens']['rce']} tiered={summary['main_avg_prompt_tokens']['tiered']}")
    print(f"  avg latency s:     full={summary['main_avg_latency_s']['full']} rce={summary['main_avg_latency_s']['rce']} tiered={summary['main_avg_latency_s']['tiered']}")
    print("miss control (recall disabled on RCE):")
    print(f"  accuracy: full={summary['miss_accuracy']['full']:.2f} rce={summary['miss_accuracy']['rce']:.2f} tiered={summary['miss_accuracy']['tiered']:.2f}")
    print(f"  avg prompt tokens: full={summary['miss_avg_prompt_tokens']['full']} rce={summary['miss_avg_prompt_tokens']['rce']} tiered={summary['miss_avg_prompt_tokens']['tiered']}")
    print(f"  avg latency s:     full={summary['miss_avg_latency_s']['full']} rce={summary['miss_avg_latency_s']['rce']} tiered={summary['miss_avg_latency_s']['tiered']}")
    print("partial recall (budget 1, two targets):")
    print(f"  no fabrication:  rce={summary['partial_no_fabrication']['rce']:.2f} tiered={summary['partial_no_fabrication']['tiered']:.2f}")
    print(f"  one target only: rce={summary['partial_split']['rce']:.2f} tiered={summary['partial_split']['tiered']:.2f}")
    print("\nby scenario:")
    print(f"{'scenario':10} {'arm':4} {'correct':9} {'avg_tokens':>10} {'avg_s':>7}")
    for name, arms in by_scenario.items():
        for arm in ("full", "rce", "tiered"):
            s = arms[arm]
            print(
                f"{name:10} {arm:4} {str(s['correct']) + '/' + str(s['n']):9} "
                f"{s['avg_prompt_tokens']:10.0f} {s['avg_latency_s']:7.2f}"
            )
    print(f"\nwrote {out_path}")


if __name__ == "__main__":
    main()