"""KV block contract and a simulated block-aligned KV engine.

The text archive remains the source of truth. A KVBlock is a derived, rebuildable
view of a text block: a contiguous range of engine token positions and its KV
bytes. The simulated engine has a resident window and a host archive, with
block-level prefetch/evict/recompute and prefix matching. It models the cost and
the policy, not the kernels: the real NeuroWare adapter plugs the same contract
into the engine's Layer/Forward window + host archive.

Block size is derived from a byte target and the model's KV bytes per token,
not from parameter count. The cost model decides recompute vs stream per block;
the block size also trades fixed overhead against eviction granularity.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from .blocks import Block, new_id
from .policy import CostModel
from .tiers import TierStore


@dataclass
class KVBlock:
    id: str
    block_id: str                 # the text block id (source of truth)
    token_start: int
    token_end: int
    tokens: int
    kv_bytes: int
    tier: str = "hot"             # hot / warm / cold / long_term (RCE tier naming)
    state: str = "resident"       # resident / archived
    text_ref: str = ""
    meta: dict = field(default_factory=dict)

    @property
    def size(self) -> int:
        return self.kv_bytes


@dataclass
class KVPolicy:
    block_bytes: int = 8 * 1024 * 1024
    min_block_tokens: int = 16
    max_block_tokens: int = 512
    hot_bytes: int = 256 * 1024 * 1024
    warm_bytes: int = 1 * 1024 * 1024 * 1024
    cold_bytes: int = 8 * 1024 * 1024 * 1024
    block_overhead_s: float = 0.001
    prefill_tps: float = 1831.0  # llama.cpp shim placeholder; NeuroWare GL is ~28.4 tok/s (see calibration.py)
    tier_bytes_per_sec: float = 20e9
    kv_bytes_per_token: float = 144_000.0

    def block_tokens_for(self, kv_bytes_per_token: float | None = None) -> int:
        per_token = self.kv_bytes_per_token if kv_bytes_per_token is None else kv_bytes_per_token
        if per_token <= 0:
            raise ValueError("kv_bytes_per_token must be positive")
        raw = self.block_bytes / per_token
        return max(self.min_block_tokens, min(self.max_block_tokens, int(raw)))

    def costs(self, kv_bytes_per_token: float | None = None) -> CostModel:
        return CostModel(
            prefill_tps=self.prefill_tps,
            kv_bytes_per_token=self.kv_bytes_per_token if kv_bytes_per_token is None else kv_bytes_per_token,
            tier_bytes_per_sec=self.tier_bytes_per_sec,
        )


@dataclass
class KVCostModel:
    costs: CostModel
    block_overhead_s: float = 0.001

    @property
    def per_token_path(self) -> str:
        recompute = 1.0 / self.costs.prefill_tps
        stream = self.costs.kv_bytes_per_token / self.costs.tier_bytes_per_sec
        return "recompute" if recompute < stream else "stream"

    def recompute_time(self, block: KVBlock) -> float:
        return self.costs.recompute_seconds(block.tokens) + self.block_overhead_s

    def stream_time(self, block: KVBlock) -> float:
        return self.costs.stream_seconds_per_step(block.tokens) + self.block_overhead_s

    def cheaper(self, block: KVBlock) -> str:
        return "recompute" if self.recompute_time(block) < self.stream_time(block) else "stream"

    def overhead_per_token(self, block_tokens: int) -> float:
        return self.block_overhead_s / max(1, block_tokens)


class SimulatedKVEngine:
    """Resident window + host archive with block-level ops.

    Every position up to `position` is held either in the resident window or in
    the archive; prefix_match is exact for that invariant. The real engine
    replaces the bodies, not the contract.
    """

    def __init__(self, policy: KVPolicy):
        self.policy = policy
        self.kv_bytes_per_token = float(policy.kv_bytes_per_token)
        self.window_bytes = int(policy.hot_bytes)
        self.block_tokens = policy.block_tokens_for(self.kv_bytes_per_token)
        self.resident: list[KVBlock] = []
        self.archive: dict[str, KVBlock] = {}
        self.position = 0
        self.stats = {"appended": 0, "evicted": 0, "prefetched": 0, "recomputed": 0, "prefix_hits": 0}

    def _make_block(self, text_block: Block) -> KVBlock:
        # When the caller supplies exact token ids, use their count; the
        # Block.tokens property is a chars/4 estimate and would inflate the
        # simulated block (e.g. 90 for a real 64-token chunk).
        ids = text_block.meta.get("token_ids")
        tokens = len(ids) if ids else text_block.tokens
        return KVBlock(
            id=new_id(), block_id=text_block.id, token_start=self.position,
            token_end=self.position + tokens, tokens=tokens,
            kv_bytes=int(tokens * self.kv_bytes_per_token), tier="hot",
            state="resident", text_ref=text_block.id, meta=dict(text_block.meta),
        )

    def _unpinned_victims(self, exclude: set[str] | None = None) -> list[KVBlock]:
        exclude = exclude or set()
        return sorted(
            (b for b in self.resident if b.id not in exclude and not b.meta.get("pinned")),
            key=lambda b: b.token_start,
        )

    def _archive(self, block: KVBlock) -> None:
        if block in self.resident:
            self.resident.remove(block)
        block.state = "archived"
        block.tier = "warm"
        self.archive[block.id] = block
        self.stats["evicted"] += 1

    def _enforce_window(self) -> None:
        while sum(b.kv_bytes for b in self.resident) > self.window_bytes:
            victims = self._unpinned_victims()
            if not victims:
                break
            self._archive(victims[0])

    def _make_room(self, block: KVBlock, exclude: set[str]) -> bool:
        while sum(b.kv_bytes for b in self.resident if b.id not in exclude) + block.kv_bytes > self.window_bytes:
            victims = self._unpinned_victims(exclude)
            if not victims:
                return False
            self._archive(victims[0])
        return True

    def _insert(self, block: KVBlock, stat: str) -> KVBlock:
        self.resident.append(block)
        self.resident.sort(key=lambda b: b.token_start)
        self.position = max(self.position, block.token_end)
        self._enforce_window()
        self.stats[stat] += 1
        return block

    def append_block(self, text_block: Block) -> KVBlock:
        return self._insert(self._make_block(text_block), "appended")

    def recompute_text_block(self, text_block: Block) -> KVBlock | None:
        block = self._make_block(text_block)
        if not self._make_room(block, exclude=set()):
            return None
        return self._insert(block, "recomputed")

    def prefetch_block(self, block_id: str) -> KVBlock | None:
        block = self.archive.get(block_id)
        if block is None:
            return None
        if not self._make_room(block, exclude={block.id}):
            return None
        self.archive.pop(block_id, None)
        block.state = "resident"
        block.tier = "hot"
        self.resident.append(block)
        self.resident.sort(key=lambda b: b.token_start)
        self.stats["prefetched"] += 1
        return block

    def recompute_block(self, block_id: str) -> KVBlock | None:
        block = self.archive.get(block_id)
        if block is None:
            return None
        if not self._make_room(block, exclude={block.id}):
            return None
        self.archive.pop(block_id, None)
        block.state = "resident"
        block.tier = "hot"
        self.resident.append(block)
        self.resident.sort(key=lambda b: b.token_start)
        self.stats["recomputed"] += 1
        return block

    def evict_block(self, block_id: str) -> KVBlock | None:
        block = next((b for b in self.resident if b.id == block_id), None)
        if block is None:
            return self.archive.get(block_id)
        self._archive(block)
        return block

    def prefix_match(self, tokens: int) -> int:
        # The invariant: every position up to `position` is resident or archived.
        self.stats["prefix_hits"] += 1
        return max(0, min(int(tokens), self.position))

    def get(self, block_id: str) -> KVBlock | None:
        for block in self.resident:
            if block.id == block_id:
                return block
        return self.archive.get(block_id)

    def resident_blocks(self) -> list[KVBlock]:
        return sorted(self.resident, key=lambda b: b.token_start)

    def archive_blocks(self) -> list[KVBlock]:
        return sorted(self.archive.values(), key=lambda b: b.token_start)

    def stats_dict(self) -> dict:
        return {
            **self.stats,
            "position": self.position,
            "block_tokens": self.block_tokens,
            "resident_blocks": len(self.resident),
            "archive_blocks": len(self.archive),
            "resident_bytes": sum(b.kv_bytes for b in self.resident),
            "archive_bytes": sum(b.kv_bytes for b in self.archive.values()),
        }


class KVBlockManager:
    """Maps text blocks to KV blocks and chooses prefetch vs recompute.

    This is the adapter seam: a NeuroWare adapter implements the same
    ensure/recall/evict calls against the real engine's window + archive.
    """

    def __init__(self, store: TierStore, policy: KVPolicy,
                 engine: SimulatedKVEngine | None = None,
                 cost_model: KVCostModel | None = None):
        self.store = store
        self.policy = policy
        self.engine = engine or SimulatedKVEngine(policy)
        self.cost_model = cost_model or KVCostModel(policy.costs(), policy.block_overhead_s)
        self.by_text: dict[str, str] = {}

    def ensure(self, text_block: Block) -> KVBlock:
        kv_id = self.by_text.get(text_block.id)
        if kv_id is not None:
            block = self.engine.get(kv_id)
            if block is not None:
                return block
        block = self.engine.append_block(text_block)
        self.by_text[text_block.id] = block.id
        return block

    def recall(self, text_block_id: str) -> KVBlock | None:
        kv_id = self.by_text.get(text_block_id)
        if kv_id is None:
            text_block = self.store.get(text_block_id, touch=False)
            if text_block is None:
                return None
            block = self.engine.recompute_text_block(text_block)
            if block is not None:
                self.by_text[text_block_id] = block.id
            return block
        block = self.engine.get(kv_id)
        if block is None:
            return None
        if block.state == "resident":
            return block
        if self.cost_model.cheaper(block) == "recompute":
            return self.engine.recompute_block(kv_id) or block
        return self.engine.prefetch_block(kv_id) or block

    def evict(self, text_block_id: str) -> KVBlock | None:
        kv_id = self.by_text.get(text_block_id)
        if kv_id is None:
            return None
        block = self.engine.evict_block(kv_id)
        if block is not None:
            self.by_text[text_block_id] = block.id
        return block

    def resident_text_blocks(self) -> list[Block]:
        out = []
        for kv in self.engine.resident_blocks():
            text = self.store.get(kv.block_id, touch=False)
            if text is not None:
                out.append(text)
        return out

    def archive_text_blocks(self) -> list[Block]:
        out = []
        for kv in self.engine.archive_blocks():
            text = self.store.get(kv.block_id, touch=False)
            if text is not None:
                out.append(text)
        return out