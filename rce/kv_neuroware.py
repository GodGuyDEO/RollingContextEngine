"""Real NeuroWare block-KV adapter for the RCE KV block contract.

The engine's block tier is a forward-only contiguous window: the slab holds the
last NW_KV_WINDOW tokens, and the host archive holds everything older. That is
not the simulator's resident-set model, so this adapter is explicit about the
mapping:

* ``ensure`` appends to the live stream (the engine's block tier allocates,
  writes, and evicts whole blocks at the tail).
* ``prefetch_block`` / ``evict_block`` move a block between the slab and the
  host archive. Prefetch is only safe while the block is inside the live window
  (the engine's window is contiguous and ends at the current position); the
  manager subclass below routes outside-window recalls to an assembly recompute
  instead of mutating the window.
* ``recompute_assembly`` rebuilds the KV from the text: the target block plus
  the blocks after it (the recent tail), reset and re-prefilled. This is the
  real-engine equivalent of the contract's "recompute from the text archive"
  for a block that is outside the live window.

The block size is the engine's NW_KV_BLOCK; token blocks are built to that
size so one manager block is one engine block.
"""

from __future__ import annotations

import ctypes
from pathlib import PurePath
from typing import Iterable

from .kv import KVBlock, KVBlockManager

DEFAULT_KV_BYTES_PER_TOKEN = 144_000.0

# Measured resident_bytes / position for the shimmed models. 57,344 B/token is
# Qwen2.5-1.5B (56 KiB/token); the 144,000 default is the 4B-shaped cost figure
# and overstates the 1.5B by 2.5x.
KV_BYTES_PER_TOKEN_BY_MODEL = {
    "qwen2.5-1.5b": 57_344.0,
    "qwen3.5-4b": 73_728.0,
    "qwen3.5-9b": 147_456.0,
}


def kv_bytes_per_token_for(model_path: str) -> float:
    name = PurePath(model_path).name.lower()
    for key, value in KV_BYTES_PER_TOKEN_BY_MODEL.items():
        if key in name:
            return value
    return DEFAULT_KV_BYTES_PER_TOKEN


class NeuroWareKVEngine:
    def __init__(self, lib_path: str, model_path: str, block_size: int, window_tokens: int,
                 kv_bytes_per_token: float | None = None, block_mode: bool = True,
                 backend: str = "gl", max_pos: int = 4096):
        self.lib = ctypes.CDLL(lib_path)
        self._setup_lib()
        self.h = self.lib.nwkv_open(model_path.encode(), max_pos, block_size, window_tokens,
                                   1 if block_mode else 0, backend.encode())
        if not self.h:
            raise RuntimeError(self.last_error())
        self.block_size = int(block_size)
        self.window_tokens = int(window_tokens)
        self.kv_bytes_per_token = float(
            kv_bytes_per_token if kv_bytes_per_token is not None
            else kv_bytes_per_token_for(model_path)
        )
        self.history: list[int] = []
        self._text_by_start: dict[int, str] = {}
        self._start_by_text: dict[str, int] = {}
        self._block_tokens: dict[int, int] = {}
        self._order: list[str] = []
        self.stats = {"appended": 0, "prefetched": 0, "recomputed": 0, "evicted": 0}
        self._blocks: dict[str, list[int]] = {}

    def _setup_lib(self) -> None:
        lib = self.lib
        lib.nwkv_open.restype = ctypes.c_void_p
        lib.nwkv_open.argtypes = [ctypes.c_char_p, ctypes.c_int, ctypes.c_int, ctypes.c_int,
                                 ctypes.c_int, ctypes.c_char_p]
        lib.nwkv_close.argtypes = [ctypes.c_void_p]
        lib.nwkv_last_error.restype = ctypes.c_char_p
        for name in ("nwkv_position", "nwkv_block_size"):
            getattr(lib, name).restype = ctypes.c_int
            getattr(lib, name).argtypes = [ctypes.c_void_p]
        lib.nwkv_ensure_ids.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_int32), ctypes.c_int]
        lib.nwkv_ensure_ids.restype = ctypes.c_int
        lib.nwkv_reset_ids.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_int32), ctypes.c_int]
        lib.nwkv_reset_ids.restype = ctypes.c_int
        for name in ("nwkv_prefetch", "nwkv_evict", "nwkv_recompute",
                     "nwkv_recompute_keep_tail", "nwkv_is_resident",
                     "nwkv_is_archived", "nwkv_resident_starts", "nwkv_archived_starts",
                     "nwkv_block_tokens"):
            extra = ([ctypes.POINTER(ctypes.c_int), ctypes.c_int]
                     if name in ("nwkv_resident_starts", "nwkv_archived_starts")
                     else [ctypes.c_int])
            getattr(lib, name).argtypes = [ctypes.c_void_p] + extra
            getattr(lib, name).restype = ctypes.c_int
        lib.nwkv_resident_bytes.argtypes = [ctypes.c_void_p]
        lib.nwkv_resident_bytes.restype = ctypes.c_longlong
        lib.nwkv_archive_bytes.argtypes = [ctypes.c_void_p]
        lib.nwkv_archive_bytes.restype = ctypes.c_longlong
        lib.nwkv_encode.argtypes = [ctypes.c_void_p, ctypes.c_char_p, ctypes.POINTER(ctypes.c_int32), ctypes.c_int]
        lib.nwkv_encode.restype = ctypes.c_int
        lib.nwkv_decode.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_int32), ctypes.c_int,
                                    ctypes.c_char_p, ctypes.c_int]
        lib.nwkv_decode.restype = ctypes.c_int
        lib.nwkv_generate.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_int32), ctypes.c_int,
                                     ctypes.c_int, ctypes.POINTER(ctypes.c_int32)]
        lib.nwkv_generate.restype = ctypes.c_int
        lib.nwkv_logits.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_float), ctypes.c_int]
        lib.nwkv_logits.restype = ctypes.c_int

    # -- low level ---------------------------------------------------------

    def last_error(self) -> str:
        return self.lib.nwkv_last_error(self.h).decode(errors="replace")

    def close(self) -> None:
        if self.h:
            self.lib.nwkv_close(self.h)
            self.h = None

    def encode(self, text: str) -> list[int]:
        cap = max(256, len(text) * 8 + 32)
        buf = (ctypes.c_int32 * cap)()
        n = self.lib.nwkv_encode(self.h, text.encode(), buf, cap)
        if n < 0:
            raise RuntimeError(self.last_error())
        return list(buf[:n])

    def decode(self, ids: Iterable[int]) -> str:
        v = list(ids)
        cap = max(256, len(v) * 8 + 64)
        buf = ctypes.create_string_buffer(cap)
        n = self.lib.nwkv_decode(self.h, (ctypes.c_int32 * len(v))(*v), len(v), buf, cap)
        if n < 0:
            raise RuntimeError(self.last_error())
        return buf.value.decode(errors="replace")

    def _ensure(self, ids: list[int]) -> None:
        if not ids:
            return
        arr = (ctypes.c_int32 * len(ids))(*ids)
        pos = self.lib.nwkv_ensure_ids(self.h, arr, len(ids))
        if pos < 0:
            raise RuntimeError(self.last_error())
        self.history.extend(ids)

    def position(self) -> int:
        return int(self.lib.nwkv_position(self.h))

    def generate(self, prompt_ids: list[int], n_out: int) -> list[int]:
        """Append prompt_ids to the live KV, then greedily generate n_out tokens."""
        if not prompt_ids:
            raise RuntimeError("generate needs a non-empty prompt")
        arr = (ctypes.c_int32 * len(prompt_ids))(*prompt_ids)
        out = (ctypes.c_int32 * n_out)()
        got = self.lib.nwkv_generate(self.h, arr, len(prompt_ids), n_out, out)
        if got < 0:
            raise RuntimeError(self.last_error())
        self.history.extend(prompt_ids)
        return list(out[:got])

    def logits(self) -> list[float]:
        """Last-position logits from the most recent prefill/step."""
        cap = 1 << 20
        buf = (ctypes.c_float * cap)()
        n = self.lib.nwkv_logits(self.h, buf, cap)
        if n < 0:
            raise RuntimeError(self.last_error())
        return list(buf[:n])

    def reset(self) -> None:
        """Clear the KV and history (shim n=0 reset) before a fresh assembly prefill."""
        self.lib.nwkv_reset_ids(self.h, None, 0)
        self.history.clear()

    def _is_resident(self, start: int) -> bool:
        return bool(self.lib.nwkv_is_resident(self.h, start))

    def _starts(self, resident: bool) -> list[int]:
        cap = 4096
        out = (ctypes.c_int * cap)()
        n = (self.lib.nwkv_resident_starts if resident else self.lib.nwkv_archived_starts)(self.h, out, cap)
        return list(out[:n])

    # -- KV block interface (mirrors SimulatedKVEngine) ----------------------

    def _kv_block(self, text_id: str) -> KVBlock | None:
        start = self._start_by_text.get(text_id)
        if start is None:
            return None
        pos = self.position()
        n = self._block_tokens.get(start, max(0, min(self.block_size, pos - start)))
        n = max(0, min(n, max(0, pos - start)))
        resident = self._is_resident(start)
        return KVBlock(
            id=text_id, block_id=text_id, token_start=start, token_end=start + n, tokens=n,
            kv_bytes=int(n * self.kv_bytes_per_token), tier="hot" if resident else "warm",
            state="resident" if resident else "archived", text_ref=text_id,
            meta={"token_ids": self._blocks.get(text_id, [])},
        )

    def append_block(self, text_block) -> KVBlock:
        ids = list(text_block.meta.get("token_ids") or self.encode(text_block.text))
        start = len(self.history)
        if start and start % self.block_size:
            raise RuntimeError(
                f"block {text_block.id} starts at token {start}, not block-aligned; "
                "build token blocks with build_token_blocks()"
            )
        existing = self._start_by_text.get(text_block.id)
        if existing is not None:
            return self._kv_block(text_block.id)
        if start + len(ids) > self.position():
            self._ensure(ids)
        self._text_by_start[start] = text_block.id
        self._start_by_text[text_block.id] = start
        self._block_tokens[start] = len(ids)
        self._blocks[text_block.id] = ids
        self._order.append(text_block.id)
        self.stats["appended"] += 1
        return self._kv_block(text_block.id)

    def get(self, kv_id: str) -> KVBlock | None:
        return self._kv_block(kv_id)

    def prefetch_block(self, kv_id: str) -> KVBlock | None:
        start = self._start_by_text.get(kv_id)
        if start is None:
            return None
        if self.lib.nwkv_prefetch(self.h, start) < 0:
            return None
        self.stats["prefetched"] += 1
        return self._kv_block(kv_id)

    def recompute_block(self, kv_id: str) -> KVBlock | None:
        start = self._start_by_text.get(kv_id)
        if start is None:
            return None
        if self.lib.nwkv_recompute(self.h, start) < 0:
            return None
        self.stats["recomputed"] += 1
        return self._kv_block(kv_id)

    def recompute_block_keep_tail(self, kv_id: str) -> KVBlock | None:
        """Recompute one block in place, keeping the resident tail.

        Used when the target is archived but the archive copy may be stale and
        the tail is resident: prefetch the target, rebuild it with the same
        resident context, and leave the tail alone.
        """
        start = self._start_by_text.get(kv_id)
        if start is None:
            return None
        if self.lib.nwkv_recompute_keep_tail(self.h, start) < 0:
            return None
        self.stats["recomputed"] += 1
        return self._kv_block(kv_id)

    def evict_block(self, kv_id: str) -> KVBlock | None:
        start = self._start_by_text.get(kv_id)
        if start is None:
            return None
        if self.lib.nwkv_evict(self.h, start) < 0:
            return None
        self.stats["evicted"] += 1
        return self._kv_block(kv_id)

    def recompute_text_block(self, text_block) -> KVBlock | None:
        # A never-ensured block is appended; there is no older KV to rebuild.
        return self.append_block(text_block)

    def resident_blocks(self) -> list[KVBlock]:
        return [b for b in (self._kv_block(t) for t in self._start_by_text) if b and b.state == "resident"]

    def archive_blocks(self) -> list[KVBlock]:
        return [b for b in (self._kv_block(t) for t in self._start_by_text) if b and b.state == "archived"]

    def resident_starts(self) -> list[int]:
        cap = 4096
        out = (ctypes.c_int * cap)()
        n = self.lib.nwkv_resident_starts(self.h, out, cap)
        return list(out[:n])

    def evict_start(self, start: int) -> bool:
        return self.lib.nwkv_evict(self.h, start) == 0

    def stats_dict(self) -> dict:
        return {
            **self.stats,
            "position": self.position(),
            "block_tokens": self.block_size,
            "resident_blocks": len(self.resident_blocks()),
            "archive_blocks": len(self.archive_blocks()),
            "resident_bytes": int(self.lib.nwkv_resident_bytes(self.h)),
            "archive_bytes": int(self.lib.nwkv_archive_bytes(self.h)),
        }

    # -- assembly recompute ---------------------------------------------------

    def recompute_assembly(self, text_id: str) -> KVBlock | None:
        """Rebuild the KV as [target block + the blocks after it] and return it.

        This is the real-engine path for a block outside the live window: the
        engine's slab is a contiguous prefix window, so bringing an old block in
        means re-prefilling the target and the recent tail, not shifting the
        old block into the current window.
        """
        try:
            idx = self._order.index(text_id)
        except ValueError:
            return None
        assembly = self._order[idx:]
        ids: list[int] = []
        for t in assembly:
            ids.extend(self._blocks.get(t, []))
        arr = (ctypes.c_int32 * len(ids))(*ids)
        pos = self.lib.nwkv_reset_ids(self.h, arr, len(ids))
        if pos < 0:
            return None
        self.history = list(ids)
        # Re-map every block in the assembly to its new start.
        start = 0
        for t in assembly:
            n = len(self._blocks.get(t, []))
            self._start_by_text[t] = start
            self._text_by_start[start] = t
            self._block_tokens[start] = n
            start += n
        # Blocks before the target are no longer in the engine; drop their maps.
        for t in self._order[:idx]:
            old = self._start_by_text.pop(t, None)
            if old is not None:
                self._text_by_start.pop(old, None)
        self._order[:] = assembly
        self.stats["recomputed"] += 1
        return self._kv_block(text_id)


class NeuroWareKVBlockManager(KVBlockManager):
    """The contract manager with the engine's contiguous-window semantics.

    A resident block is returned directly. An in-window non-resident block is
    restored from the host archive with `prefetch_block` (its tail is already
    resident, so the slab does not need to shift). Only a block older than the
    live window — or one with an archived block after it — falls back to the
    assembly recompute (target + the blocks after it), because the slab cannot
    span the whole prompt.
    """

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.partial_recompute = False

    def recall(self, text_block_id: str):
        block = self.engine.get(text_block_id)
        if block is None:
            text_block = self.store.get(text_block_id, touch=False)
            if text_block is None:
                return None
            block = self.engine.recompute_text_block(text_block)
            if block is not None:
                self.by_text[text_block_id] = block.id
            return block
        if block.state == "resident":
            return block
        if self._can_prefetch(block):
            if self.partial_recompute and self._can_partial(block):
                rebuilt = self.recompute_assembly_partial(text_block_id)
                if rebuilt is not None:
                    return rebuilt
            rebuilt = self.engine.prefetch_block(text_block_id)
            if rebuilt is not None:
                return rebuilt
        rebuilt = self.engine.recompute_assembly(text_block_id)
        return rebuilt or block

    def recompute_assembly_partial(self, text_block_id: str):
        """Recompute one archived block in place, keeping the resident tail.

        The target is prefetched from its archive slot, rebuilt with the same
        resident context, and the tail is left resident. Use when the archive
        copy may be stale and the tail is resident: the full assembly recompute
        (target + tail) is the fallback, the partial recompute is correct and
        cheaper when the target is the only block that needs rebuilding.
        """
        block = self.engine.get(text_block_id)
        if block is None:
            return None
        if block.state == "resident":
            return block
        try:
            order = self.engine._order
            idx = order.index(text_block_id)
        except ValueError:
            return None
        tail = order[idx + 1:]
        context = order[:idx]
        for t in tail + context:
            other = self.engine.get(t)
            if other is None or other.state != "resident":
                return None
        if self.engine.prefetch_block(text_block_id) is None:
            return None
        rebuilt = self.engine.recompute_block_keep_tail(text_block_id)
        return rebuilt or self.engine.get(text_block_id)

    def _can_prefetch(self, block) -> bool:
        """True when the block and its tail are both inside the live window.

        The engine's slab is the last `window_tokens` tokens. A block whose
        start is in that range can be restored from the host archive in place;
        its tail is already resident, so prefetch does not disturb it. Older
        blocks need the assembly recompute (the slab cannot span the prompt).
        If anything after the target is archived, the assembly is the safe
        path: it rebuilds the target and the tail together.
        """
        start = int(getattr(block, "token_start", 0) or 0)
        position = int(self.engine.position())
        window = int(self.engine.window_tokens)
        if not (start < position and start >= position - window):
            return False
        for kv_id in self.by_text.values():
            other = self.engine.get(kv_id)
            if other is None:
                continue
            if block.token_start < other.token_start < position and other.state != "resident":
                return False
        return True

    def _can_partial(self, block) -> bool:
        """Partial recompute needs room to shift the tail without evicting context.

        The engine's slab is contiguous and compacts on eviction. Bringing an
        archived block back shifts every block after it right; if the slab is
        full, the oldest blocks — which are exactly the context before the
        target — are evicted first, and the in-place rebuild would run against
        a missing prefix. Only when the slab has room for the whole block is
        the tail-safe rebuild valid; otherwise the assembly recompute (which
        re-prefills from the token history, not the slab) is the correct path.
        """
        if not self._can_prefetch(block):
            return False
        window = int(self.engine.window_tokens)
        if window <= 0:
            return True  # full-context slab: capacity is max_pos, not exposed
        position = int(self.engine.position())
        need = int(getattr(block, "tokens", self.engine.block_size) or self.engine.block_size)
        return position + need <= window