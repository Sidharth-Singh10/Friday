"""Bounded asynchronous prefetch buffer for existing prepared audio clips."""
import asyncio

import numpy as np
import soundfile as sf
from study import eligible

MAX_ENTRIES = 3
MAX_BYTES = 8 * 1024 * 1024
RATE = 24000


def _entries(pack):
    entries = pack.entries
    return list(entries.values()) if isinstance(entries, dict) else list(entries)


def _snapshot(pack, ids):
    """Resolve ordered eligible IDs in a worker thread. All pack reads stay off-loop."""
    if not pack.current():
        return None
    by_id = {}
    for entry in _entries(pack):
        if isinstance(entry, dict) and isinstance(entry.get("id"), str):
            by_id.setdefault(entry["id"], entry)
    candidates = []
    seen = set()
    for entry_id in ids:
        if not isinstance(entry_id, str) or entry_id in seen:
            continue
        seen.add(entry_id)
        entry = by_id.get(entry_id)
        if entry is None or not eligible(entry,pack.source_hash):
            continue
        try:
            path = pack.path(entry)
        except (OSError, KeyError, TypeError, ValueError):
            continue
        candidates.append((entry_id, path))
    return candidates


def _read(pack, path):
    """Read one existing 24 kHz mono cached WAV in a worker thread."""
    if not pack.current():
        return None
    try:
        samples, rate = sf.read(path, dtype="float32")
    except (OSError, TypeError, ValueError, RuntimeError, sf.LibsndfileError):
        return None
    if rate != RATE or samples.ndim != 1 or not samples.size:
        return None
    if not np.isfinite(samples).all() or np.max(np.abs(samples))<=.01:
        return None
    if not pack.current():
        return None
    return np.ascontiguousarray(samples, dtype=np.float32)


class Buffer:
    """At most three ordered PCM clips, bounded by total sample bytes."""

    def __init__(self, max_entries=None, max_bytes=None):
        self.max_entries = MAX_ENTRIES if max_entries is None else max_entries
        self.max_bytes = MAX_BYTES if max_bytes is None else max_bytes
        if self.max_entries < 0 or self.max_bytes < 0:
            raise ValueError("Buffer limits must be non-negative")
        self._generation = 0
        self._pack = None
        self._items = {}
        self._bytes = 0

    def __len__(self):
        return len(self._items)

    @property
    def total_bytes(self):
        return self._bytes

    def clear(self):
        self._generation += 1
        self._pack = None
        self._items = {}
        self._bytes = 0

    async def fill(self, pack, ids):
        """Replace buffered clips with up to the first eligible IDs that fit.

        Loading happens in worker threads and commits atomically. A newer fill,
        clear(), cancellation, or pack invalidation discards late results.
        """
        if isinstance(ids, str):
            ids = [ids]
        else:
            ids = list(ids)
        self._generation += 1
        generation = self._generation
        self._pack = None
        self._items = {}
        self._bytes = 0
        try:
            candidates = await asyncio.to_thread(_snapshot, pack, ids)
            if generation != self._generation or not candidates:
                return
            loaded = {}
            total = 0
            for entry_id, path in candidates:
                if generation != self._generation:
                    return
                if len(loaded) >= self.max_entries or total >= self.max_bytes:
                    break
                pcm = await asyncio.to_thread(_read, pack, path)
                if generation != self._generation:
                    return
                if pcm is None:
                    continue
                size = int(pcm.nbytes)
                if size > self.max_bytes - total:
                    continue
                loaded[entry_id] = pcm
                total += size
            if generation != self._generation or not loaded:
                return
            current = await asyncio.to_thread(pack.current)
            if generation != self._generation or not current:
                return
            self._pack = pack
            self._items = loaded
            self._bytes = total
        except asyncio.CancelledError:
            if generation == self._generation:
                self.clear()
            raise

    def get(self, pack, entry):
        """Return buffered PCM for a still-current, eligible pack entry."""
        entry_id = entry.get("id") if isinstance(entry, dict) else entry
        if not isinstance(entry_id, str) or self._pack is not pack:
            if self._pack is not None and self._pack is not pack:
                self.clear()
            return None
        try:
            current = pack.current()
        except Exception:
            current = False
        if not current:
            self.clear()
            return None
        pcm = self._items.get(entry_id)
        if pcm is None:
            return None
        try:
            canonical = next((e for e in _entries(pack)
                              if isinstance(e, dict) and e.get("id") == entry_id), None)
        except Exception:
            self.clear()
            return None
        if canonical is None or not eligible(canonical,pack.source_hash):
            self._bytes -= int(pcm.nbytes)
            del self._items[entry_id]
            return None
        return pcm
