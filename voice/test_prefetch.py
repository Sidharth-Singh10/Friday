import asyncio
from pathlib import Path
from tempfile import TemporaryDirectory
import threading
import unittest
from unittest.mock import patch

import numpy as np
import soundfile as sf

import prefetch
from prefetch import Buffer
from study import evidence_key


class FakePack:
    source_hash = "test"
    def __init__(self, folder, entries):
        self.folder = Path(folder)
        self._entries = entries
        self.valid = True
        self.threads = []

    @property
    def entries(self):
        self.threads.append(("entries", threading.get_ident()))
        return self._entries

    def current(self):
        self.threads.append(("current", threading.get_ident()))
        return self.valid

    def path(self, entry):
        self.threads.append(("path", threading.get_ident()))
        return self.folder / (entry["id"] + ".wav")


class PrefetchTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.folder = Path(self.enterContext(TemporaryDirectory()))

    def write(self, name, samples=None, rate=24000, channels=1, verified=True, **extra):
        samples = np.ones(2400, dtype=np.float32) * .25 if samples is None else samples
        if channels == 2:
            samples = np.column_stack([samples, samples])
        path = self.folder / (name + ".wav")
        sf.write(path, samples, rate)
        entry = dict(id=name, verified=verified, answer="answer " + name)
        entry.update(extra)
        return entry

    def pack(self, entries):
        return FakePack(self.folder, entries)

    async def test_ordered_max_three_and_cached_pcm(self):
        entries = [self.write(f"q{i}") for i in range(1, 5)]
        pack = self.pack(entries)
        buf = Buffer()
        await buf.fill(pack, ["q1", "q2", "q3", "q4", "missing", "q2"])
        self.assertEqual(len(buf), 3)
        for entry in entries[:3]:
            pcm = buf.get(pack, entry)
            self.assertIsNotNone(pcm)
            self.assertEqual(pcm.dtype, np.float32)
            self.assertEqual(pcm.ndim, 1)
            np.testing.assert_allclose(pcm, np.full(2400, .25, dtype=np.float32))
        self.assertIsNone(buf.get(pack, entries[3]))
        self.assertIsNone(buf.get(pack, "q4"))
        self.assertIsNone(buf.get(pack, {"id": "missing", "verified": True}))

    async def test_eligibility_gate(self):
        supported = self.write("supported")
        supported.update(verified=False, verification={"status": "supported", "confidence": .99})
        supported["questions"] = ["test question"]
        supported["verification"]["binding"] = evidence_key(supported,FakePack.source_hash)
        entries = [
            self.write("reviewed", verification={"status": "draft", "confidence": 0}),
            supported,
            self.write("truthy", verified=1),
            self.write("low_confidence", verified=False,
                       verification={"status": "supported", "confidence": .989}),
            self.write("wrong_status", verified=False,
                       verification={"status": "unsupported", "confidence": .999}),
            self.write("bool_confidence", verified=False,
                       verification={"status": "supported", "confidence": True}),
        ]
        pack = self.pack(entries)
        buf = Buffer()
        await buf.fill(pack, [e["id"] for e in entries])
        self.assertEqual(len(buf), 2)
        self.assertIsNotNone(buf.get(pack, entries[0]))
        self.assertIsNotNone(buf.get(pack, supported))
        for entry in entries[2:]:
            self.assertIsNone(buf.get(pack, entry))

    async def test_rejects_wrong_rate_stereo_empty_and_missing(self):
        wrong_rate = self.write("wrong_rate", rate=16000)
        stereo = self.write("stereo", channels=2)
        silent = self.write("silent", samples=np.zeros(1000, dtype=np.float32))
        missing = dict(id="missing", verified=True)
        good = self.write("good")
        pack = self.pack([wrong_rate, stereo, silent, missing, good])
        buf = Buffer()
        await buf.fill(pack, ["wrong_rate", "stereo", "silent", "missing", "good"])
        self.assertEqual(len(buf), 1)
        self.assertIsNotNone(buf.get(pack, good))
        self.assertIsNone(buf.get(pack, silent))
        self.assertIsNone(buf.get(pack, wrong_rate))
        self.assertIsNone(buf.get(pack, stereo))
        self.assertIsNone(buf.get(pack, missing))

    async def test_byte_limit_and_oversized_clip(self):
        first = self.write("first", samples=np.ones(1000, dtype=np.float32))
        second = self.write("second", samples=np.ones(1000, dtype=np.float32))
        third = self.write("third", samples=np.ones(1000, dtype=np.float32))
        pack = self.pack([first, second, third])
        buf = Buffer(max_bytes=8000)
        await buf.fill(pack, ["first", "second", "third"])
        self.assertEqual(len(buf), 2)
        self.assertEqual(buf.total_bytes, 8000)
        self.assertIsNotNone(buf.get(pack, first))
        self.assertIsNotNone(buf.get(pack, second))
        self.assertIsNone(buf.get(pack, third))

        huge = self.write("huge", samples=np.ones(3000, dtype=np.float32))
        small = self.write("small", samples=np.ones(500, dtype=np.float32))
        pack = self.pack([huge, small])
        await buf.fill(pack, ["huge", "small"])
        self.assertEqual(len(buf), 1)
        self.assertEqual(buf.total_bytes, 2000)
        self.assertIsNone(buf.get(pack, huge))
        self.assertIsNotNone(buf.get(pack, small))

    async def test_pack_reads_and_audio_read_happen_off_event_loop(self):
        entry = self.write("q1")
        pack = self.pack([entry])
        main_thread = threading.get_ident()
        read_threads = []
        original = sf.read

        def tracked_read(*args, **kwargs):
            read_threads.append(threading.get_ident())
            return original(*args, **kwargs)

        buf = Buffer()
        with patch("prefetch.sf.read", side_effect=tracked_read):
            await buf.fill(pack, ["q1"])
        self.assertTrue(pack.threads)
        self.assertTrue(all(thread != main_thread for _, thread in pack.threads))
        self.assertEqual(len(read_threads), 1)
        self.assertNotEqual(read_threads[0], main_thread)
        pack.threads.clear()
        self.assertIsNotNone(await asyncio.to_thread(buf.get, pack, entry))

    async def test_pack_invalidation_and_clear(self):
        entry = self.write("q1")
        pack = self.pack([entry])
        buf = Buffer()
        await buf.fill(pack, ["q1"])
        self.assertIsNotNone(buf.get(pack, entry))
        pack.valid = False
        self.assertIsNone(buf.get(pack, entry))
        self.assertEqual(len(buf), 0)
        self.assertEqual(buf.total_bytes, 0)

        pack.valid = True
        await buf.fill(pack, ["q1"])
        self.assertIsNotNone(buf.get(pack, entry))
        buf.clear()
        self.assertEqual(len(buf), 0)
        self.assertIsNone(buf.get(pack, entry))

        other = self.pack([entry])
        await buf.fill(pack, ["q1"])
        self.assertIsNone(buf.get(other, entry))
        self.assertEqual(len(buf), 0)

    async def test_invalidated_during_read_is_discarded(self):
        entry = self.write("q1")
        pack = self.pack([entry])
        original = sf.read

        def invalidating_read(*args, **kwargs):
            pack.valid = False
            return original(*args, **kwargs)

        buf = Buffer()
        with patch("prefetch.sf.read", side_effect=invalidating_read):
            await buf.fill(pack, ["q1"])
        self.assertEqual(len(buf), 0)
        pack.valid = True
        self.assertIsNone(buf.get(pack, entry))

    async def test_ineligible_entry_removed_on_get(self):
        entry = self.write("q1")
        pack = self.pack([entry])
        buf = Buffer()
        await buf.fill(pack, ["q1"])
        entry["verified"] = False
        self.assertIsNone(buf.get(pack, entry))
        self.assertEqual(len(buf), 0)
        self.assertEqual(buf.total_bytes, 0)

    async def wait_for(self, event):
        for _ in range(200):
            if event.is_set():
                return
            await asyncio.sleep(.01)
        self.fail("worker thread did not start")

    async def test_cancelled_fill_does_not_commit_late_audio(self):
        entry = self.write("q1")
        pack = self.pack([entry])
        entered = threading.Event()
        release = threading.Event()
        original = sf.read

        def slow_read(*args, **kwargs):
            entered.set()
            release.wait(5)
            return original(*args, **kwargs)

        buf = Buffer()
        try:
            with patch("prefetch.sf.read", side_effect=slow_read):
                task = asyncio.create_task(buf.fill(pack, ["q1"]))
                await self.wait_for(entered)
                task.cancel()
                with self.assertRaises(asyncio.CancelledError):
                    await task
                release.set()
                await asyncio.sleep(.05)
                self.assertEqual(len(buf), 0)
                self.assertIsNone(buf.get(pack, entry))
        finally:
            release.set()

    async def test_clear_and_newer_fill_ignore_late_results(self):
        old = self.write("old")
        new = self.write("new")
        pack = self.pack([old, new])
        entered = threading.Event()
        release = threading.Event()
        original = sf.read

        def slow_old(*args, **kwargs):
            if Path(args[0]).name == "old.wav":
                entered.set()
                release.wait(5)
            return original(*args, **kwargs)

        buf = Buffer()
        try:
            with patch("prefetch.sf.read", side_effect=slow_old):
                stale = asyncio.create_task(buf.fill(pack, ["old"]))
                await self.wait_for(entered)
                buf.clear()
                release.set()
                await stale
                self.assertIsNone(buf.get(pack, old))

                entered.clear()
                release.clear()
                stale = asyncio.create_task(buf.fill(pack, ["old"]))
                await self.wait_for(entered)
                await buf.fill(pack, ["new"])
                release.set()
                await stale
                self.assertIsNotNone(buf.get(pack, new))
                self.assertIsNone(buf.get(pack, old))
                self.assertEqual(len(buf), 1)
        finally:
            release.set()
