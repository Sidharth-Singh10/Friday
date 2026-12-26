import asyncio
import json
from datetime import datetime, timedelta, timezone
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import AsyncMock, patch

import freshness
import study
import topics

UTC = timezone.utc
NOW = datetime(2026, 12, 26, 12, 0, tzinfo=UTC)
MISSING = object()


class FreshnessTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        directory = self.enterContext(TemporaryDirectory())
        self.root = Path(directory)
        self.enterContext(patch("study.ROOT", self.root))

    def write_pack(self, name="Cooking", fetched=NOW, *, material_expiry=MISSING,
                   pack_expiry=MISSING, omit_fetched=False, omit_material=False):
        folder = study.topic_path(name)
        folder.mkdir(parents=True, exist_ok=True)
        material = {"topic": name, "queries": ["q"], "sources": []}
        if not omit_fetched:
            material["fetched"] = fetched.isoformat() if isinstance(fetched, datetime) else fetched
        if material_expiry is not MISSING:
            material["expires_at"] = material_expiry
        raw = json.dumps(material, indent=2, ensure_ascii=False).encode()
        revision = study.digest(raw)
        if not omit_material:
            (folder / (revision + ".json")).write_bytes(raw)
        pack = {"section": name, "model": "m", "entries": [], "research_sha256": revision}
        if pack_expiry is not MISSING:
            pack["expires_at"] = pack_expiry
        (folder / "pack.json").write_text(json.dumps(pack))
        return folder

    def state(self, name="Cooking"):
        return json.loads((study.topic_path(name) / freshness.STATE_FILE).read_text())

    def stamp(self, value):
        return datetime.fromisoformat(value).astimezone(UTC)

    def test_fresh_pack_and_staleness_by_category(self):
        cases = [("Cooking", timedelta(days=14)),
                 ("Plate tectonics", timedelta(days=60)),
                 ("Python programming", timedelta(days=7)),
                 ("Latest election polls", timedelta(hours=12))]
        for name, ttl in cases:
            self.write_pack(name)
            self.assertFalse(freshness.needs_refresh(name, now=NOW + ttl - timedelta(seconds=1)))
            self.assertTrue(freshness.needs_refresh(name, now=NOW + ttl))

    def test_category_precedence_and_recent_years(self):
        self.assertEqual(freshness.topic_category("Latest AI news", now=NOW), "time_sensitive")
        self.assertEqual(freshness.topic_category("Artificial intelligence", now=NOW), "fast_moving")
        self.assertEqual(freshness.topic_category("World War II history", now=NOW), "evergreen")
        self.assertEqual(freshness.topic_category("Gardening", now=NOW), "standard")
        self.assertEqual(freshness.topic_category("2027 garden trends", now=NOW), "time_sensitive")

    def test_missing_pack_or_metadata_requires_refresh(self):
        self.assertTrue(freshness.needs_refresh("Never prepared", now=NOW))
        folder = self.write_pack()
        (folder / "pack.json").write_text("not json")
        self.assertTrue(freshness.needs_refresh("Cooking", now=NOW))
        folder = self.write_pack()
        (folder / "pack.json").write_text("[]")
        self.assertTrue(freshness.needs_refresh("Cooking", now=NOW))

    def test_missing_or_invalid_timestamps_require_refresh(self):
        self.write_pack(omit_fetched=True)
        self.assertTrue(freshness.needs_refresh("Cooking", now=NOW))
        for bad in (None, "", "yesterday", "2026-12-26T12:00:00", 123):
            self.write_pack(fetched=bad)
            self.assertTrue(freshness.needs_refresh("Cooking", now=NOW), bad)
        self.write_pack(fetched=NOW + timedelta(seconds=1))
        self.assertTrue(freshness.needs_refresh("Cooking", now=NOW))
        self.write_pack(fetched="2026-12-26T12:00:00Z")
        self.assertFalse(freshness.needs_refresh("Cooking", now=NOW))
        self.write_pack(omit_material=True)
        self.assertTrue(freshness.needs_refresh("Cooking", now=NOW))

    def test_invalid_source_hash_requires_refresh(self):
        folder = self.write_pack()
        material = next(p for p in folder.iterdir() if p.name.endswith(".json")
                        and p.name not in ("pack.json", freshness.STATE_FILE))
        pack = json.loads((folder / "pack.json").read_text())
        original = pack["research_sha256"]
        for bad in ("../" * 20, "ABC", "0" * 63, "g" * 64, None, 7):
            pack["research_sha256"] = bad
            (folder / "pack.json").write_text(json.dumps(pack))
            self.assertTrue(freshness.needs_refresh("Cooking", now=NOW), bad)
        pack["research_sha256"] = original
        (folder / "pack.json").write_text(json.dumps(pack))
        self.assertFalse(freshness.needs_refresh("Cooking", now=NOW))
        material.write_bytes(material.read_bytes() + b" ")
        self.assertTrue(freshness.needs_refresh("Cooking", now=NOW))
        material.unlink()
        self.assertTrue(freshness.needs_refresh("Cooking", now=NOW))

    def test_explicit_expiry_only_shortens_lifetime(self):
        self.write_pack(material_expiry=(NOW + timedelta(days=2)).isoformat())
        self.assertFalse(freshness.needs_refresh("Cooking", now=NOW + timedelta(days=1)))
        self.assertTrue(freshness.needs_refresh("Cooking", now=NOW + timedelta(days=2)))
        self.write_pack(pack_expiry=(NOW + timedelta(hours=1)).isoformat())
        self.assertTrue(freshness.needs_refresh("Cooking", now=NOW + timedelta(hours=1)))
        self.write_pack(fetched=NOW, pack_expiry=(NOW + timedelta(days=400)).isoformat())
        self.assertTrue(freshness.needs_refresh("Cooking", now=NOW + timedelta(days=14)))
        self.write_pack(pack_expiry="2026-12-26T13:00:00")
        self.assertTrue(freshness.needs_refresh("Cooking", now=NOW))
        self.write_pack(pack_expiry=None)
        self.assertTrue(freshness.needs_refresh("Cooking", now=NOW))

    def test_timezone_aware_input(self):
        self.write_pack()
        plus_two = NOW.astimezone(timezone(timedelta(hours=2)))
        self.assertFalse(freshness.needs_refresh("Cooking", now=plus_two))
        with self.assertRaises(ValueError):
            freshness.needs_refresh("Cooking", now=datetime(2026, 12, 26, 12, 0))
        with self.assertRaises(ValueError):
            freshness.needs_refresh("   ", now=NOW)

    async def test_not_due_does_not_call_prepare(self):
        self.write_pack()
        prepare = AsyncMock()
        with patch.object(topics, "prepare", prepare), patch.object(freshness, "_utcnow", return_value=NOW):
            self.assertFalse(await freshness.refresh_if_due("Cooking"))
            self.assertFalse(await freshness.refresh_if_due("Cooking", model="extra"))
        prepare.assert_not_awaited()

    async def test_due_success_forwards_arguments_and_clears_cooldown(self):
        self.write_pack(fetched=NOW - timedelta(days=20))
        calls = []

        async def prepare(name, **kwargs):
            calls.append((name, kwargs))
            self.write_pack(fetched=NOW)

        idle = AsyncMock()
        with patch.object(topics, "prepare", new=prepare), \
             patch.object(freshness, "_utcnow", return_value=NOW):
            self.assertTrue(await freshness.refresh_if_due("Cooking", idle=idle, model="demo"))
            self.assertFalse(freshness.needs_refresh("Cooking", now=NOW))
        self.assertEqual(len(calls), 1)
        self.assertEqual(calls[0][0], "Cooking")
        self.assertEqual(calls[0][1], {"refresh": True, "idle": idle, "model": "demo"})
        state = self.state()
        self.assertEqual(state["failures"], 0)
        self.assertIsNone(state["retry_after"])
        self.assertEqual(self.stamp(state["last_success"]), NOW)
        self.assertEqual(len(state["attempts"]), 1)

    async def test_missing_pack_is_refreshed(self):
        prepare = AsyncMock(return_value=Path("pack.json"))
        with patch.object(topics, "prepare", prepare), \
             patch.object(freshness, "_utcnow", return_value=NOW):
            self.assertTrue(await freshness.refresh_if_due("New topic"))
        prepare.assert_awaited_once_with("New topic", refresh=True, idle=None, model=None)

    async def test_failure_sets_durable_exponential_cooldown(self):
        self.write_pack(fetched=NOW - timedelta(days=20))
        prepare = AsyncMock(side_effect=TimeoutError("offline"))
        with patch.object(topics, "prepare", prepare), \
             patch.object(freshness, "_utcnow", return_value=NOW):
            self.assertFalse(await freshness.refresh_if_due("Cooking"))
        state = self.state()
        self.assertEqual(state["failures"], 1)
        self.assertEqual(self.stamp(state["retry_after"]), NOW + timedelta(minutes=15))
        self.assertIn("offline", state["last_error"])
        self.assertEqual(prepare.await_count, 1)

        with patch.object(topics, "prepare", prepare), \
             patch.object(freshness, "_utcnow", return_value=NOW + timedelta(minutes=14)):
            self.assertFalse(await freshness.refresh_if_due("Cooking"))
        self.assertEqual(prepare.await_count, 1)

        second = NOW + timedelta(minutes=15)
        with patch.object(topics, "prepare", prepare), \
             patch.object(freshness, "_utcnow", return_value=second):
            self.assertFalse(await freshness.refresh_if_due("Cooking"))
        self.assertEqual(prepare.await_count, 2)
        state = self.state()
        self.assertEqual(state["failures"], 2)
        self.assertEqual(self.stamp(state["retry_after"]), second + timedelta(minutes=30))

        third = second + timedelta(minutes=30)
        with patch.object(topics, "prepare", prepare), \
             patch.object(freshness, "_utcnow", return_value=third):
            self.assertFalse(await freshness.refresh_if_due("Cooking"))
        self.assertEqual(self.stamp(self.state()["retry_after"]), third + timedelta(minutes=60))

    async def test_retry_budget_is_bounded_and_slides(self):
        self.write_pack(fetched=NOW - timedelta(days=20))
        prepare = AsyncMock(side_effect=RuntimeError("down"))
        times = [NOW, NOW + timedelta(minutes=15), NOW + timedelta(minutes=45),
                 NOW + timedelta(minutes=105)]
        with patch.object(topics, "prepare", prepare):
            for moment in times:
                with patch.object(freshness, "_utcnow", return_value=moment):
                    self.assertFalse(await freshness.refresh_if_due("Cooking"))
        self.assertEqual(prepare.await_count, 4)
        with patch.object(topics, "prepare", prepare), \
             patch.object(freshness, "_utcnow", return_value=NOW + timedelta(minutes=225)):
            self.assertFalse(await freshness.refresh_if_due("Cooking"))
        self.assertEqual(prepare.await_count, 4)
        with patch.object(topics, "prepare", prepare), \
             patch.object(freshness, "_utcnow", return_value=NOW + timedelta(hours=24, seconds=1)):
            self.assertFalse(await freshness.refresh_if_due("Cooking"))
        self.assertEqual(prepare.await_count, 5)

    async def test_cooldown_is_capped(self):
        self.assertEqual(freshness._cooldown(1), freshness.RETRY_BASE)
        self.assertEqual(freshness._cooldown(100), freshness.RETRY_MAX)

    async def test_cancellation_persists_cooldown_and_reraises(self):
        self.write_pack(fetched=NOW - timedelta(days=20))
        started = asyncio.Event()

        async def blocked(name, **kwargs):
            started.set()
            await asyncio.Event().wait()

        prepare = AsyncMock(side_effect=blocked)
        with patch.object(topics, "prepare", prepare), \
             patch.object(freshness, "_utcnow", return_value=NOW):
            task = asyncio.create_task(freshness.refresh_if_due("Cooking"))
            await started.wait()
            task.cancel()
            with self.assertRaises(asyncio.CancelledError):
                await task
        self.assertEqual(prepare.await_count, 1)
        state = self.state()
        self.assertEqual(state["failures"], 1)
        self.assertEqual(state["last_error"], "cancelled")
        self.assertEqual(self.stamp(state["retry_after"]), NOW + timedelta(minutes=15))
        self.assertEqual(len(state["attempts"]), 1)
        with patch.object(topics, "prepare", prepare), \
             patch.object(freshness, "_utcnow", return_value=NOW + timedelta(minutes=1)):
            self.assertFalse(await freshness.refresh_if_due("Cooking"))
        self.assertEqual(prepare.await_count, 1)

    async def test_cancelled_attempt_can_succeed_after_cooldown(self):
        self.write_pack(fetched=NOW - timedelta(days=20))
        started = asyncio.Event()

        async def blocked(name, **kwargs):
            started.set()
            await asyncio.Event().wait()

        with patch.object(topics, "prepare", new=blocked), \
             patch.object(freshness, "_utcnow", return_value=NOW):
            task = asyncio.create_task(freshness.refresh_if_due("Cooking"))
            await started.wait()
            task.cancel()
            with self.assertRaises(asyncio.CancelledError):
                await task

        async def succeed(name, **kwargs):
            self.write_pack(fetched=NOW + timedelta(minutes=15))

        with patch.object(topics, "prepare", new=succeed), \
             patch.object(freshness, "_utcnow", return_value=NOW + timedelta(minutes=15)):
            self.assertTrue(await freshness.refresh_if_due("Cooking"))
        self.assertFalse(freshness.needs_refresh("Cooking", now=NOW + timedelta(minutes=15)))
        state = self.state()
        self.assertEqual(state["failures"], 0)
        self.assertIsNone(state["retry_after"])

    async def test_invalid_state_and_naive_clock(self):
        self.write_pack(fetched=NOW - timedelta(days=20))
        folder = study.topic_path("Cooking")
        (folder / freshness.STATE_FILE).write_text("{broken")
        prepare = AsyncMock(side_effect=RuntimeError("fail"))
        with patch.object(topics, "prepare", prepare), \
             patch.object(freshness, "_utcnow", return_value=NOW):
            self.assertFalse(await freshness.refresh_if_due("Cooking"))
        self.assertEqual(prepare.await_count, 1)
        with patch.object(freshness, "_utcnow", return_value=datetime(2026, 12, 26, 12, 0)):
            with self.assertRaises(ValueError):
                await freshness.refresh_if_due("Cooking")


if __name__ == "__main__":
    unittest.main()
