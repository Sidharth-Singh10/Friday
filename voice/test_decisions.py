import asyncio
from types import SimpleNamespace
import unittest
from unittest.mock import AsyncMock,Mock,patch

import numpy as np

from engine import Engine
from study import evidence_key,eligible


class DecisionTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.entry = dict(id="one",questions=["what is one"],answer="One.",
                          source="https://example.org",reference="Example",verified=False)
        self.entry["verification"] = dict(status="supported",confidence=.99,
                                          binding=evidence_key(self.entry,"version"))

    def test_machine_decision_bound_to_answer_and_source(self):
        self.assertTrue(eligible(self.entry,"version"))
        self.assertFalse(eligible(self.entry,"different"))
        self.assertFalse(eligible(dict(self.entry,answer="Two."),"version"))
        self.entry["verification"]["confidence"] = .98
        self.assertFalse(eligible(self.entry,"version"))

    def test_conflict_supersedes_prior_approval(self):
        self.entry["verified"] = True
        self.entry["verification"]["status"] = "contradicted"
        self.assertFalse(eligible(self.entry,"version"))

    async def asyncSetUp(self):
        self.app = Engine(SimpleNamespace(model="test/model",live=True,study="preview",offline=True))
        self.addCleanup(self.app.stt.shutdown)
        self.addCleanup(self.app.tts.shutdown)
        self.enterContext(patch("engine.emit"))
        self.app.study = SimpleNamespace(topic="demo",entries=[self.entry],source_hash="version",
                                         current=lambda:True,version="v1",
                                         lookup=lambda text:(self.entry,1.,True,np.ones(100)))

    async def test_expiry_after_partial_blocks_playback(self):
        self.app.predict("what is one")
        await self.app.prediction[1]
        with patch("freshness.needs_refresh",return_value=True):
            self.assertEqual(await self.app.route("what is one"),(None,None))

    async def test_only_bound_supported_entries_reach_prefetch(self):
        self.app.study.entries.append(dict(self.entry,id="other",answer="Changed"))
        with patch("prediction.predict",return_value=["other","one"]), patch("prefetch.Buffer") as buf:
            buf.return_value.fill = AsyncMock()
            self.app.anticipate("What comes first?","One.")
            await asyncio.wait_for(self.app.forecast,1)
            buf.return_value.fill.assert_awaited_once_with(self.app.study,["one"])
            self.app.activate(Mock())
            buf.return_value.clear.assert_called_once()
            self.assertIsNone(self.app.prediction)

    async def test_interrupt_drops_prediction_and_incomplete_exchange(self):
        writing = asyncio.Event()
        async def block(_):
            writing.set()
            await asyncio.Event().wait()
        self.app.buffer = Mock()
        with patch("freshness.needs_refresh",return_value=False), \
             patch("engine.Player") as player, patch("prediction.predict",return_value=["one"]):
            self.app.args.output = None
            self.app.buffer.fill = AsyncMock()
            player.return_value.__aenter__.return_value.cue = Mock()
            player.return_value.__aenter__.return_value.write.side_effect = block
            self.app.response = asyncio.create_task(self.app.reply("what is one"))
            await asyncio.wait_for(writing.wait(),1)
            await asyncio.wait_for(self.app.forecast,1)
            self.app.buffer.clear.reset_mock()
            self.app.interrupt()
            with self.assertRaises(asyncio.CancelledError):
                await self.app.response
            self.app.buffer.clear.assert_called_once()
            self.assertFalse(self.app.recent)
            self.assertFalse(self.app.cached_playback)
