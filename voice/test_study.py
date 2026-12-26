import asyncio
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from engine import Engine


class RoutingTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.app = Engine(SimpleNamespace(model="test/model",study="preview",
                                          live=True,offline=True,output=None))
        self.addCleanup(self.app.stt.shutdown)
        self.addCleanup(self.app.tts.shutdown)
        self.entry = dict(id="scale",reference="footnote 4",answer="Scale the scores.")
        self.question = "why scale attention scores"
        self.valid = True
        self.app.study = SimpleNamespace(data={"source":"test"},current=lambda:self.valid,
                                         lookup=lambda q:(self.entry,.99,q==self.question,np.ones(5000)))
        self.emit = self.enterContext(patch("engine.emit"))
        self.app.predict(self.question)
        await self.app.prediction[1]

    async def test_correction_cannot_reuse_preload(self):
        entry,pcm = await self.app.route(self.question+" actually explain the mask")
        self.assertIsNone(pcm)
        self.assertIsNone(entry)

    async def test_negated_question_does_not_prime_hosted_reply(self):
        self.assertEqual(await self.app.route("why not scale attention scores"),(None,None))

    async def test_related_question_supplies_evidence_without_playing(self):
        self.assertEqual(await self.app.route(self.question+" with an example"),(self.entry,None))

    async def test_invalidated_after_preload(self):
        self.valid = False
        self.assertEqual(await self.app.route(self.question),(None,None))

    async def test_shadow_does_not_change_live_prompt(self):
        self.app.args.study = "shadow"
        self.assertEqual(await self.app.route(self.question),(None,None))

    async def test_cancel_cached_audio(self):
        started = asyncio.Event()
        async def write(_):
            started.set()
            await asyncio.Event().wait()
        with patch("engine.Player",autospec=True) as player:
            sink = player.return_value.__aenter__.return_value
            sink.cue = unittest.mock.Mock()
            sink.write.side_effect = write
            self.app.response = asyncio.create_task(self.app.reply(self.question))
            await asyncio.wait_for(started.wait(),1)
            self.app.interrupt()
            with self.assertRaises(asyncio.CancelledError):
                await self.app.response
            player.return_value.__aexit__.assert_awaited_once()
            self.assertFalse(self.app.history)
            self.assertEqual(sink.write.await_count,1)
