import asyncio
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
from engine import Engine, split_phrase
from endpoint import Endpoint


class EndpointTests(unittest.TestCase):
    def silence(self, turn, ms):
        for _ in range(ms//20):
            turn.frame(False)

    def test_native_pause_before_correction(self):
        turn = Endpoint()
        turn.update("why use multiple heads<EOU>")
        self.silence(turn,560)
        self.assertIsNone(turn.decision())
        turn.frame(True)
        turn.resume()
        turn.update("actually explain masking instead<EOU>")
        self.silence(turn,780)
        self.assertEqual(turn.decision(),"native")
        self.assertEqual(turn.text,"why use multiple heads actually explain masking instead")

    def test_missing_correction_cannot_release_old_question(self):
        turn = Endpoint()
        turn.update("why use multiple heads<EOU>")
        turn.resume()
        self.silence(turn,2100)
        self.assertEqual(turn.decision(),"discard")

    def test_unfinished_and_revised_input(self):
        turn = Endpoint()
        turn.update("what is the square root of")
        self.silence(turn,700)
        self.assertIsNone(turn.decision())
        turn.update("what is the square root of nine")
        self.assertIsNone(turn.decision())
        self.silence(turn,300)
        self.assertEqual(turn.decision(),"stable")

    def test_short_acknowledgment(self):
        turn = Endpoint()
        turn.update("thank you")
        self.silence(turn,320)
        self.assertEqual(turn.decision(),"stable")


class VoiceTests(unittest.IsolatedAsyncioTestCase):
    async def test_resume_after_native_end_sends_one_question(self):
        engine = Engine(SimpleNamespace(model="test/model", threshold=.008, live=True))
        decoders = iter([lambda _: "why use multiple heads<EOU>",
                         lambda _: "actually explain masking instead<EOU>"])
        engine.asr = SimpleNamespace(decoder=lambda: next(decoders))
        sent = []

        async def reply(text):
            sent.append(text)

        engine.reply = reply

        async def frames():
            for count, level in [(8,.05),(28,0),(2,.05),(60,0)]:
                for _ in range(count):
                    yield np.full(320,level,dtype=np.float32)

        try:
            with patch("engine.emit"):
                await engine.recognize(frames())
                await engine.response
            self.assertEqual(sent,["why use multiple heads actually explain masking instead"])
        finally:
            engine.stt.shutdown()
            engine.tts.shutdown()

    def test_split_decimal(self):
        self.assertEqual(split_phrase("Use 0."), (None, "Use 0."))
        self.assertEqual(split_phrase("Use 0.001. Next"), ("Use 0.001.", "Next"))

    async def test_barge_in(self):
        # No device or model required. A single transient must not cancel playback.
        engine = Engine(SimpleNamespace(model="test/model", threshold=.008, live=True))
        engine.asr = SimpleNamespace(decoder=lambda: lambda _: "new question<EOU>")
        cancelled = asyncio.Event()
        dispatched = []

        async def old_turn():
            try:
                await asyncio.Event().wait()
            finally:
                cancelled.set()

        async def new_turn(question):
            self.assertTrue(cancelled.is_set())
            dispatched.append(question)

        engine.reply = new_turn
        engine.response = asyncio.create_task(old_turn())
        await asyncio.sleep(0)

        async def frames():
            loud = np.full(320,.05,dtype=np.float32)
            yield loud
            yield np.zeros_like(loud)
            self.assertFalse(engine.response.cancelling())
            for _ in range(6):
                yield loud
            for _ in range(40):
                yield np.zeros_like(loud)

        try:
            with patch("engine.emit"):
                await engine.recognize(frames())
                await asyncio.wait_for(engine.response,1)
            self.assertEqual(dispatched,["new question"])
        finally:
            engine.stt.shutdown()
            engine.tts.shutdown()
