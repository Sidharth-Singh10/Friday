import unittest
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

import numpy as np

from engine import Engine


class Diagnostics(unittest.IsolatedAsyncioTestCase):
    async def replay(self, levels, text, controls=None):
        app = Engine(SimpleNamespace(model="local/test",threshold=.008,live=True,mode="stt"))
        app.asr = SimpleNamespace(decoder=lambda: lambda _:text)
        app.reply = AsyncMock()
        async def frames():
            for i,level in enumerate(levels):
                if controls and i in controls:
                    app.configure_detection(**controls[i])
                yield np.full(320,level,dtype=np.float32)
        events = []
        try:
            with patch("engine.emit",lambda name,**data:events.append((name,data))):
                await app.recognize(frames())
                await app.stop_turn()
            app.reply.assert_not_called()
            return events
        finally:
            app.stt.shutdown()
            app.tts.shutdown()

    async def test_quiet_voice_and_periodic_clicks(self):
        events = await self.replay([0]*40+[.003]*15+([0]*19+[.012])*3,"what is attention")
        self.assertEqual([e["text"] for k,e in events if k=="transcript"],["what is attention"])
        self.assertTrue(any(k=="input_level" for k,_ in events))

    async def test_empty_decoder_reports_discard(self):
        events = await self.replay([.04]*9+[0]*120,"")
        self.assertTrue(any(k=="discarded" and e["message"] for k,e in events))

    async def test_constant_noise_does_not_hold_turn_open(self):
        events = await self.replay([.04]*12+[.006]*150,"hello")
        self.assertEqual([e["text"] for k,e in events if k=="transcript"],["hello"])
        self.assertEqual(sum(k=="listening" for k,_ in events),1)

    async def test_live_manual_adjustment(self):
        events = await self.replay([.001]*50+[0]*60,"hi",{
            0:dict(threshold=.005,adaptive=False),
            30:dict(threshold=.0005,adaptive=False)})
        self.assertEqual([e["threshold"] for k,e in events if k=="listening"],[.0005])
        self.assertEqual([e["text"] for k,e in events if k=="transcript"],["hi"])

    async def test_calibration_ignores_click_and_only_recommends(self):
        events = await self.replay([.001]*70+[.08]+[.001]*89,"noise",{0:dict(calibrate=True)})
        self.assertEqual([e["recommended_db"] for k,e in events if k=="calibration"],[-50])
        self.assertFalse(any(k=="listening" for k,_ in events))
        self.assertNotEqual(events[-1][1]["threshold"],10**(-50/20))

    async def test_muted_microphone_cannot_calibrate(self):
        events = await self.replay([0]*150,"",{0:dict(calibrate=True)})
        self.assertTrue(any(k=="calibration" and "error" in e for k,e in events))
