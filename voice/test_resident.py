import asyncio
from types import SimpleNamespace
from unittest import IsolatedAsyncioTestCase
from unittest.mock import AsyncMock, patch

from engine import Resident


class ResidentTests(IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.events = self.enterContext(patch("engine.emit"))
        self.args = SimpleNamespace(model="test/model",topic=None,threshold=.008,
                                    microphone=None,speakers=None)
        self.worker = Resident(self.args)
        self.addAsyncCleanup(self.worker.close)

    async def test_stop_during_warmup_never_opens_mic(self):
        release = asyncio.Event()
        self.worker.prepare = release.wait
        self.worker.session = AsyncMock()
        self.worker.start({})
        await asyncio.sleep(0)
        await self.worker.stop()
        release.set()
        await self.worker.warm
        self.worker.session.assert_not_awaited()

    async def test_diagnostics_never_connect_or_run_planner(self):
        self.worker.models.asr = object()
        self.worker.models.voice = object()
        self.worker.prepare = AsyncMock()
        self.worker.connect = AsyncMock()
        with patch("engine.Engine.listen", autospec=True) as listen, \
             patch("engine.Engine.test_speech", autospec=True) as play, \
             patch("engine.Engine.setup_planner") as planner:
            self.worker.start({"mode":"stt","echo":False})
            await self.worker.active
            listen.assert_awaited_once()
            self.assertFalse(listen.call_args.args[0].args.echo)
            play.assert_not_awaited()
            self.worker.start({"mode":"tts","text":"Hello!"})
            await self.worker.active
            play.assert_awaited_once()
            self.assertEqual(play.call_args.args[0].args.text,"Hello!")
            listen.assert_awaited_once()
            self.worker.connect.assert_not_awaited()
            planner.assert_not_called()

    async def test_two_starts_keep_models_but_not_session_or_device_settings(self):
        calls = []
        ready = asyncio.Event()
        async def listen(session):
            calls.append(session)
            ready.set()
            await asyncio.Event().wait()
        self.worker.session = listen
        self.worker.prepare = AsyncMock()
        self.worker.preload()
        await self.worker.warm
        self.assertFalse(calls)
        for settings in [{"microphone":"usb","threshold":.02},{}]:
            ready.clear()
            self.worker.start(settings)
            await asyncio.wait_for(ready.wait(),1)
            await self.worker.stop()
        self.worker.prepare.assert_awaited_once()
        self.assertIsNot(calls[0].chat,calls[1].chat)
        self.assertIs(calls[0].stt,calls[1].stt)
        self.assertEqual(calls[0].args.microphone,"usb")
        self.assertIsNone(calls[1].args.microphone)
        self.assertEqual(calls[1].args.threshold,.008)
