import asyncio
from types import SimpleNamespace
import unittest
from unittest.mock import AsyncMock, Mock, patch

import numpy as np

from engine import DEFAULT_MODEL, Engine
from wake import command
from wake_platform import supervise, unlocked


async def frames(levels):
    for level in levels:
        yield np.full(320,level,dtype=np.float32)
        await asyncio.sleep(0)


class WakeTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.events = []
        emit = patch("engine.emit",lambda kind,**data:self.events.append((kind,data)))
        emit.start()
        self.addCleanup(emit.stop)

    async def asyncSetUp(self):
        args = SimpleNamespace(mode="wake",model=DEFAULT_MODEL,threshold=.008,
                               acknowledge=True,live=True,study="off",wake_timeout=3,
                               phrases=["hey friday","hi friday"])
        self.engine = Engine(args)
        self.addCleanup(self.engine.stt.shutdown)
        self.addCleanup(self.engine.tts.shutdown)
        self.engine.spotter = Mock()
        self.engine.spotter.feed.side_effect = lambda frame:"hey friday" if frame[0]==1 else None
        self.engine.asr = Mock()
        self.engine.acknowledge = AsyncMock()
        self.engine.reply = AsyncMock()

    def test_prefix(self):
        self.assertEqual(command("High Friday, what time is it?",["hi friday"]),"what time is it?")
        for text in ("hey friday","hi fridays","hey freddy","by hi friday"):
            self.assertIsNone(command(text,["hi friday"]))

    async def test_standby_and_rejection(self):
        await self.engine.wake_loop(frames([.2]*90))
        self.engine.asr.decoder.assert_not_called()
        self.engine.asr.decoder.return_value.return_value = "hey free day"
        await self.engine.wake_loop(frames([1]+[0]*100))
        self.assertNotIn("free day",str(self.events))
        self.engine.reply.assert_not_awaited()
        self.engine.acknowledge.assert_not_awaited()

    def test_session_must_be_active_and_unlocked(self):
        with patch("wake_platform.subprocess.check_output") as status:
            for result in ["Active=yes\nLockedHint=yes","Active=no\nLockedHint=no","Active=yes"]:
                status.return_value = result
                self.assertFalse(unlocked())
            status.return_value = "Active=yes\nLockedHint=no\n"
            self.assertTrue(unlocked())
            status.side_effect = OSError()
            self.assertFalse(unlocked())

    async def test_lock_closes_capture_before_reopening(self):
        transitions = []
        async def capture():
            transitions.append("open")
            try:
                await asyncio.Future()
            finally:
                transitions.append("closed")
        self.engine.listen = capture
        with patch("wake_platform.unlocked",side_effect=[True,False,False,True,True]):
            task = asyncio.create_task(supervise(self.engine,lambda kind:transitions.append(kind)))
            try:
                async with asyncio.timeout(4):
                    while transitions.count("open")<2:
                        await asyncio.sleep(.02)
            finally:
                task.cancel()
                await asyncio.gather(task,return_exceptions=True)
        self.assertEqual(transitions,["open","closed","wake_paused","open","closed"])

    async def test_continuous(self):
        self.engine.asr.decoder.return_value.return_value = "hey friday what is attention<EOU>"
        await self.engine.wake_loop(frames([1]+[0]*60))
        self.engine.reply.assert_awaited_once_with("what is attention")
        self.engine.acknowledge.assert_not_awaited()

    async def test_companion_tap_accepts_one_turn_without_wake_phrase(self):
        self.engine.manual_wake = True
        self.engine.asr.decoder.return_value.return_value = "what is attention"
        await self.engine.wake_loop(frames([0]*5+[.1]*12+[0]*60+[.1]*12+[0]*60))
        self.engine.acknowledge.assert_not_awaited()
        self.engine.reply.assert_awaited_once_with("what is attention")
        self.assertFalse(self.engine.manual_wake)

    async def test_timeout(self):
        self.engine.asr.decoder.return_value.return_value = "hey friday"
        await self.engine.wake_loop(frames([1]+[0]*170))
        self.engine.acknowledge.assert_awaited_once()
        self.engine.reply.assert_not_awaited()
        self.assertIn(("wake_timeout",{}),self.events)

    async def test_interrupt_ack(self):
        cancelled = asyncio.Event()
        async def play():
            try:
                await asyncio.Future()
            finally:
                cancelled.set()
        self.engine.acknowledge = play
        self.engine.asr.decoder.side_effect = [lambda block:"hey friday",lambda block:"hello"]
        await self.engine.wake_loop(frames([1]+[0]*22+[.1]*4+[0]*60))
        self.assertTrue(cancelled.is_set())
        self.engine.reply.assert_awaited_once_with("hello")
