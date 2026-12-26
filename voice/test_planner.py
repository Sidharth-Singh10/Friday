import asyncio
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import IsolatedAsyncioTestCase
from unittest.mock import AsyncMock,Mock,patch

from planner import Planner,command


class PlannerTests(IsolatedAsyncioTestCase):
    def setUp(self):
        self.path = Path(self.enterContext(TemporaryDirectory()))/"queue.json"
        self.app = SimpleNamespace(listening=False,response=None,history=[],
                                   study=None,activate=Mock(),
                                   args=SimpleNamespace(model="test/model",explicit_study=False))
        self.planner = Planner(self.app,Mock(),self.path)

    def test_intent(self):
        for text in ["Friday, I’m planning to learn quantum computing tomorrow.",
                     "I am going to read about quantum computing next week",
                     "Please prepare a lesson on quantum computing"]:
            self.assertEqual(command(text),("prepare","quantum computing"))
        for text in ["I'm not going to study physics","I'm planning to study tomorrow",
                     "I'm planning to learn biology actually chemistry instead",
                     "How should I prepare a lesson on biology?"]:
            self.assertIsNone(command(text))

    def test_restart_and_deduplication(self):
        self.planner.handle("prepare","biology")
        restarted = Planner(self.app,Mock(),self.path)
        restarted.handle("prepare","biology")
        restarted.handle("prepare","chemistry")
        self.assertEqual(restarted.state["queue"],["biology","chemistry"])
        restarted.handle("cancel","")
        self.assertEqual(Planner(self.app,Mock(),self.path).state["queue"],["chemistry"])

    async def test_shutdown_preserves_job_and_cancel_removes_it(self):
        self.planner.handle("prepare","biology")
        started = asyncio.Event()
        async def blocked(topic):
            started.set()
            await asyncio.Event().wait()
        self.planner.build = blocked
        for cancel in (False,True):
            started.clear()
            worker = asyncio.create_task(self.planner.run())
            await asyncio.wait_for(started.wait(),1)
            if cancel:
                self.planner.handle("cancel","")
            worker.cancel()
            with self.assertRaises(asyncio.CancelledError):
                await worker
            expected = [] if cancel else ["biology"]
            self.assertEqual(Planner(self.app,Mock(),self.path).state["queue"],expected)

    async def test_activate_only_between_turns(self):
        pack = SimpleNamespace(entries=[],current=lambda:True)
        self.planner.idle_since -= 5
        self.app.listening = True
        with patch("planner.prepare",new_callable=AsyncMock) as prepare, patch("planner.Study",return_value=pack):
            task = asyncio.create_task(self.planner.build("biology"))
            await asyncio.sleep(0)
            prepare.assert_not_awaited()
            self.app.listening = False
            self.planner.idle_since -= 5
            await asyncio.wait_for(task,1)
            self.app.activate.assert_called_once_with(pack)
            self.assertEqual(self.planner.state["active"],"biology")

    async def test_refresh_replaces_only_active_topic(self):
        self.app.study = SimpleNamespace(topic="biology")
        replacement = SimpleNamespace(entries=[],current=lambda:True)
        with patch("freshness.needs_refresh",return_value=True), \
             patch("freshness.refresh_if_due",return_value=True), \
             patch("planner.Study",return_value=replacement):
            self.planner.idle_since -= 5
            await self.planner.maintain()
            self.app.activate.assert_called_once_with(replacement)
            self.app.activate.reset_mock()
            self.planner.handle("prepare","chemistry")
            await self.planner.maintain()
            self.app.activate.assert_not_called()
