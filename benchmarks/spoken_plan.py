"""Real CUDA replay with an isolated queue, no microphone or speaker."""
import asyncio
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import numpy as np
import soundfile as sf

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"voice"))
from engine import Engine,emit,recording,synthesize
from planner import Planner


async def main(folder):
    args = SimpleNamespace(live=True,offline=False,study="off",explicit_study=False,
                           model="opencode-go/deepseek-v4.1-flash#low",topic=None,
                           threshold=.008,output=str(folder/"ack.wav"))
    app = Engine(args)
    worker = None
    try:
        await app.load()
        app.planner = Planner(app,emit,folder/"queue.json")
        def fixture():
            text = "Friday, I'm planning to learn quantum computing tomorrow."
            samples = np.concatenate([np.array(p,copy=True) for p in synthesize(app.voice,text)])
            sf.write(folder/"plan.wav",np.interp(np.arange(0,len(samples),1.5),
                                                  np.arange(len(samples)),samples),16000)
        await app.loop.run_in_executor(app.tts,fixture)
        await app.recognize(recording(folder/"plan.wav"))
        await app.response
        assert app.planner.state["queue"]==["quantum computing"],app.planner.state
        worker = asyncio.create_task(app.planner.run())
        async with asyncio.timeout(240):
            while app.planner.state["queue"]:
                await app.planner.changed.wait()
                app.planner.changed.clear()
        assert app.study and app.study.current()
        from study import eligible
        approved = [e for e in app.study.entries if eligible(e,app.study.source_hash)]
        assert all(app.study.path(e).exists() for e in approved[:2])
        for q,e in app.study.questions:
            if not eligible(e,app.study.source_hash):
                assert not app.study.lookup(q)[2]
        emit("replay_passed",topic=app.planner.state["active"])
    finally:
        if worker:
            worker.cancel()
            await asyncio.gather(worker,return_exceptions=True)
        await app.chat.close()
        app.stt.shutdown()
        app.tts.shutdown()


with TemporaryDirectory() as tmp:
    asyncio.run(main(Path(tmp)))
