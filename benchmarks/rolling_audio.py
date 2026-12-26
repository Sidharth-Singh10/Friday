"""Exercise the real engine's cached-turn and follow-up paths without audio devices."""
import asyncio
from pathlib import Path
import sys
from types import SimpleNamespace
from unittest.mock import patch

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"voice"))
import engine
from study import Study


async def run():
    app = engine.Engine(SimpleNamespace(model="local/replay",live=True,offline=True,
                                        study="preview",output=None))
    app.study = Study()
    try:
        # A silent sink allows all PCM writes to run without changing a user's devices.
        with patch("engine.Player"),patch("engine.emit") as events:
            await app.reply("what is scaled dot product attention")
            await app.forecast
            ids = next(event.kwargs["eligible"] for event in events.call_args_list
                       if event.args==("followups",))
            assert ids and 0<len(app.buffer)<=3
            entry = next(e for e in app.study.entries if e["id"]==ids[0])
            print("Predictions:",ids,"buffered bytes:",app.buffer.total_bytes)
            question = entry["questions"][0]
            with patch("soundfile.read",side_effect=AssertionError("unexpected disk read")):
                app.predict(question)
                await app.prediction[1]
                matched,pcm = await app.route(question)
                assert matched is entry and pcm is app.buffer.get(app.study,entry)
                assert events.call_args.kwargs["predicted"]
                assert await app.route(question+" actually never mind")== (None,None)
            print("Memory hit:",question,"; correction discarded.")
    finally:
        app.stop_forecast()
        app.stt.shutdown()
        app.tts.shutdown()


if __name__=="__main__":
    asyncio.run(run())
