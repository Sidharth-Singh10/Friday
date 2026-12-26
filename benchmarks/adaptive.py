"""Exercise Friday's actual turn loop on saved audio without any provider calls."""
import asyncio
import json
from pathlib import Path
import sys
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import soundfile as sf

base = Path(__file__).resolve().parent
sys.path.insert(0, str(base.parent/"voice"))
import engine
from endpoint import Endpoint
from speech import Parakeet, ROOT


async def main():
    app = engine.Engine(SimpleNamespace(model="local/replay", threshold=.008, live=True))
    app.asr = await app.loop.run_in_executor(app.stt, Parakeet)
    results = []
    async def consume(_):
        pass
    app.reply = consume
    try:
        for fixture in ("paced", "turns"):
            rows = json.loads((base/"results"/f"eou-{fixture}.json").read_text())["rows"]
            for row in rows:
                clip = row["clip"]
                if clip.startswith("ask-"):
                    path = ROOT/"turns"/(clip+".flac")
                elif clip.startswith("tech-"):
                    path = ROOT/(clip+".wav")
                else:
                    path = next((ROOT/"LibriSpeech").rglob(clip+".flac"))
                x,sr = sf.read(path,dtype="float32")
                assert sr == 16000
                audio = np.pad(x,(0,40000+(-len(x)%320))).reshape(-1,320)
                events = []
                cursor = 0
                async def frames():
                    nonlocal cursor
                    for frame in audio:
                        cursor += 20
                        yield frame
                def observe(kind,**fields):
                    if kind in ("transcript","continued","endpoint_candidate","error"):
                        fields.pop("since_voice_ms",None)
                        events.append(dict(kind=kind,offset_ms=cursor-row["offset_ms"],**fields))
                def native(turn):
                    if turn.native and turn.text:
                        return "native"
                    if turn.quiet>=2100:
                        return "silence" if turn.text else "discard"
                decision = native if "--native" in sys.argv else Endpoint.decision
                with patch.object(engine,"emit",observe), patch.object(Endpoint,"decision",decision):
                    await app.recognize(frames())
                if app.response:
                    await app.response
                results.append(dict(clip=clip,ref=row["ref"],events=events))
                print(clip,events,flush=True)
                name = "native" if "--native" in sys.argv else "adaptive"
                (base/f"results/{name}.json").write_text(json.dumps(results,indent=2))
    finally:
        app.stt.shutdown()
        app.tts.shutdown()


asyncio.run(main())
