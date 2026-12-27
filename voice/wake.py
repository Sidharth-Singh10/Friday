"""Local keyword spotting on 16 kHz mono frames. No general transcription."""
from collections import deque
from pathlib import Path
import re
from time import monotonic

import numpy as np

from pack_paths import ROOT

PREFIX = re.compile(r"^(hey|hi|high)[ ,]+friday\b[ ,.!?]*",re.I)


def command(raw, phrases):
    match = PREFIX.match(raw.strip())
    if not match:
        return None
    phrase = "hey friday" if match[1].lower()=="hey" else "hi friday"
    if phrase not in phrases:
        return None
    return raw.strip()[match.end():]


class Spotter:
    def __init__(self, threshold=.25):
        try:
            import sherpa_onnx
        except ImportError as error:
            raise RuntimeError("Wake detector missing. Run bash voice/setup-wake.sh.") from error
        folder = ROOT/"sherpa-onnx-kws-zipformer-gigaspeech-3.3M-2024-01-01"
        weights = {part:str(folder/f"{part}-epoch-12-avg-2-chunk-16-left-64.int8.onnx")
                   for part in ("encoder","decoder","joiner")}
        if not all(Path(path).is_file() for path in [*weights.values(),folder/"tokens.txt"]):
            raise RuntimeError("Wake model missing. Run bash voice/setup-wake.sh.")
        self.model = sherpa_onnx.KeywordSpotter(
            **weights, tokens=str(folder/"tokens.txt"), num_threads=1,
            keywords_file=str(Path(__file__).with_name("friday-keywords.txt")),
            keywords_threshold=threshold, num_trailing_blanks=1)
        self.reset()

    def reset(self):
        self.stream = self.model.create_stream()

    def feed(self, frame):
        self.stream.accept_waveform(16000,frame)
        while self.model.is_ready(self.stream):
            self.model.decode_stream(self.stream)
            word = self.model.get_result(self.stream)
            if word:
                self.reset()
                return word.replace("_"," ").lower()


class WakeListener:
    """Standby only runs keyword spotting. Verify a hit before exposing text."""
    def __init__(self,spotter,phrases,emit):
        self.spotter,self.phrases,self.emit = spotter,phrases,emit

    async def wait(self,frames,engine):
        recent = deque(maxlen=80)
        self.spotter.reset()
        if not engine.response or engine.response.done():
            self.emit("standby")
        async for frame in frames:
            if getattr(engine,"manual_wake",False):
                engine.manual_wake = False
                self.emit("wake_detected",phrase="tap",verify_ms=0)
                return (None,"")
            recent.append(frame)
            phrase = self.spotter.feed(frame)
            if phrase not in self.phrases:
                continue
            started = monotonic()
            self.emit("wake_candidate",phrase=phrase)
            # Replay only the candidate window, using the same decoder for
            # any command already underway. Never publish unconfirmed text.
            samples = np.concatenate(recent)
            recent.clear()
            samples = np.pad(samples,(-len(samples)%2560,0))
            def verify():
                decoder = engine.asr.decoder()
                for block in samples.reshape(-1,2560):
                    raw = decoder(block)
                return decoder,raw
            decoder,raw = await engine.loop.run_in_executor(engine.stt,verify)
            text = command(raw,self.phrases)
            if text is None:
                self.emit("wake_rejected",phrase=phrase)
                continue
            self.emit("wake_detected",phrase=phrase,verify_ms=round((monotonic()-started)*1000))
            return decoder,text
