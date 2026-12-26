"""Turn decisions on the input audio clock, independent of GPU or network speed."""
import re
from collections import deque
from math import log10

FRAME_MS = 20
MAX_QUIET_MS = 2100

# These English cues extend a pause; they never rewrite the words sent to the model.
UNFINISHED = re.compile(
    r"\b(a|an|the|and|or|but|so|if|because|to|of|with|for|from|by|in|at|is|are|"
    r"than|versus|between|not|actually|sorry|wait|instead of|i mean|uh+|um+|er+|"
    r"point|minus|plus|divided by|can you|could you|would you)$"
)
QUESTION = re.compile(r"^(who|what|when|where|why|how|which|can|could|would|do|does|is|are|explain|tell)\b")
ACK = {"yes", "no", "okay", "thanks", "thank you", "yes that's correct", "stop"}


def recommend_threshold(levels):
    # Ignore brief peaks, but reject a noisy or disconnected input instead of
    # recommending a threshold that would never open (or stay open forever).
    levels = sorted(levels)
    floor = levels[len(levels)//2]
    upper = levels[len(levels)*9//10]
    if floor < .00001:
        return {"error":"Very little input. Check the microphone or disable noise suppression and retry."}
    if upper > floor*5:
        return {"error":"Noise varied too much. Stay quiet and try again."}
    noise_db = round(20*log10(floor))
    target = max(noise_db+10, round(20*log10(upper))+4)
    if target > -20:
        return {"error":"Room noise is too loud. Reduce input gain and try again."}
    return {"noise_db":noise_db, "recommended_db":max(-70,target)}


class SpeechGate:
    """Estimate background from the quietest fifth of recent 20 ms frames."""
    def __init__(self, sensitivity, adaptive=True):
        self.base = sensitivity
        self.adaptive = adaptive
        self.levels = deque(maxlen=100)
        self.start = sensitivity if not adaptive else sensitivity / 4
        self.run = self.frames = 0
        self.threshold = self.start

    def update(self, rms, active, interrupting):
        self.frames += 1
        if self.adaptive and not interrupting:
            self.levels.append(rms)
            if self.frames % 5 == 0 and len(self.levels) >= 20:
                recent = sorted(list(self.levels)[-20:])
                # A fan already running when capture starts can open the gate
                # before we have a baseline. Only learn through a turn when
                # the last 400 ms have been steady, not speech-like peaks.
                steady = recent[17] <= recent[2]*1.5
                if not active or steady:
                    noise = recent[4] if steady else sorted(self.levels)[len(self.levels)//5]
                    ratio = max(2, 3*self.base/.008)
                    self.start = max(self.base/4, min(.04, noise*ratio))
        self.threshold = max(self.base,self.start) if interrupting else self.start
        if active and self.adaptive:
            self.threshold *= .7
        self.run = self.run+1 if rms > self.threshold else 0
        # Isolated clicks should neither open the gate nor extend a pause.
        return self.run >= 2


class Endpoint:
    def __init__(self):
        self.text = self.prefix = ""
        self.native = False
        self.quiet = self.age = self.stable = self.pause = 0
        self.continuing = False

    def frame(self, loud):
        self.age += FRAME_MS
        self.stable += FRAME_MS
        if loud:
            if self.text:
                self.pause = max(self.pause, self.quiet)
            self.quiet = 0
        else:
            self.quiet += FRAME_MS

    def resume(self):
        # The RNNT can stop producing tokens after EOU. Preserve the first clause
        # while a fresh decoder listens to the rest of the same user turn.
        self.prefix = self.text
        self.continuing = True
        self.native = False
        self.stable = 0

    def update(self, raw):
        segment, marker, _ = raw.partition("<EOU>")
        if segment.strip():
            self.continuing = False
        text = (self.prefix + " " + segment).strip()
        self.native = bool(marker)
        if text != self.text:
            self.text = text
            self.stable = 0
            return True
        return False

    def decision(self):
        if self.quiet >= MAX_QUIET_MS:
            return "discard" if self.continuing or not self.text else "silence"
        if self.age >= 45000:
            return "limit"
        if not self.text or self.continuing or self.stable < 120:
            return None
        words = self.text.lower().strip(" .?!,")
        if UNFINISHED.search(words):
            hold = 1250
        elif words in ACK:
            hold = 320
        elif QUESTION.match(words) and len(words.split()) >= 4:
            hold = 600
        else:
            hold = 600 if self.native else 700
        # A speaker who has already paused inside a sentence needs more room.
        if self.pause >= 300:
            hold = max(hold, min(1200, self.pause + 200))
        if self.quiet < hold:
            return None
        if self.native:
            return "native"
        if self.stable >= 300:
            return "stable"
        return None
