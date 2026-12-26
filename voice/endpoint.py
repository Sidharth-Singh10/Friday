"""Turn decisions on the input audio clock, independent of GPU or network speed."""
import re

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
