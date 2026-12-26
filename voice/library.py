"""Session-wide retrieval with one CPU embedding and pack-specific provenance."""
import json
import re
import sys

from freshness import needs_refresh
from study import ROOT, Study, digest, normalize, voice_revision


class ConversationPack(Study):
    """Fixed social replies are exact-only; never embed them as factual evidence."""
    topic = None
    buffer = None
    data = {"section":"Conversation"}

    def __init__(self):
        self.voice = voice_revision()
        self.entries = [
            dict(id=key, questions=questions, answer=answer, verified=True,
                 reference="Built-in conversation", source="local")
            for key,questions,answer in [
                ("hello",["hello","hi","hey","hello friday","hi friday","hey friday"],
                 "Hello! How can I help?"),
                ("thanks",["thanks","thank you","thanks friday","thank you friday"],
                 "You're welcome."),
                ("bye",["bye","goodbye","goodbye friday","see you later"],
                 "See you later."),
                ("okay",["okay","ok","got it","all right"],"Okay."),
            ]
        ]
        self.source_hash = digest(json.dumps(self.entries).encode())
        self.by_text = {q:e for e in self.entries for q in e["questions"]}

    def current(self):
        return self.voice == voice_revision()

    def lookup(self,text,*,audio=True):
        entry = self.by_text.get(text.lower().strip().rstrip("!?."))
        if not entry:
            return None
        pcm = self.clip(entry) if audio else None
        return dict(entry,_pack=self),1.,True,pcm


def decision(question,score,direct,entry):
    if entry.get("verification",{}).get("status")=="contradicted":
        return "live","Contradicted answer skipped"
    if direct:
        return "direct",None
    if re.search(r"\b(actually|sorry|instead|wait|i mean|not|never|no)\b|n't\b",question,re.I):
        return "live","Correction or negation; skipped prepared context"
    if score < .65:
        # A named concept in a passage can provide context even if the question
        # is phrased differently. Never play a clip on lexical overlap alone.
        words = set(re.findall(r"[a-z]{6,}",normalize(question)))
        words -= {"please","explain","question","another","something","example","models",
                  "definition","research","difference","between","suggest","really","provide"}
        passage = entry.get("evidence") or entry.get("answer","")
        if score>=.50 and words.intersection(re.findall(r"[a-z]+",passage.lower())):
            return "adapt","Related concept in source; context only"
        return "live","Match below 0.65 for prepared context"
    return "adapt",entry.get("_reason")


class Library:
    def __init__(self,packs):
        self.packs = packs
        self.social = ConversationPack()

    @classmethod
    def load(cls,primary=None):
        packs = [primary] if primary else []
        topics = [None]
        for path in sorted((ROOT/"topics").glob("*/pack.json")):
            try:
                topics.append(json.loads(path.read_text())["section"])
            except (OSError,KeyError,ValueError,TypeError):
                continue
        for topic in topics:
            if any(pack.topic==topic for pack in packs):
                continue
            try:
                if topic and needs_refresh(topic):
                    continue
                packs.append(Study(topic,shared=packs[0] if packs else None))
            except Exception as error:
                print("Skipped study pack:",error,file=sys.stderr)
        return cls(packs)

    def activate(self,pack):
        self.packs = [pack]+[p for p in self.packs if p.topic!=pack.topic]

    def lookup(self,text,*,audio=True):
        social = self.social.lookup(text,audio=audio)
        if social:
            return social
        vector = None
        candidates = []
        for pack in self.packs:
            if not pack.current() or (pack.topic and needs_refresh(pack.topic)):
                continue
            if vector is None:
                vector = pack.embed([normalize(text)])[0]
            entry,score,direct,pcm = pack.lookup(text,vector,audio=audio)
            candidates.append((dict(entry,_pack=pack),score,direct,pcm))
        if not candidates:
            raise ValueError("No current study packs")
        candidates.sort(key=lambda match:match[1],reverse=True)
        entry,score,direct,pcm = candidates[0]
        if direct and len(candidates)>1 and score-candidates[1][1]<.08:
            entry["_reason"] = "Close competing match in another topic"
            direct,pcm = False,None
        return entry,score,direct,pcm
