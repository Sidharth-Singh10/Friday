"""Versioned study packs with exact phrasing and evidence gates for direct audio."""
from hashlib import sha256
import json
import os
import re
from pathlib import Path
import asyncio
import tempfile

import numpy as np
import soundfile as sf

from pack_paths import ROOT, PACK

PDF = ROOT/"attention-v7.pdf"
VOICE = "phonon-31m-en-default-24000-speed1-ptts0.10.2"


def voice_revision():
    override = os.getenv("FRIDAY_PHONON")
    if override:
        folder = Path(override)
    else:
        base = Path.home()/".cache/huggingface/hub/models--gradium--phonon-31m-en/snapshots"
        folder = next(p for p in base.glob("*") if (p/"config.json").exists())
    files = sorted(p for p in folder.iterdir() if p.is_file())
    return VOICE + str([(str(p.resolve()),p.stat().st_mtime_ns,p.stat().st_size) for p in files])


def digest(data):
    return sha256(data).hexdigest()


def evidence_key(entry,source_hash):
    fields = [source_hash,entry["questions"],entry["answer"],entry.get("source"),entry.get("evidence")]
    return digest(json.dumps(fields,ensure_ascii=False).encode())


def eligible(entry,source_hash):
    report = entry.get("verification",{})
    if report.get("status")=="contradicted":
        return False
    if entry.get("verified") is True:
        return True
    confidence = report.get("confidence")
    return (report.get("status")=="supported" and bool(report.get("binding")) and type(confidence) in (float,int)
            and .99<=confidence<=1 and report.get("binding")==evidence_key(entry,source_hash))


def topic_path(name):
    key = " ".join(name.casefold().split())
    if not 1 <= len(key) <= 200:
        raise ValueError("Use a topic of 1–200 characters")
    return ROOT/"topics"/digest(key.encode())


def normalize(text):
    # Only remove conversational framing. Keep negation, quantities and modifiers.
    text = " ".join(text.lower().strip().rstrip("?.!").split())
    text = re.sub(r"\bsoft max\b","softmax",text)
    text = re.sub(r"(?<=[a-z])-(?=[a-z])", " ", text)
    text = re.sub(r"^(?:hey )?friday,? ", "", text)
    text = re.sub(r"^please,? ", "", text)
    text = re.sub(r"^(?:can|could|would) you (?:please )?(?:tell me |explain to me |(?=explain |compare ))", "", text)
    return re.sub(r",? please$", "", text)


class Study:
    def __init__(self,topic=None,shared=None):
        self.pack,self.material = PACK,PDF
        self.topic = topic
        self.buffer = None
        if topic is not None:
            folder = topic_path(topic)
            self.pack = folder/"pack.json"
        raw = self.pack.read_bytes()
        self.version = digest(raw)
        self.data = json.loads(raw)
        self.source_hash = self.data["pdf_sha256" if topic is None else "research_sha256"]
        if topic is not None:
            self.material = folder/(self.source_hash+".json")
        self.source_state = self.material.stat()
        if digest(self.material.read_bytes()) != self.source_hash:
            raise ValueError("Source changed; refresh the study pack")
        self.voice = voice_revision()
        self.folder = ROOT/"study"/self.version
        self.entries = [e for e in self.data["entries"] if topic is not None or e["verified"]]
        self.questions = [(normalize(q),e) for e in self.entries for q in e["questions"]]
        self.reviewed = {q:e["id"] for q,e in self.questions}
        if len(self.reviewed)!=len(self.questions):
            raise ValueError("Duplicate reviewed question")
        if shared is None:
            self.load_encoder()
        else:
            self.tokenizer,self.encoder = shared.tokenizer,shared.encoder
        self.index = self.saved_index([q for q,_ in self.questions])
        self.passages = []
        if topic is not None:
            for i,source in enumerate(json.loads(self.material.read_text())["sources"]):
                for j,text in enumerate(source["passages"]):
                    if len(text)>=40:
                        self.passages.append(dict(id=f"s{i}.{j}",source=source["url"],
                            reference=source["title"],evidence=text,verified=False))
            if self.passages:
                self.passage_index = self.saved_index([p["evidence"] for p in self.passages])

    def saved_index(self,texts):
        """Reuse immutable corpus vectors across short-lived desktop requests."""
        model = ROOT/"minilm"
        revision = [(model/name).stat().st_mtime_ns for name in ("model.onnx","tokenizer.json")]
        key = digest(json.dumps(["mean128-v1",revision,texts]).encode())
        path = self.folder/(key+".npy")
        try:
            index = np.load(path,allow_pickle=False)
            if index.shape==(len(texts),384) and np.isfinite(index).all():
                return index
        except (OSError,ValueError,EOFError):
            pass
        index = self.embed(texts)
        try:
            self.folder.mkdir(parents=True,exist_ok=True)
            with tempfile.NamedTemporaryFile(dir=self.folder,delete=False) as f:
                np.save(f,index,allow_pickle=False)
            Path(f.name).replace(path)
        except OSError:
            pass
        return index

    def load_encoder(self):
        import onnxruntime as ort
        from tokenizers import Tokenizer
        model = ROOT/"minilm"
        self.tokenizer = Tokenizer.from_file(str(model/"tokenizer.json"))
        self.tokenizer.enable_padding()
        self.tokenizer.enable_truncation(max_length=128)
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = 2
        self.encoder = ort.InferenceSession(str(model/"model.onnx"), opts,
                                            providers=["CPUExecutionProvider"])

    def current(self):
        try:
            return (self.material.stat() == self.source_state and digest(self.pack.read_bytes()) == self.version
                    and self.voice == voice_revision())
        except (OSError,StopIteration):
            return False

    def embed(self, texts):
        batch = self.tokenizer.encode_batch(texts)
        ids = np.array([t.ids for t in batch],dtype=np.int64)
        mask = np.array([t.attention_mask for t in batch],dtype=np.int64)
        tokens = self.encoder.run(None,{"input_ids":ids, "attention_mask":mask,
                                        "token_type_ids":np.zeros_like(ids)})[0]
        pooled = (tokens*mask[:,:,None]).sum(axis=1)
        return pooled / np.maximum(np.linalg.norm(pooled,axis=1,keepdims=True),1e-9)

    def path(self, entry):
        key = digest((self.voice+entry["answer"]).encode())
        return ROOT/"study"/"audio"/self.source_hash/(key+".wav")

    def lookup(self, text, vector=None, *, audio=True):
        query = normalize(text)
        if vector is None:
            vector = self.embed([query])[0]
        scores = self.index @ vector
        ranked = {}
        for score,(_,entry) in zip(scores,self.questions):
            ranked[entry["id"]] = max(float(score),ranked.get(entry["id"],-1))
        best = max(ranked,key=ranked.get)
        runner_up = max((v for k,v in ranked.items() if k!=best),default=-1)
        entry = next(e for e in self.entries if e["id"]==best)
        score = ranked[best]
        trusted = eligible(entry,self.source_hash)
        direct = (trusted and score >= .90 and score-runner_up >= .08
                  and self.reviewed.get(query)==best)
        if self.passages and not direct:
            similarities = self.passage_index @ vector
            hit = int(similarities.argmax())
            if similarities[hit]>score:
                return dict(self.passages[hit],_reason="Source passage matched, not a reviewed answer"),float(similarities[hit]),False,None
        if not direct:
            reason = ("Answer not verified for playback" if not trusted else
                      "Match below 0.90" if score < .90 else
                      "Close competing intents" if score-runner_up < .08 else
                      "Wording not reviewed for playback")
            entry = dict(entry,_reason=reason)
        pcm = self.clip(entry) if direct and audio else None
        return entry,score,direct,pcm

    def clip(self,entry):
        if self.buffer is not None:
            pcm = self.buffer.get(self,entry)
            if pcm is not None:
                return pcm
        try:
            samples,rate = sf.read(self.path(entry),dtype="float32")
            if rate==24000 and samples.ndim==1 and samples.size and np.max(abs(samples))>.01:
                return samples
        except (OSError,sf.LibsndfileError):
            pass
        return None

    def store(self,entry,chunks,rate):
        path = self.path(entry)
        path.parent.mkdir(parents=True,exist_ok=True)
        samples = np.concatenate(chunks)
        start = max(0,int(np.flatnonzero(abs(samples)>.01)[0])-720)
        with tempfile.NamedTemporaryFile(dir=path.parent,delete=False) as f:
            sf.write(f.name,samples[start:],rate,format="WAV")
        Path(f.name).replace(path)
        from captions import clip_starts
        clip_starts(path,entry["answer"],samples[start:],rate,refresh=True)

    def prepare(self):
        from speech import phonon
        self.folder.mkdir(parents=True,exist_ok=True)
        voice = None
        for entry in self.entries:
            if not eligible(entry,self.source_hash):
                continue
            path = self.path(entry)
            path.parent.mkdir(parents=True,exist_ok=True)
            if path.exists():
                continue
            if voice is None:
                voice = phonon()
            with voice.stream(entry["answer"]) as stream:
                chunks = [np.array(x,copy=True) for x in stream]
            self.store(entry,chunks,voice.sample_rate)
            print("Prepared",entry["id"],flush=True)


async def anticipate(pack):
    """Generate bounded review material; never index model-authored drafts."""
    from provider import DEFAULT_MODEL, Conversation, api
    pack.folder.mkdir(parents=True, exist_ok=True)
    path = pack.folder/"drafts.json"
    if path.exists():
        return
    prompt = (
        f"For a reader of {pack.data['section']}, anticipate one "
        "new follow-up question per topic below and draft a short spoken answer "
        "using only the supplied evidence. Cite the reference. Avoid duplicates. "
        "Keep each pair under 45 words.\n"+json.dumps(pack.entries)
    )
    reply = await api("post","/api/experimental/generate/text",{
        "model":Conversation(DEFAULT_MODEL).model,"prompt":prompt},timeout=60)
    if not reply["text"].strip():
        raise ValueError("Empty draft response")
    if pack.current():
        path.write_text(json.dumps({"verified":False,"model":DEFAULT_MODEL,
                                    "drafts":reply["text"]},indent=2))
        print("Review drafts:",path)


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--topic")
    parser.add_argument("--anticipate",action="store_true")
    args = parser.parse_args()
    pack = Study(args.topic)
    pack.prepare()
    if args.anticipate:
        asyncio.run(anticipate(pack))
