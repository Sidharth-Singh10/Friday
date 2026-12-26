"""Causal replay of measured Parakeet partials against a small prepared cache."""
from pathlib import Path
import json
import re
from time import perf_counter

import numpy as np
import soundfile as sf

root = Path.home()/".cache/friday-eou/turns"
base = Path(__file__).parent
rows = json.loads((base/"results/eou-turns.json").read_text())["rows"]
questions = json.loads((root/"manifest.json").read_text())

def normalize(text):
    return " ".join(re.findall("[a-z]+",text.lower()))

index = {normalize(questions[k]):k for k in ("scale","mask","heads")}

def simulate(row,hold):
    x,sr = sf.read(root/(row["clip"]+".flac"),dtype="float32")
    assert sr==16000
    events = iter(row["partials"])
    event = next(events,None)
    text = ""
    last_voice = changed = 0
    candidate = prepared = preload = None
    endpoint = None
    for t in range(10,len(x)//16+2010,10):
        frame = x[16*(t-10):16*t]
        if len(frame) and np.mean(frame**2) > .005**2:
            if endpoint is not None and t>endpoint:
                # The decoder ended the first utterance and may ignore a correction.
                return "abstain",preload
            last_voice = t
        while event and event[0]<=t:
            if "<EOU>" in event[1]:
                endpoint = t
            current = normalize(event[1].replace("<EOU>"," "))
            if current != text:
                changed,text = t,current
                matches = [k for q,k in index.items() if q.startswith(text)]
                key = matches[0] if len(matches)==1 and len(text.split())>=3 else None
                if key != candidate:
                    candidate,prepared = key,None
                    if key:
                        start = perf_counter()
                        pcm,rate = sf.read(root/f"answer-{key}.wav",dtype="float32")
                        lead = np.flatnonzero(np.abs(pcm)>.01)[0]*1000/rate
                        prepared = t+(perf_counter()-start)*1000
                        preload = t-row["offset_ms"]
            event = next(events,None)
        if (candidate and index.get(text)==candidate and t>=prepared
                and t-last_voice>=hold and t-changed>=80):
            return f"{candidate} {t+lead-row['offset_ms']:.0f} ms",preload
    return "abstain",preload

lines = ["# Prepared answer timing", "",
         "Simulated first non-quiet sample relative to estimated end of speech. "
         "Negative means the assistant interrupted. Local prefix matching preloads "
         "the WAV; release requires an exact normalized question, 80 ms stable text "
         "and the indicated quiet period. Speech resuming after an endpoint cancels "
         "any unplayed answer. No speaker device latency included.", "",
         "| Prompt | Preload vs end | 180 ms | 300 ms | 600 ms | Native first endpoint |",
         "|---|---:|---|---|---|---:|"]
for row in rows:
    results = [simulate(row,h) for h in (180,300,600)]
    preload = results[0][1]
    cells = [row["clip"],str(preload) if preload is not None else "—",
             *[r[0] for r in results],str(row["eou_ms"][:1])]
    lines.append("| "+" | ".join(cells)+" |")
lines.extend(["","These are synthetic, known prompts. This test does not validate paraphrase "
              "matching, microphone noise, or real playback. Preloading is speculative; "
              "a late correction can invalidate even a complete question."])
report = "\n".join(lines)
print(report)
(base/"turns-report.md").write_text(report+"\n")
