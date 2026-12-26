"""Replay LibriSpeech and technical speech in 100 ms blocks, without sleeping."""
import json
import os
import re
import sys
from threading import Event
from subprocess import check_output
from pathlib import Path
from time import perf_counter as now

import numpy as np
import soundfile as sf

name, data, out, *voice = sys.argv[1:]
data, out = Path(data), Path(out)

def words(text):
    return re.findall("[a-z0-9]+", text.lower().replace("'", "").replace("’", ""))

def errors(ref, hyp):
    row = list(range(len(hyp)+1))
    for i, a in enumerate(ref, 1):
        prev, row = row, [i]
        for j, b in enumerate(hyp, 1):
            row.append(min(prev[j]+1, row[-1]+1, prev[j-1]+(a != b)))
    return row[-1]

quick = os.getenv("VOICE_QUICK") == "1"
device = os.getenv("VOICE_STT", "cpu")
transducer = name in {"nemotron","parakeet","zipformer"}
if transducer:
    import sherpa_onnx
    pattern = {"nemotron":"nemotron*", "parakeet":"nemo-parakeet*240ms",
               "zipformer":"streaming-zipformer-en-20M*"}[name]
    folder = next(data.glob("sherpa-onnx-"+pattern))
    model = sherpa_onnx.OnlineRecognizer.from_transducer(
        tokens=str(folder/"tokens.txt"), num_threads=4, provider=device,
        **{k: str(next(folder.glob(k+("*1.onnx" if name=="zipformer" else "*.onnx"))))
           for k in ("encoder","decoder","joiner")})
else:
    import moonshine_voice as m
    arch = getattr(m.ModelArch, name.upper()+"_STREAMING")
    model = m.Transcriber(*m.get_model_for_language("en",arch), update_interval=.1)

def replay(x):
    stream = model.create_stream()
    lines = {}
    if not transducer:
        def update(event):
            if hasattr(event, "line"):
                lines[event.line.line_id] = event.line.text
        stream.add_listener(update)
        stream.start()
    def feed(block):
        if transducer:
            stream.accept_waveform(16000,block)
            while model.is_ready(stream):
                model.decode_stream(stream)
            return model.get_result(stream)
        stream.add_audio(block.tolist(),16000)
        return " ".join(lines.values())
    first = None
    start = now()
    for i in range(0,len(x),1600):
        step = now()
        partial = feed(x[i:i+1600])
        if first is None and partial.strip():
            first = min(i+1600,len(x))/16 + 1000*(now()-step)
    flush = now()
    if transducer:
        text = feed(np.zeros(8000,dtype=np.float32))
    else:
        transcript = stream.stop()
        for line in transcript.lines:
            lines[line.line_id] = line.text
        text = " ".join(lines.values())
    end = now()
    if not transducer:
        stream.close()
    return dict(text=text, first_ms=first, flush_ms=1000*(end-flush),
                compute_s=end-start,audio_s=len(x)/16000)

clips = []
for path in sorted((data/"multivoice").rglob("*.trans.txt")):
    for line in path.read_text().splitlines()[:4]:
        key, ref = line.split(" ",1)
        clips.append(("human",path.with_name(key+".flac"),ref))
for i, row in enumerate(json.loads((out/"phonon-cpu.json").read_text())[:8],1):
    clips.append(("synthetic", data/f"tech-{i}.wav",row["text"]))
def gpu_used():
    return int(check_output(["nvidia-smi","--query-gpu=memory.used","--format=csv,noheader,nounits"]))

if quick:
    clips = [min((c for c in clips if c[1].stem.startswith(s+"-")),
                 key=lambda c: sf.info(c[1]).duration)
             for s in ("260","6930","1320","5639")] + [clips[i] for i in (-7,-5,-2)]
    out = out/"quick"
    out.mkdir(exist_ok=True)
    name += "-"+device
    replay(sf.read(clips[0][1],dtype="float32")[0])
    if device == "cuda":
        processes = check_output(["nvidia-smi","--query-compute-apps=pid,used_memory",
                                  "--format=csv,noheader,nounits"],text=True)
        stt_mem = next(int(line.split(",")[1]) for line in processes.splitlines()
                       if int(line.split(",")[0]) == os.getpid())
        print("STT CUDA process MiB before Phonon",stt_mem,flush=True)
if voice:
    import ptts
    from concurrent.futures import ThreadPoolExecutor
    if not quick:
        clips = clips[-8:]
    ready, stop = Event(), Event()
    def speak():
        tts = ptts.TTS(voice[0], lang="en", device="cuda")
        text = "The transformer uses attention instead of recurrence."
        tts.synth(text)
        times = []
        ready.set()
        while not stop.is_set():
            start = now()
            with tts.stream(text) as audio:
                next(iter(audio))
                times.append((now()-start)*1000)
                for _ in audio:
                    pass
        return times
    baseline = gpu_used()
    pool = ThreadPoolExecutor(max_workers=1)
    job = pool.submit(speak)
    if not ready.wait(15):
        stop.set()
        job.result()
        raise RuntimeError("TTS failed to start")
rows = []
def run():
    for kind,path,ref in clips:
        x,sr = sf.read(path,dtype="float32")
        assert sr == 16000
        if not rows and not quick:
            replay(x)
        r = replay(x)
        rows.append(dict(**r,clip=path.stem,kind=kind,ref=ref,words=len(words(ref)),
                         errors=errors(words(ref),words(r["text"]))))
        if quick:
            (out/f"{name}-partial.json").write_text(json.dumps(rows,indent=2))
try:
    run()
    if voice:
        delta = gpu_used()-baseline
finally:
    if voice:
        stop.set()
        pool.shutdown()
if voice:
    times = job.result()
    stats = dict(gpu_delta_mib=delta, tts_runs=len(times),tts_first_ms=np.median(times).item())
    if quick:
        stats["stt_mib"] = stt_mem if device == "cuda" else 0
        stats["tts_first_p95_ms"] = np.percentile(times,95).item()
    print(name,stats)
    name += "-concurrent"
    (out/f"{name}-gpu.json").write_text(json.dumps(stats,indent=2))
(out/f"{name}.json").write_text(json.dumps(rows,indent=2))
if quick:
    (out/f"{name.removesuffix('-concurrent')}-partial.json").unlink()
for kind in ("human","synthetic"):
    group = [r for r in rows if r["kind"] == kind]
    if not group:
        continue
    def total(key):
        return sum(r[key] for r in group)
    print(name,kind,total("errors"),total("words"),"WER",round(100*total("errors")/total("words"),2),
          "speed",round(total("audio_s")/total("compute_s"),1),
          {k:np.percentile([r[k] for r in group if r[k] is not None],[50,95]).round(1).tolist()
           for k in ("first_ms","flush_ms")})
