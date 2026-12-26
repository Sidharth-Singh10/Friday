"""Short native CUDA benchmark for NVIDIA Parakeet Realtime EOU 120M."""
import json
import re
import sys
from pathlib import Path
from statistics import median
from threading import Event
from concurrent.futures import ThreadPoolExecutor
from time import perf_counter, sleep
from itertools import chain

import numpy as np
import soundfile as sf
control = "--moonshine" in sys.argv

root = Path.home()/".cache/friday-eou"
out = Path(__file__).parent/"results"
short = "--paced80" in sys.argv
paced = "--paced" in sys.argv or "--realtime" in sys.argv or short
paired = "--paired" in sys.argv or "--paced" in sys.argv or short
mode = "moonshine" if control else ("paired" if paired else "solo")
if paced:
    mode = "paced" if paired else "realtime"
rate = 16000
block = 1280 if short else 2560
if short:
    mode = "paced80"
refs = {r["clip"]: r["ref"] for r in json.loads((out/"small.json").read_text())}
clips = sorted((root/"LibriSpeech").rglob("*.flac")) + sorted(root.glob("tech-*.wav"))
assert len(clips) == 8
if "--turns" in sys.argv:
    mode = "turns"
    paired = paced = True
    clips = sorted((root/"turns").glob("ask-*.flac"))
    refs = {"ask-"+k:v for k,v in json.loads((root/"turns/manifest.json").read_text()).items()}
    assert len(clips)==len(refs)==6
if control:
    import moonshine_voice as m
    model = m.Transcriber(*m.get_model_for_language("en",m.ModelArch.SMALL_STREAMING),update_interval=.1)
else:
    import torch
    # NeMo 3.1 imports the old public name; PyTorch 2.16 still ships the implementation.
    if not hasattr(torch.jit, "script"):
        from torch.jit._script import script
        torch.jit.script = script
    from nemo.collections.asr.models import EncDecRNNTBPEModel
    assert torch.cuda.is_available()
    model = EncDecRNNTBPEModel.restore_from(str(root/"model.nemo"), map_location="cpu")
    model.eval().cuda()
    model.preprocessor.featurizer.dither = 0
    model.preprocessor.featurizer.pad_to = 0
    cfg = model.cfg.decoding
    cfg.strategy = "greedy"
    cfg.preserve_alignments = False
    cfg.compute_timestamps = False
    model.change_decoding_strategy(cfg)
    if short:
        model.encoder.set_default_att_context_size([70,0])
    cache_size = model.encoder.streaming_cfg.pre_encode_cache_size[1]
    print("GPU",torch.cuda.get_device_name(0),model.encoder.streaming_cfg,flush=True)

def edits(ref,text):
    def words(s):
        return re.findall("[a-z0-9]+",s.lower().replace("'",""))
    a,b = words(ref),words(text)
    row = list(range(len(b)+1))
    for i,u in enumerate(a,1):
        prev,row = row,[i]
        for j,v in enumerate(b,1):
            row.append(min(row[-1]+1,prev[j]+1,prev[j-1]+(u!=v)))
    return row[-1],len(a)

def parakeet():
    cache = model.encoder.get_initial_cache_state(batch_size=1)
    history = torch.zeros(1,128,cache_size,device="cuda")
    length = torch.tensor([block],device="cuda")
    pred = hyps = None
    def step(samples):
        nonlocal history,cache,pred,hyps
        signal = torch.from_numpy(samples).unsqueeze(0).cuda()
        features,n = model.preprocessor(input_signal=signal,length=length.clone())
        inputs = torch.cat((history,features[:,:,:block//160]),dim=2)
        history = inputs[:,:,-cache_size:].contiguous()
        with torch.autocast("cuda",dtype=torch.float16):
            pred,transcripts,c,t,l,hyps = model.conformer_stream_step(
                processed_signal=inputs,processed_signal_length=n+cache_size,
                cache_last_channel=cache[0],cache_last_time=cache[1],
                cache_last_channel_len=cache[2],previous_hypotheses=hyps,
                previous_pred_out=pred,keep_all_outputs=False,return_transcription=True)
        cache = (c,t,l)
        current = getattr(transcripts[0],"text",transcripts[0])
        torch.cuda.synchronize()
        return current
    torch.cuda.synchronize()
    return step

def replay(path, live=False):
    x,sr = sf.read(path,dtype="float32")
    assert sr==rate
    frames = np.pad(x,(0,-len(x)%160)).reshape(-1,160)
    rms = np.sqrt(np.mean(frames**2,axis=1))
    active = np.flatnonzero(rms > max(.002, rms.max()*.025))
    onset,offset = int(active[0])*10,int(active[-1]+1)*10
    changes, durations, endpoints = [], [], []
    text = ""
    ready = 0
    first = None
    padded = np.pad(x,(0,rate*2+(-len(x)%block)))
    if control:
        stream = model.create_stream()
        lines = {}
        def listener(event):
            if hasattr(event,"line"):
                line = event.line
                lines[line.line_id] = line.text + (" <EOU>" if line.is_complete else "")
        stream.add_listener(listener)
        stream.start()
        def step(samples):
            stream.add_audio(samples.tolist(),rate)
            return " ".join(lines.values())
    else:
        step = parakeet()
    clock = perf_counter()
    for i in range(0,len(padded)-block+1,block):
        end = (i+block)/16
        if live:
            sleep(max(0,clock+end/1000-perf_counter()))
            decoding.set()
        start = perf_counter()
        try:
            current = step(padded[i:i+block])
        finally:
            decoding.clear()
        elapsed = (perf_counter()-start)*1000
        durations.append(elapsed)
        ready = (perf_counter()-clock)*1000 if live else max(end,ready)+elapsed
        if current != text:
            changes.append([round(ready,1),current])
            if current.count("<EOU>") > text.count("<EOU>"):
                endpoints.append(round(ready-offset,1))
            text = current
            if first is None and text.replace("<EOU>","").strip():
                first = round(ready-onset,1)
        if end >= len(x)/16 and endpoints and endpoints[-1] >= 0:
            break
    if control:
        stream.stop()
        stream.close()
    ref = refs[path.stem]
    errors,words = edits(ref,text.replace("<EOU>"," "))
    return dict(clip=path.stem,ref=ref,text=text,errors=errors,words=words,
                onset_ms=onset,offset_ms=offset,first_ms=first,eou_ms=endpoints,
                audio_s=len(x)/rate,processed_ms=end,compute_ms=sum(durations),
                step_ms=durations,partials=changes)

def speak():
    import ptts
    folder = next((Path.home()/".cache/huggingface/hub/models--gradium--phonon-31m-en/snapshots").iterdir())
    voice = ptts.TTS(str(folder),device="cuda",lang="en")
    phrase = "The transformer uses attention instead of recurrence."
    voice.synth(phrase)
    playback_end = None
    if not paced:
        ready.set()
    while not stop.is_set():
        start = perf_counter()
        with voice.stream(phrase) as stream:
            first = next(iter(stream))
            times.append((perf_counter()-start)*1000)
            for chunk in chain((first,),stream):
                if stop.is_set():
                    return
                if paced:
                    now = perf_counter()
                    if playback_end is None:
                        playback_end = now + .12
                    if now > playback_end:
                        gaps.append((now-playback_end)*1000)
                    playback_end = max(now,playback_end)+len(chunk)/voice.sample_rate
                    ready.set()
                    # Consume at 1x; defer the next pull while STT is busy unless
                    # less than 120 ms remains. Phonon's own queue is bounded.
                    stop.wait(max(0,playback_end-perf_counter()-.32))
                    while decoding.is_set() and playback_end-perf_counter()>.12:
                        if stop.wait(.002):
                            return

if not control:
    replay = torch.inference_mode()(replay)
stop,ready = Event(),Event()
decoding,gaps = Event(),[]
times,rows = [],[]
replay(clips[0])
with ThreadPoolExecutor(max_workers=1) as pool:
    if paired:
        task = pool.submit(speak)
    try:
        if paired and not ready.wait(12):
            stop.set()
            task.result()
            raise RuntimeError("TTS startup timed out")
        for path in clips:
            row = replay(path,live=paced)
            rows.append(row)
            print(path.stem,row["text"],row["first_ms"],row["eou_ms"],flush=True)
            report = dict(mode=mode,block_ms=block//16,rows=rows,tts_first_ms=list(times),
                          playback_gaps_ms=list(gaps),
                          torch_peak_mib=0 if control else torch.cuda.max_memory_allocated()/2**20,
                          device_used_mib=0 if control else (torch.cuda.mem_get_info()[1]-torch.cuda.mem_get_info()[0])/2**20)
            dest = out/f"eou-{mode}.json"
            dest.with_suffix(".tmp").write_text(json.dumps(report,indent=2))
            dest.with_suffix(".tmp").replace(dest)
    finally:
        stop.set()
    if paired:
        task.result()
print("Median step ms",median(x for r in rows for x in r["step_ms"]))
