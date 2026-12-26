"""Run one backend per process. Arguments: backend, model directory, output directory."""
import json
import os
import sys
from pathlib import Path
from time import perf_counter as now

import numpy as np
import soundfile as sf

name, root, out = sys.argv[1:]
out = Path(out)
out.mkdir(exist_ok=True, parents=True)
device = name.split("-")[-1]
prompts = [
    "Yes, that's correct.",
    "Why divide the dot product by the square root of the key dimension?",
    "The transformer uses attention instead of recurrence.",
    "The learning rate is zero point zero zero one, not zero point zero one.",
    "In section three point two, the authors compare two different ways of computing attention.",
    "If the scores are too large, the softmax function can produce very small gradients.",
    "Would you like me to explain that with an example?",
    "The first matrix contains queries. The second contains keys.",
]
if name.startswith("phonon"):
    import ptts
    model = ptts.TTS(root, lang="en", device=device)
    rate = model.sample_rate

    def generate(text):
        with model.stream(text) as audio:
            yield from audio
else:
    provider = {"cpu": "CPUExecutionProvider", "cuda": "CUDAExecutionProvider"}[device]
    os.environ["ONNX_PROVIDER"] = provider
    from kokoro_onnx import Kokoro
    model = Kokoro(root + "/kokoro.onnx", root + "/voices.bin")
    print(model.sess.get_providers())
    assert model.sess.get_providers()[0] == provider
    rate = 24000

    def generate(text):
        samples, sr = model.create(text, voice="af_heart")
        assert sr == rate
        yield samples

rows = []
for i, text in enumerate(["Warm up the speech engine.", *prompts] + prompts * 2):
    chunks = []
    start = now()
    audible = first = None
    for chunk in generate(text):
        if first is None:
            first = now()
        if audible is None and np.max(np.abs(chunk)) > .01:
            audible = now()
        chunks.append(chunk)
    end = now()
    pcm = np.concatenate(chunks)
    assert audible and np.isfinite(pcm).all()
    if i == 0:
        continue
    if i <= len(prompts):
        sf.write(out / f"{name}-{i}.wav", pcm, rate)
    rows.append(dict(text=text, first_ms=1000*(first-start), audible_chunk_ms=1000*(audible-start),
                     total_ms=1000*(end-start), audio_s=len(pcm)/rate))
(out / f"{name}.json").write_text(json.dumps(rows, indent=2))
print(name, "median/p95 ms", {key: np.percentile([r[key] for r in rows], [50,95]).round(1).tolist()
                              for key in ("first_ms","audible_chunk_ms","total_ms")})
print("speed",sum(r["audio_s"] for r in rows)*1000/sum(r["total_ms"] for r in rows))
