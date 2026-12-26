"""Build local Phonon speech fixtures for prepared-answer and interruption tests."""
from pathlib import Path
import json
import numpy as np
import soundfile as sf
import ptts

root = Path.home()/".cache/friday-eou/turns"
root.mkdir(exist_ok=True)
folder = next((Path.home()/".cache/huggingface/hub/models--gradium--phonon-31m-en/snapshots").iterdir())
tts = ptts.TTS(str(folder),device="cpu",lang="en")
questions = {
    "scale": ("Why divide the dot product by the square root of the key dimension?",
              "Scaling keeps large dot products from pushing softmax into a region with very small gradients."),
    "mask": ("Why do we mask future tokens?",
             "Masking prevents the decoder from seeing later tokens when predicting the next one."),
    "heads": ("Why use multiple attention heads?",
              "Different heads can focus on different relationships between tokens."),
}
def synth(text):
    audio = tts.synth(text)
    voiced = np.flatnonzero(np.abs(audio)>.005)
    return audio[max(0,voiced[0]-720):voiced[-1]+721]

assert tts.sample_rate==24000
manifest = {}
for name,(q,a) in questions.items():
    sf.write(root/f"answer-{name}.wav",synth(a),24000)
    sf.write(root/f"ask-{name}.wav",synth(q),24000)
    manifest[name] = q
suffix = "Actually, explain the mask instead."
for pause in (150,450):
    audio = np.concatenate([synth(questions["heads"][0]),np.zeros(24*pause),synth(suffix)])
    sf.write(root/f"ask-correction-{pause}.wav",audio,24000)
    manifest[f"correction-{pause}"] = questions["heads"][0]+" "+suffix
negative = "Why should we not mask future tokens?"
sf.write(root/"ask-negative.wav",synth(negative),24000)
manifest["negative"] = negative
(root/"manifest.json").write_text(json.dumps(manifest,indent=2))
