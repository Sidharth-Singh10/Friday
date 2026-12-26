"""Summarize finished short STT runs with simultaneous CUDA Phonon synthesis."""
from pathlib import Path
import json
from statistics import median

base = Path(__file__).parent
root = base / "results" / "quick"
lines = [
    "# GPU sharing experiment",
    "",
    "One recognizer at a time with Phonon 31M continuously synthesizing on CUDA. "
    "Four short LibriSpeech clips (one per speaker) and three Phonon clips. "
    "This small sample tests speed and contention, not general recognition quality.",
    "",
    "| STT | Replay speed | First partial | Flush | Human edits/words | Synthetic edits/words | STT MiB | Added MiB with TTS | Phonon first PCM median / p95 |",
    "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
]
reference = None
for path in sorted(root.glob("*-concurrent.json")):
    rows = json.loads(path.read_text())
    gpu = json.loads(path.with_name(path.stem+"-gpu.json").read_text())
    ids = [r["clip"] for r in rows]
    if reference is None:
        reference = ids
    assert len(rows) == 7 and ids == reference
    def edits(kind):
        group = [r for r in rows if r["kind"] == kind]
        return f"{sum(r['errors'] for r in group)}/{sum(r['words'] for r in group)}"
    speed = sum(r["audio_s"] for r in rows)/sum(r["compute_s"] for r in rows)
    partial = [r["first_ms"] for r in rows if r["first_ms"] is not None]
    first = f"{median(partial):.0f} ms ({len(partial)}/7)" if partial else "none"
    lines.append(f"| {path.stem.removesuffix('-concurrent')} | {speed:.2f}× | {first} | "
                 f"{median(r['flush_ms'] for r in rows):.0f} ms | {edits('human')} | "
                 f"{edits('synthetic')} | {gpu['stt_mib']} | {gpu['gpu_delta_mib']} | "
                 f"{gpu['tts_first_ms']:.1f} / {gpu['tts_first_p95_ms']:.1f} ms |")
assert reference
partials = sorted(root.glob("*-partial.json"))
if partials:
    lines += ["", "## Incomplete runs (32-second limit)", "",
              "These speeds cover saved clips only, not the full seven-clip test.", ""]
    for path in partials:
        rows = json.loads(path.read_text())
        audio = sum(r["audio_s"] for r in rows)
        compute = sum(r["compute_s"] for r in rows)
        lines.append(f"- {path.stem.removesuffix('-partial')}: {len(rows)}/7 clips; "
                     f"{audio:.2f} s audio in {compute:.2f} s ({audio/compute:.2f}×).")
lines += [
    "",
    "Replay speed is audio duration divided by decode time, including explicit flush. "
    "First partial is estimated from block position, not measured microphone latency. "
    "Flush excludes endpointing. Phonon first PCM can include silence.",
    "",
    "STT memory is the process reading after a warm-up clip before loading Phonon. "
    "Added memory is a device-wide change while both run. Neither measures peak usage. "
    "The CUDA provider can keep unsupported operations on CPU.",
    "",
    "Raw data: [quick runs](results/quick/). See [benchmark methodology](README.md).",
]
report = "\n".join(lines)+"\n"
(base/"gpu-comparison.md").write_text(report)
print(report)
