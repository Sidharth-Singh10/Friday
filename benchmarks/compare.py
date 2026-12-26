"""Compare matched recordings from completed runs."""
import json
from pathlib import Path
from statistics import median

root = Path(__file__).parent / "results"
report = ["# Streaming STT comparison", "",
          "Some runs overlapped and competed for CPU time. Latencies are preliminary. "
          "Only completed runs are included.", "",
          "CPU speech recognition. Lower word error rate (WER) is better. "
          "First partial and flush are medians on the human clips. "
          "Flush excludes endpoint detection. See [method](README.md).", "",
          "| Engine | Human WER | Synthetic WER | First partial | Flush | Human replay speed |",
          "|---|---:|---:|---:|---:|---:|"]
stress = ["", "## Simultaneous CUDA Phonon 31M synthesis", "",
          "Eight synthetic clips replayed as fast as possible with continuous speech generation. "
          "GPU delta is a device-wide snapshot relative to before TTS loaded, not peak allocation. "
          "First PCM can be silent.", "",
          "| Engine | Alone | With TTS | TTS first PCM | GPU delta |",
          "|---|---:|---:|---:|---:|"]
detail = ["", "## Technical prompt transcripts", "",
          "Raw WER counts numeric formatting as edits. For example, `3.2` and "
          "`three point two` mean the same thing. Check the decimal correction "
          "against [the source recording](results/phonon-cpu-4.wav) before attributing "
          "a missing zero to the recognizer. The intended values are 0.001 and 0.01.", ""]

def read(name):
    return json.loads((root / f"{name}.json").read_text())

def wer(group):
    edits = sum(r["errors"] for r in group)
    words = sum(r["words"] for r in group)
    return f"{100*edits/words:.2f}% ({edits}/{words})"

def speed(group):
    return sum(r["audio_s"] for r in group) / sum(r["compute_s"] for r in group)

reference = [(r["clip"],r["ref"]) for r in read("small")]
for name,label in [("small","Moonshine Small"),("medium","Moonshine Medium"),
                   ("nemotron","Nemotron 160 ms"),("parakeet","Parakeet Unified 240 ms")]:
    if not (root/f"{name}.json").exists():
        continue
    rows = read(name)
    assert [(r["clip"],r["ref"]) for r in rows] == reference
    human, tech = rows[:-8], rows[-8:]
    assert len(human)==36
    first = [r["first_ms"] for r in human if r["first_ms"] is not None]
    flush = median(r["flush_ms"] for r in human)
    report.append(f"| {label} | {wer(human)} | {wer(tech)} | {median(first):.0f} ms "
                  f"({len(first)}/36) | {flush:.0f} ms | {speed(human):.2f}× |")
    if (root/f"{name}-concurrent-gpu.json").exists():
        paired = read(name+"-concurrent")
        assert [r["clip"] for r in paired] == [r["clip"] for r in tech]
        gpu = read(name+"-concurrent-gpu")
        stress.append(f"| {label} | {speed(tech):.2f}× | {speed(paired):.2f}× | "
                      f"{gpu['tts_first_ms']:.1f} ms | {gpu['gpu_delta_mib']} MiB |")
    detail.extend([f"### {label}", ""])
    detail.extend(f"- {r['text']}" for r in tech)
    detail.append("")
text = "\n".join(report+stress+detail)
(root.parent/"comparison.md").write_text(text)
print("\n".join(report+stress))
