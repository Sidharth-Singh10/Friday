"""Summarize saved EOU results, keeping early or missing endpoints explicit."""
import json
from pathlib import Path
from statistics import median
from math import ceil

base = Path(__file__).parent
lines = [
    "# Parakeet Realtime EOU 120M on CUDA vs. Moonshine Small on CPU",
    "",
    "One warm-up clip. Each run replays three LibriSpeech clips and five "
    "synthetic Phonon prompts in 160 ms blocks (80 ms for experimental paced80). Paired mode runs Phonon 31M "
    "continuously at full speed on the same GPU. Realtime (STT alone) and paced "
    "(STT plus playback-paced TTS) use wall-clock input. Other modes use a simulated "
    "audio clock with measured processing time and backlog. Speech edges are "
    "estimates from 10 ms RMS windows, not manual labels. Silence is appended "
    "to expose delayed endpoints. Negative endpoint offsets indicate early stops. "
    "Moonshine uses its line-completed event as the endpoint; Parakeet emits an EOU token.",
    "",
]
for path in sorted((base/"results").glob("eou-*.json")):
    if path.stem=="eou-turns":
        continue
    report = json.loads(path.read_text())
    rows = report["rows"]
    block = report.get("block_ms",160)
    def typical(values):
        return f"{median(values):.0f} ms" if values else "not detected"
    first = [r["first_ms"] for r in rows if r["first_ms"] is not None]
    ends = [r["eou_ms"][0] for r in rows if r["eou_ms"]]
    steps = sorted(ms for r in rows for ms in r["step_ms"])
    speed = sum(r["processed_ms"] for r in rows)/sum(r["compute_ms"] for r in rows)
    lines.extend([f"## {report['mode'].title()} ({len(rows)} clips)", "",
                  f"- First nonempty text: {typical(first)} median.",
                  f"- First EOU: {typical(ends)} median; {len(ends)}/{len(rows)} detected, "
                  f"{sum(e<0 for e in ends)} early.",
                  f"- Compute throughput including appended silence, excluding pacing waits: {speed:.2f}× real time.",
                  f"- Decode per {block} ms block: {median(steps):.1f} ms median, "
                  f"{steps[ceil(len(steps)*.95)-1]:.1f} ms p95; "
                  f"{sum(ms>block for ms in steps)}/{len(steps)} blocks took over {block} ms."])
    if report["mode"].startswith("paced"):
        gaps = report["playback_gaps_ms"]
        lines.append(f"- Simulated audio underruns: {len(gaps)} ({sum(gaps):.1f} ms total). "
                     "120 ms initial pre-roll, 320 ms pull target; excludes hardware and echo cancellation.")
    if report["torch_peak_mib"]:
        lines.append(f"- Device-wide memory used at last snapshot: {report['device_used_mib']:.0f} MiB. "
                     f"Peak allocated by PyTorch: {report['torch_peak_mib']:.0f} MiB.")
    if report["tts_first_ms"]:
        lines.append(f"- Phonon first PCM: {median(report['tts_first_ms']):.1f} ms median (may include silence).")
    for kind in ("Human","Synthetic"):
        group = [r for r in rows if r["clip"].startswith("tech") == (kind=="Synthetic")]
        if group:
            lines.append(f"- {kind}: {sum(r['errors'] for r in group)} edits / "
                         f"{sum(r['words'] for r in group)} reference words.")
    lines.extend(["","| Clip | First text (ms) | EOU offsets (ms) | Transcript |",
                  "|---|---:|---|---|"])
    for r in rows:
        lines.append(f"| {r['clip']} | {r['first_ms']} | {r['eou_ms']} | "
                     f"{r['text'].replace('<EOU>', '[EOU]')} |")
    lines.append("")
wall_runs = [base/"results"/f"eou-{mode}.json" for mode in ("realtime","paced")]
if all(p.exists() for p in wall_runs):
    solo, paced = [json.loads(p.read_text())["rows"] for p in wall_runs]
    if len(solo)==len(paced)==8:
        assert [r["clip"] for r in solo] == [r["clip"] for r in paced]
        pairs = list(zip(solo,paced))
        first_delta = [b["first_ms"]-a["first_ms"] for a,b in pairs
                       if a["first_ms"] is not None and b["first_ms"] is not None]
        end_delta = [b["eou_ms"][0]-a["eou_ms"][0] for a,b in pairs
                     if a["eou_ms"] and b["eou_ms"]]
        lines.extend(["## Effect of playback pacing", "",
                      "Median per-clip differences (paced minus realtime STT alone):",
                      f"- First text: {typical(first_delta)}.",
                      f"- First endpoint: {typical(end_delta)}.",
                      f"- Identical final transcripts: {sum(a['text']==b['text'] for a,b in pairs)}/8.", ""])
if len(lines) > 4:
    (base/"eou-report.md").write_text("\n".join(lines))
    print("\n".join(lines))
