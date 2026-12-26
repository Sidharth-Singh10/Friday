"""Compare audio-clock dispatch offsets; don't count a premature send as a speedup."""
import json
from pathlib import Path
from statistics import median

base = Path(__file__).parent

def load(name):
    data = json.loads((base/f"results/{name}.json").read_text())
    return {row["clip"]:[e for e in row["events"] if e["kind"]=="transcript"] for row in data}

native,adaptive = load("native"),load("adaptive")
assert native.keys()==adaptive.keys() and len(native)==14
matched = [k for k in native if all(len(run[k])==1 and run[k][0]["offset_ms"]>=0
                                     for run in (native,adaptive))]
lines = [
    "# Adaptive turn replay", "",
    "Friday's live recognition loop replayed 14 clips with Parakeet on CUDA. "
    "These are audio-clock offsets relative to estimated speech end, not wall-clock "
    "or response times. Negative values mean a premature send. The provider was disabled. "
    "The two correction clips were used to tune the thresholds, not held out.", "",
    f"Matched single-turn clips: {len(matched)}/14.", "",
]
for name,run in (("Native",native),("Adaptive",adaptive)):
    offsets = [run[k][0]["offset_ms"] for k in matched]
    lines.append(f"- {name}: {median(offsets):.0f} ms median on matched clips; "
                 f"{sum(len(v)>1 for v in run.values())} split turns; "
                 f"{sum(not v for v in run.values())} missing turns.")
lines.extend(["", "| Clip | Native (ms) | Adaptive (ms) | Adaptive transcript |",
              "|---|---:|---:|---|"])
for k in native:
    cells = [k]+[", ".join(str(e["offset_ms"]) for e in run[k]) for run in (native,adaptive)]
    cells.append(" / ".join(e["text"] for e in adaptive[k]))
    lines.append("| "+" | ".join(cells)+" |")
lines.extend(["", "Run `adaptive.py --native`, `adaptive.py`, then `adaptive_summary.py` "
              "with the same audio and model setup as the EOU tests."])
report = "\n".join(lines)+"\n"
(base/"adaptive-report.md").write_text(report)
print(report)
