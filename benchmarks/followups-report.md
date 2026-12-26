# Follow-up prediction: development evaluation

The [46 hand-labeled exchanges](fixtures/followups.json) use the 14-topic attention pack. Each of 32 in-scope cases has one intended next question. The other 14 call for abstention. The baseline matches the current question alone using MiniLM with a 0.65 threshold.

| Measure | Current-question retrieval | Follow-up ranking |
|---|---:|---:|
| First choice matched | 1/32 | 21/32 |
| Match among three choices | 14/32 | 26/32 |
| Unwanted predictions | 0/14 | 0/14 |

Warm ranking took 26.7 ms median and 44.4 ms p95 on CPU. The initial version returned candidates on all 14 no-target examples. The relevance gate was added after observing this, so this is a development benchmark, not an independent test of real-world precision or a measure of audible latency.

`benchmarks/rolling_audio.py` exercises the live engine with an isolated playback sink. After a cached explanation of scaled dot-product attention, three predictions occupied 3,044,936 bytes. With WAV reads blocked, the scaling question used a buffered clip and a subsequent correction returned no audio. This selects the first prediction deliberately to test delivery, not ranking accuracy.

Reproduce with the voice environment's Python: `benchmarks/followups.py --json` and `benchmarks/rolling_audio.py`. [Results and individual misses](results/followups.json).
