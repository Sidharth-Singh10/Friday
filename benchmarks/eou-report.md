# Parakeet Realtime EOU 120M on CUDA vs. Moonshine Small on CPU

One warm-up clip. Each run replays three LibriSpeech clips and five synthetic Phonon prompts in 160 ms blocks (80 ms for experimental paced80). Paired mode runs Phonon 31M continuously at full speed on the same GPU. Realtime (STT alone) and paced (STT plus playback-paced TTS) use wall-clock input. Other modes use a simulated audio clock with measured processing time and backlog. Speech edges are estimates from 10 ms RMS windows, not manual labels. Silence is appended to expose delayed endpoints. Negative endpoint offsets indicate early stops. Moonshine uses its line-completed event as the endpoint; Parakeet emits an EOU token.

## Moonshine (8 clips)

- First nonempty text: 589 ms median.
- First EOU: 594 ms median; 8/8 detected, 0 early.
- Compute throughput including appended silence, excluding pacing waits: 4.84× real time.
- Decode per 160 ms block: 1.5 ms median, 170.4 ms p95; 14/177 blocks took over 160 ms.
- Human: 2 edits / 22 reference words.
- Synthetic: 9 edits / 47 reference words.

| Clip | First text (ms) | EOU offsets (ms) | Transcript |
|---|---:|---|---|
| 6930-75918-0000 | 1260.9 | [507.1] | Concord returned to its place amidst the tents. [EOU] |
| 6930-76324-0000 | 1240.9 | [337.1] | Goliath makes another discovery. [EOU] |
| 6930-76324-0001 | 1392.7 | [803.5] | There were certainly no near the solution of their problem. [EOU] |
| tech-1 | 594.9 | [778.4] | Yes, that's correct. [EOU] |
| tech-2 | 583.6 | [573.1] | Why divide the dot product by the square root of the key dimension? [EOU] |
| tech-3 | 552.7 | [615.1] | The transformer uses attention instead of recurrence. [EOU] |
| tech-4 | 577.2 | [1021.6] | The learning rate is 0.01, not 0.01. [EOU] |
| tech-7 | 566.4 | [486.9] | Would you like me to explain that with an example? [EOU] |

## Paced (8 clips)

- First nonempty text: 445 ms median.
- First EOU: 731 ms median; 8/8 detected, 0 early.
- Compute throughput including appended silence, excluding pacing waits: 5.89× real time.
- Decode per 160 ms block: 23.4 ms median, 33.3 ms p95; 3/185 blocks took over 160 ms.
- Simulated audio underruns: 0 (0.0 ms total). 120 ms initial pre-roll, 320 ms pull target; excludes hardware and echo cancellation.
- Device-wide memory used at last snapshot: 1116 MiB. Peak allocated by PyTorch: 717 MiB.
- Phonon first PCM: 9.3 ms median (may include silence).
- Human: 1 edits / 22 reference words.
- Synthetic: 2 edits / 47 reference words.

| Clip | First text (ms) | EOU offsets (ms) | Transcript |
|---|---:|---|---|
| 6930-75918-0000 | 1018.6 | [352.0] | concord returned to its place amidst the tents[EOU] |
| 6930-76324-0000 | 822.7 | [544.5] | goliath makes another discovery[EOU] |
| 6930-76324-0001 | 664.4 | [508.5] | they were certainly no near the solution of their problem[EOU] |
| tech-1 | 378.8 | [899.0] | yes that's correct[EOU] |
| tech-2 | 368.9 | [733.2] | why divide the dot product by the square root of the key dimension[EOU] |
| tech-3 | 343.3 | [1756.7] | the transformer uses attention instead of recurrence[EOU] |
| tech-4 | 367.9 | [767.9] | the learning rate is zero point zero one not zero point zero zero[EOU] |
| tech-7 | 510.3 | [728.7] | would you like me to explain that with an example[EOU] |

## Paced80 (8 clips)

- First nonempty text: 400 ms median.
- First EOU: 769 ms median; 8/8 detected, 0 early.
- Compute throughput including appended silence, excluding pacing waits: 3.61× real time.
- Decode per 80 ms block: 20.1 ms median, 24.4 ms p95; 8/376 blocks took over 80 ms.
- Simulated audio underruns: 0 (0.0 ms total). 120 ms initial pre-roll, 320 ms pull target; excludes hardware and echo cancellation.
- Device-wide memory used at last snapshot: 1116 MiB. Peak allocated by PyTorch: 717 MiB.
- Phonon first PCM: 7.1 ms median (may include silence).
- Human: 3 edits / 22 reference words.
- Synthetic: 1 edits / 47 reference words.

| Clip | First text (ms) | EOU offsets (ms) | Transcript |
|---|---:|---|---|
| 6930-75918-0000 | 1018.3 | [350.5] | comincord returned to its place amidst the tents[EOU] |
| 6930-76324-0000 | 818.3 | [458.3] | goliath makes another discovery[EOU] |
| 6930-76324-0001 | 578.0 | [596.6] | there were certainly no near the solution of their problem[EOU] |
| tech-1 | 300.6 | [897.9] | yes that's correct[EOU] |
| tech-2 | 368.1 | [730.8] | why divide the dot product by the square root of the key dimension[EOU] |
| tech-3 | 260.4 | [2073.3] | the transformer uses attention instead of recurrence[EOU] |
| tech-4 | 283.8 | [851.0] | the learning rate is zero point zero one not zero point zero one[EOU] |
| tech-7 | 431.7 | [808.0] | would you like me to explain that with an example[EOU] |

## Paired (8 clips)

- First nonempty text: 930 ms median.
- First EOU: 3202 ms median; 8/8 detected, 0 early.
- Compute throughput including appended silence, excluding pacing waits: 0.61× real time.
- Decode per 160 ms block: 259.0 ms median, 349.9 ms p95; 184/185 blocks took over 160 ms.
- Device-wide memory used at last snapshot: 1116 MiB. Peak allocated by PyTorch: 717 MiB.
- Phonon first PCM: 5.4 ms median (may include silence).
- Human: 1 edits / 22 reference words.
- Synthetic: 2 edits / 47 reference words.

| Clip | First text (ms) | EOU offsets (ms) | Transcript |
|---|---:|---|---|
| 6930-75918-0000 | 1687.2 | [2327.5] | concord returned to its place amidst the tents[EOU] |
| 6930-76324-0000 | 1530.8 | [2800.6] | goliath makes another discovery[EOU] |
| 6930-76324-0001 | 1243.9 | [4210.8] | they were certainly no near the solution of their problem[EOU] |
| tech-1 | 760.5 | [2177.7] | yes that's correct[EOU] |
| tech-2 | 780.8 | [3604.4] | why divide the dot product by the square root of the key dimension[EOU] |
| tech-3 | 877.7 | [5059.6] | the transformer uses attention instead of recurrence[EOU] |
| tech-4 | 827.6 | [3735.4] | the learning rate is zero point zero one not zero point zero zero[EOU] |
| tech-7 | 981.4 | [2709.9] | would you like me to explain that with an example[EOU] |

## Realtime (8 clips)

- First nonempty text: 467 ms median.
- First EOU: 750 ms median; 8/8 detected, 0 early.
- Compute throughput including appended silence, excluding pacing waits: 4.45× real time.
- Decode per 160 ms block: 39.1 ms median, 42.1 ms p95; 0/185 blocks took over 160 ms.
- Device-wide memory used at last snapshot: 870 MiB. Peak allocated by PyTorch: 717 MiB.
- Human: 1 edits / 22 reference words.
- Synthetic: 2 edits / 47 reference words.

| Clip | First text (ms) | EOU offsets (ms) | Transcript |
|---|---:|---|---|
| 6930-75918-0000 | 1019.3 | [348.9] | concord returned to its place amidst the tents[EOU] |
| 6930-76324-0000 | 827.9 | [556.9] | goliath makes another discovery[EOU] |
| 6930-76324-0001 | 680.4 | [530.2] | they were certainly no near the solution of their problem[EOU] |
| tech-1 | 400.3 | [920.4] | yes that's correct[EOU] |
| tech-2 | 390.1 | [750.3] | why divide the dot product by the square root of the key dimension[EOU] |
| tech-3 | 360.4 | [1770.1] | the transformer uses attention instead of recurrence[EOU] |
| tech-4 | 380.0 | [790.0] | the learning rate is zero point zero one not zero point zero zero[EOU] |
| tech-7 | 534.2 | [750.1] | would you like me to explain that with an example[EOU] |

## Solo (8 clips)

- First nonempty text: 444 ms median.
- First EOU: 729 ms median; 8/8 detected, 0 early.
- Compute throughput including appended silence, excluding pacing waits: 8.81× real time.
- Decode per 160 ms block: 17.9 ms median, 20.2 ms p95; 0/185 blocks took over 160 ms.
- Device-wide memory used at last snapshot: 870 MiB. Peak allocated by PyTorch: 717 MiB.
- Human: 1 edits / 22 reference words.
- Synthetic: 2 edits / 47 reference words.

| Clip | First text (ms) | EOU offsets (ms) | Transcript |
|---|---:|---|---|
| 6930-75918-0000 | 1018.0 | [350.2] | concord returned to its place amidst the tents[EOU] |
| 6930-76324-0000 | 818.6 | [539.0] | goliath makes another discovery[EOU] |
| 6930-76324-0001 | 659.8 | [508.4] | they were certainly no near the solution of their problem[EOU] |
| tech-1 | 377.9 | [897.9] | yes that's correct[EOU] |
| tech-2 | 367.6 | [730.8] | why divide the dot product by the square root of the key dimension[EOU] |
| tech-3 | 340.0 | [1748.0] | the transformer uses attention instead of recurrence[EOU] |
| tech-4 | 358.0 | [767.7] | the learning rate is zero point zero one not zero point zero zero[EOU] |
| tech-7 | 510.2 | [727.7] | would you like me to explain that with an example[EOU] |

## Effect of playback pacing

Median per-clip differences (paced minus realtime STT alone):
- First text: -17 ms.
- First endpoint: -19 ms.
- Identical final transcripts: 8/8.
