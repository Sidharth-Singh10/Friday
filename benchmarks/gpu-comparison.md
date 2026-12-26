# GPU sharing experiment

One recognizer at a time with Phonon 31M continuously synthesizing on CUDA. Four short LibriSpeech clips (one per speaker) and three Phonon clips. This small sample tests speed and contention, not general recognition quality.

| STT | Replay speed | First partial | Flush | Human edits/words | Synthetic edits/words | STT MiB | Added MiB with TTS | Phonon first PCM median / p95 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| small-cpu | 3.56× | 1205 ms (7/7) | 92 ms | 1/52 | 9/37 | 0 | 416 | 4.5 / 5.3 ms |
| zipformer-cpu | 24.99× | 1412 ms (7/7) | 23 ms | 12/52 | 15/37 | 0 | 416 | 4.2 / 4.5 ms |
| zipformer-cuda | 22.64× | 1412 ms (7/7) | 21 ms | 12/52 | 15/37 | 280 | 328 | 5.7 / 8.8 ms |

## Incomplete runs (32-second limit)

These speeds cover saved clips only, not the full seven-clip test.

- nemotron-cuda: 5/7 clips; 24.04 s audio in 25.46 s (0.94×).
- parakeet-cuda: 2/7 clips; 4.76 s audio in 14.93 s (0.32×).

Replay speed is audio duration divided by decode time, including explicit flush. First partial is estimated from block position, not measured microphone latency. Flush excludes endpointing. Phonon first PCM can include silence.

STT memory is the process reading after a warm-up clip before loading Phonon. Added memory is a device-wide change while both run. Neither measures peak usage. The CUDA provider can keep unsupported operations on CPU.

Raw data: [quick runs](results/quick/). See [benchmark methodology](README.md).
