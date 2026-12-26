# Local speech benchmark

## Desktop voice startup

Close Friday, then run `python benchmarks/startup.py`. The script loads one resident worker, opens the default microphone three times, and requests a stop as soon as the first 20 ms frame arrives. It prints timings as they arrive. Start and stop measure the worker command round trip, excluding the desktop UI. The `startup` events in desktop Logs also include click-to-first-frame time.

On the RTX 3050 laptop, the original sequential startup reached the first microphone frame in 34,594 ms. A single resident run reached `warmed` in 32,119 ms from process launch, with the microphone closed. Times below are milliseconds; concurrent stages overlap.

| Stage | Sequential | Resident |
|---|---:|---:|
| PyTorch | 3,101 | 3,270 |
| NeMo import and CUDA check | 18,099 | 17,574 |
| Parakeet restore | 6,335 | 6,672 |
| Decoder warm-up | 5,236 | 4,294 |
| Phonon | 507 | 2,867 |
| Study library | 410 | 1,221 |

Warm starts took 131, 123 and 127 ms. Stops took 31, 30 and 32 ms with no reply in progress. OpenCode session creation ran in parallel with activation. The script captured two connection times, 485 and 463 ms, before it stopped reading events.

## Native Parakeet endpoint test

`bash benchmarks/run-eou.sh` runs [Parakeet Realtime EOU 120M v1](https://huggingface.co/nvidia/parakeet_realtime_eou_120m-v1) alone and alongside Phonon. Each process has a 65-second limit. The script uses `~/.cache/friday-eou` for the original `model.nemo`, Python environment, Phonon CUDA bindings, and audio. `eou.py --moonshine` uses the separate Moonshine control environment. Each clip is checkpointed in `results/eou-*.json`.

Use LibriSpeech clips 6930-75918-0000 and 6930-76324-0000/0001 plus 16 kHz resamples of Phonon prompts 1, 2, 3, 4 and 7, named `tech-N.wav`. Total: 26.61 seconds, 69 reference words. The endpoint test measures automatic turn detection rather than the earlier forced flush. The PyTorch run uses FP16 autocast for the streaming step, not a fully half-precision checkpoint.

### Playback-paced GPU sharing

Run `bash benchmarks/run-eou.sh realtime paced`. The first pass feeds input at 160 ms wall-clock intervals with Parakeet alone. The second repeats this while consuming Phonon output at its sample rate. The simulated player starts 120 ms after receiving its first buffer. It aims for 320 ms queued, deferring further reads while recognition runs unless the buffer falls below 120 ms. Phonon also has internal bounded queues. This is application-level pacing, not CUDA kernel preemption.

The test deliberately overlaps listening and speech for the entire run without feeding synthesized output into the recognizer. No microphone or speakers are involved. Count an underrun whenever a new buffer arrives after the simulated queue has drained. Inspect `results/eou-paced.json` for individual timings. Compare first text, EOU, and the fraction of 160 ms blocks taking longer than their audio duration. Compute throughput excludes intentional waits.

### Earlier endpoints and prepared audio

`bash benchmarks/run-eou.sh paced80` tests zero right context experimentally; the checkpoint specifies `[70,1]` (160 ms). Compare it with `paced` in [the EOU report](eou-report.md).

`prepare_turns.py` generates synthetic questions and cached answers. Resample `ask-*.wav` to matching 16 kHz mono FLAC files under `~/.cache/friday-eou/turns`. Run `bash benchmarks/run-eou.sh turns`, then run `turns.py` in the same Python environment. The [turn report](turns-report.md) uses the saved sequence of partial transcripts and a 10 ms energy detector. It models release timing without playing audio. Prefix lookup is a narrow test of the cache timing, not a general intent classifier.

Hardware: i7-12650H, 16 GB RAM, RTX 3050 Laptop 4 GB. Python 3.12 on Linux. Raw timings and generated WAVs are in `results/`. Models and dependencies live outside the project.

## Synthesis

`tts.py BACKEND MODEL_DIRECTORY results` runs one warm-up, then three passes over eight English prompts. Use `phonon-cpu` or `phonon-cuda` with the Gradium Phonon 31M English checkpoint (default voice), or `kokoro-cuda` with Kokoro v1.0 `kokoro.onnx` and `voices.bin` (`af_heart`). The Phonon GPU run requires a CUDA build of `ptts`, not the standard CPU wheel.

- `first_ms`: time to receive PCM, even if silent.
- `audible_chunk_ms`: time to receive a buffer whose peak exceeds 0.01. This excludes device latency and silence within the buffer. Phonon emits frames; Kokoro's `create` returns the complete submitted segment. This compares these playback strategies, not the fastest possible configuration of either model.
- Speed: total audio duration divided by total synthesis time. Higher is faster. WAV writing, initial model loading and hosted model latency are excluded.

Listen to identical prompts before choosing a voice. Prompt 2 tests technical phrasing, 4 tests a decimal correction and 8 tests sentence boundaries. These are synthesis tests, not listening-quality scores.

| Warm synthesis, 24 runs | First PCM median | Non-quiet buffer median / p95 | Speed | Median leading quiet audio in 8 WAVs |
| --- | ---: | ---: | ---: | ---: |
| Phonon 31M CUDA | 4.6 ms | 24.1 / 48.1 ms | 48.4× | 152 ms |
| Phonon 31M CPU | 16.0 ms | 32.5 / 51.2 ms | 12.7× | 152 ms |
| Kokoro 82M CUDA | 276.8 ms | 276.9 / 328.0 ms | 13.6× | 40 ms |

The leading quiet period is the time until the first sample above 0.01 absolute amplitude in each saved WAV. Playing every frame immediately preserves this delay. Test trimming only the start of each reply with a short pre-roll to protect quiet initial consonants. Do not remove pauses between clauses.

## Recognition

`stt.py small|medium|nemotron|parakeet DATA_DIRECTORY results` replays 16 kHz mono recordings in 100 ms blocks as quickly as possible. The model receives no hints. Use Moonshine Voice 0.1.6 with `MOONSHINE_ORT_SINGLE_THREAD=1 OPENBLAS_NUM_THREADS=1` or sherpa-onnx 2.0.4 with the 160 ms INT8 Nemotron or 240 ms INT8 Parakeet Unified transducer and four CPU threads. The NVIDIA model names describe their training and export; recognition runs on CPU for both, leaving the GPU for speech synthesis.

- Human set: [LibriSpeech test-clean](https://www.openslr.org/12/) (Panayotov et al., CC BY 4.0). Under `DATA_DIRECTORY/multivoice`, include the first four clips and transcript per chapter for 1320/{122612,122617}, 260/{123286,123288,123440}, 5639/40744 and 6930/{75918,76324,81414}. This is clean audiobook speech from four speakers, not a microphone or accent assessment.
- Synthetic set: resample the eight `phonon-cpu-N.wav` files to 16 kHz mono as `DATA_DIRECTORY/tech-N.wav`. Errors here can come from either synthesis or recognition.
- Word error rate is total word edits divided by total reference words. Ignore case, punctuation and apostrophes; digits and spelled numbers can still disagree. Check individual transcripts before interpreting errors.
- `first_ms` estimates when a nonempty partial appears using audio position plus processing time for that block. It ignores any accumulated backlog. `flush_ms` measures final processing after an explicit stop, **not** automatic end-of-turn detection. Nemotron receives 500 ms of zero padding in memory at the end. `compute_s` includes decoding and flushing, not file loading.

Append the local Phonon checkpoint directory to the recognition command to run a simultaneous synthesis stress test on the eight synthetic clips. Use the CUDA build of `ptts`. Once all four standalone and concurrent runs finish, run `python compare.py` to generate `comparison.md`.

The desktop was in active use. Treat these as screening measurements. Before choosing production settings, repeat with live questions, speaker echo and automatic turn detection, and measure time to first audible answer with both engines active.

## Short GPU comparison

Use `VOICE_QUICK=1 VOICE_STT=cuda` with the Phonon checkpoint argument for a seven-clip run. Use `VOICE_STT=cpu` for controls. The CPU and CUDA Zipformer runs use the same FP32 streaming English 20M checkpoint (2023-02-17). Moonshine Small is a CPU control. The NVIDIA checkpoints are INT8 exports; fallback to CPU for individual operators can offset CUDA gains.

The experiment uses a temporary copy of sherpa-onnx with its versioned C API calls forwarded to ONNX Runtime GPU 1.31.1, CUDA 13 and cuDNN 9. Standard CPU-only wheels are insufficient. The script checks the STT process in `nvidia-smi` before starting Phonon. Set `OPENBLAS_NUM_THREADS=1`, `OMP_NUM_THREADS=4`, `RAYON_NUM_THREADS=4`, and `MOONSHINE_ORT_SINGLE_THREAD=1`. Run sequentially with a 32-second limit per process. Per-clip checkpoints stay under `results/quick` if interrupted. `python gpu_summary.py` compares complete matched runs only.
