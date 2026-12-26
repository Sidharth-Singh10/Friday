# Hosted voice assistant — implementation checklist

Companion to the [ultimate plan](plan.md). Each stage builds on the previous one.

## Current backend milestones

- [x] **Phase 4:** Cross-check topic drafts, gate playback on evidence and freshness, and refresh expired sources during idle time.
- [x] **Phase 5:** Rank follow-ups, prefetch approved clips during playback, and measure prediction coverage and invalidation. [Development evaluation](../benchmarks/followups-report.md)

## Long-term goals

- **Phase 6 (deferred):** Personalization, durable learning progress, knowledge gaps, preferred depth and longer-term interests.

## Validation checklist

- [x] **1a. Set up local STT:** Replay technical questions on the target device. Measure partial and final transcript delays and check negations, numbers and mathematical terms. See [EOU results](../benchmarks/eou-report.md) and [correction tests](../benchmarks/turns-report.md); decimal accuracy still needs work.
- [ ] **1b. Set up local TTS:** Synthesize prepared clips and streamed text with the same voice. Check formula pronunciation, time to first audio and cancellation during playback.
- [ ] **1c. Baseline:** Connect STT → hosted DeepSeek (text only) → TTS. Replay recorded questions and save cold and repeated latency, answer quality and cost.
  - [x] Recorded single-turn baseline with OpenCode Go, Parakeet and Phonon: [events](../benchmarks/results/friday-e2e.jsonl), [speech](../benchmarks/results/friday-answer.wav).
  - [x] Test interruption logic and stop/restart of audio on a silent PipeWire sink.
  - [ ] Verify a live multi-turn session in the user's room, including echo, voice interruptions, pronunciation and warm-turn latency.
- [x] **Adaptive endpoints:** Combine native end tokens, transcript stability, pause history and English continuation cues. Resume decoding if speech returns before dispatch.
  - [ ] Test on previously unseen questions and speaker-specific hesitations before reducing the silence thresholds further.
- [x] **2. Study pack:** Prepare §3.2.1 of *Attention Is All You Need*. Restart the application and retrieve verified explanations with exact source references, even with a cold hosted cache. [Phase 3 replay](../benchmarks/study-report.md)
- [ ] **Checkpoint:** Run retrieval without playing cached answers. Compare candidates with human-labeled intents, including near misses. Reserve a separate test set for the final evaluation.
- [ ] **3. Answer routing:** Exercise direct, adapted, novel and ambiguous questions. Confirm unsupported answers cannot bypass live evaluation. Verify that changing the paper invalidates old matches.
- [ ] **4. Audio reuse:** Disconnect the network and answer a spoken question using local STT, retrieval and cached audio. Change voice or answer revision and confirm stale audio is rejected.
- [ ] **Checkpoint:** Apply the plan's precision gate before enabling automatic playback. Keep live fallback available.
- [ ] **5. Prediction:** Preload likely answers while the user speaks. Replay a mid-question correction and an interruption; confirm discarded speech never resumes.
- [ ] **6. Final comparison:** Replay the held-out set with and without preparation. Report median and p95 by route, accuracy, direct-hit coverage and total cost. Use results to set preparation limits and decide whether to expand beyond one paper.
