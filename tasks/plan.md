# Ultimate plan: a prepared voice assistant using hosted DeepSeek

> Use the time when you're not talking to the assistant to make it better prepared for when you are.

**Goal:** Reduce the silence between a question and the first useful spoken answer while preserving accuracy. Use the hosted DeepSeek Flash 4.1 1214 endpoint for language generation. Keep preparation, retrieval, routing and playback under application control.

## Voice stack

Treat hosted DeepSeek as **text only**. Phase 1 runs a headless [voice engine](../voice/README.md) with Tauri 2 commands and a static Next.js shell. OpenCode supplies the configured model and credentials. Default: `opencode-go/deepseek-v4.1-flash#low` (1214). Keep future model selection separate from the audio pipeline.

On the RTX 3050 laptop, use Parakeet Realtime EOU 120M with 160 ms input blocks and Gradium Phonon 31M with paced playback. In the [eight-clip trial](../benchmarks/eou-report.md), pacing reduced median endpoint delay from 3,202 ms under continuous generation to 731 ms; 80 ms blocks did not improve it. The [correction test](../benchmarks/turns-report.md) showed why speculative playback needs a separate confidence gate. For Phase 1, wait for a final transcript before sending a prompt.

- **Speech-to-text (STT):** Stream microphone audio into the recognizer. Use partial transcripts for retrieval and the final transcript for answer selection. Detect speech starts and pauses, and distinguish user interruptions from speaker echo.
- **Text-to-speech (TTS):** Use the same voice and pronunciation rules for prepared clips and live responses. Convert notation such as `√dₖ` into spoken words before synthesis. Support streamed playback and immediate cancellation.
- **Offline check:** With the network disconnected, verify that a spoken question with a verified, locally indexed answer can be transcribed and answered aloud without a hosted call. Novel questions still require hosted DeepSeek.

## The design decision

**Phase 4 — evidence checks.** Compare each drafted answer with independent sources, check quantities and qualifications, and attach the decision and supporting passages to the answer. A high score is a routing heuristic, not a measured probability. Expired, conflicting and insufficiently supported claims need fresh evaluation.

**Phase 5 — conversational prediction.** Rank likely next questions from the current exchange and a short session-only history. Prepare a bounded set of clips while answering. Never start predicted speech before the final transcript passes the normal routing checks.

**Long-term goal — Phase 6, personalization.** Defer durable learning profiles, knowledge-gap tracking, cross-session interests, personalized difficulty and proactive preparation based on outside activities. The current topic queue and source cache are operational state, not a learner profile.

**Phase 2 — adaptive turn detection.** Use local speech energy, transcript stability, likely sentence completion and Parakeet's end token to decide when to dispatch. Keep listening through pauses so corrections can join the original question. Evaluate with the [replay harness](../benchmarks/adaptive.py) and real conversations before shortening thresholds. Keep OpenCode as the provider; the [latency study](../benchmarks/provider-report.md) is the baseline for future model selection.

Store tomorrow's knowledge in a durable, searchable study pack. A provider's KV cache can reduce the work of processing repeated input, but it cannot look up an answer by meaning. The assistant must work even if every hosted request starts cold.

| Layer | What it stores | What a hit saves |
| --- | --- | --- |
| Hosted prefix cache, if available | Computation for identical opening tokens | Reprocessing shared instructions and context |
| Application answer index | Verified answers, reusable explanations and source passages | Live reasoning and generation for an exact intent match |
| Application audio cache | Speech for selected verified answers | Speech synthesis and, with an answer hit, the hosted request |
| In-memory prediction buffer | Likely next answers and ready-to-play audio | Retrieval and loading after the speaker finishes |

## Before the session: prepare a study pack

**Topic-first preparation.** Start with a subject, not necessarily a file. The [topic workflow](../voice/README.md#learn-a-topic-without-a-document) uses OpenCode to expand the subject, fetches encyclopedia passages and research abstracts, and indexes them alongside cited draft answers. Review gates direct audio reuse. A particular paper is one specialization of this workflow.

Example: “Tomorrow I'm reading *Attention Is All You Need*.”

1. Confirm the edition and obtain the actual paper. Index sections, equations, captions and passages with stable source references. If only the title is available, request the paper before treating answers as source-verified.
2. Use hosted DeepSeek to map prerequisites, concepts, likely questions, misconceptions and follow-ups. Prepare short spoken answers alongside reusable definitions, derivations, examples and analogies. Start with the highest-value sections rather than generating every possible question.
3. Check claims against the cited passages. Check numerical examples independently. Mark unsupported or ambiguous material as ineligible for direct playback. A second model pass alone does not establish correctness.
4. Persist each entry with user scope, document version, section, intent, paraphrases, required context, answer text, evidence, verification status and revision. Index by both meaning and exact terms so symbols and numbers survive retrieval.
5. Pre-synthesize only likely, self-contained answers. Key audio by answer revision, voice, language and speed. Review pronunciation of technical terms and equations. Invalidate dependent text and audio when sources or corrections change.

Limit preparation by spend, time and storage. Prioritize live turns over background work. Save progress so preparation can resume without paying twice for finished entries.

## During the session: retrieve early, speak only after validation

```text
Microphone → streaming transcription → provisional retrieval and audio preload
                                           ↓
                          End of turn + final intent check
                              ├─ Verified match → cached audio or streaming speech synthesis
                              ├─ Partial match  → DeepSeek adapts evidence → speech synthesis
                              └─ New question   → DeepSeek reasons from sources or asks for clarification
```

Use the current section, selected passage and recent conversation to resolve references like “that denominator.” Refresh the prediction buffer when the reader changes sections. Start with local retrieval on partial transcripts; avoid paying for a model request on every word.

**Direct playback requires more than similarity.** Check the final transcript against intent, negation, quantities, requested depth, source version and conversation context. Require a clear lead over competing answers. Calibrate the decision on held-out spoken questions. If uncertain, adapt from evidence or clarify.

For example, “Why divide by the square root of the key dimension?” can preload the explanation from §3.2.1. If the speaker adds “instead of the dimension itself?”, discard the generic answer and explain the comparison. If the speaker interrupts playback, stop immediately, discard queued audio and ignore late responses from the old turn.

## Hosted API strategy

- Confirm the provider's exact model identifier, streaming support, rate limits, pricing and cache telemetry. DeepSeek's [official prefix caching guide](https://api-docs.deepseek.com/guides/kv_cache) describes its own service; verify behavior on the selected host.
- Put stable instructions and a compact, versioned study brief first. Append retrieved evidence, conversation state and the question. Keep timestamps and other changing data out of the prefix. Benchmark against sending the full paper before choosing a default.
- Persist the study pack overnight. Do not depend on pinning KV state or sending keep-alive prompts. Measure cold and repeated requests separately.
- Reuse connections where supported. Stream complete, speakable clauses to synthesis; buffer unfinished formulas and numbers. Keep request credentials server-side. On timeout or throttling, use a verified local match if available; otherwise report the delay or failure.
- Keep the index user-scoped. Removing a document must remove its derived entries and audio. Send only necessary context to hosted services.

## How to judge success

Measure from **the user's last spoken sound to the first meaningful audio heard**, including end-of-turn detection. Track median and p95 separately for each route. Record transcription delay, retrieval, hosted first token, synthesis startup and playback buffering. A filler phrase does not count.

Compare the same held-out recordings with preparation off and on. Include paraphrases, changed numbers, negation, corrections, interruptions and novel questions. Track direct-answer precision, coverage, source accuracy, audible mistakes and total cost per session including unused preparation.

Initial targets to test, not provider guarantees: median under 300 ms for preloaded audio hits and under 1.2 seconds for straightforward hosted answers. Enable direct playback only after it reaches 99% precision on a representative held-out set with no critical meaning reversals. Report sample counts and coverage alongside precision. Keep the optimization only if it improves latency without reducing overall answer accuracy.

## Implementation order

1. Measure a streaming hosted baseline.
2. Build one source-grounded study pack and evaluate retrieval.
3. Enable verified answer reuse, then audio reuse.
4. Add predictive loading and interruptible playback.
5. Compare quality, latency and cost against the baseline.

See the [implementation checklist](todo.md) for acceptance checks.
