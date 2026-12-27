# Friday voice · Linux development setup

Run `npm run voice` from the repository root, wait for `microphone_open`, and speak. Use Ctrl+C to stop. The first launch loads both CUDA models; they stay resident for subsequent turns. `npm run tauri dev` starts the desktop shell separately. It opens the microphone automatically only if you previously enabled Always On.

For [Always On](../README.md#always-on--wayland), run `bash voice/setup-wake.sh` after creating the voice environment. This uses `uv` to install sherpa-onnx and checks the archive checksum before extracting the English GigaSpeech keyword model under `FRIDAY_HOME`. Linux needs PipeWire/Pulse, `loginctl`, AppIndicator and a tray host. For Hyprland, configure your session manager to run XDG autostart entries if using login startup.

The installed environment on this laptop is `~/.cache/friday-eou` (`FRIDAY_HOME` overrides it). `run.sh` expects:

- `.venv/bin/python` with Python 3.12, NVIDIA NeMo Toolkit 3.1.0 with ASR dependencies, PyTorch 2.16 CUDA, NumPy and SoundFile. The benchmark's local TorchScript compatibility alias is applied only within the voice process.
- `model.nemo` from [Parakeet Realtime EOU 120M](https://huggingface.co/nvidia/parakeet_realtime_eou_120m-v1); `xn-ptts-0.10.2/ptts-pyo3/python` containing the compiled CUDA-enabled Phonon bindings.
- Friday prefers locally cached [Phonon 40M English](https://huggingface.co/gradium/phonon-40m-en) (CC BY-NC 4.0) and falls back to [31M English](https://huggingface.co/gradium/phonon-31m-en) (Apache 2.0) if the larger checkpoint is missing, incomplete or fails initialization. Each snapshot needs `config.json`, `tokenizer.json`, `model.safetensors` and `default-voice.safetensors`. With both installed, 40M uses the 31M speaker embedding to retain Friday's voice. Set `FRIDAY_PHONON` to pin a local model directory and its own default speaker instead. The desktop's `startup` logs show the active model. Prepared audio is keyed by checkpoint and speaker.
- PipeWire with Pulse compatibility and WebRTC echo cancellation, `pactl`, `parec`, `pacat`, and a signed-in OpenCode v2 CLI on `PATH`.

## Model and data flow

`opencode models` lists provider IDs. Change the text model without touching STT or TTS:

```sh
FRIDAY_MODEL=opencode-go/deepseek-v4.1-flash#low npm run voice
```

Friday requests a dedicated OpenCode session with tools denied. It sends final transcripts, receives text deltas, and archives the session on shutdown. Archiving does not delete chat history. Raw microphone audio stays local. The terminal emits JSON events including transcripts and model text. Stop the session before clearing its local model cache.

Input is mono 16 kHz. Two consecutive 20 ms frames above the RMS threshold trigger interruption. Adjust `bash voice/run.sh --live --threshold 0.008` for your room. The response streams through a phrase splitter into Phonon at 24 kHz, paced to keep about 320 ms queued. During an interruption the sink client stops, queued phrases are discarded and an active model request is interrupted.

## Speech tests

Stop normal voice mode and choose **Settings → Speech tests** in the desktop app. Both tests use the resident models locally, skip OpenCode and study preparation, and keep results out of conversation history. The session Logs can still include test text. Closing a test stops capture or playback.

- **STT · Microphone:** Start listening, pause briefly, say “What is attention?”, then pause again. The bar shows the highest 20 ms RMS in the last 100 ms, in dBFS. The white line is the current detection threshold. The gate requires 40 ms above threshold; first text and end pause are measured on the input audio clock. Stop before changing devices or expanding **Audio processing**. Turn echo cancellation off to bypass the entire WebRTC chain, including noise suppression.
- **TTS · Speaker:** Select a speaker and type up to 500 characters. Speak or replay to check pronunciation, caption timing, first non-quiet buffer time and synthesis speed. This path does not open the microphone.
- **Wake words:** Stop any active voice session, then test the selected wake phrases and sensitivity. The test displays the last detection and local verification time without playing audio or calling OpenCode.

In normal mode **Listening** means the microphone is open, **Hearing** means the gate opened, and **Transcribing** means the recognizer returned partial text. Adaptive detection lowers the threshold in quiet rooms and uses a lower threshold within a turn. Interruptions still require at least the configured sensitivity threshold. Isolated 20 ms peaks do not restart the silence timer.

### Set the microphone threshold

In the running STT test, move **Manual threshold** to disable adaptive detection and change the gate live from −70 to −20 dBFS. More negative values pick up quieter speech. Choose **Auto-calibrate** and stay quiet for three seconds. Friday pauses transcription, measures 150 local RMS levels, and suggests the higher of 10 dB above the median and 4 dB above the 90th percentile. Unusable or highly variable samples prompt a retry. **Apply** tries the recommendation; **Save as default** stores the detection mode and manual threshold for future sessions. Test device and processing selections remain temporary.

## Spoken captions

`caption_word` events carry a zero-based whitespace-delimited word index within Friday's current reply. The player schedules them from queued sample counts and the requested output latency, independently of text generation. Timing is approximate: Phonon streams PCM without word boundaries, so `captions.py` uses speech energy, pauses and pronunciation weights. It recalculates each phrase, and stores reusable `.words.json` timing files beside prepared WAVs. Interrupting playback cancels pending highlights. Bluetooth and other device buffering can introduce additional delay.

## Adaptive turn detection

Parakeet's end token is a candidate, not an immediate send. `endpoint.py` combines quiet time, transcript stability, English phrase endings and the longest pause already observed in this turn. Short acknowledgments need 320 ms of quiet, ordinary questions at least 600 ms, and trailing words such as “because” or “actually” at least 1,250 ms. Stable transcripts may finish before the native token. Silence is capped at 2.1 seconds. These are local heuristics; they do not call a second model.

If speech resumes after an early native endpoint, Friday starts a fresh decoder, retains the preceding clause, and joins the correction before sending. An undecoded continuation discards the stale question. `endpoint_candidate`, `continued` and `transcript` events expose the decisions. `endpoint` in a committed transcript is `native`, `stable`, or `silence`.

## Recorded integration check

```sh
bash voice/run.sh --input "$HOME/.cache/friday-eou/tech-2.wav" --output /tmp/opencode/friday-answer.wav
```

This sends one transcript to the configured model, with no mic or speaker use. Supply a 16 kHz mono WAV or FLAC. The output path is overwritten. `ms` is relative to engine startup. `turn_ms` starts at dispatch of the committed transcript. `speech_buffer` means the first non-quiet PCM buffer is available, not that sound has reached a listener.

## Desktop boundary

The Tauri 2 development host exposes `start_voice` (optional `model`), `interrupt_voice` and `stop_voice`. It forwards JSON on the `voice` event. Closing the host signals shutdown. The engine and model environment currently run from the development checkout; packaging them for distribution is separate. Next.js is a static shell only.

## Spoken study plans

Start `npm run voice` and wait for `microphone_open`. Try:

- “Friday, I'm planning to learn quantum computing tomorrow.”
- “Prepare a lesson on plate tectonics.”
- “What are you preparing?”
- “Cancel preparation.”

Friday recognizes these commands locally after the turn ends and speaks an acknowledgment. It queues up to five distinct topics, one job at a time. “Tomorrow” describes the study plan; work starts as soon as Friday has about three quiet seconds. The live process must be running. On shutdown, unfinished jobs remain in `$FRIDAY_HOME/study-queue.json` and resume on the next online voice start. A failed topic can be requested again. Cancelling removes the front job; an already submitted request may still finish.

Between stages the worker waits for quiet. It uses the same OpenCode model as the session and never opens a second speech model. It tries to render up to two eligible answers. Foreground speech interrupts background synthesis. You can inspect drafts with `npm run learn -- "Quantum computing"`.

After `study_ready`, the new topic becomes the focus for follow-up prediction. Live voice searches all fresh packs loaded at startup plus packs activated by the planner. The most recently activated topic is restored on restart unless you supply `--topic`. `--study shadow` keeps matches diagnostic; `--study off`, recorded replay and `--offline` disable the spoken planner.

In live preview mode, a second short “what is/are”, “define” or “explain” question on the same topic during a session can queue idle research when the queue is empty. Only the extracted topic is queued. As with explicit study plans this uses OpenCode and public search sources. Say “cancel preparation” to cancel the job. Social replies such as “hello” and “thank you” use exact local matches. Typed requests search the same library for text and evidence, without starting the microphone or idle worker.

## Learn a topic without a document

```sh
npm run learn -- "Plate tectonics"
npm run voice -- --topic "Plate tectonics"
```

Preparation is a separate job. OpenCode proposes two related searches. Friday fetches English Wikipedia introductions and OpenAlex research abstracts, then asks OpenCode for likely questions with cited answers. Only public search terms go to those catalogs; the topic and selected source passages go to OpenCode. No microphone, PDF or CUDA synthesis is needed for research. Sources range from introductory to technical; niche or recent topics may have little coverage.

A fresh run uses up to four catalog requests, two OpenCode generations for planning and drafting, and up to two additional verification requests. Results live in `$FRIDAY_HOME/topics/<topic hash>/` (default `~/.cache/friday-eou/topics/`). Repeat the command to inspect the saved sources and drafts. Add `--refresh` to research again. After a generation failure rerun without `--refresh` to resume from saved sources. A completed refresh replaces the active pack and clears reviews.

Selecting `--topic` enables preview routing. Friday searches the questions and passages locally as you speak. It can send a relevant passage to OpenCode to answer a new question. `--study shadow` logs matches only. The MiniLM setup below is required for retrieval.

For offline answers, compare the printed question, answer, evidence and linked source first. Substitute the current revision and IDs you checked:

```sh
npm run learn -- "Plate tectonics" --review REVISION:q2,q3
bash voice/run.sh --prepare --topic "Plate tectonics"
npm run voice -- --topic "Plate tectonics" --offline
```

Offline mode requires matching cached audio and unexpired material.

## Phase 4: evidence checks

Run `npm run learn -- "Plate tectonics" --verify` to assess an existing pack against its saved sources. Automated eligibility requires `supported` status, a score of at least 0.99 and a matching answer, question and source revision. The current heuristic tops out at 0.92, so new drafts still need manual review for direct playback. Contradictions block even previously approved replies. A stale pack cannot supply a direct reply; the online worker checks the active topic every five minutes and refreshes when due during idle time. Use `--refresh` to fetch new material explicitly.

Freshness is estimated from the topic name and fetch timestamp. The defaults are 12 hours for time-sensitive subjects, 7 days for fast-moving ones, 14 days for ordinary topics and 60 days for evergreen subjects. An earlier `expires_at` can shorten this window. Missing timestamps and source integrity failures require refresh. Automatic refresh makes at most four attempts per topic in 24 hours with a 15-minute initial failure cooldown. Explicit CLI refreshes are separate.

## Phase 5: follow-up prediction

During a live reply, `followups` reports up to three predicted intent IDs plus the subset eligible for audio. The ranking uses the current answer and up to four previous exchanges in memory. The buffer holds at most three 24 kHz mono clips and 8 MiB of PCM. During cached playback the free synthesis worker may prepare one missing eligible clip. The next final transcript still needs to match independently. `candidate.predicted` indicates that the candidate used the rolling audio buffer. Interruptions and topic changes discard speculative work.

## Phase 3: prepared attention questions

`attention.json` contains 14 reviewed answers and 48 question phrasings for [§§3.2.1–3.5, pages 4–6](https://arxiv.org/pdf/1706.03762v7#page=4).
Live voice defaults to `--study preview`. Recorded input without a topic defaults to `--study shadow`, which logs candidates but keeps the normal hosted response.
`--study off` skips retrieval. To try prepared playback explicitly:

```sh
bash voice/run.sh --prepare
npm run voice -- --study preview
```

Ask “Why divide the dot product by the square root of the key dimension?”
Direct study playback requires reviewed wording after removing simple conversational framing such as “Hey Friday” or “please”, a MiniLM score of at least 0.90, and a lead of 0.08 over competing intents across packs. Only an identical final transcript can reuse a partial lookup. Matches scoring at least 0.65, or at least 0.50 with a shared content term, can supply context to OpenCode unless correction, contradiction or negation cues are detected. These thresholds are experimental. Completed local replies are passed along with the next hosted prompt for continuity.

`bash voice/run.sh --live --offline` skips OpenCode and live synthesis entirely. Misses emit an error instead of playing a guess. For a recording use `--offline --input ... --output ...` instead of `--live`.

Run preparation between sessions to avoid GPU contention. `bash voice/run.sh --prepare --anticipate` also requests one batch of follow-up questions and draft answers through OpenCode Go, once per pack revision. Review `study/<revision>/drafts.json` under `FRIDAY_HOME` against the paper before adding anything to `attention.json`. Drafts are never loaded into the index. WAVs under `study/audio/<paper hash>/` are reused across wording changes. A new paper, answer text or voice revision selects new clips.

Setup on another machine: install `onnxruntime==1.32.0` and `tokenizers==0.23.3` in the speech environment. Save the v7 PDF as `attention-v7.pdf` in `FRIDAY_HOME` (SHA-256 in the pack). From [MiniLM revision 1110a24](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2/tree/1110a243fdf4706b3f48f1d95db1a4f5529b4d41), save `tokenizer.json` and `onnx/model_quint8_avx2.onnx` as `minilm/tokenizer.json` and `minilm/model.onnx` there. Embeddings run locally on CPU and the small index is rebuilt at startup.
