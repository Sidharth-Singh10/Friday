# Friday

**A Linux voice assistant that uses the time between conversations to prepare for the next question.**

Tell Friday, *“I'm planning to study quantum computing tomorrow.”* When the conversation goes quiet, Friday looks up sources, drafts answers to likely questions, and checks them against the evidence. You can start with a subject. You don't need to bring a document.

The next time you ask a question, Friday may already have a useful passage, a reviewed answer, or even the audio ready to play. If you change your mind halfway through the question, Friday waits for the correction.

**Prepare early. Speak only after the question is clear.**

[Get started](#get-started) · [Desktop companion](#floating-desktop-companion) · [Always On](#always-on--wayland) · [Architecture](#architecture) · [Measurements](#what-weve-measured) · [Voice setup](voice/README.md)

## Why build this?

In a voice conversation, you hear the cost of every step. The assistant waits for you to finish, decides what you meant, generates an answer, and turns the first sentence into speech. Even a good answer can feel late.

Friday explores a different question: **how much of that work could have happened before you stopped talking?**

- **Before a conversation**, Friday can research a topic and save passages, answers, and speech locally.
- **While you speak**, partial transcripts start a search across the library. If the final wording changes, Friday checks the new question.
- **While Friday answers**, it ranks likely follow-ups and loads a few eligible clips into memory. A prediction can load audio, but it cannot start playback.

You can interrupt Friday mid-answer, switch to the keyboard, or open **Query activity** to see what it reused and where the time went.

For a detailed trace, open **Logs** next to Query activity. Combine **Level** and **Type** to narrow the feed, then expand an entry for its full payload. For example, choose `DEBUG` and `candidate` to inspect cache matches. The panel collects voice events, worker output, desktop requests and interface diagnostics throughout the current app session, including transcripts and reply text. Logs stay in memory until you clear them, clear conversation history, or close the app.

## Get started

Friday is a development build for **Linux with an NVIDIA GPU**. You'll need Node.js and npm, Rust, the [Tauri Linux prerequisites](https://v2.tauri.app/start/prerequisites/), and the [voice environment](voice/README.md). The voice guide covers Python, CUDA, local model files, PipeWire, and signing in to OpenCode.

From the repository root:

```sh
npm ci
npm run tauri dev
```

Press **Space** or click the microphone to start a voice session. Try this sequence:

1. Say **“Hello.”** Friday can answer locally. Open the waveform icon to see whether it reused text or audio.
2. Say **“Prepare a lesson on quantum computing.”** Leave voice mode running while Friday works. Ask **“What are you preparing?”** to check progress.
3. Open **Study library** to inspect the questions and references. Ask **“What is quantum computing?”** and expand the turn in **Query activity** to see which source, if any, Friday used.

To build and launch the optimized desktop executable:

```sh
npm run tauri build
./src-tauri/target/release/friday
```

The executable uses the Python worker from this checkout and the speech models installed on your machine. Keep both in place. For a terminal-only session, use `npm run voice`.

### Using Friday alongside other apps

The two desktop settings work independently. **Desktop companion** gives you a floating control without turning on the microphone. **Always On** keeps the microphone listening for a wake phrase, even with the main window closed.

1. On Hyprland, enable **Settings → Desktop companion**. Drag the golden face from the bottom-right corner to wherever you want it.
2. For hands-free use, run `bash voice/setup-wake.sh` once, then check both phrases in **Settings → Speech tests → Wake words**. Stop the test and enable **Always On**.
3. Say **“Hey Friday, what is attention?”** for a direct answer, or say **“Hi Friday”**, wait for **“Yes, boss!”**, then ask. You can also click the companion to skip the wake phrase.

Use **Stop microphone** in the tray to keep the companion visible without listening. **Quit Friday** closes both windows and releases the voice models.

## Architecture

### 1. The desktop and the speech engine

The desktop starts preparing the speech models at launch and keeps them in GPU memory between voice sessions. The microphone stays off until you start voice mode or opt into Always On. Stopping closes the microphone and ends the conversation; quitting Friday releases the models. Keyboard questions and library actions use short-lived requests.

Filter **Logs → Type → `startup`** to see model loading, audio setup and click-to-first-frame timings. Some stages overlap. To benchmark three warm starts and stops with the default microphone, run `python benchmarks/startup.py` with Friday closed.

```mermaid
flowchart TB
    subgraph Desktop["Linux desktop"]
        UI["Next.js interface<br/>Voice controls, keyboard, study library"]
        Host["Tauri 2 · Rust<br/>Commands and child processes"]
        View["Captions, animated figure<br/>and query activity"]
        Companion["Transparent companion<br/>Pinned across Hyprland workspaces"]
        UI -->|Phase and spoken words| Companion
        Companion -->|Talk or interrupt| UI
        Companion -->|Move or reopen main window| Host
        UI -->|Commands| Host
        Host -->|Voice events and request results| View
    end

    subgraph Local["Local Python runtime"]
        Voice["Persistent voice worker<br/>engine.py"]
        Tasks["One request per process<br/>desktop.py"]
        Search["Shared retrieval logic<br/>library.py and study.py"]
        Audio["Local CUDA speech models<br/>Parakeet and Phonon"]
        Disk[("Study packs, source revisions,<br/>vectors and WAV clips")]
        Provider["OpenCode adapter<br/>provider.py"]
        Voice <--> Audio
        Voice --> Search
        Tasks --> Search
        Search <--> Disk
        Voice -->|Generation when needed| Provider
        Tasks -->|Generation when needed| Provider
    end

    Host -->|Start, interrupt, stop| Voice
    Voice -->|JSON events on stdout| Host
    Host <-->|JSON request and result| Tasks
    Provider <-->|Prompts and streamed text| Model["Hosted language model<br/>via OpenCode"]
```

The [Rust host](src-tauri/src/main.rs) owns the voice process. The [interface](app/page.js) subscribes to its events. The [activity panel](app/activity.js) records the route the engine actually took, so finding a similar passage doesn't count as a cache hit.

#### Floating desktop companion

Enable **Settings → Desktop companion**. On Hyprland with Lua rules, Friday floats above other windows across workspaces. A runtime rule handles placement and removes the compositor border, shadow and blur. No edits to your Hyprland configuration are required.

- Drag the golden face to move it. Friday saves its position when you hide the companion or quit from the tray.
- Click to start or stop a normal voice session. In Always On standby, a click opens one question without a wake phrase. Click during an Always On reply to interrupt it.
- Double-click to bring back the full app. Right-click to hide the companion. Closing the main window while the companion is visible keeps Friday running; use **Quit Friday** in the tray to exit.

The companion is a transparent Tauri webview. It uses a smaller version of the same particle renderer and receives the current phase and spoken caption from the main window. Both windows share one voice worker and one microphone session. Compositor-specific placement lives in [companion.rs](src-tauri/src/companion.rs).

#### Always On · Wayland

After setting up the voice environment, run `bash voice/setup-wake.sh` once. Use **Settings → Speech tests → Wake words** to check detection without sending a question. Enable **Settings → Always On** to listen in the background. Friday remembers this choice at launch. **Wake phrases & startup** lets you choose either or both phrases, sensitivity, acknowledgement, timeout and optional login startup.

```mermaid
flowchart TD
    Session["Linux logind · active and unlocked"] --> Mic["PipeWire · 16 kHz mono"]
    Mic --> Ring["Last 1.6 s in RAM"]
    Mic --> KWS["CPU · sherpa-onnx Zipformer 3.3M"]
    KWS -->|Enabled phrase candidate| Verify["Local Parakeet confirmation"]
    Ring -->|Replay on candidate only| Verify
    Verify -->|Rejected| KWS
    Verify -->|Confirmed| Turn{"Speech after Hi Friday or Hey Friday?"}
    Turn -->|Yes| Query["Continue decoding without wake prefix"]
    Turn -->|260 ms quiet, no words| Ack["Optional cached Phonon: Yes, boss!"]
    Ack -->|Speech interrupts playback| Query
    Ack -->|No speech for 8 s by default| KWS
    Query --> End["Existing turn detector"]
    End -->|Final question| Route["Prepared answer or OpenCode"]
    End -->|Rearm for next wake phrase| KWS
```

Each wake phrase or companion tap opens one question. The detector stays armed during answers, so you can interrupt with another wake phrase. Standby does not continuously transcribe conversations. Candidate audio is checked locally; rejected text is neither logged nor sent to OpenCode. Logs show `wake_candidate`, `wake_detected` (including verification time), `wake_rejected` and `wake_timeout`.

Closing the window while Always On is active hides it in the tray. Use **Show Friday**, **Stop microphone**, or **Quit Friday** there. The Linux [session supervisor](voice/wake_platform.py) checks logind about once a second, closes capture on lock or inactive/unknown status, and retries disconnected audio. Lock detection depends on the locker updating `LockedHint`. The [wake detector](voice/wake.py) consumes audio frames independently of the Linux [audio adapter](voice/audio.py), so another platform can supply its own capture and session policy.

### 2. From microphone to first sound

Friday listens for pauses, changes in the transcript, and signs that a sentence is unfinished. A pause after *“because…”* gets more time than a pause after *“thanks.”* The recognizer's end-of-utterance signal is one input to that decision.

```mermaid
flowchart TD
    Mic["Microphone · 16 kHz mono<br/>PipeWire echo cancellation"] --> Frames["20 ms frames<br/>Speech energy and interruption detection"]
    Frames --> ASR["Parakeet Realtime EOU 120M<br/>160 ms streaming blocks"]
    ASR -->|Partial transcript| Early["Search early and preload candidate audio"]
    ASR --> Gate{"Turn complete?<br/>Silence, stability, wording, end token"}
    Gate -->|Still speaking| ASR
    Gate -->|Final transcript| Intent{"Study command?"}
    Intent -->|Yes| Planner["Local planner response"]
    Intent -->|No| Lookup["Exact social replies or MiniLM search<br/>across current study packs"]
    Early -.->|Reuse only for identical final text| Lookup
    Lookup --> Check{"Eligible for direct reuse?"}
    Check -->|Yes| Clip{"Matching audio ready?"}
    Clip -->|Yes| PCM["Rolling memory or saved WAV"]
    Clip -->|No| Text["Local answer text"]
    Check -->|No| Context{"Relevant evidence safe to use?"}
    Context -->|Yes| Adapt["Question plus source passage"]
    Context -->|No| Live["Question without study evidence"]
    Adapt --> LLM["OpenCode · streamed reply"]
    Live --> LLM
    LLM --> Split["Split text into speakable phrases"]
    Split --> TTS["Phonon 40M · local CUDA synthesis · 31M fallback"]
    Text --> TTS
    Planner --> TTS
    PCM --> Out["Paced playback · 24 kHz mono"]
    TTS --> Out
    Frames -.->|New speech cancels the active reply| Out
```

For study answers, direct reuse requires current sources, eligible evidence, reviewed wording after normalization, a semantic score of at least **0.90**, and a lead of at least **0.08** over competing intents. A related passage can still help the model answer a different question. For example, a passage about scaling attention scores may help explain softmax, but playing the scaling answer verbatim would miss the point.

| Query activity | What Friday reused | Work still needed for a voice reply |
| --- | --- | --- |
| **Cache hit** | Prepared audio from memory or disk | Playback |
| **Text cache hit** | A local answer | Speech synthesis and playback |
| **Prepared context** | Relevant source material | Model generation, synthesis, and playback |
| **No cache used** | No prepared answer or study passage | Model generation, synthesis, and playback |
| **Local command** | A built-in study action | Run the action and speak its status |

The [voice engine](voice/engine.py) can stop playback, discard queued phrases, and interrupt a model request when you speak again. [Turn detection](voice/endpoint.py) and [answer selection](voice/library.py) are separate decisions: recognizing that you finished speaking doesn't establish that Friday knows the answer.

### 3. What happens during quiet time

A **study pack** is a local collection of source passages, likely questions, cited answers, and verification results. Friday keeps the source revision alongside the answers so a changed source can invalidate earlier work.

```mermaid
flowchart TD
    Plan["Spoken study plan"] --> Queue[("Durable queue<br/>Up to five topics")]
    Repeat["Repeated short definition question<br/>in the current voice session"] -->|When eligible and queue empty| Queue
    Queue --> Idle["Single idle worker<br/>Yields to conversation between stages"]
    Idle --> Research["Plan searches with OpenCode"]
    Manual["Study library or CLI request"] --> Research
    Research --> Wiki["Wikipedia introductions"]
    Research --> Papers["OpenAlex abstracts"]
    Wiki --> Sources[("Saved passages, URLs,<br/>fetch time and source hash")]
    Papers --> Sources
    Sources --> Draft["Draft likely questions<br/>and cite specific passages"]
    Draft --> Verify["Check support, independent sources,<br/>quantities and contradictions"]
    Verify --> Pack[("Versioned study pack")]
    Pack --> Index["MiniLM question and passage vectors<br/>CPU retrieval"]
    Pack --> Review{"Eligible for direct playback?"}
    Review -->|No| Hold["Keep for inspection or review"]
    Review -->|Yes| Warm["Synthesize selected answers while idle"]
    Warm --> Clips[("Audio keyed by source,<br/>answer and voice revision")]
    Pack --> Fresh{"Active topic expired?"}
    Fresh -->|Yes, subject to cooldown| Idle
    Index --> Rank["Rank follow-ups using the current exchange<br/>and up to four recent exchanges"]
    Rank --> Buffer["Rolling audio buffer<br/>At most three clips and 8 MiB"]
    Clips --> Buffer
    Buffer --> Final["Wait for the next final transcript<br/>and repeat the normal eligibility checks"]
```

**A draft is not a playback approval.** The current automated verifier's highest score is 0.92, below the 0.99 direct-playback requirement. Newly researched answers therefore need manual review before Friday can speak them verbatim. Fresh passages can help a generated response in the meantime. These scores are decision rules, not measured probabilities.

Explore the implementation: [planner](voice/planner.py) · [research](voice/topics.py) · [verification](voice/verification.py) · [freshness](voice/freshness.py) · [prediction](voice/prediction.py) · [audio buffer](voice/prefetch.py).

## What stays on your machine?

- **Local:** microphone audio, speech recognition, speech synthesis, semantic search, study packs, and prepared clips. The default working directory is `~/.cache/friday-eou`, configurable with `FRIDAY_HOME`.
- **Hosted:** when generation is needed, Friday sends text through OpenCode. That can include your question, recent conversation, and selected passages. Research also sends topic searches to public sources. An eligible repeated definition question can trigger research during an idle voice session.
- **History:** saving desktop conversation history is optional. OpenCode maintains its own sessions; archiving a session does not delete it.

The default model is `opencode-go/deepseek-v4.1-flash#low`. You can change it independently of the speech models. Prepared audio can be replayed without a hosted generation request, but ordinary voice startup and new research require OpenCode. See the [voice guide](voice/README.md) for offline replay and study controls.

## What we've measured

These development experiments measure different parts of the system. None measures the full delay from a person finishing a sentence to hearing sound from a physical speaker.

| Experiment | Observation |
| --- | --- |
| [Hosted generation](benchmarks/provider-report.md) | Across six prompts, the median time from dispatch to the first text reaching Friday was **3,455 ms**. |
| [Network-isolated speech replay](benchmarks/study-report.md) | For “Why use multiple attention heads?”, turn detection took **600 ms**. The prepared audio buffer was ready **2 ms after transcript commitment**. |
| [Follow-up prediction](benchmarks/followups-report.md) | The intended next question appeared in the top three for **26 of 32** in-scope examples. Friday abstained on all 14 no-target examples in the development set. |

The replay makes the next challenge clear: even when the audio is ready, Friday still has to decide whether you've finished speaking. Shortening that pause without cutting off corrections is a central part of the [project plan](tasks/plan.md).

## Credits

Friday's floating gold figure is inspired by **Ember**, created by [burn.dev](https://burn.dev).
