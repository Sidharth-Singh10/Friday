# Friday

A desktop voice assistant for Linux. Ask a question, follow along with live captions, or interrupt mid-answer to steer the conversation.

![Friday’s home screen with a floating gold entity and microphone controls](friday-home.png)

The floating entity we call **Friday** is **Ember**, created by [burn.dev](https://burn.dev).

## Architecture

```mermaid
flowchart LR
    UI["Next.js interface"] <--> Shell["Tauri desktop shell"]
    Shell <--> Engine["Python voice engine"]
    STT["Parakeet"] -->|Transcript| Engine
    Engine <-->|Text| Model["OpenCode"]
    Engine -->|Reply| TTS["Phonon"]
    style Engine fill:#ffe1a3,stroke:#b78b42,color:#211907
```

Parakeet transcribes speech and Phonon reads replies aloud. Both run locally. Only text goes to the language model through OpenCode.

## Run locally

Install the [Tauri prerequisites](https://v2.tauri.app/start/prerequisites/) and follow the [Linux voice setup](voice/README.md) for the speech models, CUDA, and OpenCode.

```sh
npm ci
npm run tauri dev
```

Press **Space** or click the microphone to start talking.
