# Phase 3: prepared speech pilot

## Expanded pack

The expanded pack covers 14 topics across §§3.2.1–3.5. [Development replay](results/study-expanded.json) matched expected playback decisions on 48 reviewed prompts, 6 conversational variants, 25 negative or out-of-scope prompts and 14 previously recorded transcripts. Median lookup was 9.33 ms. The 57 direct matches include three recorded transcripts. Both corrections stayed out of direct playback. Parakeet heard “mask” as “mast” on one recording, so that question also fell back. These are development checks, not a held-out precision estimate.

In a new network-isolated replay of “Why use multiple attention heads?”, the endpoint took 600 ms and the prepared speech buffer was ready 2 ms later. [Events](results/heads-offline.jsonl) · [Audio](results/heads-local.wav)

## Initial pilot

The initial [study pack](../voice/attention.json) covered four topics from §3.2.1 of arXiv:1706.03762v7. OpenCode generated four additional draft pairs, excluded from retrieval pending review.

`benchmarks/study_replay.py` exercised [27 development cases](results/study.json). All 15 indexed phrasings selected their intended audio and all 12 other prompts were blocked from direct playback. Median lookup including embedding and optional WAV loading was 9.51 ms. These include exact training phrases and hand-picked near misses, not an independent estimate of precision. Shadow mode remains the default.

After preparation, a new process ran with its own isolated Linux network namespace:

```sh
unshare -Urn bash voice/run.sh --offline --input "$HOME/.cache/friday-eou/tech-2.wav" --output benchmarks/results/friday-local.wav
```

The [events](results/offline.jsonl) show 619 ms from the last active frame to transcript, then 2 ms to a preloaded speech buffer. The [WAV](results/friday-local.wav) first exceeds 0.01 absolute amplitude at 30 ms. This is one replay, not physical speaker timing. The earlier [hosted run](results/friday-e2e.jsonl) took 4,255 ms after transcription and used a different endpoint policy. The current endpoint delay alone exceeds the 300 ms goal.
