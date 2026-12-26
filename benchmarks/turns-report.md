# Prepared answer timing

Simulated first non-quiet sample relative to estimated end of speech. Negative means the assistant interrupted. Local prefix matching preloads the WAV; release requires an exact normalized question, 80 ms stable text and the indicated quiet period. Speech resuming after an endpoint cancels any unplayed answer. No speaker device latency included.

| Prompt | Preload vs end | 180 ms | 300 ms | 600 ms | Native first endpoint |
|---|---:|---|---|---|---:|
| ask-correction-150 | -3020 | heads -1967 ms | abstain | abstain | [808.0] |
| ask-correction-450 | -3320 | heads -2267 ms | heads -2147 ms | abstain | [-2212.0] |
| ask-heads | -830 | heads 223 ms | heads 343 ms | heads 643 ms | [304.3] |
| ask-mask | -1180 | abstain | abstain | abstain | [234.9] |
| ask-negative | — | abstain | abstain | abstain | [237.6] |
| ask-scale | -2300 | scale 216 ms | scale 336 ms | scale 636 ms | [371.4] |

These are synthetic, known prompts. This test does not validate paraphrase matching, microphone noise, or real playback. Preloading is speculative; a late correction can invalidate even a complete question.
