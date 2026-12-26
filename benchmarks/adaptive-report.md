# Adaptive turn replay

Friday's live recognition loop replayed 14 clips with Parakeet on CUDA. These are audio-clock offsets relative to estimated speech end, not wall-clock or response times. Negative values mean a premature send. The provider was disabled. The two correction clips were used to tune the thresholds, not held out.

Matched single-turn clips: 13/14.

- Native: 520 ms median on matched clips; 1 split turns; 0 missing turns.
- Adaptive: 590 ms median on matched clips; 0 split turns; 0 missing turns.

| Clip | Native (ms) | Adaptive (ms) | Adaptive transcript |
|---|---:|---:|---|
| 6930-75918-0000 | 270 | 430 | comcord returned to its place amidst the tents |
| 6930-76324-0000 | 520 | 300 | goliath makes another discovery |
| 6930-76324-0001 | 490 | 490 | they were certainly no near the solution of their problem |
| tech-1 | 880 | 300 | yes that's correct |
| tech-2 | 710 | 610 | why divide the dot product by the square root of the key dimension |
| tech-3 | 1730 | 690 | the transformer uses attention instead of recurrence |
| tech-4 | 750 | 690 | the learning rate is zero point zero one not zero point zero zero |
| tech-7 | 710 | 590 | would you like me to explain that with an example |
| ask-correction-150 | 760 | 580 | why use multiple attention heads actually explain the mask instead |
| ask-correction-450 | -2260, 300 | 740 | why use multiple attention heads actually explain the mask instead |
| ask-heads | 230 | 590 | why use multiple attention heads |
| ask-mask | 160 | 600 | why do we mast future tokens |
| ask-negative | 180 | 600 | why should we not mask future tokens |
| ask-scale | 320 | 600 | why divide the dot product by the square root of the key dimension |

Run `adaptive.py --native`, `adaptive.py`, then `adaptive_summary.py` with the same audio and model setup as the EOU tests.
