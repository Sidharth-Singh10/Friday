# Streaming STT comparison

Some runs overlapped and competed for CPU time. Latencies are preliminary. Only completed runs are included.

CPU speech recognition. Lower word error rate (WER) is better. First partial and flush are medians on the human clips. Flush excludes endpoint detection. See [method](README.md).

| Engine | Human WER | Synthetic WER | First partial | Flush | Human replay speed |
|---|---:|---:|---:|---:|---:|
| Moonshine Small | 3.46% (30/867) | 14.29% (12/84) | 1218 ms (36/36) | 161 ms | 2.37× |
| Moonshine Medium | 3.34% (29/867) | 14.29% (12/84) | 1335 ms (36/36) | 487 ms | 1.17× |
| Nemotron 160 ms | 2.42% (21/867) | 2.38% (2/84) | 1115 ms (36/36) | 350 ms | 1.16× |

## Simultaneous CUDA Phonon 31M synthesis

Eight synthetic clips replayed as fast as possible with continuous speech generation. GPU delta is a device-wide snapshot relative to before TTS loaded, not peak allocation. First PCM can be silent.

| Engine | Alone | With TTS | TTS first PCM | GPU delta |
|---|---:|---:|---:|---:|
| Moonshine Small | 2.99× | 1.76× | 5.5 ms | 448 MiB |
| Moonshine Medium | 2.24× | 1.38× | 5.3 ms | 448 MiB |
| Nemotron 160 ms | 1.07× | 0.65× | 9.3 ms | 448 MiB |

## Technical prompt transcripts

Raw WER counts numeric formatting as edits. For example, `3.2` and `three point two` mean the same thing. Check the decimal correction against [the source recording](results/phonon-cpu-4.wav) before attributing a missing zero to the recognizer. The intended values are 0.001 and 0.01.

### Moonshine Small

- Yes, that's correct.
- Why divide the dot product by the square root of the key dimension?
- The transformer uses attention instead of recurrence.
- The learning rate is 0.01, not 0.01.
- In section 3.2, the authors compare two different ways of computing attention.
- If the scores are too large, the Softmax function can produce very small gradients.
- Would you like me to explain that with an example?
- The first matrix contains queries. The second contains keys.

### Moonshine Medium

- Yes, that's correct.
- Why divide the dot product by the square root of the key dimension?
- The transformer uses attention instead of recurrence.
- The learning rate is 0.01, not 0.01.
- In section 3.2, the authors compare two different ways of computing attention.
- If the scores are too large, the Softmax function can produce very small gradients.
- Would you like me to explain that with an example?
- The first matrix contains queries. The second contains keys.

### Nemotron 160 ms

- Yes, that's correct
- Y divide the dot product by the square root of the key dimension
- The transformer uses attention instead of recurrence
- The learning rate is zero point zero one, not zero point zero one
- In section three point two, the authors compare two different ways of computing attention
- If the scores are too large, the softmax function can produce very small gradients
- Would you like me to explain that with an example
- The first matrix contains queries, the second contains keys
