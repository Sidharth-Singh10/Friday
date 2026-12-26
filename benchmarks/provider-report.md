# Friday · DeepSeek Flash 1214 latency

Using `opencode-go/deepseek-v4.1-flash#low` and OpenCode v2.5.1, the median time from prompt dispatch to text reaching Friday was **3,455 ms**. The median first phrase was ready at **3,540 ms**. These exclude recognition and synthesis.

Two new sessions each received three short technical questions in opposite order. Each session kept one event stream open. Friday opened the session before timing the first prompt, just as it does before opening the microphone. Session setup cost 499 and 1,005 ms, outside the turn. The local `/api/info` CLI round trip was 245 ms median.

| Interval | Median | Range |
|---|---:|---:|
| Dispatch → OpenCode execution started | 231 ms | 197–237 |
| Execution started → first model token event | 2,671 ms | 1,789–4,768 |
| First model token → text started | 24 ms | 2–609 |
| Text started → first text delta created | 103 ms | 76–103 |
| Delta created → Friday received it | 2.5 ms | 2–38 |
| Delta received → complete phrase or stream end | 52 ms | 0–551 |

The execution-to-first-token interval accounts for **85.8% of total time to first text** across the six calls. Server events do not split that interval into prompt assembly, provider routing, network delay, queueing, prefill or model computation. The first-token event can be a reasoning token. The next interval is observable delay before text, not a measurement of all reasoning. Medians of separate stages do not sum to a total median.

The first two session-opening turns had a median first text of 3,995 ms; the four follow-ups had a median of 2,916 ms. Follow-ups reported 512–768 cached input tokens but one still took 5,079 ms. The original attention-scaling question took 4,271 ms fresh and 2,124 ms as a follow-up. Session reuse helps avoid setup but this sample cannot isolate its effect on provider time.

## Stateless comparison

OpenCode's experimental stateless generation returned **complete answers** in 2,870, 3,648 and 2,874 ms versus a median 3,701 ms for session completion. One earlier attempt returned HTTP 404; it is not counted as a success. Stateless requests had a shorter prompt and no conversation history or streaming. This is a diagnostic comparison, not a matched first-token test.

## Decision

Keep streaming and session reuse. Removing CLI startup alone would save only about a quarter second. Prioritize verified local answer hits for predictable questions. For uncached questions, next measure the same prompt set on an alternative low-latency route before changing the default. Do not treat the observed difference between fresh and warm requests as a guaranteed speedup.

Raw [session events](results/provider-baseline.json) and [stateless timings](results/provider-stateless.json) contain timing and usage fields only. Reproduce using the voice environment's Python and `benchmarks/provider_latency.py baseline` or `benchmarks/provider_latency.py stateless`. Each run sends real model requests and replaces its result file.
