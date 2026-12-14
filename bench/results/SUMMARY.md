# Benchmark summary

2026-12-14 23:12 on Apple M1, 8 GB RAM, Darwin 27.2.1

**Unit tests:** 53 passed in 18.78s

## Phase 1: VAD (labelled tracks)

```
VAD params: on=0.5 off=0.35 confirm=0.8 min_speech=96 ms pause=64 ms end=1200 ms
condition   recall  false  f.res  distr  onset err   end err  endpoint splits  frameP  frameR spec/utt
------------------------------------------------------------------------------------------------------
clean        1.000      0      0   0/5        12.7      57.8     121.8      0   0.962   0.844     1.38
white20      1.000      0      0   0/5         6.1      36.8     100.8      1   0.972   0.820     1.56
pink10       1.000      0      0   0/5         5.8      52.4     116.4      0   0.967   0.808     1.69
afterpause   1.000      0      0   0/16        9.9      63.5     127.5      1   0.959   0.822     1.44
```

## Phase 2: frame selection (82 s scripted clip, reference)

```
410 frames (82 s at 5 fps), 10 scene states, analysis 2.42 ms/frame

method                sent  saved  recall  gesture  decoys  blurred  lat.med  lat.max  img tokens
-------------------------------------------------------------------------------------------------
saccade                 11  97.3%    1.00      yes       0        0      0.4      0.4      22,528
uniform@11              11  97.3%    0.70      yes       3        0      1.0      3.2      22,528
1 fps                   82  80.0%    1.00      yes      51       16      0.4      0.8     167,936
every frame (5 fps)    410   0.0%    1.00      yes     312       63      0.0      0.0     839,680

```

## Phase 3: Whisper encoder window

```
  window  full  WER   1.8%  empty  0  median   151 ms  p90   163 ms
  window    15 s  WER   1.8%  empty  0  median    86 ms  p90   116 ms
  window    10 s  WER   1.8%  empty  0  median    70 ms  p90    89 ms
  window     8 s  WER   1.8%  empty  0  median    64 ms  p90    83 ms
  window     6 s  WER   2.8%  empty  1  median    56 ms  p90    80 ms
  window     4 s  WER  22.2%  empty 13  median    60 ms  p90   634 ms
  window short  WER  33.0%  empty 24  median    73 ms  p90   661 ms
  chosen: 8 (smallest window with the full window's accuracy)
```

## Phase 3: TTFAB (client-measured from the true end of speech)

```
================ TTFAB (client-measured, from the true end of speech) ================
all         n= 26  p50   1168  p90   2402  p95   3272  mean   1385  min   385  max   3628  <500ms   3/26  accuracy 24/26
            median stages: {'vad_endpoint': 71.0, 'asr': 61.9, 'llm_ttft': 817.1, 'first_phrase': 29.4, 'tts_first': 78.8, 'wait_commit_or_send': 0.7}
text path   n= 26  p50   1168  p90   2402  p95   3272  mean   1385  min   385  max   3628  <500ms   3/26  accuracy 24/26
            median stages: {'vad_endpoint': 71.0, 'asr': 61.9, 'llm_ttft': 817.1, 'first_phrase': 29.4, 'tts_first': 78.8, 'wait_commit_or_send': 0.7}
answered by: {'groq:qwen/qwen3.8-27b': 3, 'groq:openai/gpt-oss-20b': 2, 'gemini (groq unavailable)': 21}
  note: Gemini answers mean Groq was rate limited (see scripts/groq_check.py); those runs
        measure the fallback, not the main path.
slow first tokens (>300 ms): 23  hedged 1  hedge won 1
   llm_ttft   355  hedged=openai/gpt-oss-20b   won=True  lane=hedge  headers   103.4 ms  groq queue   47.9 ms  loop lag    0.5 ms
   llm_ttft   514  hedged=None                 won=False lane=turn   headers   512.6 ms  groq queue  371.7 ms  loop lag    1.2 ms
   llm_ttft  3400  hedged=None                 won=False lane=None   headers    None ms  groq queue   None ms  loop lag    1.5 ms
```

## Phase 4: echo gate (offline)

```
1) the agent's own voice only (false barge-ins out of trials)
   gate off  echo -30 dB: false barge-ins 6/6
   gate off  echo -20 dB: false barge-ins 6/6
   gate off  echo -14 dB: false barge-ins 6/6
   gate on   echo -30 dB: false barge-ins 0/6
   gate on   echo -20 dB: false barge-ins 1/6
   gate on   echo -14 dB: false barge-ins 1/6
2) the user interrupts over the echo: confirmation time after the first voiced sample
   gate off  no echo     : median 85 ms, max 200 ms
   gate off  echo -30 dB : never confirmed  (4 stopped by the echo before the user spoke)
   gate off  echo -20 dB : never confirmed  (4 stopped by the echo before the user spoke)
   gate off  echo -14 dB : never confirmed  (4 stopped by the echo before the user spoke)
   gate on   no echo     : median 85 ms, max 200 ms
   gate on   echo -30 dB : median 65 ms, max 100 ms
   gate on   echo -20 dB : median 85 ms, max 100 ms
   gate on   echo -14 dB : median 95 ms, max 140 ms
```

## Phase 4: barge-in (client-measured from the first voiced sample)

```
================ barge-in (client-measured from the first voiced sample) ================
stage 1  duck received  n=21  p50    24  p90   104  max   148  mean    43 ms
stage 2  stop received  n=21  p50    66  p90   164  max   426  mean    96 ms
         stop under 150 ms: 18/21   audio after stop: 0 chunks
backchannel resumed: 5/5   resume gap n=5  p50  1035  p90  1114  max  1114  mean  1004 ms
echo at -30 dB: false stops 1/4   withdrawn ducks 1
echo at -20 dB: false stops 0/3   withdrawn ducks 1
skipped runs: 2
```
