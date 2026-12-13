# Benchmark summary

2026-12-13 14:26 on Apple M1, 8 GB RAM, Darwin 27.2.1

**Unit tests:** 51 passed in 16.89s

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
  window  full  WER   1.8%  empty  0  median   155 ms  p90   200 ms
  window    15 s  WER   1.8%  empty  0  median    85 ms  p90   109 ms
  window    10 s  WER   1.8%  empty  0  median    71 ms  p90    91 ms
  window     8 s  WER   1.8%  empty  0  median    64 ms  p90    88 ms
  window     6 s  WER   2.8%  empty  1  median    58 ms  p90    80 ms
  window     4 s  WER  22.2%  empty 13  median    61 ms  p90   640 ms
  window short  WER  33.0%  empty 24  median    79 ms  p90   853 ms
  chosen: 8 (smallest window with the full window's accuracy)
```

## Phase 3: TTFAB (client-measured from the true end of speech)

```
================ TTFAB (client-measured, from the true end of speech) ================
all         n= 30  p50    402  p90    514  p95    647  mean    433  min   315  max    812  <500ms  25/30  accuracy 30/30
            median stages: {'vad_endpoint': 73.5, 'asr': 73.0, 'llm_ttft': 126.0, 'first_phrase': 12.4, 'tts_first': 80.3, 'wait_commit_or_send': 0.6}
text path   n= 29  p50    402  p90    511  p95    521  mean    426  min   315  max    812  <500ms  25/29  accuracy 29/29
            median stages: {'vad_endpoint': 73.5, 'asr': 72.5, 'llm_ttft': 125.9, 'first_phrase': 12.4, 'tts_first': 80.2, 'wait_commit_or_send': 0.6}
image path  n=  1  p50    647  p90    647  p95    647  mean    647  min   647  max    647  <500ms    0/1  accuracy 1/1
            median stages: {'vad_endpoint': 73.2, 'asr': 77.6, 'llm_ttft': 397.8, 'first_phrase': 12.2, 'tts_first': 84.4, 'wait_commit_or_send': 0.5}
answered by: {'groq:qwen/qwen3.8-27b': 30}
slow first tokens (>300 ms): 2  hedged 1  hedge won 1
   llm_ttft   477  hedged=qwen/qwen3.8-27b     won=True  lane=hedge  headers   238.5 ms  groq queue  170.3 ms  loop lag    2.8 ms
   llm_ttft   398  hedged=None                 won=False lane=turn   headers   248.3 ms  groq queue  190.8 ms  loop lag    1.2 ms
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
stage 1  duck received  n=22  p50    29  p90    43  max    54  mean    31 ms
stage 2  stop received  n=22  p50    65  p90   126  max   398  mean    92 ms
         stop under 150 ms: 20/22   audio after stop: 0 chunks
backchannel resumed: 6/6   resume gap n=6  p50  1315  p90  1958  max  1958  mean  1345 ms
echo at -30 dB: false stops 0/4   withdrawn ducks 0
echo at -20 dB: false stops 1/4   withdrawn ducks 1
skipped runs: 0
```
