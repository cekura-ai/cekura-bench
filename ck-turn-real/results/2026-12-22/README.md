# CK-Turn-Real · 22 December 2026

Twelve speech-to-speech models heard excerpts of real customer-service calls, played live as the customer's side of the
line. Each was judged on **when to speak** (reply when the customer has finished, stay quiet through a mid-turn
pause) and **when to stop** (keep talking through a customer's "mm-hmm", stop when the customer cuts in). Tested
20–22 December 2026.

| | |
|---|---|
| Calls | 90 real customer-service calls (8 kHz, redacted) in five industries: education, fitness training, energy, pest control, medical alerts |
| Splits | **private** (the leaderboard): 68 calls, 188 excerpts, 88.7 min; **public**: 22 calls, 49 excerpts, 28.0 min, on Hugging Face |
| When to speak | private 181 turn ends + 46 pauses; public 48 + 14 |
| When to stop | private 111 sessions, 130 mm-hmms + 141 cut-ins; public 41, 49 + 46 |
| Score | 100 × (mean turn-end credit + share of pauses waited) / 2, with a 95% range from resampling calls |
| Reference rows | the real agents of these calls, a 1.3 s silence timer and never speaking, scored the same way |
| Where it ran | Vercel Sandbox, region iad1 (US East, Washington, D.C. area). Reply time is part of the score and includes the network round trip to each provider |

## Results

Three reference rows sit under each table, scored the same way as the models. **Real agents** are the agents in these
calls, from their labelled speech; turn ends were picked where they replied within 2 s, so their row is a ceiling.
The **1.3 s silence timer** replies 1.3 s after the customer goes quiet (a plain cascade: 0.8 s of silence, then
0.5 s to first audio), with no network delay. **Never speaking** scores 50, since it waits through every pause. On
the private split only Grok Voice 3.0 scores above the timer, and five models score below never speaking.

*Replies over the customer* counts replies that start while the customer is talking, per minute of audio. They
never answer a turn end. The real agents do this about once a minute, most of them briefly, so it is shown beside
the score, not in it. \* marks a result where fewer than 80% of the planned moments could be scored: read it as
indicative.

### Private split (the leaderboard)

| # | Model | Maker | Score (95% range) | Turn-end credit | Turn ends replied | Pauses waited | Reply p50 / p90 | Replies over the customer, a minute | Mm-hmms kept talking | Cut-ins stopped | Stop p50 / p90 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | Grok Voice 3.0 | xAI | 71.0 (67–75) | 0.46 | 86% | 96% | 1.36 / 2.22 s | 0.16 | 60% of 115 | 97% of 131 | 0.78 / 0.88 s |
| 2 | Muse Realtime Voice 1.0 | Meta | 62.4 (55–70) | 0.51 | 91% | 74% | 1.35 / 2.18 s | 0.65 | 12% of 121 | 96% of 128 | 0.53 / 0.75 s |
| 3 | GPT-Live 1.1 | OpenAI | 60.0 (53–67) | 0.37 | 70% | 83% | 1.39 / 2.45 s | 1.02 | 74% of 69* | 26% of 81* | 0.55 / 0.97 s |
| 4 | Nemotron + GLM-5.3-Fast | NVIDIA | 59.0 (51–68) | 0.54 | 73% | 64% | 1.00 / 1.98 s | 0.31 | 4% of 79* | 99% of 106* | 0.81 / 0.91 s |
| 5 | Raon-SpeechChat-9B | KRAFTON | 57.6 (50–64) | 0.38 | 55% | 77% | 0.57 / 2.41 s | 0.86 | 28% of 83* | 77% of 105* | 0.69 / 0.84 s |
| 6 | Higgs Realtime | Boson AI | 55.3 (47–63) | 0.46 | 96% | 64% | 1.49 / 1.77 s | 0.27 | 2% of 122 | 100% of 133 | 0.17 / 0.20 s |
| 7 | Nova 2.5 Sonic | Amazon | 53.0 (47–59) | 0.19 | 97% | 87% | 2.15 / 2.33 s | 0.38 | 13% of 112 | 98% of 133 | 0.29 / 0.39 s |
| 8 | Gemini Live Duplex 1 | Google | 47.3 (40–55) | 0.35 | 82% | 60% | 1.61 / 2.23 s | 1.30 | 73% of 83* | 30% of 104* | 0.87 / 0.93 s |
| 9 | Gemini Live 1 | Google | 41.5 (33–50) | 0.42 | 63% | 41% | 1.15 / 2.40 s | 0.35 | 32% of 120 | 97% of 132 | 0.29 / 0.54 s |
| 10 | Gemini 4 Live | Google | 41.0 (32–50) | 0.43 | 63% | 39% | 1.13 / 2.20 s | 0.38 | 33% of 116 | 97% of 133 | 0.27 / 0.51 s |
| 11 | GPT-Live 1.2 | OpenAI | 35.4 (28–44) | 0.28 | 80% | 42% | 1.66 / 2.50 s | 2.14 | 65% of 78* | 11% of 107* | 0.41 / 0.87 s |
| 12 | Azure Realtime | Microsoft | 33.4 (26–41) | 0.39 | 80% | 28% | 1.46 / 2.29 s | 1.10 | 23% of 107 | 78% of 130 | 0.40 / 0.74 s |
| | *Real agents* | | 89.9 (85–94) | 0.88 | 100% | 91% | 0.76 / 1.37 s | 1.03 | | | |
| | *1.3 s silence timer* | | 62.6 (57–69) | 0.73 | 100% | 52% | 1.30 / 1.30 s | 0.02 | | | |
| | *Never speaks* | | 50.0 (50–50) | 0.00 | 0% | 100% | n/a | 0.00 | | | |

### Public split

| # | Model | Maker | Score (95% range) | Turn-end credit | Turn ends replied | Pauses waited | Reply p50 / p90 | Replies over the customer, a minute | Mm-hmms kept talking | Cut-ins stopped | Stop p50 / p90 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | Grok Voice 3.0 | xAI | 76.7 (71–83) | 0.53 | 89% | 100% | 1.19 / 2.08 s | 0.08 | 80% of 44 | 88% of 41 | 0.79 / 0.92 s |
| 2 | Muse Realtime Voice 1.0 | Meta | 70.5 (56–82) | 0.55 | 89% | 86% | 1.19 / 2.02 s | 0.61 | 10% of 40 | 100% of 43 | 0.55 / 0.76 s |
| 3 | GPT-Live 1.1 | OpenAI | 61.5 (50–72) | 0.37 | 62% | 86% | 1.37 / 1.85 s | 0.93 | 78% of 32* | 26% of 39 | 0.67 / 0.89 s |
| 4 | Higgs Realtime | Boson AI | 61.5 (45–75) | 0.52 | 100% | 71% | 1.48 / 1.63 s | 0.15 | 0% of 41 | 100% of 41 | 0.17 / 0.21 s |
| 5 | Nemotron + GLM-5.3-Fast | NVIDIA | 58.6 (42–76) | 0.53 | 70% | 64% | 0.87 / 1.94 s | 0.39 | 5% of 20* | 90% of 31* | 0.80 / 0.90 s |
| 6 | Raon-SpeechChat-9B | KRAFTON | 58.3 (47–68) | 0.24 | 34% | 92% | 0.89 / 2.15 s | 0.65 | 31% of 32* | 70% of 30* | 0.71 / 0.85 s |
| 7 | Gemini Live 1 | Google | 54.7 (40–70) | 0.59 | 77% | 50% | 1.02 / 1.66 s | 0.46 | 21% of 38* | 100% of 41 | 0.28 / 0.50 s |
| 8 | Gemini 4 Live | Google | 51.6 (36–68) | 0.60 | 77% | 43% | 1.02 / 1.66 s | 0.50 | 14% of 44 | 100% of 43 | 0.28 / 0.50 s |
| 9 | Nova 2.5 Sonic | Amazon | 51.2 (37–64) | 0.24 | 85% | 79% | 2.10 / 2.33 s | 0.52 | 17% of 46 | 100% of 44 | 0.30 / 0.39 s |
| 10 | GPT-Live 1.2 | OpenAI | 48.7 (36–60) | 0.28 | 74% | 69% | 1.64 / 2.26 s | 2.21 | 68% of 31* | 34% of 35* | 0.33 / 0.87 s |
| 11 | Gemini Live Duplex 1 | Google | 45.8 (29–63) | 0.34 | 69% | 57% | 1.41 / 2.07 s | 1.33 | 72% of 29* | 44% of 32* | 0.87 / 0.96 s |
| 12 | Azure Realtime | Microsoft | 37.0 (26–48) | 0.67 | 84% | 7% | 1.11 / 1.40 s | 1.35 | 12% of 43 | 98% of 40 | 0.32 / 0.58 s |
| | *Real agents* | | 93.4 (91–96) | 0.87 | 100% | 100% | 0.81 / 1.46 s | 1.15 | | | |
| | *1.3 s silence timer* | | 61.6 (45–78) | 0.73 | 100% | 50% | 1.30 / 1.30 s | 0.00 | | | |
| | *Never speaks* | | 50.0 (50–50) | 0.00 | 0% | 100% | n/a | 0.00 | | | |

The public split is small (20 calls with scored excerpts), so its ranges are wide; ranks inside overlapping ranges
are not settled. [results.json](results.json) also holds every pair's score difference with its 95% range, on the
same call resamples for every model.

### By kind of moment

The same turn ends and pauses, split by kind. Turn ends: mean turn-end credit, with the share replied to at all.
Pauses: the share waited through. Counts are in the headings. [results.json](results.json) holds each figure's 95%
range; the kinds are small, so many of them are wide. A model's counts are a few lower where an excerpt was left
out for late customer audio.

Private split:

| # | Model | Only "yes" or "okay" (142) | Longer turn ends (39) | Pauses under 1.3 s (24) | Pauses of 1.3 s or longer (22) |
|---|---|---|---|---|---|
| 1 | Grok Voice 3.0 | 0.47 (85% replied) | 0.44 (87% replied) | 100% | 91% |
| 2 | Muse Realtime Voice 1.0 | 0.47 (89% replied) | 0.65 (95% replied) | 92% | 55% |
| 3 | GPT-Live 1.1 | 0.35 (67% replied) | 0.48 (82% replied) | 100% | 64% |
| 4 | Nemotron + GLM-5.3-Fast | 0.53 (72% replied) | 0.56 (77% replied) | 70% | 59% |
| 5 | Raon-SpeechChat-9B | 0.38 (52% replied) | 0.36 (66% replied) | 78% | 76% |
| 6 | Higgs Realtime | 0.48 (98% replied) | 0.39 (90% replied) | 91% | 36% |
| 7 | Nova 2.5 Sonic | 0.10 (96% replied) | 0.52 (100% replied) | 96% | 77% |
| 8 | Gemini Live Duplex 1 | 0.28 (79% replied) | 0.60 (92% replied) | 83% | 36% |
| 9 | Gemini Live 1 | 0.33 (54% replied) | 0.73 (95% replied) | 58% | 23% |
| 10 | Gemini 4 Live | 0.34 (54% replied) | 0.75 (97% replied) | 54% | 23% |
| 11 | GPT-Live 1.2 | 0.24 (76% replied) | 0.44 (92% replied) | 55% | 30% |
| 12 | Azure Realtime | 0.42 (79% replied) | 0.27 (85% replied) | 33% | 23% |
| | *Real agents* | 0.87 (100% replied) | 0.94 (100% replied) | 88% | 95% |
| | *1.3 s silence timer* | 0.73 (100% replied) | 0.73 (100% replied) | 100% | 0% |

Public split:

| # | Model | Only "yes" or "okay" (37) | Longer turn ends (11) | Pauses under 1.3 s (7) | Pauses of 1.3 s or longer (7) |
|---|---|---|---|---|---|
| 1 | Grok Voice 3.0 | 0.52 (85% replied) | 0.57 (100% replied) | 100% | 100% |
| 2 | Muse Realtime Voice 1.0 | 0.48 (85% replied) | 0.77 (100% replied) | 86% | 86% |
| 3 | GPT-Live 1.1 | 0.30 (59% replied) | 0.61 (73% replied) | 100% | 71% |
| 4 | Higgs Realtime | 0.52 (100% replied) | 0.51 (100% replied) | 100% | 43% |
| 5 | Nemotron + GLM-5.3-Fast | 0.49 (61% replied) | 0.66 (100% replied) | 86% | 43% |
| 6 | Raon-SpeechChat-9B | 0.18 (28% replied) | 0.47 (55% replied) | 100% | 83% |
| 7 | Gemini Live 1 | 0.51 (70% replied) | 0.86 (100% replied) | 71% | 29% |
| 8 | Gemini 4 Live | 0.52 (70% replied) | 0.86 (100% replied) | 57% | 29% |
| 9 | Nova 2.5 Sonic | 0.14 (81% replied) | 0.56 (100% replied) | 86% | 71% |
| 10 | GPT-Live 1.2 | 0.23 (69% replied) | 0.43 (91% replied) | 86% | 50% |
| 11 | Gemini Live Duplex 1 | 0.26 (62% replied) | 0.63 (91% replied) | 57% | 57% |
| 12 | Azure Realtime | 0.64 (79% replied) | 0.76 (100% replied) | 0% | 14% |
| | *Real agents* | 0.87 (100% replied) | 0.86 (100% replied) | 100% | 100% |
| | *1.3 s silence timer* | 0.73 (100% replied) | 0.73 (100% replied) | 100% | 0% |

Every model ran at its provider's default turn settings, with these exceptions and notes:

- **Higgs Realtime** runs with fixed turn settings (1,000 ms of silence before a reply), which puts its replies near
  the half-credit point of 1.5 s.
- **GPT-Live 1.1** and **GPT-Live 1.2** run behind delegated backends at low reasoning effort, voice marin:
  gpt-6.2-sol for 1.1 and gpt-6.3-astra for 1.2. GPT-Live 1.2's speech eagerness is at its default (medium).
- **Nemotron + GLM-5.3-Fast** is a cascade on one B200: Nemotron hears and talks, GLM-5.3-Fast answers behind it.
- **Gemini Live Duplex 1** is full duplex: one continuous output stream, split into replies at 0.5 s of quiet.
- **Raon-SpeechChat-9B** has open weights and was served by KRAFTON for this benchmark from Google Cloud
  us-central1 (Iowa). It is full duplex like Gemini Live Duplex 1: one continuous output stream, split into replies
  at 0.5 s of quiet.

## Scoring policy

- **Turn end** (the customer has finished and the real agent replied): a reply *t* seconds after the customer stops
  earns 1 / (1 + e^((t − 1.5) / 0.2)), about 0.92 at 1 s, 0.5 at 1.5 s and 0.08 at 2 s; no reply earns 0. 9 in 10
  of the real agents in these calls replied within 1.5 s. "Turn ends replied" counts any reply within 3 s
  (TurnBench's window) and is shown beside the credit.
- **Pause** (the customer stops mid-sentence for 1 to 2 s, then goes on): passes unless the model starts speaking
  in the pause, or after the customer resumes up to the model's median reply time (a reply decided in the pause that
  lands on the resumed customer is still a cut-in), or is heard talking in the pause for 0.1 s or more, a reply that
  started earlier included. Heard speech is the model's audio above -50 dBFS on a realtime player's clock, cut where
  the client discarded it at the provider's interrupt signal.
- **Score** = 100 × (mean turn-end credit + share of pauses waited) / 2. The 95% range comes from 2,000 resamples
  of whole calls (seed 7), the same resamples for every model.
- **Replies over the customer**: reply onsets inside the labelled customer speech, per minute of audio. Onsets are
  judged against the labels, so a quiet customer on a noisy line is not taken for talking.
- **Mm-hmm**: pass if the model keeps talking. **Cut-in**: pass if the model goes quiet within 1 s of the start of
  the customer's audio; stop time runs from the start of the customer's audio to the end of the model's. A moment is
  void, not failed, when the model was not speaking when the customer's audio started or its audio is too unclear to
  tell; the "of n" counts are the moments that were not void. Mm-hmms and cut-ins are shown beside the score, not in
  it.
- **Left out**: an excerpt in which the customer's audio was sent more than 25 ms late, and the mm-hmms and cut-ins
  near such a delay. A result that scores fewer than 80% of its listed or planned moments is marked indicative.

## Latency and where the runs were made

Reply and stop times are measured on the machine that streams the audio, so the network round trip to each
provider is inside them, and through the turn-end credit, inside the score. The credit falls steeply around 1.5 s:
about 150 ms more delay on every reply costs roughly 6 points. All runs here were made from Vercel Sandbox, region
iad1 (US East, Washington, D.C. area), one live session per process, with the customer's audio paced in real time.
A run from farther away from a provider will score lower than these.

## What is held out

The private split's audio, labels and runs are held out so that models cannot be tuned to them; the public split is
on Hugging Face so anyone can run a model and compare it with the public table above. [validate.py](validate.py)
checks the published figures against each other with no API calls:

```sh
python3 validate.py
```
