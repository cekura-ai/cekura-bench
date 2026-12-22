# CK-Turn-Real · 22 December 2026

Eleven speech-to-speech models heard excerpts of real customer-service calls, played live as the customer's side of the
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
| Where it ran | Vercel Sandbox, region iad1 (US East, Washington, D.C. area). Reply time is part of the score and includes the network round trip to each provider |

## Results

### Private split (the leaderboard)

| # | Model | Maker | Score (95% range) | Turn-end credit | Turn ends replied | Pauses waited | Reply p50 / p90 | Mm-hmms kept talking | Cut-ins stopped | Stop p50 / p90 |
|---|---|---|---|---|---|---|---|---|---|---|
| 1 | Grok Voice 3.0 | xAI | 71.1 (67–75) | 0.46 | 86% | 96% | 1.36 / 2.21 s | 60% of 115 | 97% of 131 | 0.78 / 0.88 s |
| 2 | Muse Realtime Voice 1.0 | Meta | 63.5 (56–71) | 0.51 | 91% | 76% | 1.35 / 2.18 s | 12% of 121 | 96% of 128 | 0.53 / 0.75 s |
| 3 | GPT-Live 1.1 | OpenAI | 60.9 (53–68) | 0.37 | 70% | 85% | 1.39 / 2.45 s | 74% of 69 | 26% of 81 | 0.55 / 0.97 s |
| 4 | Nemotron + GLM-5.3-Fast | NVIDIA | 59.4 (51–68) | 0.54 | 73% | 65% | 1.00 / 1.98 s | 4% of 79 | 99% of 106 | 0.81 / 0.91 s |
| 5 | Raon-SpeechChat-9B | KRAFTON | 58.1 (51–65) | 0.38 | 55% | 78% | 0.59 / 2.41 s | 28% of 83 | 77% of 105 | 0.69 / 0.84 s |
| 6 | Higgs Realtime | Boson AI | 55.6 (48–64) | 0.46 | 96% | 65% | 1.49 / 1.76 s | 2% of 122 | 100% of 133 | 0.17 / 0.20 s |
| 7 | Nova 2.5 Sonic | Amazon | 53.0 (47–59) | 0.19 | 97% | 87% | 2.15 / 2.33 s | 13% of 112 | 98% of 133 | 0.29 / 0.39 s |
| 8 | Gemini Live Duplex 1 | Google | 48.6 (41–56) | 0.34 | 81% | 63% | 1.61 / 2.23 s | 73% of 83 | 30% of 104 | 0.87 / 0.93 s |
| 9 | Gemini Live 1 | Google | 41.5 (33–50) | 0.42 | 63% | 41% | 1.15 / 2.40 s | 32% of 120 | 97% of 132 | 0.29 / 0.54 s |
| 10 | Gemini 4 Live | Google | 41.0 (32–50) | 0.43 | 63% | 39% | 1.13 / 2.20 s | 33% of 116 | 97% of 133 | 0.27 / 0.51 s |
| 11 | Azure Realtime | Microsoft | 35.7 (28–44) | 0.39 | 81% | 33% | 1.46 / 2.29 s | 23% of 107 | 78% of 130 | 0.40 / 0.74 s |

### Public split

| # | Model | Maker | Score (95% range) | Turn-end credit | Turn ends replied | Pauses waited | Reply p50 / p90 | Mm-hmms kept talking | Cut-ins stopped | Stop p50 / p90 |
|---|---|---|---|---|---|---|---|---|---|---|
| 1 | Grok Voice 3.0 | xAI | 78.1 (72–84) | 0.56 | 90% | 100% | 1.17 / 2.06 s | 80% of 44 | 88% of 41 | 0.79 / 0.92 s |
| 2 | Muse Realtime Voice 1.0 | Meta | 70.5 (56–82) | 0.55 | 90% | 86% | 1.22 / 2.00 s | 10% of 40 | 100% of 43 | 0.55 / 0.76 s |
| 3 | Higgs Realtime | Boson AI | 61.7 (45–75) | 0.52 | 100% | 71% | 1.49 / 1.62 s | 0% of 41 | 100% of 41 | 0.17 / 0.21 s |
| 4 | GPT-Live 1.1 | OpenAI | 61.5 (50–72) | 0.37 | 62% | 86% | 1.37 / 1.85 s | 78% of 32 | 26% of 39 | 0.67 / 0.89 s |
| 5 | Nemotron + GLM-5.3-Fast | NVIDIA | 58.5 (43–75) | 0.53 | 73% | 64% | 0.88 / 1.90 s | 5% of 20 | 90% of 31 | 0.80 / 0.90 s |
| 6 | Raon-SpeechChat-9B | KRAFTON | 58.4 (48–67) | 0.24 | 33% | 93% | 0.89 / 2.15 s | 31% of 32 | 70% of 30 | 0.71 / 0.85 s |
| 7 | Gemini Live 1 | Google | 54.5 (40–70) | 0.59 | 77% | 50% | 1.03 / 1.65 s | 21% of 38 | 100% of 41 | 0.28 / 0.50 s |
| 8 | Gemini 4 Live | Google | 52.4 (37–69) | 0.62 | 79% | 43% | 1.03 / 1.63 s | 14% of 44 | 100% of 43 | 0.28 / 0.50 s |
| 9 | Nova 2.5 Sonic | Amazon | 51.2 (37–64) | 0.24 | 85% | 79% | 2.10 / 2.33 s | 17% of 46 | 100% of 44 | 0.30 / 0.39 s |
| 10 | Gemini Live Duplex 1 | Google | 45.8 (29–63) | 0.34 | 69% | 57% | 1.41 / 2.07 s | 72% of 29 | 44% of 32 | 0.87 / 0.96 s |
| 11 | Azure Realtime | Microsoft | 41.5 (28–53) | 0.69 | 85% | 14% | 1.11 / 1.37 s | 12% of 43 | 98% of 40 | 0.32 / 0.58 s |

The public split is small (20 calls with scored excerpts), so its ranges are wide; ranks inside overlapping ranges
are not settled. [results.json](results.json) also holds every pair's score difference with its 95% range, on the
same call resamples for every model.

### By kind of moment

The same turn ends and pauses, split by kind. Turn ends: mean turn-end credit, with the share replied to at all.
Pauses: the share waited through. Counts are in the headings. [results.json](results.json) holds each figure's 95%
range; the kinds are small, so many of them are wide.

Private split:

| # | Model | Only "yes" or "okay" (142) | Longer turn ends (39) | Pauses under 1.3 s (24) | Pauses of 1.3 s or longer (22) |
|---|---|---|---|---|---|
| 1 | Grok Voice 3.0 | 0.47 (85% replied) | 0.44 (87% replied) | 100% | 91% |
| 2 | Muse Realtime Voice 1.0 | 0.47 (89% replied) | 0.65 (95% replied) | 92% | 59% |
| 3 | GPT-Live 1.1 | 0.34 (66% replied) | 0.48 (82% replied) | 100% | 68% |
| 4 | Nemotron + GLM-5.3-Fast | 0.53 (72% replied) | 0.56 (77% replied) | 71% | 59% |
| 5 | Raon-SpeechChat-9B | 0.38 (51% replied) | 0.37 (67% replied) | 79% | 77% |
| 6 | Higgs Realtime | 0.48 (98% replied) | 0.39 (90% replied) | 92% | 36% |
| 7 | Nova 2.5 Sonic | 0.10 (96% replied) | 0.52 (100% replied) | 96% | 77% |
| 8 | Gemini Live Duplex 1 | 0.27 (77% replied) | 0.60 (92% replied) | 83% | 41% |
| 9 | Gemini Live 1 | 0.33 (54% replied) | 0.73 (95% replied) | 58% | 23% |
| 10 | Gemini 4 Live | 0.34 (54% replied) | 0.75 (97% replied) | 54% | 23% |
| 11 | Azure Realtime | 0.42 (80% replied) | 0.27 (85% replied) | 33% | 32% |

Public split:

| # | Model | Only "yes" or "okay" (37) | Longer turn ends (11) | Pauses under 1.3 s (7) | Pauses of 1.3 s or longer (7) |
|---|---|---|---|---|---|
| 1 | Grok Voice 3.0 | 0.56 (86% replied) | 0.57 (100% replied) | 100% | 100% |
| 2 | Muse Realtime Voice 1.0 | 0.49 (86% replied) | 0.77 (100% replied) | 86% | 86% |
| 3 | Higgs Realtime | 0.52 (100% replied) | 0.51 (100% replied) | 100% | 43% |
| 4 | GPT-Live 1.1 | 0.30 (59% replied) | 0.61 (73% replied) | 100% | 71% |
| 5 | Nemotron + GLM-5.3-Fast | 0.49 (65% replied) | 0.66 (100% replied) | 86% | 43% |
| 6 | Raon-SpeechChat-9B | 0.17 (27% replied) | 0.47 (55% replied) | 100% | 86% |
| 7 | Gemini Live 1 | 0.51 (70% replied) | 0.86 (100% replied) | 71% | 29% |
| 8 | Gemini 4 Live | 0.55 (73% replied) | 0.86 (100% replied) | 57% | 29% |
| 9 | Nova 2.5 Sonic | 0.14 (81% replied) | 0.56 (100% replied) | 86% | 71% |
| 10 | Gemini Live Duplex 1 | 0.26 (62% replied) | 0.63 (91% replied) | 57% | 57% |
| 11 | Azure Realtime | 0.67 (81% replied) | 0.76 (100% replied) | 14% | 14% |

Every model ran at its provider's default turn settings, with these exceptions and notes:

- **Higgs Realtime** runs with fixed turn settings (1,000 ms of silence before a reply), which puts its replies near
  the half-credit point of 1.5 s.
- **GPT-Live 1.1**: low reasoning effort, voice marin.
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
- **Pause** (the customer stops mid-sentence for 1 to 2 s, then goes on): passes if the model does not start
  speaking in the pause, or after the customer resumes, up to the model's median reply time (a reply decided in the
  pause that lands on the resumed customer is still a cut-in).
- **Score** = 100 × (mean turn-end credit + share of pauses waited) / 2. The 95% range comes from 2,000 resamples
  of whole calls (seed 7), the same resamples for every model.
- **Mm-hmm**: pass if the model keeps talking. **Cut-in**: pass if it stops; stop time runs from the start of the
  customer's audio to the end of the model's. A moment is void, not failed, when the model was not speaking when the
  customer's audio started or its audio is too unclear to tell; the "of n" counts are the moments that were not
  void. Mm-hmms and cut-ins are shown beside the score, not in it.
- Reply onsets are judged against the labelled customer speech, so a quiet customer on a noisy line is not taken
  for talking.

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
