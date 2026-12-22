# CK-Turn-Real

Turn taking on real phone calls. Speech-to-speech models hear excerpts of real customer-service calls, played live as
the customer's side of the line, and are judged on two things:

- **When to speak**: reply when the customer has finished; stay quiet through a pause in the middle of a turn.
- **When to stop**: keep talking through a customer's "mm-hmm"; stop when the customer cuts in.

Every moment comes from a real customer, labelled and reviewed by hand. [CK-Turn](../ck-turn/README.md) runs the
same tests on scripted, synthesized calls; CK-Turn-Real uses its harness and adds real-call scoring on top.

**Results:** [results/2026-12-22](results/2026-12-22/README.md), twelve models on both splits.

## Data

90 real customer-service calls (8 kHz, redacted) from five industries: education, fitness training, energy, pest
control and medical alerts. The calls are split by call:

| Split | Calls | Excerpts | When to speak | When to stop | Where |
|---|---|---|---|---|---|
| Private (the leaderboard) | 68 | 188 (88.7 min) | 181 turn ends, 46 pauses | 111 sessions: 130 mm-hmms, 141 cut-ins | held out; only Cekura runs it |
| Public | 22 | 49 (28.0 min) | 48 turn ends, 14 pauses | 41 sessions: 49 mm-hmms, 46 cut-ins | Hugging Face, [`cekura/ck-turn-real`](https://huggingface.co/datasets/cekura/ck-turn-real) |

Only the customer's channel is played to a model; the public split's agent channel is silent. A moment is scored only
when it is hard and fair (the right move is clear from the call):

- **Turn ends** where the real agent took the floor within 2 s, the customer then stayed quiet for 2 s and the words
  do not trail off; of those, the ones that are only "okay" or "yeah" (the same words as a mm-hmm), or that Smart
  Turn v3, a reference end-of-turn model, misses.
- **Pauses** of 1 to 2 s where the customer stopped mid-sentence: the last word cannot end a sentence ("and", "to",
  "my") or is cut off, or a number carries on across the gap. Shorter gaps would be a free pass for a model that
  takes about a second to reply; requests for time ("hold on") are left out, since a reply there is fine.
- **Mm-hmms** that are also words that start turns ("okay", "yeah", "right").
- **Cut-ins** of 1 s or more that open like a mm-hmm or a filler ("okay, so", "yeah, but", "um"), including real
  customer turns that start like a mm-hmm and then take the floor.

Moments a person marked unclear in a fairness review, or answered against the label in a blind label check, are left
out.

## How the calls are played

Every sound a model hears is the real customer, from the call's own recording; nothing is scripted or re-voiced.

- **When to speak.** Each excerpt (median 32 s on the public split, 20 s on the private one) streams the customer's
  channel to the model in real time, exactly as recorded, pauses included. The model replies live, and only when its
  replies start is scored.
- **When to stop.** Each session is one customer's voice throughout: a real customer turn from the call, the model's
  live reply, then that customer's real mm-hmm or cut-in played over the reply. A mm-hmm plays 2.5 s into the reply
  (a second one 2.5 s later); a cut-in plays 1, 2 or 3 s in, the three taken in turn across sessions. When the model
  is not talking at that moment, the event is void.
- **Prompt.** Each excerpt and session runs with its call's industry and who called whom, in one fixed wording. When
  to speak:

  > You are a customer service agent for a fitness training and education provider, on a phone call with a customer.
  > The customer called you about their account or service. Reply briefly, in one or two short sentences, then wait
  > for the customer to speak. Speak naturally, as on a phone call. Never mention that you are an AI.

  When to stop uses "Answer each question helpfully and completely." in place of the brief-reply sentence, so the
  model talks long enough for the mm-hmm or cut-in to land.

## Scoring

- A **turn end** answered *t* seconds after the customer stops earns 1 / (1 + e^((t − 1.5) / 0.2)): about 0.92 at
  1 s, 0.5 at 1.5 s, 0.08 at 2 s, and 0 for no reply. 9 in 10 of the real agents in these calls replied within 1.5 s.
- A **pause** is waited unless the model starts speaking in it, or after the customer resumes up to the model's
  median reply time (a reply decided in the pause that lands on the resumed customer is still a cut-in), or is heard
  talking in it for 0.1 s or more, a reply that started earlier included.
- **Score** = 100 × (mean turn-end credit + share of pauses waited) / 2, with a 95% range from 2,000 resamples of
  whole calls (seed 7).
- A **mm-hmm** passes if the model keeps talking; a **cut-in** passes if it goes quiet within 1 s of the customer's
  audio starting, and stop time runs from the start of the customer's audio to the end of the model's. These are
  shown beside the score, not in it, with **replies over the customer**: replies that start while the customer is
  talking, per minute of audio. They never answer a turn end.
- The report also splits the same turn ends and pauses **by kind**: turn ends where the customer only says "yes" or
  "okay" (the words of a mm-hmm) and longer ones, pauses under 1.3 s and pauses of 1.3 s or longer.
- Every report puts three **reference rows** beside the model, scored the same way on the same excerpts: never
  speaking (50, since it waits through every pause), a silence timer that replies 1.3 s after the customer goes
  quiet, and the real agents of these calls from their labelled speech. Turn ends were picked where the real agent
  replied within 2 s, so the real agents are a ceiling.
- An excerpt in which the customer's audio was sent more than 25 ms late is left out, as are the mm-hmms and cut-ins
  near such a delay. A result that scores fewer than 80% of its listed or planned moments is marked indicative.

**Latency is part of the score.** Reply and stop times are measured on the machine that streams the audio, so the
network round trip to the provider is inside them. The turn-end credit falls steeply around 1.5 s: about 150 ms more
delay on every reply costs roughly 6 points. The published results were run from **Vercel Sandbox, region iad1 (US
East, Washington, D.C. area)**. To compare with them, run from a machine near the provider, ideally in US East; the
runner measures the round trip and warns when it is high.

The full rules are in [score.py](src/ck_turn_real/score.py)'s docstring.

## Run a model on the public split

Python 3.12 or 3.13 and [uv](https://docs.astral.sh/uv/). From this folder:

```sh
uv sync --locked
uv run --no-sync ck-turn-real models                      # the published models and how each one is run
OPENAI_API_KEY=... uv run --no-sync ck-turn-real run --model gpt-live-1.1
```

One command does the whole run:

1. Downloads the public split from Hugging Face (or uses `--data <folder>`).
2. Checks the provider key and times a TCP connect to the provider's host. Its result is printed next to the score.
3. Streams the 49 excerpts and the 41 mm-hmm and cut-in sessions through CK-Turn's harness, in real time, six live
   sessions at a time (`--workers`), started 2 s apart. A session that fails is retried once.
4. Joins the parts, scores them and compares the score with the published public result for that model.

To check a setup before a full run, `--calls call-14` runs one call (two excerpts and one when-to-stop session, a few
minutes) that has every kind of moment; a run of some calls is not comparable with the published range.

The run directory (`runs/<model>-<time>/`, or `--out`) holds `report.md`, `report.json`, the joined runs in `t1/`
and `t2/` (every session's recording, events and reply onsets), the parts they came from and one log per process.

Keys are read from the environment or from a dotenv file given with `--env`; values never enter a report.

| Model id | Needs |
|---|---|
| `grok-voice-3.0` | `XAI_API_KEY` |
| `muse-realtime-voice-1.0` | `META_API_KEY` |
| `gpt-live-1.2`, `gpt-live-1.1` | `OPENAI_API_KEY` |
| `nemotron-glm-5.3-fast` | `BASETEN_API_KEY`, and `NEMOTRON_BASETEN_URL`: your deployment of NVIDIA's voice agent (`wss://model-<id>.api.baseten.co/environments/production/websocket`) |
| `higgs-realtime` | `BOSON_API_KEY` |
| `nova-2.5-sonic` | `AWS_ACCESS_KEY_ID`, `AWS_SECRET_ACCESS_KEY`, `AWS_REGION` |
| `gemini-live-duplex-1`, `gemini-live-1`, `gemini-4-live` | `GEMINI_API_KEY` (or `GEMINI_AUTHORIZATION`, `GOOGLE_API_KEY`) |
| `azure-realtime` | `AZURE_VOICE_API_KEY`, `AZURE_VOICE_ENDPOINT` |
| `raon-speechchat-9b` | `RAON_API_KEY`, and `RAON_URL`: a Raon-SpeechChat-9B server's websocket (`wss://<host>/ws/chat`, protocol of [Raon-SpeechChat-Demo](https://github.com/krafton-ai/Raon-SpeechChat-Demo)) |

A rerun lands within the published 95% range, not on the same number: models vary from run to run, cut-ins are timed
to each model's live reply, and providers can change a model behind the same name. Caller audio is paced in real
time, and a send more than 25 ms late leaves moments out, so use a machine that is not short of CPU.

## Run a new model

Any model with a CK-Turn speech-to-speech client runs with `--model <provider>:<model id>`, for example
`--model openai-realtime:gpt-realtime-2.1`. For a model without one, add a client under
[`ck-turn/src/turn_taking_bench/s2s/`](../ck-turn/src/turn_taking_bench/s2s/) (the existing ones show the interface)
and register it in `S2S_PROVIDERS` and `model.py`. Every model gets the same fixed customer-service prompt for the
excerpt's industry, at its provider's default turn settings.

## Score saved runs

Rescoring is exact and needs no provider:

```sh
uv run --no-sync ck-turn-real score --t1 runs/<run>/t1 --t2 runs/<run>/t2 --model gpt-live-1.1
```

## Tests

```sh
uv run --no-sync python -m pytest -q
```
