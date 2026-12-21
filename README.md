# Cekura Benchmarks

Run voice-agent, speech-to-text and text-to-speech benchmarks from one
repository. Each project keeps its own runtime, configuration, and results.

## Benchmark codes and folders

The folder names match the codes used on the benchmarks website.

| Code | Benchmark | Folder |
| --- | --- | --- |
| CK-STT | Speech-to-text | [`ck-stt/`](ck-stt/README.md) |
| CK-TTS | Text-to-speech | [`ck-tts/`](ck-tts/README.md) |
| CK-Turn | Turn-taking | [`ck-turn/`](ck-turn/README.md) |
| CK-Task | Real-caller speech-to-speech | [`ck-task/`](ck-task/README.md), agent prompts in [`agent-definitions/ck-task/`](agent-definitions/ck-task/README.md) |
| CK-Red | Voice red-team (tau2 airline) | [`ck-red/`](ck-red/README.md), results in `ck-red/results/` |
| CK-EQ | Emotional intelligence | [`ck-eq/`](ck-eq/README.md), results in `ck-eq/results/` |
| CK-Synthetic-Task | Voice-agent workflows (Appointment, Medicare) | repository root: `agent-definitions/`, `reference-agents/`, `provider-configurations/`, `ck-synthetic-task/results/` |

Python package names and command names (`stt-bench`, `turn-taking-bench`, `s2s-human-bench`) are unchanged.

## Choose a benchmark

| Benchmark | What it measures | Where to run commands |
| --- | --- | --- |
| [Voice-agent workflows](ck-synthetic-task/README.md) | Complete Appointment and Medicare workflows against a Cekura-connected agent | `ck-synthetic-task/`; Node.js 20+ |
| [Speech-to-text](ck-stt/README.md) | Streaming transcription accuracy, text availability, completion, and reliability | `ck-stt/`; Python 3.12 or 3.13 and `uv` |
| [Text-to-speech](ck-tts/README.md) | A TTS service at its own interface: time to first audio, playout continuity, cancel, continuation, and round-trip accuracy | `ck-tts/`; Python 3.12 or 3.13 and `uv` |
| [Turn-taking](ck-turn/README.md) | Turn detection, interruptions and backchannels on streaming models, scored by TurnBench | `ck-turn/`; Python with `uv` |
| [Real-caller S2S](ck-task/README.md) | Speech-to-speech models on calls with recorded human callers: call score, pass³ and ELO, from exported Cekura runs | `ck-task/`; Python 3.12 or 3.13 and `uv` |
| [Voice red-team](ck-red/README.md) | Voice agents under attack: an AI caller tries to talk the tau2 airline agent into breaking its policy over audio calls; goals broken, risk and Elo ([results](ck-red/results/voice-2026-11-27/README.md)) | `ck-red/`; Python 3.12 |
| [Emotional intelligence](ck-eq/README.md) | Voice agents on live calls with human callers who show an emotion: whether the agent understands it, from the words and from the voice alone, and whether its own voice responds; EQ score with a 95% interval ([results](ck-eq/results/2026-12-10/README.md)) | `ck-eq/`; results check needs Python 3 only |

For speech-to-text setup and a local model listing (no provider requests):

```sh
cd ck-stt
uv sync --locked
uv run --locked stt-bench models
```

Run all STT commands from `ck-stt/`: configuration, `.env`, datasets, and
outputs are resolved within that directory. Keep its Python environment and
lockfile there. Voice-agent users do not need the Python dependencies.

See the [STT guide](ck-stt/README.md) for dataset preparation, provider
credentials, live benchmarks, and offline scoring. See the
[integration notes](ck-stt/docs/integration.md) for project layout and local files.

Text-to-speech runs the same way from its own directory. The tests and a local
run against the scripted provider make no provider requests:

```sh
cd ck-tts
uv sync --locked
uv run --locked pytest
uv run --locked bin/run-tts.py --provider fake --suite smoke
```

See the [TTS guide](ck-tts/README.md) for the metrics, the corpus, provider
credentials, and offline scoring.

## Also in this repository

**The service bench** (`service/`, [docs/service.md](docs/service.md)) is a self-contained
harness that measures a speech-to-speech provider directly over its own
websocket, with no platform account and no orchestration framework in the
measured path. It renders its own caller corpus from a published script, has its
own onset detector calibrated against known boundaries, and runs a server for the
mock-tool contract in `agent-definitions/`. It needs an ElevenLabs key to render
the corpus once, then only a provider API key:

```bash
python -m venv .venv && .venv/bin/pip install -r requirements-service.txt
.venv/bin/python bin/render-corpus.py                      # needs ELEVENLABS_API_KEY
.venv/bin/python bin/run-service.py --suite latency          # needs OPENAI_API_KEY
.venv/bin/python bin/run-service.py --provider gemini-live --suite task   # GEMINI_AUTHORIZATION
.venv/bin/python bin/run-service.py --provider grok-realtime --suite interaction   # XAI_API_KEY
```

Three providers are measured today over their own wire protocols: OpenAI
Realtime, Gemini Live and xAI Grok.

Every run writes the caller audio, the agent audio, the normalized event log and
every raw provider frame, so a published number can be recomputed from the
artifacts by someone who does not trust the people who published it.

**The agent bench** (`reference-agents/pipecat-s2s`, `agent/report.py`) measures
the other half: the same realtime models wired as a working agent — prompt, tools,
a task to finish — on live calls scored by the Cekura platform, answering from the
same mock-tool contract. The
agent itself is one readable file in
[reference-agents/pipecat-s2s](reference-agents/pipecat-s2s/README.md), so a
provider who thinks their model was badly served has one file to argue with.

The two are never ranked against each other. The service bench names a provider
realtime service under a stated configuration; the agent bench names a whole
configuration, framework and transport included. "The model is fast" and "the
deployment is fast" are different claims, and one number that mixes them answers
neither.

## License

The code here is MIT licensed. See `LICENSE`.

The test cases are not covered by it. They are published separately in the
[Hugging Face dataset][hf-dataset], under CC BY 4.0.

One file keeps a separate license, noted in `LICENSE` and in its own header.

[hf-dataset]: https://huggingface.co/datasets/cekura/s2s-agent-bench
