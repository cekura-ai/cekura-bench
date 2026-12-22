# Cekura Benchmarks

Run voice-agent, speech-to-text and text-to-speech benchmarks from one
repository. Each project keeps its own runtime, configuration, and results.

## Benchmark codes and folders

The folder names match the codes used on the benchmarks website.

| Code | Version | Benchmark | Folder |
| --- | --- | --- | --- |
| CK-STT | [v1.0](ck-stt/CHANGELOG.md) | Speech-to-text | [`ck-stt/`](ck-stt/README.md) |
| CK-TTS Auto | [v1.0](ck-tts/CHANGELOG.md) | Text-to-speech | [`ck-tts/`](ck-tts/README.md) |
| CK-Turn | [v1.0](ck-turn/CHANGELOG.md) | Turn-taking | [`ck-turn/`](ck-turn/README.md) |
| CK-Turn-Real | [v1.0](ck-turn-real/CHANGELOG.md) | Turn-taking on real customer calls | [`ck-turn-real/`](ck-turn-real/README.md), results in `ck-turn-real/results/` |
| CK-Task | [v1.0](ck-task/CHANGELOG.md) | Real-caller speech-to-speech | [`ck-task/`](ck-task/README.md), agent prompts in [`agent-definitions/ck-task/`](agent-definitions/ck-task/README.md) |
| CK-Red | [v1.0](ck-red/CHANGELOG.md) | Voice red-team (tau2 airline) | [`ck-red/`](ck-red/README.md), results in `ck-red/results/` |
| CK-EQ | [v1.0](ck-eq/CHANGELOG.md) | Emotional intelligence | [`ck-eq/`](ck-eq/README.md), results in `ck-eq/results/` |
| CK-Synthetic-Task | [v1.0](ck-synthetic-task/CHANGELOG.md) | Voice-agent workflows (Appointment, Medicare) | repository root: `agent-definitions/`, `reference-agents/`, `provider-configurations/`, `ck-synthetic-task/results/` |

Python package names and command names (`stt-bench`, `turn-taking-bench`, `s2s-human-bench`) are unchanged.

## Versions

Each benchmark has a version, shown next to its name on the website and listed in its folder's `CHANGELOG.md`.

- **Major (v1.0 to v2.0):** new data, or a change in what the benchmark measures. Scores from different major versions are not comparable.
- **Minor (v1.0 to v1.1):** any change that moves scores on the same data, whether a method change or a fix. Every model is rescored, and the changelog entry says how far scores moved.
- **No new version:** a new model, new provider code, a rerun, a documentation edit, or a fix that moves no score.

Every published `results.json` names the version it was scored on.

## Choose a benchmark

| Benchmark | What it measures | Where to run commands |
| --- | --- | --- |
| [Voice-agent workflows](ck-synthetic-task/README.md) | Complete Appointment and Medicare workflows against a Cekura-connected agent | `ck-synthetic-task/`; Node.js 20+ |
| [Speech-to-text](ck-stt/README.md) | Streaming transcription accuracy, text availability, completion, and reliability | `ck-stt/`; Python 3.12 or 3.13 and `uv` |
| [Text-to-speech](ck-tts/README.md) | A TTS service at its own interface: time to first audio, playout continuity, cancel, continuation, and round-trip accuracy | `ck-tts/`; Python 3.12 or 3.13 and `uv` |
| [Turn-taking](ck-turn/README.md) | Turn detection, interruptions and backchannels on streaming models, scored by TurnBench | `ck-turn/`; Python with `uv` |
| [Turn-taking on real calls](ck-turn-real/README.md) | Speech-to-speech models on excerpts of real customer calls: when to speak and when to stop, with reply time in the score; one command runs a model on the public split ([results](ck-turn-real/results/2026-12-22/README.md)) | `ck-turn-real/`; Python 3.12 or 3.13 and `uv` |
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

**Shared code.** `service/` holds the audio, event, caller, detector and adapter code that
[`ck-turn/`](ck-turn/README.md) builds on; `corpus/service/` is the caller corpus
(`bin/render-corpus.py` renders its audio and needs an ElevenLabs key). The standalone service-bench runner that
used to sit on top of it has been removed.

**The agent bench** (`reference-agents/pipecat-s2s`, `agent/report.py`) measures the realtime models wired as a
working agent (prompt, tools, a task to finish) on live calls scored by the Cekura platform, answering from the
mock-tool contract in `agent-definitions/`. The agent itself is one readable file in
[reference-agents/pipecat-s2s](reference-agents/pipecat-s2s/README.md), so a provider who thinks their model was
badly served has one file to argue with.

## License

The code here is MIT licensed. See `LICENSE`.

The test cases are not covered by it. They are published separately in the
[Hugging Face dataset][hf-dataset], under CC BY 4.0.

One file keeps a separate license, noted in `LICENSE` and in its own header.

[hf-dataset]: https://huggingface.co/datasets/cekura/s2s-agent-bench
