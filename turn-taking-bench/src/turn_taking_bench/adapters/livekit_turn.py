"""LiveKit Turn Detector v1.1, the audio end-of-turn model of LiveKit Agents.

Two rows, one adapter. Both run the detector through the LiveKit Agents SDK
(``livekit.agents.inference.TurnDetector``), outside an ``AgentSession``:

* ``livekit_turn_v1_1``: v1.1 on LiveKit Inference (``version="v1"``), which
  hears the user turn's audio and reads the agent's last message as text and
  the user turn's length. A live service: needs ``--realtime`` and
  ``LIVEKIT_API_KEY`` / ``LIVEKIT_API_SECRET`` (optional
  ``LIVEKIT_INFERENCE_URL``) from the environment or ``env_file``. This is
  the benchmark row, at livekit/agents ``examples/bank_support``'s
  endpointing (``min_delay`` 1.2 s, ``max_delay`` 3.0 s).
* ``livekit_turn_v1_1_mini``: v1.1-mini, open weights on CPU, audio only. The
  weights ship inside ``livekit-local-inference`` 0.3.x (the SDK's
  ``version="v1-mini"``; livekit-agents 1.8.12 release notes: "updated local
  v1-mini model with turn-length input"). Offline and deterministic, at the
  SDK's default endpointing; for local comparison, not published.

The turn decision is the one an ``AgentSession`` makes with this detector and
no STT (livekit-agents 1.8.13, ``voice/audio_recognition.py``), on audio time:

1. VAD: ``inference.VAD()`` at its defaults (Silero in livekit-local-inference,
   32 ms windows at 16 kHz; activation 0.5, deactivation 0.35, min speech
   0.05 s, min silence 0.25 s). Its window loop (``inference/vad.py``) is
   ported here so each window runs in step with the audio pushed; the SDK runs
   the same loop in an executor.
2. The first window whose accumulated silence before it reaches 200 ms while
   the user speaks asks the detector stream for a prediction (``predict``,
   which runs after the audio pushed so far). Speech in a later window cancels it.
3. At VAD end of speech the session waits for that prediction (at most 1 s)
   and picks the endpointing delay: ``min_delay`` when P(end of turn) is at or
   above the detector's unlikely threshold (or ``unlikely_threshold``, applied
   here so the SDK still waits for the server's session), else ``max_delay``.
4. The turn commits at speech end + delay (speech end = the end-of-speech
   window minus the silence that confirmed it) unless speech starts first. The
   detector stream is then flushed as of the commit time (audio it already
   holds from after the commit is pushed again) and the next speech starts a
   new user turn (``on_start_of_turn``, which sets the turn length the model reads).

Events: a committed turn -> ``eot``; a VAD start of speech -> ``interruption``
(speech-start semantics, as ``cascade_flux`` maps Flux's ``StartOfTurn``).

Commit time. v1.1-mini: audio time only, as for ``smart_turn_v3``. The
model's CPU time is recorded per prediction in ``diagnostics()`` but not added;
at the default VAD settings the prediction is requested on the end-of-speech
window, so a live session commits no earlier than that window plus the
inference time (median ~170 ms on a capped 4-core box) instead of 44 ms after
it. v1.1: a prediction counts from the audio already pushed when it arrived,
so network and server latency count against the model, as for ``cascade_flux``.

Resampling. The SDK resamples 48 kHz input with livekit's QUICK resampler,
whose int16 output dithers by one LSB differently on every run; that moves
v1.1-mini's probabilities by up to ~0.05 between identical runs. By default
(``resampler="decimator"``) the adapter decimates to 16 kHz itself with
``cascade_flux``'s causal FIR and hands the SDK 16 kHz audio, which it uses
as is, so runs repeat exactly. ``resampler="livekit"`` keeps the SDK's path,
as does any input rate that is not a multiple of 16 kHz (recorded in
``diagnostics()["resampler"]``).

The agent's last message (v1.1 only): ``agent_text`` names the dataset's
``ground_truth.json``, or is ``"dataset"`` for the ``ground_truth.json`` of the
directory given to ``run --dataset`` (read from the command line, which
spawned workers inherit; one setting then serves every condition's dataset).
For a channel, the last scripted line of the other channel that ended before
the prediction is sent as the assistant message.
Without it v1.1 decides from audio and turn length alone. The cloud stream
runs with ``local_fallback=False``: a failed or degraded stream fails the
channel instead of silently scoring v1.1-mini.

Not modelled: STT gating (a session with STT also waits for a transcript),
adaptive interruption, backchannel replies (v1.1's backchannel probability is
recorded only) and preemptive generation.

Licence. The weights are under the LiveKit Model License (in the
livekit-local-inference wheel), which allows use only together with LiveKit
Agents; this adapter therefore drives them through the Agents SDK. Results
are benchmark outputs, not redistributed weights.
"""

from __future__ import annotations

import asyncio
import concurrent.futures
import os
import re
import sys
import threading
import time
from collections import deque
from collections.abc import Callable
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
from typing import Any, Protocol

import numpy as np

from turn_taking_bench.adapters.cascade_flux import TURN_TAKING_BENCH_ROOT, Decimator
from turn_taking_bench.author import service_bridge
from turn_taking_bench.model import FRAME_S, Event

MINI_MODEL_NAME = "livekit_turn_v1_1_mini"
CLOUD_MODEL_NAME = "livekit_turn_v1_1"
CREDENTIAL_NAMES = ("LIVEKIT_API_KEY", "LIVEKIT_API_SECRET")

# livekit.agents.inference.vad / inference.eot.base, livekit-agents 1.8.13
MODEL_SR = 16_000
VAD_WINDOW = 512
WINDOW_S = VAD_WINDOW / MODEL_SR
PREDICT_SILENCE_S = 0.2  # MIN_SILENCE_DURATION_MS
PREDICTION_TIMEOUT_S = 1.0  # DEFAULT_PREDICTION_TIMEOUT

DEFAULT_CONFIG: dict[str, Any] = {
    "version": "v1-mini",  # "v1-mini" (local, open weights) | "v1" (LiveKit Inference)
    "min_delay": 0.3,  # the SDK's endpointing defaults for a streaming detector
    "max_delay": 2.5,
    "unlikely_threshold": None,  # None: the shipped (mini) or server-calibrated (v1) threshold
    "vad_activation_threshold": 0.5,  # inference.VAD() defaults
    "vad_deactivation_threshold": None,  # None: activation - 0.15
    "vad_min_speech_s": 0.05,
    "vad_min_silence_s": 0.25,
    "prediction_timeout_s": PREDICTION_TIMEOUT_S,
    "resampler": "decimator",  # "decimator" (reproducible) | "livekit" (the SDK's dithering resampler)
    "agent_text": None,  # v1: a ground_truth.json path, or "dataset" for the run's --dataset
    "ready_timeout_s": 15.0,
    "max_ahead_s": 0.5,
    "env_file": None,  # v1 credentials; default: turn-taking-bench/.env
}
CLOUD_CONFIG: dict[str, Any] = {**DEFAULT_CONFIG, "version": "v1", "min_delay": 1.2, "max_delay": 3.0}
VERSIONS = ("v1-mini", "v1")


# ---- boundaries (tests substitute fakes) -----------------------------------------


@dataclass
class Prediction:
    probability: float
    threshold: float | None
    backchannel: float | None = None
    inference_s: float | None = None
    wall_s: float | None = None


class Detector(Protocol):
    """One detector stream per channel: what the session calls on it."""

    def push(self, pcm: np.ndarray, sample_rate: int) -> None: ...
    def start_of_turn(self, elapsed_s: float) -> None: ...
    def request(self, agent_text: str | None) -> Any: ...
    def result(self, handle: Any, timeout_s: float | None) -> Prediction | None: ...
    def cancel(self) -> None: ...
    def flush(self) -> None: ...
    def close(self) -> None: ...


DetectorFactory = Callable[[dict[str, Any]], Detector]
VadFactory = Callable[[int], tuple[Callable[[np.ndarray], float], Callable[[np.ndarray], np.ndarray] | None]]


def read_credentials(env_file: str | os.PathLike[str] | None) -> dict[str, str]:
    """LIVEKIT_API_KEY / LIVEKIT_API_SECRET (and LIVEKIT_INFERENCE_URL if set):
    process environment first, then a dotenv file. Values are never logged."""
    wanted = (*CREDENTIAL_NAMES, "LIVEKIT_INFERENCE_URL")
    found = {name: os.environ[name].strip() for name in wanted if os.environ.get(name, "").strip()}
    path = Path(env_file) if env_file else TURN_TAKING_BENCH_ROOT / ".env"
    if path.is_file():
        for line in path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if line.startswith("export "):
                line = line[len("export "):].strip()
            name, sep, raw = line.partition("=")
            name, raw = name.strip(), raw.strip()
            if sep and name in wanted and name not in found:
                if len(raw) >= 2 and raw[0] == raw[-1] and raw[0] in "\"'":
                    raw = raw[1:-1]
                if raw.strip():
                    found[name] = raw.strip()
    missing = [name for name in CREDENTIAL_NAMES if name not in found]
    if missing:
        raise RuntimeError(f"{', '.join(missing)} not set (environment or {path})")
    return found


class SdkDetector:
    """``inference.TurnDetector(...).stream()`` on a background event loop.

    Every call is queued on the loop with ``call_soon_threadsafe``, so the
    stream sees pushes, predictions, cancels and flushes in exactly the order
    the adapter made them, as in a session. Exceptions leave with the
    credentials redacted."""

    def __init__(self, config: dict[str, Any]) -> None:
        self.version = config["version"]
        self._http = None
        self._stream = None
        self._loop: asyncio.AbstractEventLoop | None = None
        self._credentials = read_credentials(config.get("env_file")) if self.version == "v1" else {}
        self._secrets = [self._credentials[name] for name in CREDENTIAL_NAMES if name in self._credentials]
        try:
            self._start_loop()
            self._stream = asyncio.run_coroutine_threadsafe(self._open(config), self._loop).result(timeout=60)
        except BaseException as exc:
            self.close()
            raise self._redacted(exc) from None

    def _start_loop(self) -> None:
        self._loop = asyncio.new_event_loop()
        self._thread = threading.Thread(target=self._loop.run_forever, name="livekit-turn", daemon=True)
        self._thread.start()

    async def _open(self, config: dict[str, Any]):
        from livekit.agents import inference

        kwargs: dict[str, Any] = {"version": self.version}
        if self.version == "v1":
            import aiohttp

            self._http = aiohttp.ClientSession()
            kwargs.update(api_key=self._credentials["LIVEKIT_API_KEY"],
                          api_secret=self._credentials["LIVEKIT_API_SECRET"],
                          http_session=self._http, local_fallback=False)
            if "LIVEKIT_INFERENCE_URL" in self._credentials:
                kwargs["base_url"] = self._credentials["LIVEKIT_INFERENCE_URL"]
        self.detector = inference.TurnDetector(**kwargs)
        stream = self.detector.stream()
        if self.version == "v1":
            deadline = time.monotonic() + float(config["ready_timeout_s"])
            while await stream.unlikely_threshold(None) is None:
                if stream.is_degraded:
                    raise RuntimeError("LiveKit Inference turn detector session failed (stream degraded)")
                if time.monotonic() > deadline:
                    raise RuntimeError("LiveKit Inference turn detector session not ready in time")
                await asyncio.sleep(0.02)
        return stream

    def _redacted(self, exc: BaseException) -> BaseException:
        if not isinstance(exc, Exception):
            return exc
        text = f"{type(exc).__name__}: {exc}"
        for secret in self._secrets:
            text = text.replace(secret, "[REDACTED]")
        return RuntimeError(text)

    def _queue(self, callback, *args) -> None:
        try:
            self._loop.call_soon_threadsafe(callback, *args)
        except Exception as exc:
            raise self._redacted(exc) from None

    def push(self, pcm: np.ndarray, sample_rate: int) -> None:
        from livekit import rtc

        frame = rtc.AudioFrame(data=pcm.tobytes(), sample_rate=sample_rate, num_channels=1,
                               samples_per_channel=len(pcm))
        self._queue(self._stream.push_audio, frame)

    def start_of_turn(self, elapsed_s: float) -> None:
        self._queue(lambda: self._stream.on_start_of_turn(time.time() - elapsed_s))

    def request(self, agent_text: str | None) -> concurrent.futures.Future:
        handle: concurrent.futures.Future = concurrent.futures.Future()
        self._queue(self._predict, agent_text, handle)
        return handle

    def _predict(self, agent_text: str | None, handle: concurrent.futures.Future) -> None:
        try:
            chat_ctx = None
            if agent_text:
                from livekit.agents.llm import ChatContext

                chat_ctx = ChatContext.empty()
                chat_ctx.add_message(role="assistant", content=agent_text)
            started = time.monotonic()
            future = self._stream.predict(chat_ctx=chat_ctx)
        except Exception as exc:
            handle.set_exception(exc)
            return
        self._loop.create_task(self._settle(future, started, handle))

    async def _settle(self, future, started: float, handle: concurrent.futures.Future) -> None:
        try:
            event = await future
            wall_s = time.monotonic() - started
            stream = self._stream
            if stream.is_degraded or stream.is_fallback or stream.model != self.detector.model:
                raise RuntimeError(f"LiveKit turn detector stream degraded (model {stream.model}); "
                                   "prediction discarded")
            handle.set_result(Prediction(
                probability=float(event.end_of_turn_probability),
                threshold=await stream.unlikely_threshold(None),
                backchannel=event.backchannel_probability,
                inference_s=event.inference_duration,
                wall_s=wall_s,
            ))
        except Exception as exc:
            handle.set_exception(exc)

    def result(self, handle, timeout_s: float | None) -> Prediction | None:
        if timeout_s is not None and timeout_s <= 0:
            if not handle.done():
                return None
            timeout_s = None
        try:
            return handle.result(timeout=timeout_s)
        except TimeoutError:
            return None
        except Exception as exc:
            raise self._redacted(exc) from None

    def cancel(self) -> None:
        self._queue(self._stream.cancel_inference)

    def flush(self) -> None:
        self._queue(self._stream.flush, "turn committed")

    def close(self) -> None:
        loop = self._loop
        if loop is None:
            return
        self._loop = None

        async def _close() -> None:
            if self._stream is not None:
                await self._stream.aclose()
            if self._http is not None:
                await self._http.close()

        try:
            asyncio.run_coroutine_threadsafe(_close(), loop).result(timeout=10)
        except Exception:
            pass
        loop.call_soon_threadsafe(loop.stop)
        self._thread.join(timeout=10)
        if not loop.is_running():
            loop.close()


def sdk_vad(sample_rate: int):
    """The VAD the SDK's ``inference.VAD`` runs: the native Silero model and,
    off 16 kHz, livekit's QUICK resampler."""
    from livekit import rtc
    from livekit.local_inference import VAD

    vad = VAD()
    resample = None
    if sample_rate != MODEL_SR:
        resampler = rtc.AudioResampler(input_rate=sample_rate, output_rate=MODEL_SR,
                                       quality=rtc.AudioResamplerQuality.QUICK)

        def resample(pcm: np.ndarray) -> np.ndarray:
            frame = rtc.AudioFrame(data=pcm.tobytes(), sample_rate=sample_rate, num_channels=1,
                                   samples_per_channel=len(pcm))
            out = [np.frombuffer(f.data, dtype=np.int16) for f in resampler.push(frame)]
            return np.concatenate(out) if out else np.zeros(0, dtype=np.int16)

    return (lambda window: float(vad.predict(window))), resample


# ---- VAD: inference/vad.py's window loop ------------------------------------------


@dataclass
class VadEvent:
    kind: str  # "done" (every window), "start", "end"
    t: float  # audio time at the end of the window
    raw_silence: float = 0.0  # "done": accumulated silence before this window
    raw_speech: float = 0.0  # "done": accumulated speech before this window
    duration: float = 0.0  # "start": speech duration; "end": silence duration


class VadLoop:
    """The ``_VADStream._main_task`` state machine, one window at a time."""

    def __init__(self, predict, resample, *, activation: float, deactivation: float | None,
                 min_speech_s: float, min_silence_s: float) -> None:
        self.predict, self.resample = predict, resample
        self.activation = float(activation)
        self.deactivation = float(deactivation) if deactivation is not None else max(self.activation - 0.15, 0.01)
        self.min_speech_s, self.min_silence_s = float(min_speech_s), float(min_silence_s)
        self.pending = np.zeros(0, dtype=np.int16)
        self.windows = 0
        self.t = 0.0
        self.speaking = False
        self.speech_acc = 0.0
        self.silence_acc = 0.0

    def push(self, pcm: np.ndarray) -> list[VadEvent]:
        audio = self.resample(pcm) if self.resample is not None else pcm
        self.pending = np.concatenate([self.pending, audio]) if len(self.pending) else audio
        events: list[VadEvent] = []
        while len(self.pending) >= VAD_WINDOW:
            window, self.pending = self.pending[:VAD_WINDOW], self.pending[VAD_WINDOW:]
            p = self.predict(np.ascontiguousarray(window, dtype=np.int16))
            self.windows += 1
            self.t = self.windows * WINDOW_S
            events.append(VadEvent("done", self.t, raw_silence=self.silence_acc, raw_speech=self.speech_acc))
            if p >= self.activation or (self.speaking and p > self.deactivation):
                self.speech_acc += WINDOW_S
                self.silence_acc = 0.0
                if not self.speaking and self.speech_acc >= self.min_speech_s:
                    self.speaking = True
                    events.append(VadEvent("start", self.t, duration=self.speech_acc))
            else:
                self.silence_acc += WINDOW_S
                self.speech_acc = 0.0
                if self.speaking and self.silence_acc >= self.min_silence_s:
                    self.speaking = False
                    events.append(VadEvent("end", self.t, duration=self.silence_acc))
        return events


# ---- the agent's last message --------------------------------------------------------

_TAG = re.compile(r"<[^>]+>")


@lru_cache(maxsize=4)
def _ground_truth(path: str) -> dict[str, Any]:
    import json

    return json.loads(Path(path).read_text(encoding="utf-8"))


def run_dataset_truth(argv: list[str] | None = None) -> Path:
    """``ground_truth.json`` of the ``--dataset`` directory on this process's command line."""
    argv = sys.argv if argv is None else argv
    for i, arg in enumerate(argv):
        if arg == "--dataset" and i + 1 < len(argv):
            return Path(argv[i + 1]) / "ground_truth.json"
        if arg.startswith("--dataset="):
            return Path(arg.split("=", 1)[1]) / "ground_truth.json"
    raise RuntimeError("agent_text=dataset needs `run --dataset <dir>` on the command line")


def agent_lines(path: str | None, conversation_id: str, speaker: int) -> list[tuple[float, str]]:
    """The other channel's spoken lines as (end time, text), in end-time order."""
    if not path:
        return []
    if path == "dataset":
        path = str(run_dataset_truth())
    conversation = _ground_truth(str(path)).get(str(conversation_id))
    if conversation is None:
        raise KeyError(f"agent_text: conversation {conversation_id} not in {path}")
    lines = []
    for item in conversation["items"]:
        if item["channel"] == speaker or item["kind"] not in ("turn", "barge_in"):
            continue
        text = " ".join(segment["text"] for segment in item.get("segments") or []) or item["text"]
        text = " ".join(_TAG.sub(" ", text).split())
        if text:
            lines.append((float(item["end_s"]), text))
    return sorted(lines)


# ---- the adapter -----------------------------------------------------------------------


@dataclass
class _Wait:
    """One end-of-speech waiting on its endpointing delay."""

    eos_s: float
    speech_end_s: float
    handle: Any = None
    record: dict[str, Any] = field(default_factory=dict)
    commit_s: float | None = None


class LiveKitTurn:
    def __init__(self, config: dict[str, Any], *, detector_factory: DetectorFactory | None = None,
                 vad_factory: VadFactory | None = None) -> None:
        self.config = {**DEFAULT_CONFIG, **config}
        if self.config["version"] not in VERSIONS:
            raise ValueError(f"version must be one of {VERSIONS}, got {self.config['version']!r}")
        if self.config["resampler"] not in ("decimator", "livekit"):
            raise ValueError(f"resampler must be 'decimator' or 'livekit', got {self.config['resampler']!r}")
        if not 0 <= float(self.config["min_delay"]) <= float(self.config["max_delay"]):
            raise ValueError("need 0 <= min_delay <= max_delay")
        self.live = self.config["version"] == "v1"
        self._detector_factory = detector_factory or SdkDetector
        self._vad_factory = vad_factory or sdk_vad
        self._detector: Detector | None = None
        self._conversation: tuple[str, int] | None = None

    def begin_channel(self, conversation_id: str, speaker: int, artifacts_dir: Path | None = None) -> bool:
        self._conversation = (str(conversation_id), int(speaker))
        return True

    def reset(self, sample_rate: int) -> None:
        self._close()
        self._decimate = None
        self._sample_rate = int(sample_rate)
        self._resampler = "none" if self._sample_rate == MODEL_SR else "livekit"
        decimate = self._sample_rate > MODEL_SR and self._sample_rate % MODEL_SR == 0
        if self.config["resampler"] == "decimator" and decimate:
            self._decimate = Decimator(self._sample_rate // MODEL_SR)
            self._sample_rate = MODEL_SR
            self._resampler = "decimator"
        predict, resample = self._vad_factory(self._sample_rate)
        c = self.config
        self._vad = VadLoop(predict, resample, activation=c["vad_activation_threshold"],
                            deactivation=c["vad_deactivation_threshold"], min_speech_s=c["vad_min_speech_s"],
                            min_silence_s=c["vad_min_silence_s"])
        self._lines = []
        if self.live and c["agent_text"] and self._conversation:
            self._lines = agent_lines(c["agent_text"], *self._conversation)
        self._detector = self._detector_factory(c)
        self._speaking = False
        self._turn_open = False
        self._pending: tuple[Any, dict[str, Any]] | None = None
        self._wait: _Wait | None = None
        self._sent: deque[tuple[float, np.ndarray]] = deque(maxlen=16)
        self._predictions: list[dict[str, Any]] = []
        self._t_pushed = 0.0
        self._wall0: float | None = None
        self._max_slip_ms = 0.0
        self._slip_events = 0

    def push(self, frame: np.ndarray, t_end_s: float) -> list[Event]:
        if self._detector is None:
            raise RuntimeError("reset(sample_rate) must be called before push()")
        try:
            if self.live:
                self._check_pacing(t_end_s)
            if self._decimate is not None:
                frame = self._decimate(frame)
            pcm = np.round(np.clip(frame, -1.0, 1.0) * 32767.0).astype(np.int16)
            self._t_pushed = t_end_s
            self._detector.push(pcm, self._sample_rate)
            self._sent.append((t_end_s, pcm))
            events: list[Event] = []
            for vad_event in self._vad.push(pcm):
                events.extend(self._on_vad(vad_event))
            events.extend(self._resolve_wait(self._vad.t, t_end_s))
            return events
        except BaseException:
            self._close()
            raise

    def flush(self, t_end_s: float) -> list[Event]:
        try:
            wait = self._wait
            if wait is None:
                return []
            if wait.commit_s is None:
                prediction = self._detector.result(wait.handle, self._timeout_left(wait, t_end_s))
                if prediction is None:
                    wait.record["outcome"] = "audio ended before the prediction"
                    return []
                self._decide(wait, prediction, t_end_s)
            return self._resolve_wait(t_end_s, t_end_s)
        finally:
            self._close()

    def diagnostics(self) -> dict[str, Any]:
        return {
            "version": self.config["version"],
            "endpointing": {"min_delay": self.config["min_delay"], "max_delay": self.config["max_delay"]},
            "resampler": self._resampler,
            "vad_windows": self._vad.windows,
            "predictions": self._predictions,
            "agent_text": bool(self._lines),
            **({"pacing": self._pacing()} if self.live else {}),
        }

    def _pacing(self) -> dict[str, Any]:
        void_ms = service_bridge.caller().VOID_SLIP_MS
        return {"max_slip_ms": round(self._max_slip_ms, 2), "slip_events": self._slip_events,
                "void_threshold_ms": void_ms, "pacing_void": self._max_slip_ms > void_ms}

    def _on_vad(self, ev: VadEvent) -> list[Event]:
        events: list[Event] = []
        if ev.kind == "done":
            if ev.raw_speech > 0.0 and self._speaking and self._pending is not None:
                self._pending[1]["outcome"] = "cancelled (speech)"
                self._pending = None
                self._detector.cancel()
            if ev.raw_silence >= PREDICT_SILENCE_S and self._speaking and self._pending is None:
                self._request(ev.t)
        elif ev.kind == "start":
            events.extend(self._resolve_wait(ev.t, self._t_pushed))
            if not self._turn_open:
                self._turn_open = True
                self._detector.start_of_turn(max(0.0, self._t_pushed - (ev.t - ev.duration)))
            self._speaking = True
            if self._pending is not None:
                self._pending[1]["outcome"] = "cancelled (speech)"
                self._pending = None
            self._detector.cancel()
            if self._wait is not None:
                self._wait.record["outcome"] = "user resumed"
                self._wait = None
            events.append(Event("interruption", min(ev.t, self._t_pushed)))
        elif ev.kind == "end":
            self._speaking = False
            wait = self._wait = _Wait(eos_s=ev.t, speech_end_s=ev.t - ev.duration)
            if self._pending is not None:
                wait.handle, wait.record = self._pending
                self._pending = None
            else:
                wait.record = {"requested_s": None}
                self._predictions.append(wait.record)
            wait.record.update(eos_s=round(wait.eos_s, 4), speech_end_s=round(wait.speech_end_s, 4))
            if wait.handle is None:
                self._decide(wait, None, ev.t)
            elif not self.live:
                self._decide(wait, self._detector.result(wait.handle, None), ev.t)
        return events

    def _request(self, t: float) -> None:
        text = None
        for end_s, line in self._lines:
            if end_s <= self._t_pushed:
                text = line
        record: dict[str, Any] = {"requested_s": round(t, 4), "agent_text": text}
        self._predictions.append(record)
        self._pending = (self._detector.request(text), record)

    def _timeout_left(self, wait: _Wait, t_now: float) -> float:
        return float(self.config["prediction_timeout_s"]) - (t_now - wait.eos_s)

    def _decide(self, wait: _Wait, prediction: Prediction | None, t_arrived: float) -> None:
        delay = float(self.config["min_delay"])
        if prediction is not None:
            override = self.config["unlikely_threshold"]
            threshold = float(override) if override is not None else prediction.threshold
            wait.record.update(probability=round(prediction.probability, 6), threshold=threshold,
                               model_threshold=prediction.threshold, backchannel=prediction.backchannel,
                               inference_ms=_ms(prediction.inference_s), wall_ms=_ms(prediction.wall_s))
            if threshold is not None and prediction.probability < threshold:
                delay = float(self.config["max_delay"])
        elif wait.handle is not None:
            wait.record["timed_out"] = True
            self._detector.cancel()
        arrived = max(t_arrived, wait.eos_s) if self.live else wait.eos_s
        wait.commit_s = max(wait.speech_end_s + delay, arrived)
        wait.record.update(delay_s=delay, commit_s=round(wait.commit_s, 4))

    def _resolve_wait(self, t_vad: float, t_heard: float) -> list[Event]:
        """Give the waiting end of speech its commit time once its prediction is
        in (or timed out); commit once the VAD has passed it without new speech."""
        wait = self._wait
        if wait is None:
            return []
        if wait.commit_s is None:
            prediction = self._detector.result(wait.handle, 0)
            if prediction is not None:
                self._decide(wait, prediction, t_heard)
            elif self._timeout_left(wait, t_heard) <= 0:
                self._decide(wait, None, t_heard)
        if wait.commit_s is None or wait.commit_s > min(t_vad, t_heard):
            return []
        wait.record["outcome"] = "committed"
        self._wait = None
        self._turn_open = False
        self._flush_at(wait.commit_s)
        return [Event("eot", min(wait.commit_s, t_heard))]

    def _flush_at(self, commit_s: float) -> None:
        """Flush the detector as of ``commit_s``: the audio it already has from
        after the commit goes back in, as it would arrive after a session's flush."""
        self._detector.flush()
        for t_end_s, pcm in self._sent:
            if t_end_s > commit_s:
                cut = max(0, round((commit_s - (t_end_s - FRAME_S)) / FRAME_S * len(pcm)))
                self._detector.push(pcm[cut:], self._sample_rate)

    def _check_pacing(self, t_end_s: float) -> None:
        """``cascade_flux``'s pacing: the push's lateness against the channel's
        wall-clock schedule (origin = its first push) is recorded, and audio
        running ahead of wall-clock time is refused."""
        now = time.monotonic()
        if self._wall0 is None:
            self._wall0 = now - t_end_s
        ahead = t_end_s - (now - self._wall0)
        self._max_slip_ms = max(self._max_slip_ms, -ahead * 1000.0)
        if -ahead * 1000.0 > service_bridge.caller().SLIP_WARN_MS:
            self._slip_events += 1
        if ahead > float(self.config["max_ahead_s"]):
            raise RuntimeError(f"{CLOUD_MODEL_NAME} requires real-time pacing (run with --realtime): "
                               f"audio is {ahead:.2f}s ahead of wall-clock time")

    def _close(self) -> None:
        detector, self._detector = self._detector, None
        if detector is not None:
            detector.close()


def _ms(seconds: float | None) -> float | None:
    return None if seconds is None else round(seconds * 1000.0, 1)


# ---- registry hooks -------------------------------------------------------------------


def build(config: dict[str, Any]) -> LiveKitTurn:
    unknown = set(config) - set(DEFAULT_CONFIG)
    if unknown:
        raise KeyError(f"unknown livekit_turn config keys: {sorted(unknown)}; known: {sorted(DEFAULT_CONFIG)}")
    return LiveKitTurn(config)


def provenance(config: dict[str, Any]) -> dict[str, Any]:
    """Package versions and the sha256 of the native library that carries the
    v1.1-mini weights and the VAD, plus the decision rule's settings."""
    from importlib import metadata

    info: dict[str, Any] = {
        "provider": "livekit",
        "model": "turn-detector-v1 (v1.1, LiveKit Inference)" if config.get("version") == "v1"
        else "turn-detector-v1-mini (v1.1-mini, local)",
        "settings": {k: config.get(k) for k in DEFAULT_CONFIG if k != "env_file"},
        "agent_text": ("last line of the other channel from "
                       + ("the run dataset's ground_truth.json" if config.get("agent_text") == "dataset"
                          else "ground_truth.json"))
        if config.get("agent_text") and config.get("version") == "v1" else None,
        "event_mapping": {"turn committed": "eot", "VAD start of speech": "interruption (speech-start semantics)"},
        "decision_rule": "livekit-agents AgentSession without STT (voice/audio_recognition.py)",
        "requires_realtime": config.get("version") == "v1",
        "libraries": {},
    }
    for name in ("livekit-agents", "livekit-local-inference", "livekit"):
        try:
            info["libraries"][name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            info["libraries"][name] = None
    try:
        import hashlib

        from livekit import local_inference

        native = sorted(Path(local_inference.__file__).parent.glob("_native*"))
        native = [p for p in native if p.suffix in (".so", ".pyd", ".dylib")]
        if native:
            info["native_library"] = {"file": native[0].name,
                                      "sha256": hashlib.sha256(native[0].read_bytes()).hexdigest()}
    except ImportError:
        info["native_library"] = None
    return info
