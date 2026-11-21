"""livekit_turn: the AgentSession decision rule against a fake detector and an
energy VAD (no model, no network); the SDK-backed path when the
``livekit-turn`` extra is installed."""

from __future__ import annotations

import asyncio
import importlib.util
import json
import os
from pathlib import Path

import numpy as np
import pytest

from turn_taking_bench.adapters import build_model, livekit_turn, model_names, resolve_config
from turn_taking_bench.adapters.livekit_turn import WINDOW_S, LiveKitTurn, Prediction
from turn_taking_bench.runner import stream_speaker

SR = 16_000
THRESHOLD = 0.25


class FakeDetector:
    """Scripted P(end of turn) per request. ``arrive_after`` > 0 makes each
    prediction arrive only after that many more pushes (a live service);
    ``None`` in the script never arrives."""

    def __init__(self, probabilities, arrive_after: int = 0) -> None:
        self.probabilities = list(probabilities)
        self.arrive_after = arrive_after
        self.pushes = 0
        self.requests: list[str | None] = []
        self.turn_starts: list[float] = []
        self.cancels = self.flushes = 0
        self.closed = False
        self._due: dict[int, int] = {}

    def __call__(self, config):
        return self

    def push(self, pcm, sample_rate):
        assert pcm.dtype == np.int16 and sample_rate == SR and len(pcm) == SR // 50
        self.pushes += 1

    def start_of_turn(self, elapsed_s):
        self.turn_starts.append(elapsed_s)

    def request(self, agent_text):
        self.requests.append(agent_text)
        handle = len(self.requests) - 1
        self._due[handle] = self.pushes + self.arrive_after
        return handle

    def result(self, handle, timeout_s):
        probability = self.probabilities[handle]
        if probability is None or (timeout_s is not None and self.pushes < self._due[handle]):
            return None
        return Prediction(probability=probability, threshold=THRESHOLD, inference_s=0.01)

    def cancel(self):
        self.cancels += 1

    def flush(self):
        self.flushes += 1

    def close(self):
        self.closed = True


def energy_vad(sample_rate):
    assert sample_rate == SR  # 16 kHz needs no resampler, as in inference.VAD
    return (lambda window: 0.9 if np.sqrt(np.mean((window / 32768.0) ** 2)) > 0.01 else 0.0), None


def audio(total_s: float, *speech: tuple[int, int]) -> np.ndarray:
    """Silence with tone bursts on whole 32 ms VAD windows: (first, last) window, 1-based."""
    x = np.zeros(int(total_s * SR), dtype=np.float32)
    for first, last in speech:
        x[(first - 1) * 512 : last * 512] = 0.1
    return x


def run(detector, samples, realtime=False, conversation=None, **config):
    model = LiveKitTurn(config, detector_factory=detector, vad_factory=energy_vad)
    if conversation is not None:
        model.begin_channel(*conversation)
    return stream_speaker(model, samples, SR, realtime=realtime)  # causality checked by the runner


# Speech on windows 17..62 = 0.512..1.984 s. VAD start of speech at window 18 (two
# windows >= 0.05 s); end of speech and the prediction request at window 70
# (8 silent windows = 0.256 s; 7 before it = 0.224 s >= 0.2 s).
SPEECH = (17, 62)
SPEECH_END = 62 * WINDOW_S
EOS = 70 * WINDOW_S


def test_likely_end_commits_after_min_delay():
    detector = FakeDetector([0.9])
    out = run(detector, audio(4.0, SPEECH))

    assert [(e.kind, round(e.commit_time_s, 4)) for e in out.events] == [
        ("interruption", round(18 * WINDOW_S, 4)), ("eot", round(SPEECH_END + 0.3, 4))]
    assert detector.requests == [None] and detector.flushes == 1 and detector.closed
    # the turn started 0.064 s of speech before the start was detected, plus the frame lag
    assert detector.turn_starts and 0.064 <= detector.turn_starts[0] < 0.064 + 0.02 + 1e-9
    (record,) = out.diagnostics["predictions"]
    assert record["requested_s"] == round(EOS, 4) and record["eos_s"] == round(EOS, 4)
    assert record["delay_s"] == 0.3 and record["outcome"] == "committed"


def test_unlikely_end_waits_max_delay_and_resumed_speech_cancels_it():
    # pause after the first phrase (P below threshold), speech resumes 1 s later,
    # then a likely end
    detector = FakeDetector([0.1, 0.9])
    out = run(detector, audio(6.0, SPEECH, (94, 125)))

    eots = [e.commit_time_s for e in out.events if e.kind == "eot"]
    assert eots == [pytest.approx(125 * WINDOW_S + 0.3)]
    first, second = out.diagnostics["predictions"]
    assert first["delay_s"] == 2.5 and first["outcome"] == "user resumed"
    assert second["outcome"] == "committed"
    assert len(detector.turn_starts) == 1  # one user turn across the pause
    assert detector.flushes == 1


def test_unlikely_end_commits_at_max_delay_without_new_speech():
    out = run(FakeDetector([0.1]), audio(5.0, SPEECH))
    assert [e.commit_time_s for e in out.events if e.kind == "eot"] == [pytest.approx(SPEECH_END + 2.5)]


def test_speech_after_the_request_cancels_it_and_a_new_one_follows():
    # with 0.5 s min silence the request (window 70) comes before end of speech; one
    # speech window (72) is too short to restart speech but cancels the request
    detector = FakeDetector([0.9, 0.9])
    out = run(detector, audio(4.0, SPEECH, (72, 72)), vad_min_silence_s=0.5)
    first, second = out.diagnostics["predictions"]
    assert first["requested_s"] == round(EOS, 4) and first["outcome"] == "cancelled (speech)"
    assert detector.cancels >= 1 and len(detector.requests) == 2
    # 0.2 s of new silence for the second request (window 80), 0.5 s for end of speech (88)
    assert second["requested_s"] == round(80 * WINDOW_S, 4) and second["eos_s"] == round(88 * WINDOW_S, 4)
    # speech end + 0.3 s falls before the end of speech, so the turn commits at end of speech
    assert [e.commit_time_s for e in out.events if e.kind == "eot"] == [pytest.approx(88 * WINDOW_S)]


def test_audio_ending_inside_the_delay_commits_nothing():
    out = run(FakeDetector([0.1]), audio(3.0, SPEECH))
    assert [e.kind for e in out.events] == ["interruption"]


def test_live_prediction_latency_counts_and_a_lost_prediction_times_out():
    # arrives 15 pushes (0.3 s) after the request: later than speech end + 0.3 s
    late = FakeDetector([0.9], arrive_after=15)
    out = run(late, audio(4.0, SPEECH), version="v1", max_ahead_s=1e9)
    (eot,) = [e.commit_time_s for e in out.events if e.kind == "eot"]
    assert eot > SPEECH_END + 0.3 and eot >= EOS + 0.3 - 0.02

    lost = FakeDetector([None])
    out = run(lost, audio(4.0, SPEECH), version="v1", max_ahead_s=1e9)
    (eot,) = [e.commit_time_s for e in out.events if e.kind == "eot"]
    assert eot == pytest.approx(EOS + 1.0, abs=0.021)  # timeout, then min_delay already elapsed
    record = out.diagnostics["predictions"][0]
    assert record["timed_out"] is True and record["delay_s"] == 0.3 and lost.cancels >= 1


def test_48k_input_is_decimated_to_16k_unless_the_sdk_resamples():
    samples = np.repeat(audio(4.0, SPEECH), 3)  # 48 kHz, same timing
    detector = FakeDetector([0.9])
    model = LiveKitTurn({}, detector_factory=detector, vad_factory=energy_vad)
    out = stream_speaker(model, samples, 48_000)
    assert [e.kind for e in out.events] == ["interruption", "eot"]  # FakeDetector checks it got 16 kHz
    # the FIR (1 ms delay) can carry the burst edge into the next VAD window
    assert SPEECH_END + 0.3 <= out.events[1].commit_time_s <= SPEECH_END + 0.3 + WINDOW_S + 1e-9

    rates = []
    model = LiveKitTurn({"resampler": "livekit"}, detector_factory=lambda c: FakeDetector([]),
                        vad_factory=lambda rate: rates.append(rate) or (lambda w: 0.0, lambda pcm: pcm[::3]))
    model.reset(48_000)
    assert rates == [48_000]
    with pytest.raises(ValueError, match="multiple of 16000"):
        LiveKitTurn({}, detector_factory=FakeDetector([]), vad_factory=energy_vad).reset(44_100)


def test_live_version_refuses_without_realtime_pacing():
    detector = FakeDetector([])
    with pytest.raises(RuntimeError, match="--realtime"):
        run(detector, audio(3.0), version="v1")
    assert detector.closed and detector.pushes < 40


def test_agent_text_is_the_other_channels_last_finished_line(tmp_path):
    truth = {"c1": {"items": [
        {"channel": 2, "kind": "turn", "end_s": 0.4, "text": "x",
         "segments": [{"text": "How can I help?"}]},
        {"channel": 1, "kind": "turn", "end_s": 0.45, "text": "the caller's own line", "segments": []},
        {"channel": 2, "kind": "turn", "end_s": 0.5, "text": "Your number, <break time=\"0.5s\"/> please.",
         "segments": []},
        {"channel": 2, "kind": "turn", "end_s": 9.0, "text": "later line", "segments": []},
    ]}}
    path = tmp_path / "ground_truth.json"
    path.write_text(json.dumps(truth), encoding="utf-8")
    detector = FakeDetector([0.9])
    run(detector, audio(4.0, SPEECH), conversation=("c1", 1), agent_text=str(path), version="v1", max_ahead_s=1e9)
    assert detector.requests == ["Your number, please."]
    mini = FakeDetector([0.9])  # v1.1-mini reads audio only
    run(mini, audio(4.0, SPEECH), conversation=("c1", 1), agent_text=str(path))
    assert mini.requests == [None]


def test_config_and_registry():
    assert {livekit_turn.MINI_MODEL_NAME, livekit_turn.CLOUD_MODEL_NAME} <= set(model_names())
    assert resolve_config(livekit_turn.CLOUD_MODEL_NAME)["version"] == "v1"
    assert resolve_config(livekit_turn.MINI_MODEL_NAME)["version"] == "v1-mini"
    with pytest.raises(KeyError, match="unknown livekit_turn config"):
        build_model(livekit_turn.MINI_MODEL_NAME, {"threshold": 0.5})
    with pytest.raises(ValueError, match="version"):
        LiveKitTurn({"version": "v2"})
    with pytest.raises(ValueError, match="min_delay"):
        LiveKitTurn({"min_delay": 3.0, "max_delay": 1.0})
    info = livekit_turn.provenance(resolve_config(livekit_turn.CLOUD_MODEL_NAME))
    assert info["requires_realtime"] is True and "env_file" not in info["settings"]


def test_credentials_from_env_file_never_leak(tmp_path, monkeypatch):
    for name in ("LIVEKIT_API_KEY", "LIVEKIT_API_SECRET", "LIVEKIT_INFERENCE_URL"):
        monkeypatch.delenv(name, raising=False)
    env = tmp_path / ".env"
    env.write_text("# comment\nexport LIVEKIT_API_KEY='key-not-real'\nLIVEKIT_API_SECRET=\"secret-not-real\"\n",
                   encoding="utf-8")
    assert livekit_turn.read_credentials(env) == {"LIVEKIT_API_KEY": "key-not-real",
                                                  "LIVEKIT_API_SECRET": "secret-not-real"}
    env.write_text("LIVEKIT_API_KEY=key-not-real\n", encoding="utf-8")
    with pytest.raises(RuntimeError, match="LIVEKIT_API_SECRET not set") as error:
        livekit_turn.read_credentials(env)
    assert "key-not-real" not in str(error.value)


# ---- the SDK-backed path (needs `uv sync --extra livekit-turn` and real speech) --------
# Silero does not switch on synthetic tones, so these read caller speech from the public
# dataset (Hugging Face cekura/turn-taking-bench) when TURN_TAKING_BENCH_PUBLIC_DATASET
# names its downloaded folder, and skip otherwise.

PUBLIC = os.environ.get("TURN_TAKING_BENCH_PUBLIC_DATASET")
needs_sdk_and_speech = pytest.mark.skipif(
    importlib.util.find_spec("livekit") is None or not PUBLIC,
    reason="livekit-turn extra or TURN_TAKING_BENCH_PUBLIC_DATASET absent")


def caller_speech(conversation_id: str = "9061", seconds: float = 16.0) -> np.ndarray:
    """The first seconds of a public conversation's caller channel at 16 kHz."""
    import io

    import pyarrow.parquet as pq
    import soundfile as sf

    from turn_taking_bench.adapters.cascade_flux import Decimator

    for shard in sorted(Path(PUBLIC).glob("*.parquet")):
        table = pq.read_table(shard, columns=["conversation_id", "speaker_1_audio"])
        for cid, audio in zip(table["conversation_id"].to_pylist(), table["speaker_1_audio"].to_pylist()):
            if cid == conversation_id:
                x, rate = sf.read(io.BytesIO(audio["bytes"]), dtype="float32")
                x = x[: int(seconds * rate)]
                return Decimator(rate // SR)(x).astype(np.float32) if rate != SR else x
    raise KeyError(conversation_id)


@needs_sdk_and_speech
def test_vad_loop_matches_the_sdk_vad_window_for_window():
    from livekit import rtc
    from livekit.agents import inference, vad

    pcm = np.round(np.clip(caller_speech(), -1, 1) * 32767).astype(np.int16)
    frame = int(0.02 * SR)

    async def sdk_events():
        stream = inference.VAD().stream()
        for i in range(0, len(pcm) - frame + 1, frame):
            stream.push_frame(rtc.AudioFrame(data=pcm[i : i + frame].tobytes(), sample_rate=SR,
                                             num_channels=1, samples_per_channel=frame))
        stream.end_input()
        probabilities, changes = [], []
        async for event in stream:
            if event.type == vad.VADEventType.INFERENCE_DONE:
                probabilities.append(event.probability)
            elif event.type in (vad.VADEventType.START_OF_SPEECH, vad.VADEventType.END_OF_SPEECH):
                changes.append((event.type.value, event.samples_index))
        await stream.aclose()
        return probabilities, changes

    sdk_probabilities, sdk_changes = asyncio.run(sdk_events())

    predict, resample = livekit_turn.sdk_vad(SR)  # 16 kHz: no resampler on either side
    seen: list[float] = []
    loop = livekit_turn.VadLoop(lambda w: seen.append(predict(w)) or seen[-1], resample, activation=0.5,
                                deactivation=None, min_speech_s=0.05, min_silence_s=0.25)
    changes = []
    for i in range(0, len(pcm) - frame + 1, frame):
        for event in loop.push(pcm[i : i + frame]):
            if event.kind != "done":
                changes.append((f"{event.kind}_of_speech", round(event.t * SR)))

    assert seen == sdk_probabilities
    assert changes == sdk_changes and len(changes) >= 4


@needs_sdk_and_speech
def test_mini_runs_through_the_sdk_and_repeats_exactly():
    from livekit.local_inference import EOT_THRESHOLDS

    speech = caller_speech()
    runs = []
    for _ in range(2):
        model = build_model(livekit_turn.MINI_MODEL_NAME, resolve_config(livekit_turn.MINI_MODEL_NAME))
        runs.append(stream_speaker(model, speech, SR))
    first, second = runs
    predictions = [p for p in first.diagnostics["predictions"] if "probability" in p]
    assert predictions and any(e.kind == "eot" for e in first.events)
    for p in predictions:
        assert 0.0 <= p["probability"] <= 1.0 and p["threshold"] == pytest.approx(EOT_THRESHOLDS["en"])
    assert first.events == second.events
    assert [p.get("probability") for p in first.diagnostics["predictions"]] == \
        [p.get("probability") for p in second.diagnostics["predictions"]]


class FakeInference:
    """LiveKit Inference's /eot websocket on localhost: session_created with a
    threshold, then one eot_prediction per inference_start."""

    def __init__(self, probability: float = 0.8, threshold: float = 0.3, status: int | None = None) -> None:
        self.probability, self.threshold, self.status = probability, threshold, status
        self.authorized: list[bool] = []
        self.agent_texts: list[list[str]] = []
        self.turn_samples: list[int] = []
        self.audio_samples = 0

    async def handler(self, request):
        from aiohttp import WSMsgType, web
        from livekit.protocol.agent_pb import agent_inference as ai

        self.authorized.append(request.headers.get("Authorization", "").startswith("Bearer "))
        if self.status is not None:
            return web.Response(status=self.status, text="LLM token credit quota exceeded")
        ws = web.WebSocketResponse()
        await ws.prepare(request)
        context: list[str] = []
        async for message in ws:
            if message.type != WSMsgType.BINARY:
                continue
            client = ai.ClientMessage()
            client.ParseFromString(message.data)
            reply = ai.ServerMessage()
            kind = client.WhichOneof("message")
            if kind == "session_create":
                reply.session_created.default_thresholds["en"] = self.threshold
                reply.session_created.default_threshold = self.threshold
            elif kind == "input_audio":
                self.audio_samples += client.input_audio.num_samples
                continue
            elif kind == "eot_input_chat_context":
                context = [c.text for m in client.eot_input_chat_context.messages for c in m.content]
                continue
            elif kind == "inference_start":
                self.agent_texts.append(context)
                self.turn_samples.append(client.inference_start.turn_samples)
                reply.request_id = client.inference_start.request_id
                reply.eot_prediction.probability = self.probability
            else:
                continue
            await ws.send_bytes(reply.SerializeToString())
        return ws

    def start(self) -> str:
        import threading

        from aiohttp import web

        self.loop = asyncio.new_event_loop()
        app = web.Application()
        app.router.add_get("/eot", self.handler)
        self.runner = web.AppRunner(app)
        self.loop.run_until_complete(self.runner.setup())
        site = web.TCPSite(self.runner, "127.0.0.1", 0)
        self.loop.run_until_complete(site.start())
        port = site._server.sockets[0].getsockname()[1]
        threading.Thread(target=self.loop.run_forever, daemon=True).start()
        return f"http://127.0.0.1:{port}"

    def stop(self) -> None:
        asyncio.run_coroutine_threadsafe(self.runner.cleanup(), self.loop).result(timeout=10)
        self.loop.call_soon_threadsafe(self.loop.stop)


@needs_sdk_and_speech
def test_v1_1_through_the_sdk_cloud_transport_against_a_local_fake(monkeypatch):
    server = FakeInference()
    monkeypatch.setenv("LIVEKIT_INFERENCE_URL", server.start())
    monkeypatch.setenv("LIVEKIT_API_KEY", "key-not-real")
    monkeypatch.setenv("LIVEKIT_API_SECRET", "secret-not-real-but-long-enough-for-hs256")
    try:
        config = resolve_config(livekit_turn.CLOUD_MODEL_NAME, {"agent_text": str(Path(PUBLIC) / "ground_truth.json")})
        model = build_model(livekit_turn.CLOUD_MODEL_NAME, config)
        model.begin_channel("9061", 1)
        # live: paced in real time, so replies land at the audio time they would in a session
        out = stream_speaker(model, caller_speech(seconds=6.5), SR, realtime=True)
    finally:
        server.stop()

    answered = [p for p in out.diagnostics["predictions"] if "probability" in p]
    assert answered and all(p["probability"] == pytest.approx(0.8) and p["threshold"] == 0.3 for p in answered)
    assert server.authorized and all(server.authorized)
    greeting = livekit_turn.agent_lines(config["agent_text"], "9061", 1)[0][1]
    assert server.agent_texts and server.agent_texts[0] == [greeting]  # the agent's last message, as text
    assert all(n > 0 for n in server.turn_samples)
    assert server.audio_samples > 6 * SR
    assert any(e.kind == "eot" for e in out.events)


@needs_sdk_and_speech
def test_v1_1_out_of_credit_fails_the_channel_instead_of_scoring_mini(monkeypatch):
    server = FakeInference(status=429)
    monkeypatch.setenv("LIVEKIT_INFERENCE_URL", server.start())
    monkeypatch.setenv("LIVEKIT_API_KEY", "key-not-real")
    monkeypatch.setenv("LIVEKIT_API_SECRET", "secret-not-real-but-long-enough-for-hs256")
    try:
        model = build_model(livekit_turn.CLOUD_MODEL_NAME,
                            resolve_config(livekit_turn.CLOUD_MODEL_NAME, {"max_ahead_s": 1e9}))
        with pytest.raises(RuntimeError, match="degraded") as error:
            stream_speaker(model, caller_speech(), SR)
    finally:
        server.stop()
    assert server.authorized and "secret-not-real" not in str(error.value)
