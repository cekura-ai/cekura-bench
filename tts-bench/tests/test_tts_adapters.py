"""Protocol handling that decides a timing: which server message ends an utterance, which one acknowledges a cancel, what goes on the wire."""

from __future__ import annotations

import asyncio
import base64
import json
import time
from collections import deque
from urllib.parse import urlsplit

import pytest
import websockets
from aiohttp import web

from tts_bench import corpus
from tts_bench.adapters import heygen
from tts_bench.adapters.base import AdapterError, TTSConfig, is_refusal
from tts_bench.adapters.boson_live import ACCOUNT_REFUSALS, BosonLiveAdapter
from tts_bench.adapters.deepgram_flux import DeepgramFluxAdapter
from tts_bench.adapters.elevenlabs_dialogue import ElevenLabsDialogueAdapter
from tts_bench.adapters.elevenlabs_dialogue_multi import ElevenLabsDialogueMultiAdapter
from tts_bench.adapters.heygen import HeyGenTTSAdapter, wait_for_room
from tts_bench.common.events import Clock, EventLog
from tts_bench.registry import BOSON_DEFAULT, NADINE, PROVIDERS, lineup
from tts_bench.runner import RunSpec, Runner
from tts_bench.probes import OneShot, Repeat, StreamedInput, _verdict


def adapter(cls, model: str, voice: str):
    clock = Clock()
    instance = cls(TTSConfig(model=model, voice=voice), "unused", EventLog(clock), clock)
    sent: list[dict] = []

    async def capture(payload):
        sent.append(payload)

    instance._send_json = capture
    return instance, sent


class TestDeepgramFlux:
    async def test_the_early_flushed_does_not_end_the_turn_speech_metadata_does(self):
        flux, _ = adapter(DeepgramFluxAdapter, "flux-haley-en", "flux-haley-en")
        synthesis = await flux.open_context("main")
        await flux.send("main", "Hello there.")
        await flux.finish("main")
        flux._on_message({"type": "SpeechStarted", "speech_id": "s"})
        flux._on_message({"type": "Flushed", "speech_id": "s"})
        assert not synthesis.done.is_set()
        flux._on_binary(b"\x01\x00" * 480)
        flux._on_message({"type": "SpeechMetadata", "speech_id": "s", "audio_duration_ms": 20})
        assert synthesis.done.is_set() and synthesis.meta["audio_duration_ms"] == 20

    async def test_interrupt_is_the_cancel_and_speech_interrupted_acknowledges_it(self):
        flux, sent = adapter(DeepgramFluxAdapter, "flux-haley-en", "flux-haley-en")
        synthesis = await flux.open_context("main")
        await flux.send("main", "A long answer.")
        await flux.cancel("main")
        assert sent[-1] == {"type": "Interrupt"}
        flux._on_message({"type": "SpeechInterrupted", "audio_played_ms": 880})
        assert synthesis.t_cancel_ack is not None and synthesis.done.is_set()

    def test_the_url_is_v2(self):
        flux, _ = adapter(DeepgramFluxAdapter, "flux-haley-en", "flux-haley-en")
        assert flux.url.startswith("wss://api.deepgram.com/v2/speak?model=flux-haley-en")


class TestElevenLabsDialogue:
    async def test_the_whole_text_goes_in_one_flushed_frame(self):
        dialogue, sent = adapter(ElevenLabsDialogueAdapter, "eleven_v3_conversational", "v")
        await dialogue.open_context("main")
        await dialogue.send("main", "Thanks for calling. ")
        await dialogue.send("main", "How can I help?")
        assert sent == []
        await dialogue.finish("main")
        assert sent == [{"inputs": [{"text": "Thanks for calling. How can I help?", "voice_id": "v"}], "flush": True}]

    async def test_the_turn_ends_on_its_final_audio_marker(self):
        dialogue, _ = adapter(ElevenLabsDialogueAdapter, "eleven_v3_conversational", "v")
        synthesis = await dialogue.open_context("main")
        dialogue._on_message({"audio": "AAAA"})
        assert not synthesis.done.is_set()
        dialogue._on_message({"is_final_audio_for_turn": True})
        assert synthesis.done.is_set() and synthesis.pcm

    def test_what_the_protocol_cannot_do_is_declared(self):
        reason = ElevenLabsDialogueAdapter.unsupported_reason(TTSConfig("eleven_v3_conversational", "v"), ("streamed_input",))
        assert reason == "elevenlabs-dialogue has no streamed input"
        assert not ElevenLabsDialogueAdapter.supports_cancel and not ElevenLabsDialogueAdapter.supports_continuation


class TestElevenLabsDialogueMulti:
    async def test_text_goes_in_pieces_per_context_and_the_flush_ends_input(self):
        multi, sent = adapter(ElevenLabsDialogueMultiAdapter, "eleven_v4_turbo", "v")
        await multi.open_context("a")
        await multi.send("a", "Thanks for ")
        await multi.send("a", "calling.")
        await multi.finish("a")
        assert sent == [
            {"context_id": "a", "voices": ["v"]},
            {"context_id": "a", "inputs": [{"text": "Thanks for ", "voice_id": "v"}]},
            {"context_id": "a", "inputs": [{"text": "calling.", "voice_id": "v"}]},
            {"context_id": "a", "flush": True},
        ]

    async def test_audio_and_the_end_of_turn_are_routed_by_context(self):
        multi, _ = adapter(ElevenLabsDialogueMultiAdapter, "eleven_v4_turbo", "v")
        a = await multi.open_context("a")
        b = await multi.open_context("b")
        multi._on_message({"audio": "AAAA", "context_id": "b"})
        multi._on_message({"is_final_audio_for_turn": True, "context_id": "b"})
        assert b.done.is_set() and b.pcm and not a.done.is_set() and not a.pcm

    async def test_close_context_is_the_cancel_and_its_final_acknowledges_it(self):
        multi, sent = adapter(ElevenLabsDialogueMultiAdapter, "eleven_v4_turbo", "v")
        synthesis = await multi.open_context("a")
        await multi.send("a", "A long answer.")
        await multi.finish("a")
        await multi.cancel("a")
        assert sent[-1] == {"context_id": "a", "close_context": True}
        multi._on_message({"is_final_audio_for_turn": True, "context_id": "a"})
        assert synthesis.t_cancel_ack is not None and synthesis.done.is_set()

    def test_v4_is_on_the_dialogue_endpoint_and_waits_for_its_done_signal(self):
        multi, _ = adapter(ElevenLabsDialogueMultiAdapter, "eleven_v4", "v")
        assert multi.url == "wss://api.elevenlabs.io/v1/text-to-dialogue/multi-stream-input?model_id=eleven_v4&output_format=pcm_24000"
        assert not ElevenLabsDialogueMultiAdapter.ends_on_quiet
        assert ElevenLabsDialogueMultiAdapter.unsupported_reason(TTSConfig("eleven_v4", "v"), ("streamed_input", "cancel", "continuation")) is None

    def test_the_lineup_runs_v4_with_text_normalization_on(self):
        entry = PROVIDERS["elevenlabs-dialogue-multi"]
        for model in ("eleven_v4_turbo", "eleven_v4"):
            options = entry.options_for(model)
            assert dict(options) == {"apply_text_normalization": "on"}
            config = TTSConfig(model=model, voice="v", options=options)
            multi = ElevenLabsDialogueMultiAdapter(config, "unused", EventLog(Clock()), Clock())
            assert multi.url.endswith("&apply_text_normalization=on")
            assert config.label.endswith(",apply_text_normalization=on")


class TestLineup:
    def test_each_model_runs_with_its_own_voice_and_names_its_run(self, tmp_path):
        spec = RunSpec(provider="gemini", probes=[OneShot()], model="gemini-3.8-flash-lite-tts", store=str(tmp_path))
        runner = Runner(spec, "unused")
        assert runner.config.voice == "Kore"
        assert "-gemini-3.8-flash-lite-tts-" in runner.root.name
        assert PROVIDERS["cartesia"].voice_for("sonic-3.5") == PROVIDERS["cartesia"].voice_for("sonic-3.6")

    def test_every_lineup_entry_is_unique_and_names_a_voice(self):
        pairs = [(key, m.model) for key, m in lineup()]
        assert len(pairs) == len(set(pairs)) and all(m.voice for _, m in lineup())
        assert ("elevenlabs-dialogue", "eleven_v3_conversational") in pairs and ("deepgram-flux", "flux-haley-en") in pairs
        assert ("elevenlabs-dialogue-multi", "eleven_v4_turbo") in pairs and ("elevenlabs-dialogue-multi", "eleven_v4") in pairs


class TestInworld:
    async def test_setup_waits_for_the_acknowledgement_and_the_flush_ends_the_utterance(self):
        import asyncio

        from tts_bench.adapters.inworld import InworldAdapter

        inworld, sent = adapter(InworldAdapter, "inworld-tts-2-flash", "Brooke")
        opening = asyncio.create_task(inworld.open_context("main"))
        await asyncio.sleep(0.01)
        assert not opening.done() and sent[0]["create"]["audioConfig"]["audioEncoding"] == "PCM"
        inworld._on_message({"result": {"contextId": "main", "contextCreated": {}, "status": {"code": 0}}})
        synthesis = await opening
        await inworld.send("main", "Hello ")
        await inworld.finish("main")
        assert sent[1:] == [{"send_text": {"text": "Hello "}, "contextId": "main"}, {"flush_context": {}, "contextId": "main"}]
        riff = b"RIFF" + b"\x00" * 32 + b"data" + b"\x00" * 4 + b"\x01\x00" * 8
        import base64

        inworld._on_message({"result": {"contextId": "main", "audioChunk": {"audioContent": base64.b64encode(riff).decode()}, "status": {"code": 0}}})
        assert bytes(synthesis.pcm) == b"\x01\x00" * 8                          # a stray WAV header never reaches the timeline
        inworld._on_message({"result": {"contextId": "main", "flushCompleted": {}, "status": {"code": 0}}})
        assert synthesis.done.is_set()

    async def test_only_tts_2_is_given_a_delivery_mode(self):
        import asyncio

        from tts_bench.adapters.inworld import InworldAdapter

        for model, expected in (("inworld-tts-2", "CREATIVE"), ("inworld-tts-2-flash", None)):
            inworld, sent = adapter(InworldAdapter, model, "Sarah")
            opening = asyncio.create_task(inworld.open_context("main"))
            await asyncio.sleep(0.01)
            assert sent[0]["create"].get("deliveryMode") == expected
            inworld._on_message({"result": {"contextId": "main", "contextCreated": {}, "status": {"code": 0}}})
            await opening

    def test_close_context_is_not_offered_as_a_cancel(self):
        from tts_bench.adapters.inworld import InworldAdapter

        assert InworldAdapter.unsupported_reason(TTSConfig("inworld-tts-2-flash", "Brooke"), ("cancel",)) == "inworld has no cancel"


class TestXai:
    async def test_text_clear_is_the_cancel_and_audio_clear_acknowledges_it(self):
        from tts_bench.adapters.xai import XaiTTSAdapter

        xai, sent = adapter(XaiTTSAdapter, "grok-tts", "carina")
        synthesis = await xai.open_context("main")
        await xai.send("main", "A long answer.")
        await xai.finish("main")
        await xai.cancel("main")
        assert [m["type"] for m in sent] == ["text.delta", "text.done", "text.clear"]
        xai._on_message({"type": "audio.clear"})
        assert synthesis.t_cancel_ack is not None and synthesis.done.is_set()
        assert "voice=carina" in xai.url and "codec=pcm" in xai.url


class TestGradium:
    async def test_setup_waits_for_ready_and_only_end_of_stream_ends_the_utterance(self):
        import asyncio

        from tts_bench.adapters.gradium import GradiumAdapter
        from tts_bench.probes import Continuation

        gradium, sent = adapter(GradiumAdapter, "default", "NbpkqMVS3CJeq2j8")
        opening = asyncio.create_task(gradium.open_context("main"))
        await asyncio.sleep(0.01)
        assert not opening.done() and gradium.contexts["main"].t0 is None
        assert sent == [{"type": "setup", "model_name": "default", "voice_id": "NbpkqMVS3CJeq2j8",
                         "output_format": "pcm_24000", "close_ws_on_eos": False, "client_req_id": "main"}]
        gradium._on_message({"type": "ready", "client_req_id": "main", "request_id": "r1", "sample_rate": 24000})
        synthesis = await opening
        for frame in Continuation.frames("Hello there. How can I help?"):
            await gradium.send("main", frame)
        await gradium.finish("main")
        assert sent[1:] == [{"type": "text", "text": "Hello there. ", "client_req_id": "main"},
                            {"type": "text", "text": "How can I help?", "client_req_id": "main"},
                            {"type": "end_of_stream", "client_req_id": "main"}]
        gradium._on_message({"type": "audio", "client_req_id": "main", "audio": "AQABAA=="})
        gradium._on_message({"type": "text", "client_req_id": "main", "text": "Hello"})
        gradium._on_message({"type": "flushed", "client_req_id": "main"})
        assert bytes(synthesis.pcm) == b"\x01\x00" * 2 and not synthesis.done.is_set()
        gradium._on_message({"type": "end_of_stream", "client_req_id": "main"})
        assert synthesis.done.is_set() and synthesis.t0 is not None and synthesis.meta["ready"]["request_id"] == "r1"

    async def test_interleaved_responses_go_to_their_own_context(self):
        import asyncio

        from tts_bench.adapters.gradium import GradiumAdapter

        gradium, _ = adapter(GradiumAdapter, "default", "v")
        a = asyncio.create_task(gradium.open_context("a"))
        b = asyncio.create_task(gradium.open_context("b"))
        await asyncio.sleep(0.01)
        gradium._on_message({"type": "ready", "client_req_id": "b"})
        second = await b
        assert not a.done()
        gradium._on_message({"type": "ready", "client_req_id": "a"})
        first = await a
        gradium._on_message({"type": "audio", "client_req_id": "b", "audio": "AQABAA=="})
        gradium._on_message({"type": "end_of_stream", "client_req_id": "b"})
        assert second.done.is_set() and second.pcm and not first.done.is_set() and not first.pcm
        gradium._on_message({"type": "error", "client_req_id": "a", "message": "Internal server error", "code": 1011})
        assert first.error == "Internal server error" and second.error is None

    async def test_setup_errors_and_a_closed_socket_release_the_ready_wait(self):
        import asyncio

        import pytest

        from tts_bench.adapters.base import AdapterError
        from tts_bench.adapters.gradium import GradiumAdapter

        for frame in ({"type": "error", "message": "Invalid API key", "code": 1008}, None):
            gradium, _ = adapter(GradiumAdapter, "default", "v")
            opening = asyncio.create_task(gradium.open_context("main"))
            await asyncio.sleep(0.01)
            if frame is None:
                gradium._on_closed("connection lost")
            else:
                gradium._on_message(frame)
            with pytest.raises(AdapterError, match="gradium refused context main"):
                await asyncio.wait_for(opening, 1.0)

    async def test_account_errors_are_refusals_but_policy_errors_on_input_are_failures(self):
        import asyncio

        from tts_bench.adapters.gradium import GradiumAdapter
        from tts_bench.probes import ProbeResult
        from tts_bench.runner import _refused

        for error in ("API key is revoked or expired", "Missing API key", "Missing subscription", "Insufficient balance",
                      "Quota exceeded", "Rate limit exceeded", "Invalid audio format"):
            gradium, _ = adapter(GradiumAdapter, "default", "v")
            opening = asyncio.create_task(gradium.open_context("main"))
            await asyncio.sleep(0.01)
            gradium._on_message({"type": "ready", "client_req_id": "main"})
            synthesis = await opening
            await gradium.send("main", "Hello.")
            gradium._on_message({"type": "error", "client_req_id": "main", "message": error, "code": 1008})
            result = _refused(ProbeResult("one_shot", verdict="fail", syntheses=[synthesis]))
            assert synthesis.done.is_set() and bool(result.void) == (error != "Invalid audio format")
            assert result.verdict == ("fail" if error == "Invalid audio format" else None)

    async def test_pcm_rates_match_the_setup_and_cancel_is_a_declared_exclusion(self):
        import asyncio

        from tts_bench.adapters.gradium import GradiumAdapter

        for rate in GradiumAdapter.native_rates:
            gradium, sent = adapter(GradiumAdapter, "default", "v")
            gradium.config = TTSConfig("default", "v", sample_rate=rate)
            opening = asyncio.create_task(gradium.open_context("main"))
            await asyncio.sleep(0.01)
            assert sent[0]["output_format"] == ("pcm" if rate == 48000 else f"pcm_{rate}")
            gradium._on_message({"type": "ready", "client_req_id": "main"})
            await opening
        assert gradium.url == "wss://api.gradium.ai/api/speech/tts" and gradium._headers() == {"x-api-key": "unused"}
        assert GradiumAdapter.unsupported_reason(gradium.config, ("cancel",)) == "gradium has no cancel"
        assert GradiumAdapter.unsupported_reason(gradium.config, ("streamed_input", "continuation")) is None
        assert GradiumAdapter.native_mulaw_8k and not GradiumAdapter.ends_on_quiet

    async def test_a_reusable_socket_streams_two_syntheses_without_logging_the_key(self, tmp_path):
        import base64
        import json

        import websockets

        from tts_bench.adapters.gradium import GradiumAdapter

        seen: list[dict] = []
        headers: dict = {}
        pcm = b"\x01\x00" * 240

        async def serve(ws):
            headers.update(ws.request.headers)
            async for raw in ws:
                frame = json.loads(raw)
                seen.append(frame)
                stamp = {"client_req_id": frame["client_req_id"]}
                if frame["type"] == "setup":
                    await ws.send(json.dumps({"type": "ready", "sample_rate": 24000, **stamp}))
                elif frame["type"] == "text":
                    await ws.send(json.dumps({"type": "audio", "audio": base64.b64encode(pcm).decode(), **stamp}))
                elif frame["type"] == "end_of_stream":
                    await ws.send(json.dumps({"type": "end_of_stream", **stamp}))

        clock = Clock()
        log = EventLog(clock, raw_path=tmp_path / "raw.jsonl")
        gradium = GradiumAdapter(TTSConfig("default", "NbpkqMVS3CJeq2j8"), "secret-key", log, clock)
        async with websockets.serve(serve, "127.0.0.1", 0) as server:
            gradium.url = f"ws://127.0.0.1:{server.sockets[0].getsockname()[1]}"
            async with gradium:
                for context_id in ("first", "repeat"):
                    synthesis = await gradium.open_context(context_id)
                    assert synthesis.t0 is None
                    await gradium.send(context_id, "Hello ")
                    await gradium.send(context_id, "there.")
                    await gradium.finish(context_id)
                    done = await gradium.wait(context_id, 5.0)
                    assert bytes(done.pcm) == pcm * 2 and done.meta["ended_by"] == "provider"
        assert [frame["type"] for frame in seen] == ["setup", "text", "text", "end_of_stream"] * 2
        assert headers["x-api-key"] == "secret-key"
        raw = (tmp_path / "raw.jsonl").read_text()
        assert "secret-key" not in raw and "secret-key" not in str(log.events) and "<640 b64 chars>" in raw


class TestRime:
    async def test_concatenable_text_waits_for_one_flush_and_done_ends_the_batch(self):
        from tts_bench.adapters.rime import RimeAdapter
        from tts_bench.probes import Continuation

        rime, sent = adapter(RimeAdapter, "coda", "astra")
        synthesis = await rime.open_context("main")
        assert synthesis.t0 is None and sent == []
        for frame in Continuation.frames("Hello there. How can I help?"):
            await rime.send("main", frame)
        await rime.finish("main")
        assert sent == [{"text": "Hello there. ", "contextId": "main"},
                        {"text": "How can I help?", "contextId": "main"}, {"operation": "flush"}]
        rime._on_message({"type": "chunk", "contextId": "main", "data": "AQABAA=="})
        rime._on_message({"type": "timestamps", "contextId": "main", "word_timestamps": {"words": ["Hello"]}})
        assert bytes(synthesis.pcm) == b"\x01\x00" * 2 and not synthesis.done.is_set()
        rime._on_message({"type": "done", "contextId": "main"})
        assert synthesis.done.is_set() and synthesis.t_done is not None

    async def test_errors_are_recorded_and_clear_is_not_offered_as_a_cancel(self):
        from tts_bench.adapters.rime import RimeAdapter
        from tts_bench.registry import PENDING

        rime, _ = adapter(RimeAdapter, "mistv3", "astra")
        synthesis = await rime.open_context("main")
        rime._on_message({"type": "error", "message": "Speaker not found"})
        assert synthesis.error == "Speaker not found" and synthesis.done.is_set()
        for model in PROVIDERS["rime"].models:
            for rate in RimeAdapter.native_rates:
                rime.config = TTSConfig(model.model, model.voice, sample_rate=rate)
                assert f"modelId={model.model}" in rime.url and f"samplingRate={rate}" in rime.url
                assert "audioFormat=pcm" in rime.url and "segment=never" in rime.url
                assert RimeAdapter.unsupported_reason(rime.config, ("streamed_input", "continuation")) is None
        assert rime.url.startswith("wss://users-ws.rime.ai/ws3?") and rime._headers() == {"Authorization": "Bearer unused"}
        assert RimeAdapter.unsupported_reason(rime.config, ("cancel",)) == "rime has no cancel"
        assert RimeAdapter.native_mulaw_8k and not RimeAdapter.ends_on_quiet and "rime" not in PENDING

    async def test_a_reusable_socket_keeps_repeat_audio_separate_and_the_key_out_of_logs(self, tmp_path):
        import base64
        import json

        import websockets

        from tts_bench.adapters.rime import RimeAdapter

        seen: list[dict] = []
        headers: dict = {}
        pcm = b"\x01\x00" * 240

        async def serve(ws):
            headers.update(ws.request.headers)
            context_id = None
            async for raw in ws:
                frame = json.loads(raw)
                seen.append(frame)
                if "text" in frame:
                    context_id = frame["contextId"]
                elif frame.get("operation") == "flush":
                    await ws.send(json.dumps({"type": "chunk", "contextId": context_id, "data": base64.b64encode(pcm).decode()}))
                    await ws.send(json.dumps({"type": "done", "contextId": context_id}))

        clock = Clock()
        log = EventLog(clock, raw_path=tmp_path / "raw.jsonl")
        rime = RimeAdapter(TTSConfig("coda", "astra"), "secret-key", log, clock)
        async with websockets.serve(serve, "127.0.0.1", 0) as server:
            rime.base = f"ws://127.0.0.1:{server.sockets[0].getsockname()[1]}"
            async with rime:
                for context_id in ("first", "repeat"):
                    synthesis = await rime.open_context(context_id)
                    assert synthesis.t0 is None
                    await rime.send(context_id, "Hello ")
                    await rime.send(context_id, "there.")
                    await rime.finish(context_id)
                    done = await rime.wait(context_id, 5.0)
                    assert bytes(done.pcm) == pcm and done.meta["ended_by"] == "provider"
        assert len(seen) == 6 and headers["authorization"] == "Bearer secret-key"
        raw = (tmp_path / "raw.jsonl").read_text()
        assert "secret-key" not in raw and "secret-key" not in str(log.events) and "<640 b64 chars>" in raw


class TestMurf:
    async def test_context_configuration_precedes_incremental_text_and_final_ends_the_turn(self):
        import base64

        from tts_bench.adapters.murf import MurfAdapter

        murf, sent = adapter(MurfAdapter, "falcon-2.1", "en-US-judith")
        synthesis = await murf.open_context("main")
        assert synthesis.t0 is None and sent == [{
            "voice_config": {"voiceId": "en-US-judith", "locale": "en-US", "style": "Conversational", "rate": 0, "pitch": 0},
            "context_id": "main",
        }]
        await murf.send("main", "Hello ")
        await murf.send("main", "there.")
        await murf.finish("main")
        assert sent[1:] == [
            {"text": "Hello ", "context_id": "main", "end": False},
            {"text": "there.", "context_id": "main", "end": False},
            {"text": "", "context_id": "main", "end": True},
        ]
        murf._on_message({"context_id": "main", "audio": base64.b64encode(b"\x01\x00" * 2).decode(), "trace_id": "t1"})
        murf._on_message({"context_id": "main", "timestamps": {"words": [{"word": "Hello", "start_s": 0, "end_s": 0.2}]}})
        murf._on_message({"context_id": "main", "final": True, "trace_id": "t1", "concurrency": {"region": "us-east", "used": 1}})
        assert bytes(synthesis.pcm) == b"\x01\x00" * 2 and synthesis.done.is_set()
        assert synthesis.meta["trace_ids"] == ["t1", "t1"]
        assert synthesis.meta["word_timestamps"][0]["word"] == "Hello"
        assert synthesis.meta["concurrency"]["region"] == "us-east"

    async def test_style_is_the_name_the_voice_lists_and_an_option_overrides_it(self):
        from tts_bench.adapters.murf import MurfAdapter

        murf, sent = adapter(MurfAdapter, "falcon-2.1", "en-US-natalie")
        await murf.open_context("main")
        assert sent[0]["voice_config"]["style"] == "Conversation"

        clock = Clock()
        murf = MurfAdapter(TTSConfig("falcon-2.1", "en-US-judith", options=(("style", "Narration"),)), "unused", EventLog(clock), clock)
        overridden: list[dict] = []

        async def capture(payload):
            overridden.append(payload)

        murf._send_json = capture
        synthesis = await murf.open_context("main")
        assert overridden[0]["voice_config"]["style"] == "Narration" and synthesis.meta["request"]["style"] == "Narration"

    async def test_clear_is_the_cancel_and_final_acknowledges_it(self):
        from tts_bench.adapters.murf import MurfAdapter

        murf, sent = adapter(MurfAdapter, "falcon-2.1", "en-US-judith")
        synthesis = await murf.open_context("main")
        await murf.send("main", "A long answer.")
        await murf.cancel("main")
        assert sent[-1] == {"clear": True, "context_id": "main"}
        murf._on_message({"context_id": "main", "final": True})
        assert synthesis.t_cancel_ack is not None and synthesis.done.is_set()

    async def test_protocol_capabilities_and_rejected_key_are_honest(self):
        from tts_bench.adapters.murf import MurfAdapter
        from tts_bench.probes import ProbeResult
        from tts_bench.registry import PENDING
        from tts_bench.runner import _refused

        murf, _ = adapter(MurfAdapter, "falcon-2.1", "en-US-judith")
        synthesis = await murf.open_context("main")
        murf._on_closed("received 1008 (policy violation) Invalid api key used")
        result = _refused(ProbeResult("one_shot", verdict="fail", syntheses=[synthesis]))
        assert result.void and "Invalid api key" in result.void
        assert murf.url.startswith("wss://global.api.murf.ai/v1/speech/stream-input?")
        assert "api-key" not in murf.url and murf._headers() == {"api-key": "unused"}
        assert MurfAdapter.native_rates == (24000,) and not MurfAdapter.native_mulaw_8k
        assert MurfAdapter.unsupported_reason(TTSConfig("other", "en-US-judith")) == "murf WebSocket serves Falcon 2.1 only"
        assert MurfAdapter.unsupported_reason(TTSConfig("falcon-2.1", "en-US-judith"), ("streamed_input", "cancel", "continuation")) is None
        assert "murf" not in PENDING

    async def test_reusable_socket_routes_contexts_and_keeps_the_key_out_of_logs(self, tmp_path):
        import base64
        import json

        import websockets

        from tts_bench.adapters.murf import MurfAdapter

        seen: list[dict] = []
        headers: dict = {}
        pcm = b"\x01\x00" * 240

        async def serve(ws):
            headers.update(ws.request.headers)
            async for raw in ws:
                frame = json.loads(raw)
                seen.append(frame)
                if frame.get("end"):
                    context_id = frame["context_id"]
                    await ws.send(json.dumps({"context_id": context_id, "audio": base64.b64encode(pcm).decode()}))
                    await ws.send(json.dumps({"context_id": context_id, "final": True}))

        clock = Clock()
        log = EventLog(clock, raw_path=tmp_path / "raw.jsonl")
        murf = MurfAdapter(TTSConfig("falcon-2.1", "en-US-judith"), "secret-key", log, clock)
        async with websockets.serve(serve, "127.0.0.1", 0) as server:
            murf.base = f"ws://127.0.0.1:{server.sockets[0].getsockname()[1]}"
            async with murf:
                for context_id in ("first", "repeat"):
                    synthesis = await murf.open_context(context_id)
                    await murf.send(context_id, "Hello ")
                    await murf.send(context_id, "there.")
                    await murf.finish(context_id)
                    done = await murf.wait(context_id, 5.0)
                    assert bytes(done.pcm) == pcm and done.meta["ended_by"] == "provider"
        assert [frame.get("context_id") for frame in seen if "voice_config" in frame] == ["first", "repeat"]
        assert headers["api-key"] == "secret-key"
        raw = (tmp_path / "raw.jsonl").read_text()
        assert "secret-key" not in raw and "secret-key" not in str(log.events) and "<640 b64 chars>" in raw


class TestFishAudio:
    async def test_start_is_before_t0_and_only_finish_ends_the_utterance(self):
        import msgpack

        from tts_bench.adapters.fish_audio import FishAudioAdapter
        from tts_bench.registry import SARAH

        fish, sent = adapter(FishAudioAdapter, "s2.1-pro", SARAH)
        synthesis = await fish.open_context("main")
        assert synthesis.t0 is None and sent == [{"event": "start", "request": {
            "text": "", "reference_id": SARAH, "format": "pcm", "sample_rate": 24000,
            "latency": "balanced", "condition_on_previous_chunks": True}}]
        await fish.send("main", "Hello ")
        await fish.send("main", "there.")
        await fish.finish("main")
        assert sent[1:] == [{"event": "text", "text": "Hello "}, {"event": "text", "text": "there."}, {"event": "stop"}]
        fish._on_binary(msgpack.packb({"event": "audio", "audio": b"\x01\x00" * 2}, use_bin_type=True))
        fish._on_binary(msgpack.packb({"event": "future_event"}, use_bin_type=True))
        assert bytes(synthesis.pcm) == b"\x01\x00" * 2 and not synthesis.done.is_set()
        fish._on_binary(msgpack.packb({"event": "finish", "reason": "stop"}, use_bin_type=True))
        assert synthesis.done.is_set() and synthesis.t_done is not None

    async def test_finish_error_is_a_failure_and_cancel_and_mulaw_are_excluded(self):
        from tts_bench.adapters.fish_audio import FishAudioAdapter
        from tts_bench.registry import PENDING, SARAH

        fish, sent = adapter(FishAudioAdapter, "s2.1-pro", SARAH)
        synthesis = await fish.open_context("main")
        fish._on_message({"event": "finish", "reason": "error"})
        assert synthesis.error and synthesis.done.is_set() and synthesis.t_done is None
        assert fish.url == "wss://api.fish.audio/v1/tts/live"
        assert fish._headers() == {"Authorization": "Bearer unused", "model": "s2.1-pro"}
        for rate in FishAudioAdapter.native_rates:
            fish, sent = adapter(FishAudioAdapter, "s2.1-pro", SARAH)
            fish.config = TTSConfig("s2.1-pro", SARAH, sample_rate=rate, options=(("latency", "low"),))
            await fish.open_context("main")
            assert sent[0]["request"]["sample_rate"] == rate and sent[0]["request"]["latency"] == "low"
            assert FishAudioAdapter.unsupported_reason(fish.config, ("streamed_input", "continuation")) is None
        assert FishAudioAdapter.unsupported_reason(fish.config, ("cancel",)) == "fish-audio has no cancel"
        assert FishAudioAdapter.unsupported_reason(TTSConfig("s2.1-pro", SARAH, sample_rate=48000)) == "fish-audio does not emit 48000 Hz PCM"
        assert not FishAudioAdapter.native_mulaw_8k and not FishAudioAdapter.ends_on_quiet and "fish-audio" not in PENDING

    async def test_language_and_normalize_go_in_the_start_request_only_when_the_run_names_them(self):
        import pytest

        from tts_bench.adapters.base import AdapterError
        from tts_bench.adapters.fish_audio import FishAudioAdapter
        from tts_bench.registry import SARAH

        fish, sent = adapter(FishAudioAdapter, "s2.1-pro", SARAH)
        await fish.open_context("main")
        assert {"language", "normalize"}.isdisjoint(sent[0]["request"]) and sent[0]["request"]["latency"] == "balanced"
        fish, sent = adapter(FishAudioAdapter, "s2.1-pro", SARAH)
        fish.config = TTSConfig("s2.1-pro", SARAH, options=(("latency", "low"), ("language", "en"), ("normalize", "true")))
        await fish.open_context("main")
        request = sent[0]["request"]
        assert (request["latency"], request["language"], request["normalize"]) == ("low", "en", True)
        fish, sent = adapter(FishAudioAdapter, "s2.1-pro", SARAH)
        fish.config = TTSConfig("s2.1-pro", SARAH, options=(("normalize", "yes"),))
        with pytest.raises(AdapterError, match="fish-audio: normalize must be true or false"):
            await fish.open_context("main")

    async def test_messagepack_streams_two_syntheses_on_two_sockets_without_logging_the_key_or_cookies(self, tmp_path):
        import msgpack
        import json

        import websockets

        from tts_bench.adapters.fish_audio import FishAudioAdapter
        from tts_bench.registry import SARAH

        seen: list[list[dict]] = []
        headers: list[dict] = []
        pcm = b"\x01\x00" * 240

        async def serve(ws):
            frames: list[dict] = []
            seen.append(frames)
            headers.append(dict(ws.request.headers))
            async for raw in ws:
                assert isinstance(raw, bytes)
                frame = msgpack.unpackb(raw, raw=False)
                frames.append(frame)
                if frame["event"] == "text":
                    await ws.send(msgpack.packb({"event": "audio", "audio": pcm}, use_bin_type=True))
                elif frame["event"] == "stop":
                    await ws.send(msgpack.packb({"event": "finish", "reason": "stop"}, use_bin_type=True))
                    await ws.close()

        def upgrade(connection, request, response):
            response.headers["x-fish-trace-id"] = "trace-1"
            response.headers["set-cookie"] = "session=private"

        clock = Clock()
        log = EventLog(clock, raw_path=tmp_path / "raw.jsonl")
        fish = FishAudioAdapter(TTSConfig("s2.1-pro", SARAH), "secret-key", log, clock)
        async with websockets.serve(serve, "127.0.0.1", 0, process_response=upgrade) as server:
            fish.url = f"ws://127.0.0.1:{server.sockets[0].getsockname()[1]}"
            async with fish:
                for context_id in ("first", "repeat"):
                    synthesis = await fish.open_context(context_id)
                    assert synthesis.t0 is None
                    await fish.send(context_id, "Hello ")
                    await fish.send(context_id, "there.")
                    await fish.finish(context_id)
                    done = await fish.wait(context_id, 5.0)
                    assert bytes(done.pcm) == pcm * 2 and done.meta["ended_by"] == "provider"
        assert [[frame["event"] for frame in frames] for frames in seen] == [["start", "text", "text", "stop"]] * 2
        assert all(h["authorization"] == "Bearer secret-key" and h["model"] == "s2.1-pro" for h in headers)
        raw = (tmp_path / "raw.jsonl").read_text()
        assert "secret-key" not in raw and "secret-key" not in str(log.events) and "<480 bytes>" in raw
        upgrades = [json.loads(line)["payload"] for line in raw.splitlines() if "http_status" in line]
        assert [(u["http_status"], u["headers"]["x-fish-trace-id"]) for u in upgrades] == [(101, "trace-1")] * 2
        assert "session=private" not in raw


class TestFishAudioHTTP:
    def test_the_request_is_fish_audios_tts_endpoint_with_only_the_options_the_run_names(self):
        from tts_bench.adapters.fish_audio_http import FishAudioHTTPAdapter
        from tts_bench.registry import SARAH

        fish, _ = adapter(FishAudioHTTPAdapter, "a-model", SARAH)
        assert f"{fish.base}{fish.speech_path}" == "https://api.fish.audio/v1/tts"
        assert fish._prewarm_url() == f"https://api.fish.audio/model/{SARAH}"
        assert fish._headers() == {"Authorization": "Bearer unused", "model": "a-model"}
        assert fish._request_args("Hello there.")["json"] == {
            "text": "Hello there.", "reference_id": SARAH, "format": "pcm", "sample_rate": 24000, "latency": "balanced"}
        fish.config = TTSConfig("a-model", SARAH, sample_rate=44100,
                                options=(("latency", "low"), ("language", "en"), ("normalize", "true")))
        assert fish._request_args("Hello there.")["json"] == {
            "text": "Hello there.", "reference_id": SARAH, "format": "pcm", "sample_rate": 44100, "latency": "low",
            "language": "en", "normalize": True}
        assert not (fish.supports_streamed_input or fish.supports_cancel or fish.supports_continuation)
        assert FishAudioHTTPAdapter.unsupported_reason(TTSConfig("a-model", SARAH, sample_rate=48000)) == \
            "fish-audio-http does not emit 48000 Hz PCM"

    def test_a_normalize_that_is_not_a_boolean_is_refused_not_guessed(self):
        import pytest

        from tts_bench.adapters.base import AdapterError
        from tts_bench.adapters.fish_audio_http import FishAudioHTTPAdapter

        fish, _ = adapter(FishAudioHTTPAdapter, "a-model", "v")
        fish.config = TTSConfig("a-model", "v", options=(("normalize", "yes"),))
        with pytest.raises(AdapterError, match="normalize must be true or false"):
            fish._request_args("Hello.")

    def test_it_runs_only_a_model_and_voice_the_run_names(self, tmp_path):
        import pytest

        assert all(key != "fish-audio-http" for key, _ in lineup())
        assert PROVIDERS["fish-audio-http"].credential_env == PROVIDERS["fish-audio"].credential_env
        with pytest.raises(ValueError, match="fish-audio-http has no lineup model"):
            PROVIDERS["fish-audio-http"].voice_for("a-model")
        spec = RunSpec(provider="fish-audio-http", probes=[OneShot()], model="a-model", voice="v", store=str(tmp_path))
        assert Runner(spec, "unused").config.voice == "v"


class TestSmallest:
    async def test_frames_continue_one_context_and_complete_does_not_end_it(self):
        from tts_bench.adapters.smallest import SmallestAdapter

        smallest, sent = adapter(SmallestAdapter, "lightning_v3.1_pro", "kelsey")
        synthesis = await smallest.open_context("main")
        await smallest.send("main", "Thanks ")
        await smallest.finish("main")
        assert [(m["context_id"], m["continue"], m["complete_backoff_ms"]) for m in sent] == [("main", True, 0), ("main", False, 0)]
        smallest._on_message({"status": "chunk", "data": {"audio": "AAAA"}})
        smallest._on_message({"status": "complete"})
        assert not synthesis.done.is_set() and synthesis.meta["completes"] == 1   # ends on quiet: complete is per segment


class TestSoniox:
    async def test_a_stream_is_a_context_and_terminated_ends_or_acknowledges_it(self):
        from tts_bench.adapters.soniox import SonioxAdapter

        soniox, sent = adapter(SonioxAdapter, "tts-rt-v2", "Emma")
        synthesis = await soniox.open_context("main")
        await soniox.send("main", "Hello ")
        await soniox.finish("main")
        assert sent[0]["stream_id"] == "main" and sent[0]["audio_format"] == "pcm_s16le"
        assert sent[1:] == [{"stream_id": "main", "text": "Hello ", "text_end": False}, {"stream_id": "main", "text": "", "text_end": True}]
        soniox._on_message({"stream_id": "main", "audio": "AAAA", "audio_end": True})
        soniox._on_message({"stream_id": "main", "terminated": True})
        assert synthesis.done.is_set() and synthesis.t_cancel_ack is None

        second = await soniox.open_context("next")
        await soniox.send("next", "Long text ")
        await soniox.cancel("next")
        assert sent[-1] == {"stream_id": "next", "cancel": True}
        soniox._on_message({"stream_id": "next", "terminated": True})
        assert second.t_cancel_ack is not None

    def test_the_key_in_the_configuration_frame_never_reaches_the_raw_log(self):
        from tts_bench.adapters.soniox import SonioxAdapter

        soniox, _ = adapter(SonioxAdapter, "tts-rt-v2", "Emma")
        assert soniox._logged({"api_key": "secret", "stream_id": "s"})["api_key"] == "<redacted>"


class TestRawLog:
    def test_nested_audio_is_elided_wherever_the_protocol_puts_it(self):
        from tts_bench.adapters._ws import WebSocketAdapter

        blob = "A" * 200
        frame = {"result": {"audioChunk": {"audioContent": blob}}, "data": {"audio": blob}, "type": "audio.delta", "delta": blob,
                 "text": "short"}
        out = WebSocketAdapter._without_audio(frame)
        assert out["result"]["audioChunk"]["audioContent"] == "<200 b64 chars>"
        assert out["data"]["audio"] == "<200 b64 chars>" and out["delta"] == "<200 b64 chars>" and out["text"] == "short"


class TestDeepInfra:
    def test_the_openai_shape_on_deepinfras_host(self):
        from tts_bench.adapters.deepinfra import DeepInfraTTSAdapter

        deepinfra, _ = adapter(DeepInfraTTSAdapter, "Qwen/Qwen3-TTS", "Vivian")
        assert f"{deepinfra.base}{deepinfra.speech_path}" == "https://api.deepinfra.com/v1/openai/audio/speech"
        assert deepinfra._prewarm_url() == "https://api.deepinfra.com/models/Qwen/Qwen3-TTS"


class TestAssemblyAI:
    def test_the_voice_is_sent_as_voice_id_and_never_as_voice(self):
        from tts_bench.adapters.assemblyai import AssemblyAITTSAdapter

        aai, _ = adapter(AssemblyAITTSAdapter, "assemblyai-tts-1", "110c952f-38ba-54b6-b3b4-b49e96c30eaa")
        assert f"{aai.base}{aai.speech_path}" == "https://tts.us.assemblyai.com/v1/openai/audio/speech"
        assert aai._prewarm_url() == "https://tts.us.assemblyai.com/v1/openai/models"
        assert aai._request_args("Text to synthesize.")["json"] == {
            "model": "assemblyai-tts-1", "voice_id": "110c952f-38ba-54b6-b3b4-b49e96c30eaa",
            "input": "Text to synthesize.", "response_format": "pcm"}
        assert not (aai.supports_streamed_input or aai.supports_cancel or aai.supports_continuation)


class TestAssemblyAIStreaming:
    async def test_generate_flush_and_cancel_on_one_socket(self):
        from tts_bench.adapters.assemblyai_ws import AssemblyAIStreamingAdapter

        aai, sent = adapter(AssemblyAIStreamingAdapter, "assemblyai-tts-1", "110c952f-38ba-54b6-b3b4-b49e96c30eaa")
        assert aai.url.startswith("wss://tts.us.assemblyai.com/v1/ws?model_id=assemblyai-tts-1&voice_id=110c952f")
        assert "sample_rate=24000" in aai.url and "encoding=pcm_s16le" in aai.url and "word_boundaries=false" in aai.url
        assert aai._headers() == {"Authorization": "unused"}
        synthesis = await aai.open_context("main")
        await aai.send("main", "Hello ")
        await aai.send("main", "there.")
        await aai.finish("main")
        assert sent == [{"type": "Generate", "text": "Hello "}, {"type": "Generate", "text": "there."}, {"type": "Flush"}]
        aai._on_message({"type": "Audio", "audio": "AAAA", "flush_id": 0})
        aai._on_message({"type": "FlushDone", "flush_id": 0, "audio_duration_ms": 0})
        assert synthesis.done.is_set() and synthesis.pcm == bytearray(3) and synthesis.t_cancel_ack is None

        second = await aai.open_context("next")
        await aai.send("next", "A long reply. ")
        await aai.cancel("next")
        assert sent[-1] == {"type": "Cancel"}
        aai._on_message({"type": "Cancelled", "audio_duration_seconds": 0.4})
        assert second.t_cancel_ack is not None and second.done.is_set()

    async def test_a_refused_session_is_an_adapter_error_that_reads_as_a_refusal(self):
        import asyncio

        from tts_bench.adapters.assemblyai_ws import AssemblyAIStreamingAdapter
        from tts_bench.adapters.base import is_refusal

        aai, _ = adapter(AssemblyAIStreamingAdapter, "assemblyai-tts-1", "v")
        aai._begin = asyncio.get_running_loop().create_future()
        aai._on_message({"type": "Error", "error_code": 3009, "error_type": "rate_limited", "error": "New sessions per minute exceeded"})
        assert "error" in aai._begin.result() and is_refusal(aai._begin.result()["error"])


class TestEndOfUtterance:
    async def test_a_pause_does_not_end_a_protocol_that_says_when_it_is_done(self):
        import asyncio

        from tts_bench.adapters.openai_tts import OpenAITTSAdapter

        openai, _ = adapter(OpenAITTSAdapter, "gpt-4o-mini-tts", "alloy")
        synthesis = await openai.open_context("main")
        synthesis.t_first_text = synthesis.t_input_done = openai.clock.now()
        openai._on_audio("main", b"\x01\x00" * 480)
        waiting = asyncio.create_task(openai.wait("main", 5.0, quiet_s=0.1))
        await asyncio.sleep(0.4)                                   # a stall four times the quiet window
        assert not waiting.done()
        openai._on_audio("main", b"\x01\x00" * 480)
        openai._on_done("main")
        finished = await waiting
        assert finished.meta["ended_by"] == "provider" and len(finished.pcm) == 1920

    async def test_a_protocol_without_a_done_message_still_ends_on_quiet(self):
        from tts_bench.adapters.smallest import SmallestAdapter

        smallest, _ = adapter(SmallestAdapter, "lightning_v3.1_pro", "kelsey")
        synthesis = await smallest.open_context("main")
        synthesis.t_first_text = synthesis.t_input_done = smallest.clock.now()
        smallest._on_audio("main", b"\x01\x00" * 480)
        finished = await smallest.wait("main", 5.0, quiet_s=0.1)
        assert finished.meta["ended_by"] == "quiet"


class TestAzureSpeech:
    def test_the_model_rides_on_the_voice_name_and_the_text_is_escaped(self):
        from tts_bench.adapters.azure_speech import AzureSpeechAdapter

        azure, _ = adapter(AzureSpeechAdapter, "MAI-Voice-2.1-Flash", "en-US-Harper")
        body = azure.ssml('Press Ctrl+Shift+T & say "5 < 6".')
        assert '<voice name="en-US-Harper:MAI-Voice-2.1-Flash">' in body and 'xml:lang="en-US"' in body
        assert "Ctrl+Shift+T &amp; say \"5 &lt; 6\"." in body and "express-as" not in body

    def test_the_region_is_the_host_and_east_us_is_the_default(self):
        from tts_bench.adapters.azure_speech import AzureSpeechAdapter
        from tts_bench.common.events import Clock, EventLog

        azure, _ = adapter(AzureSpeechAdapter, "MAI-Voice-2.1", "en-US-Harper")
        assert f"{azure.base}{azure.speech_path}" == "https://eastus2.tts.speech.microsoft.com/cognitiveservices/v1"
        clock = Clock()
        west = AzureSpeechAdapter(TTSConfig(model="MAI-Voice-2.1", voice="en-US-Harper", options=(("region", "westus2"),)),
                                  "unused", EventLog(clock), clock)
        assert west.base == "https://westus2.tts.speech.microsoft.com"

    async def test_one_request_streams_pcm_and_the_key_never_reaches_the_log(self, tmp_path):
        from aiohttp import web

        from tts_bench.adapters.azure_speech import AzureSpeechAdapter

        seen: dict = {}

        async def voices(request):
            return web.json_response([])

        async def speak(request):
            seen["headers"], seen["body"] = dict(request.headers), await request.text()
            response = web.StreamResponse(headers={"X-RequestId": "r1"})
            await response.prepare(request)
            for _ in range(3):
                await response.write(b"\x01\x00" * 240)
            await response.write_eof()
            return response

        app = web.Application()
        app.router.add_get("/cognitiveservices/voices/list", voices)
        app.router.add_post("/cognitiveservices/v1", speak)
        runner = web.AppRunner(app)
        await runner.setup()
        site = web.TCPSite(runner, "127.0.0.1", 0)
        await site.start()
        port = site._server.sockets[0].getsockname()[1]
        try:
            clock = Clock()
            log = EventLog(clock, raw_path=tmp_path / "raw.jsonl")
            azure = AzureSpeechAdapter(TTSConfig(model="MAI-Voice-2.1-Flash", voice="en-US-Harper"), "secret-key", log, clock)
            azure.base = f"http://127.0.0.1:{port}"
            async with azure:
                synthesis = await azure.open_context("main")
                await azure.send("main", "Your total is $42.")
                await azure.finish("main")
                done = await azure.wait("main", 5.0)
        finally:
            await runner.cleanup()
        assert len(done.pcm) == 1440 and done.meta["ended_by"] == "provider" and synthesis is done
        assert seen["headers"]["X-Microsoft-OutputFormat"] == "raw-24khz-16bit-mono-pcm"
        assert seen["headers"]["Ocp-Apim-Subscription-Key"] == "secret-key" and "$42." in seen["body"]
        assert done.meta["headers"]["x-requestid"] == "r1"
        raw = (tmp_path / "raw.jsonl").read_text()
        assert "secret-key" not in raw and "secret-key" not in str(log.events)
        assert "$42" not in raw and '"input": "<18 chars>"' in raw


class TestHume:
    async def test_the_voice_rides_on_the_first_frame_and_only_the_closed_socket_ends_the_utterance(self):
        from tts_bench.adapters.hume import HumeAdapter
        from tts_bench.probes import Continuation

        hume, sent = adapter(HumeAdapter, "octave-2", "voice-id")
        synthesis = await hume.open_context("main")
        for frame in Continuation.frames("Hello there. How can I help?"):
            await hume.send("main", frame)
        await hume.finish("main")
        assert sent == [{"text": "Hello there. ", "voice": {"id": "voice-id"}}, {"text": "How can I help?"}, {"close": True}]
        hume._on_message({"type": "audio", "audio": "AQABAA==", "is_last_chunk": True})
        assert bytes(synthesis.pcm) == b"\x01\x00" * 2 and not synthesis.done.is_set()   # one snippet ending is not the end
        hume._on_closed("closed by server")
        assert synthesis.done.is_set() and synthesis.t_done is not None

    async def test_errors_are_recorded_and_the_protocol_limits_are_declared(self):
        from tts_bench.adapters.hume import HumeAdapter

        hume, _ = adapter(HumeAdapter, "octave-2", "voice-id")
        synthesis = await hume.open_context("main")
        hume._on_message({"type": "error", "message": "Voice not found"})
        assert synthesis.error == "Voice not found" and synthesis.done.is_set()
        assert "version=2" in hume.url and "format_type=pcm" in hume.url and "no_binary=true" in hume.url
        assert HumeAdapter.native_rates == (48000,) and not HumeAdapter.supports_cancel
        assert HumeAdapter.unsupported_reason(TTSConfig(model="octave-2", voice="v", sample_rate=24000)) is not None


class TestSpeechify:
    async def test_settings_ride_the_url_and_only_speech_done_ends_the_utterance(self):
        from urllib.parse import parse_qs, urlsplit

        from tts_bench.adapters.speechify import SpeechifyAdapter
        from tts_bench.probes import Continuation
        from tts_bench.registry import HARPER

        speechify, sent = adapter(SpeechifyAdapter, "simba-3.5", HARPER)
        assert parse_qs(urlsplit(speechify.url).query) == {
            "voice_id": [HARPER], "model": ["simba-3.5"], "output_format": ["pcm_24000"], "language": ["en-US"]}
        synthesis = await speechify.open_context("main")
        assert synthesis.t0 is None and sent == []
        for frame in Continuation.frames("Hello there. How can I help?"):
            await speechify.send("main", frame)
        await speechify.finish("main")
        assert sent == [{"type": "input.text", "text": "Hello there. "}, {"type": "input.text", "text": "How can I help?"},
                        {"type": "input.close"}]
        speechify._on_message({"type": "speech.chunk", "audio": "AQABAA=="})
        speechify._on_message({"type": "speech.chunk", "speech_marks": []})
        speechify._on_message({"type": "speech.flushed"})
        assert bytes(synthesis.pcm) == b"\x01\x00" * 2 and not synthesis.done.is_set()
        speechify._on_message({"type": "speech.done", "billable_characters_count": 28, "audio_duration_ms": 1900,
                               "reason": "closed"})
        assert synthesis.done.is_set() and synthesis.t_done is not None
        assert synthesis.meta["billable_characters"] == 28 and synthesis.meta["reason"] == "closed"

    async def test_errors_are_recorded_and_the_protocol_limits_are_declared(self):
        from tts_bench.adapters.base import is_refusal
        from tts_bench.adapters.speechify import SpeechifyAdapter
        from tts_bench.registry import HARPER, PENDING

        speechify, _ = adapter(SpeechifyAdapter, "simba-3.5", HARPER)
        synthesis = await speechify.open_context("main")
        speechify._on_message({"type": "speech.error", "request_id": "r1",
                               "error": {"code": "payment_required", "message": "Your balance is exhausted."}})
        assert synthesis.error.startswith("payment_required:") and synthesis.done.is_set() and is_refusal(synthesis.error)
        speechify.config = TTSConfig("simba-3.5", HARPER, sample_rate=8000, language="es-MX")
        assert "output_format=pcm_8000" in speechify.url and "language=es-MX" in speechify.url
        assert SpeechifyAdapter.unsupported_reason(speechify.config, ("streamed_input", "continuation")) is None
        assert SpeechifyAdapter.unsupported_reason(speechify.config, ("cancel",)) == "speechify has no cancel"
        assert SpeechifyAdapter.native_mulaw_8k and not SpeechifyAdapter.ends_on_quiet and "speechify" not in PENDING

    async def test_each_utterance_gets_its_own_session_and_the_key_stays_out_of_the_log(self, tmp_path):
        import base64
        import json

        import websockets

        from tts_bench.adapters.speechify import SpeechifyAdapter
        from tts_bench.registry import HARPER

        seen: list[list[dict]] = []
        requests: list = []
        pcm = b"\x01\x00" * 240

        def process_response(connection, request, response):
            response.headers["Speechify-Request-Id"] = f"req-{len(seen) + 1}"
            response.headers["RateLimit-Remaining"] = str(9 - len(seen))

        async def serve(ws):
            frames: list[dict] = []
            seen.append(frames)
            requests.append(ws.request)
            async for raw in ws:
                frame = json.loads(raw)
                frames.append(frame)
                if frame["type"] == "input.text":
                    await ws.send(json.dumps({"type": "speech.chunk", "audio": base64.b64encode(pcm).decode()}))
                elif frame["type"] == "input.close":
                    await ws.send(json.dumps({"type": "speech.done", "billable_characters_count": 12,
                                              "audio_duration_ms": 20, "reason": "closed"}))
                    await ws.close()

        clock = Clock()
        log = EventLog(clock, raw_path=tmp_path / "raw.jsonl")
        speechify = SpeechifyAdapter(TTSConfig("simba-3.5", HARPER), "secret-key", log, clock)
        async with websockets.serve(serve, "127.0.0.1", 0, process_response=process_response) as server:
            speechify.base = f"ws://127.0.0.1:{server.sockets[0].getsockname()[1]}/v1/audio/stream/ws"
            async with speechify:
                for context_id in ("first", "repeat"):
                    synthesis = await speechify.open_context(context_id)
                    assert synthesis.t0 is None
                    await speechify.send(context_id, "Hello ")
                    await speechify.send(context_id, "there.")
                    await speechify.finish(context_id)
                    done = await speechify.wait(context_id, 5.0)
                    assert bytes(done.pcm) == pcm * 2 and done.meta["ended_by"] == "provider"
        assert [[frame["type"] for frame in frames] for frames in seen] == [["input.text", "input.text", "input.close"]] * 2
        assert all(r.headers["Authorization"] == "Bearer secret-key" and "model=simba-3.5" in r.path for r in requests)
        assert [speechify.contexts[c].meta["request_id"] for c in ("first", "repeat")] == ["req-1", "req-2"]
        assert [speechify.contexts[c].meta["ratelimit_remaining"] for c in ("first", "repeat")] == ["9", "8"]
        raw = (tmp_path / "raw.jsonl").read_text()
        assert "secret-key" not in raw and "secret-key" not in str(log.events) and "<640 b64 chars>" in raw

    async def test_a_recording_cut_short_is_an_error_and_a_full_account_is_a_refusal(self):
        import base64
        import http
        import json

        import pytest
        import websockets

        from tts_bench.adapters.base import AdapterError, is_refusal
        from tts_bench.adapters.speechify import SpeechifyAdapter
        from tts_bench.registry import HARPER

        pcm = b"\x01\x00" * 240
        ending = {"mode": ""}

        def process_request(connection, request):
            if ending["mode"] == "429":
                return connection.respond(http.HTTPStatus.TOO_MANY_REQUESTS, '{"error":{"code":"rate_limited"}}')
            return None

        async def serve(ws):
            async for raw in ws:
                if json.loads(raw)["type"] != "input.close":
                    continue
                await ws.send(json.dumps({"type": "speech.chunk", "audio": base64.b64encode(pcm).decode()}))
                if ending["mode"] == "shutdown":
                    await ws.send(json.dumps({"type": "speech.done", "billable_characters_count": 6,
                                              "audio_duration_ms": 10, "reason": "shutdown"}))
                    await ws.close(1001)
                else:
                    await ws.close(1011 if ending["mode"] == "fault" else 1000)

        clock = Clock()
        async with websockets.serve(serve, "127.0.0.1", 0, process_request=process_request) as server:
            base = f"ws://127.0.0.1:{server.sockets[0].getsockname()[1]}/v1/audio/stream/ws"
            for mode, expected in (("fault", "closed before speech.done"), ("clean", "closed before speech.done"),
                                   ("shutdown", "speech.done with reason 'shutdown'")):
                ending["mode"] = mode
                speechify = SpeechifyAdapter(TTSConfig("simba-3.5", HARPER), "k", EventLog(clock), clock)
                speechify.base = base
                async with speechify:
                    await speechify.open_context("main")
                    await speechify.send("main", "Hello.")
                    await speechify.finish("main")
                    synthesis = await speechify.wait("main", 5.0)
                assert synthesis.error.startswith(expected), mode
                assert synthesis.t_done is None and synthesis.meta["ended_by"] != "timeout" and not is_refusal(synthesis.error)
            assert synthesis.meta["reason"] == "shutdown"
            ending["mode"] = "429"
            speechify = SpeechifyAdapter(TTSConfig("simba-3.5", HARPER), "k", EventLog(clock), clock)
            speechify.base = base
            with pytest.raises(AdapterError) as refused:
                await speechify.connect()
            assert is_refusal(str(refused.value))

        speechify, _ = adapter(SpeechifyAdapter, "simba-3.5", HARPER)
        synthesis = await speechify.open_context("main")
        speechify._on_message({"type": "speech.chunk", "audio": base64.b64encode(b"\x01\x00\x02").decode()})
        assert synthesis.error.endswith("ends inside a 16-bit sample") and bytes(synthesis.pcm) == b""

    async def test_a_speech_done_for_any_reason_but_closed_is_an_error_that_keeps_its_audio_and_counts(self):
        import base64

        from tts_bench.adapters.speechify import SpeechifyAdapter
        from tts_bench.registry import HARPER

        for reason in ("idle", "session_limit", "shutdown", None):
            speechify, _ = adapter(SpeechifyAdapter, "simba-3.5", HARPER)
            synthesis = await speechify.open_context("main")
            speechify._on_message({"type": "speech.chunk", "audio": base64.b64encode(b"\x01\x00" * 4).decode()})
            speechify._on_message({"type": "speech.done", "reason": reason, "billable_characters_count": 5,
                                   "audio_duration_ms": 1})
            assert synthesis.error == f"speech.done with reason {reason!r}, not 'closed'", reason
            assert synthesis.done.is_set() and synthesis.t_done is None and bytes(synthesis.pcm) == b"\x01\x00" * 4
            assert synthesis.meta["reason"] == reason and synthesis.meta["billable_characters"] == 5
            assert synthesis.meta["server_duration_ms"] == 1

    async def test_a_refused_key_or_an_unknown_voice_stops_the_cell_before_any_text_is_sent(self):
        import http

        import pytest
        import websockets

        from tts_bench.adapters.base import AdapterError
        from tts_bench.adapters.speechify import SpeechifyAdapter

        answer: dict = {}
        sessions: list = []

        def process_request(connection, request):
            return connection.respond(answer["status"], answer["body"])

        async def serve(ws):
            sessions.append(ws.request.path)

        clock = Clock()
        async with websockets.serve(serve, "127.0.0.1", 0, process_request=process_request) as server:
            base = f"ws://127.0.0.1:{server.sockets[0].getsockname()[1]}/v1/audio/stream/ws"
            for status, code in ((http.HTTPStatus.UNAUTHORIZED, "unauthorized"),
                                 (http.HTTPStatus.PAYMENT_REQUIRED, "payment_required"),
                                 (http.HTTPStatus.NOT_FOUND, "voice_not_found")):
                answer.update(status=status, body=f'{{"error":{{"code":"{code}"}}}}')
                speechify = SpeechifyAdapter(TTSConfig("simba-3.5", "no-such-voice"), "k", EventLog(clock), clock)
                speechify.base = base
                # The runner records an AdapterError at connect as a void that a resume runs again.
                with pytest.raises(AdapterError, match=f"HTTP {status.value}"):
                    await speechify.connect()
                assert speechify.contexts == {}
        assert sessions == []

    def test_the_lineup_and_the_sandbox_allowlist(self):
        from urllib.parse import urlsplit

        from tts_bench.adapters.speechify import SpeechifyAdapter
        from tts_bench.registry import HARPER

        entry = PROVIDERS["speechify"]
        assert entry.adapter is SpeechifyAdapter and entry.credential_env == "SPEECHIFY_API_KEY"
        assert entry.default_model == "simba-3.5"
        assert [(m.model, m.voice, m.rate) for m in entry.models] == [
            ("simba-3.5", HARPER, 24000), ("simba-3.2", HARPER, 24000), ("simba-3.0", HARPER, 24000)]
        assert [m.model for key, m in lineup() if key == "speechify"] == ["simba-3.5", "simba-3.2", "simba-3.0"]
        for m in entry.models:
            instance, _ = adapter(SpeechifyAdapter, m.model, m.voice)
            assert urlsplit(instance.url).hostname == "api.speechify.ai"   # the host sandbox.mjs allows

    async def test_a_run_measures_streaming_and_continuation_excludes_cancel_and_retries_refusals(self, tmp_path,
                                                                                                 monkeypatch):
        import base64
        import json
        import re
        from urllib.parse import parse_qs, urlsplit

        import pytest
        import websockets

        from tts_bench import corpus
        from tts_bench.adapters.speechify import SpeechifyAdapter
        from tts_bench.probes import Cancel, Continuation, Repeat, StreamedInput
        from tts_bench.registry import HARPER

        items = corpus.by_id()
        greet, hold, prep = items["prose.greet"], items["prose.hold"], items["long.prep"]
        tone = (8000).to_bytes(2, "little", signed=True) + (-8000).to_bytes(2, "little", signed=True)
        sessions: list[dict] = []

        def chunk(text: str) -> str:
            # 1 ms of tone per character at 24 kHz: the audio depends only on the text, however it was split.
            return json.dumps({"type": "speech.chunk", "audio": base64.b64encode(tone * 12 * len(text)).decode()})

        async def serve(ws):
            session = {"path": ws.request.path, "auth": ws.request.headers["Authorization"], "frames": []}
            sessions.append(session)
            heard = held = ""
            async for raw in ws:
                frame = json.loads(raw)
                session["frames"].append(frame)
                if frame["type"] == "input.text":
                    heard += frame["text"]
                    held += frame["text"]
                    # As live: a sentence is spoken once its closing punctuation and the space after it arrive.
                    while (end := re.search(r"[.?!] ", held)) is not None:
                        await ws.send(chunk(held[:end.end()]))
                        held = held[end.end():]
                elif frame["type"] == "input.close":
                    if heard == hold.text:
                        await ws.send(json.dumps({"type": "speech.error", "error": {
                            "code": "payment_required", "message": "Your balance is exhausted."}}))
                    else:
                        if held:
                            await ws.send(chunk(held))
                        await ws.send(json.dumps({"type": "speech.done", "reason": "closed",
                                                  "billable_characters_count": len(heard),
                                                  "audio_duration_ms": len(heard)}))
                    await ws.close()

        async with websockets.serve(serve, "127.0.0.1", 0) as server:
            monkeypatch.setattr(SpeechifyAdapter, "base",
                                f"ws://127.0.0.1:{server.sockets[0].getsockname()[1]}/v1/audio/stream/ws")
            spec = RunSpec(provider="speechify", items=[greet, hold, prep], repeats=1, sentinel=False,
                           probes=[OneShot(), Repeat(), StreamedInput(words_per_s=100), Continuation(frame_gap_ms=10),
                                   Cancel()], store=str(tmp_path))
            runner = Runner(spec, api_key="secret-key")
            await runner.run()
        cells = {(c.probe, c.item): c for c in runner.cells}

        shot = cells[("one_shot", "prose.greet")]
        assert shot.verdict == "pass" and shot.values["ttfa_ms"] is not None
        assert shot.values["audio_ms"] == pytest.approx(len(greet.text), abs=1)
        repeat = cells[("repeat", "prose.greet")]
        assert repeat.verdict == "pass" and repeat.values["identical_pcm"] is True
        streamed = cells[("streamed_input", "prose.greet")]
        assert streamed.verdict == "pass" and streamed.values["words"] == len(greet.text.split())
        assert streamed.values["started_before_input_done"] is True    # the first sentence spoke while words still came
        continuation = cells[("continuation", "long.prep")]
        assert continuation.verdict == "pass" and continuation.values["frames"] > 1
        assert continuation.values["duration_delta_ms"] == pytest.approx(0, abs=1)
        cancels = [c for c in runner.cells if c.probe == "cancel"]
        assert cancels and all(c.void == "configuration not supported: speechify has no cancel" for c in cancels)
        for probe in ("one_shot", "repeat", "streamed_input"):
            assert cells[(probe, "prose.hold")].void.startswith("provider refused: payment_required"), probe
        # Only the refused cells run again on a resume; measurements and declared exclusions stay.
        assert {(p.probe.name, p.item.id) for p in runner.pending()} == {
            ("one_shot", "prose.hold"), ("repeat", "prose.hold"), ("streamed_input", "prose.hold")}

        # One utterance per session: warm-up 1, one_shot 3, repeat 6, streamed 3, continuation 2 (whole and framed), cancel none.
        assert len(sessions) == 15
        for session in sessions:
            kinds = [frame["type"] for frame in session["frames"]]
            assert kinds[-1] == "input.close" and kinds.count("input.close") == 1 and set(kinds[:-1]) == {"input.text"}
            assert session["auth"] == "Bearer secret-key"
            assert parse_qs(urlsplit(session["path"]).query) == {
                "voice_id": [HARPER], "model": ["simba-3.5"], "output_format": ["pcm_24000"], "language": ["en-US"]}
        assert runner.config.model == "simba-3.5" and runner.config.voice == HARPER
        assert not [p for p in tmp_path.rglob("*.jsonl") if "secret-key" in p.read_text()]


async def _speechify_http_server(stream, models_status: int = 200):
    """A local stand-in for api.speechify.ai: ``GET /v1/audio/models`` and ``POST /v1/audio/stream``."""
    from aiohttp import web

    requests: list[dict] = []

    async def models(request):
        return web.json_response({"models": []}, status=models_status)

    async def speak(request):
        body = await request.json()
        requests.append({"auth": request.headers.get("Authorization"), "body": body})
        return await stream(request, body)

    app = web.Application()
    app.router.add_get("/v1/audio/models", models)
    app.router.add_post("/v1/audio/stream", speak)
    runner = web.AppRunner(app)
    await runner.setup()
    site = web.TCPSite(runner, "127.0.0.1", 0)
    await site.start()
    return runner, f"http://127.0.0.1:{site._server.sockets[0].getsockname()[1]}", requests


async def _pcm_response(request, pcm: bytes, pieces: tuple[int, ...] = (7, 333, 1, 4096)):
    """Stream ``pcm`` in pieces that cut through samples, as Speechify's chunked body does live."""
    import asyncio

    from aiohttp import web

    response = web.StreamResponse(headers={
        "Content-Type": "audio/L16;rate=24000;channels=1", "Speechify-Request-Id": "req-1",
        "RateLimit-Remaining": "58", "Server-Timing": "ttfb;dur=44.2, model;dur=35.5"})
    await response.prepare(request)
    at, turn = 0, 0
    while at < len(pcm):
        size = pieces[turn % len(pieces)]
        await response.write(pcm[at:at + size])
        await asyncio.sleep(0)
        at, turn = at + size, turn + 1
    await response.write_eof()
    return response


class TestSpeechifyHTTP:
    def test_the_request_body_the_prewarm_and_what_a_whole_text_request_cannot_do(self):
        from tts_bench.adapters.speechify_http import SpeechifyHTTPAdapter
        from tts_bench.registry import HARPER

        speechify, _ = adapter(SpeechifyHTTPAdapter, "simba-3.5", HARPER)
        assert f"{speechify.base}{speechify.speech_path}" == "https://api.speechify.ai/v1/audio/stream"
        assert speechify._prewarm_url() == "https://api.speechify.ai/v1/audio/models"
        assert speechify._request_args("Your total is $42.")["json"] == {
            "input": "Your total is $42.", "voice_id": HARPER, "model": "simba-3.5", "language": "en-US",
            "output_format": "pcm_24000"}
        assert not (speechify.supports_streamed_input or speechify.supports_cancel or speechify.supports_continuation)

    def test_the_lineup_shares_the_websocket_key_and_host(self):
        from urllib.parse import urlsplit

        from tts_bench.adapters.speechify_http import SpeechifyHTTPAdapter
        from tts_bench.registry import HARPER

        entry = PROVIDERS["speechify-http"]
        assert entry.adapter is SpeechifyHTTPAdapter and entry.credential_env == "SPEECHIFY_API_KEY"
        assert [(m.model, m.voice, m.rate) for m in entry.models] == [
            ("simba-3.5", HARPER, 24000), ("simba-3.2", HARPER, 24000), ("simba-3.0", HARPER, 24000)]
        # The websocket lineup is unchanged by the HTTP one.
        assert [m.model for key, m in lineup() if key == "speechify"] == ["simba-3.5", "simba-3.2", "simba-3.0"]
        assert urlsplit(SpeechifyHTTPAdapter.base).hostname == "api.speechify.ai"   # the host sandbox.mjs allows

    async def test_a_split_sample_is_held_for_the_next_chunk_and_a_stray_byte_at_the_end_is_an_error(self):
        from tts_bench.adapters.speechify_http import SpeechifyHTTPAdapter
        from tts_bench.registry import HARPER

        speechify, _ = adapter(SpeechifyHTTPAdapter, "simba-3.5", HARPER)
        whole = bytes(range(200)) * 3                                   # 600 bytes, 300 samples
        synthesis = await speechify.open_context("main")
        for piece in (whole[:7], whole[7:340], whole[340:341], whole[341:]):
            speechify._on_audio("main", piece)
        speechify._on_done("main")
        assert bytes(synthesis.pcm) == whole and synthesis.timeline.n_samples == 300 and synthesis.error is None

        cut = await speechify.open_context("cut")
        speechify._on_audio("cut", whole[:9])
        speechify._on_done("cut")
        assert cut.error == "the stream ended inside a 16-bit sample" and len(cut.pcm) == 8

    async def test_a_run_measures_one_shot_and_repeat_excludes_the_rest_and_retries_refusals(self, tmp_path,
                                                                                             monkeypatch):
        import json

        import pytest
        from aiohttp import web

        from tts_bench import corpus
        from tts_bench.adapters.speechify_http import SpeechifyHTTPAdapter
        from tts_bench.probes import Cancel, Continuation, Repeat, StreamedInput
        from tts_bench.registry import HARPER

        items = corpus.by_id()
        greet, hold, prep = items["prose.greet"], items["prose.hold"], items["long.prep"]
        tone = (8000).to_bytes(2, "little", signed=True) + (-8000).to_bytes(2, "little", signed=True)

        async def stream(request, body):
            if body["input"] == hold.text:
                return web.json_response({"error": {"code": "payment_required", "message": "Your balance is exhausted."}},
                                         status=402)
            return await _pcm_response(request, tone * 12 * len(body["input"]))   # 1 ms of audio per character

        server, base, requests = await _speechify_http_server(stream)
        try:
            monkeypatch.setattr(SpeechifyHTTPAdapter, "base", base)
            spec = RunSpec(provider="speechify-http", items=[greet, hold, prep], repeats=1, sentinel=False,
                           probes=[OneShot(), Repeat(), StreamedInput(words_per_s=100), Continuation(frame_gap_ms=10),
                                   Cancel()], store=str(tmp_path))
            runner = Runner(spec, api_key="secret-key")
            await runner.run()
        finally:
            await server.cleanup()
        cells = {(c.probe, c.item): c for c in runner.cells}

        shot = cells[("one_shot", "prose.greet")]
        assert shot.verdict == "pass" and shot.values["ttfa_ms"] is not None
        assert shot.values["audio_ms"] == pytest.approx(len(greet.text), abs=1)
        repeat = cells[("repeat", "prose.greet")]
        assert repeat.verdict == "pass" and repeat.values["identical_pcm"] is True
        for probe in ("streamed_input", "continuation", "cancel"):
            excluded = [c for c in runner.cells if c.probe == probe]
            assert excluded and all(c.void.startswith("configuration not supported") for c in excluded), probe
        for probe in ("one_shot", "repeat"):
            assert cells[(probe, "prose.hold")].void.startswith("provider refused: HTTP 402"), probe
        assert {(p.probe.name, p.item.id) for p in runner.pending()} == {("one_shot", "prose.hold"), ("repeat", "prose.hold")}

        # One request per utterance (warm-up 1, one_shot 3, repeat 6), the settings in the body and the key only in the header.
        assert len(requests) == 10
        for request in requests:
            assert request["auth"] == "Bearer secret-key"
            assert {k: v for k, v in request["body"].items() if k != "input"} == {
                "voice_id": HARPER, "model": "simba-3.5", "language": "en-US", "output_format": "pcm_24000"}
        assert runner.config.model == "simba-3.5" and runner.config.voice == HARPER
        syntheses = json.dumps([json.loads(p.read_text()) for p in tmp_path.rglob("syntheses.json")])
        assert "req-1" in syntheses and "ttfb;dur=44.2" in syntheses   # request id and Speechify's own timing kept
        # The run's records (harness.patch, a diff of this uncommitted test, is not one of them).
        assert not [p for p in tmp_path.rglob("*.json*") if "secret-key" in p.read_text()]

    async def test_a_refused_key_stops_before_t0_and_a_cut_or_refused_stream_is_an_error(self):
        import asyncio

        import pytest
        from aiohttp import web

        from tts_bench.adapters.base import AdapterError, is_refusal
        from tts_bench.adapters.speechify_http import SpeechifyHTTPAdapter
        from tts_bench.registry import HARPER

        async def stream(request, body):
            if body["input"] == "busy":
                return web.json_response({"error": {"code": "rate_limited"}}, status=429)
            if body["input"] == "odd":
                return await _pcm_response(request, b"\x01\x00" * 100 + b"\x01")
            # A body that stops partway: the connection drops before the chunked transfer completes.
            response = web.StreamResponse(headers={"Content-Type": "audio/L16;rate=24000;channels=1"})
            await response.prepare(request)
            await response.write(b"\x01\x00" * 100)
            await asyncio.sleep(0.05)
            request.transport.close()
            return response

        async def speak(base: str, text: str):
            clock = Clock()
            speechify = SpeechifyHTTPAdapter(TTSConfig(model="simba-3.5", voice=HARPER), "secret-key",
                                             EventLog(clock), clock)
            speechify.base = base
            async with speechify:
                await speechify.open_context("main")
                await speechify.send("main", text)
                await speechify.finish("main")
                return await speechify.wait("main", 5.0)

        refused, base, _ = await _speechify_http_server(stream, models_status=401)
        try:
            with pytest.raises(AdapterError, match="rejected the key"):
                await speak(base, "never sent")
        finally:
            await refused.cleanup()

        server, base, requests = await _speechify_http_server(stream)
        try:
            busy = await speak(base, "busy")
            odd = await speak(base, "odd")
            cut = await speak(base, "cut short")
        finally:
            await server.cleanup()
        assert busy.error.startswith("HTTP 429") and is_refusal(busy.error)
        assert odd.error == "the stream ended inside a 16-bit sample" and len(odd.pcm) == 200
        assert cut.error is not None and cut.error.startswith("http: ") and not is_refusal(cut.error)
        assert len(requests) == 3


class TestLineupRates:
    def test_a_model_that_emits_one_rate_names_it_and_the_rest_keep_the_default(self):
        assert PROVIDERS["hume"].rate_for("octave-2") == 48000
        assert PROVIDERS["cartesia"].rate_for("sonic-3.6") == 24000
        assert PROVIDERS["cartesia"].rate_for("a-model-outside-the-lineup") == 24000


# -- HeyGen ------------------------------------------------------------------

# Odd chunk sizes, so a chunk ends inside a sample the way a TCP read can.
HEYGEN_PCM = bytes(range(256)) * 40                     # 10240 bytes: 5120 samples at 24 kHz
HEYGEN_CHUNKS = (1001, 2047, 3, 4095, 3094)
assert sum(HEYGEN_CHUNKS) == len(HEYGEN_PCM)


class FakeHeyGen:
    """The two HeyGen endpoints the adapter calls, scripted per test.

    ``speech`` maps the request text to a mode: ``ok`` streams ``HEYGEN_PCM``
    as raw PCM in ``HEYGEN_CHUNKS``; ``rate`` labels it 44.1 kHz; ``sse`` sends
    events instead of PCM; ``half`` ends inside a sample; ``429`` and ``503``
    answer with HeyGen's error envelope.
    """

    def __init__(self) -> None:
        self.voice_status, self.voice_state = 200, "ACTIVE"
        self.speech = lambda text: "ok"
        self.requests: list[dict] = []
        self.base = ""

    def _seen(self, request: web.Request, body: dict | None = None) -> None:
        self.requests.append({"method": request.method, "path": request.path, "body": body,
                              "key": request.headers.get("X-Api-Key"),
                              "client_port": request.transport.get_extra_info("peername")[1]})

    async def voice(self, request: web.Request) -> web.Response:
        self._seen(request)
        if request.headers.get("X-Api-Key") != "secret-key":
            return web.json_response({"error": {"code": "unauthorized", "message": "Unauthorized"}}, status=401)
        if self.voice_status != 200:
            return web.json_response({"error": {"code": "voice_not_found", "message": "Voice not found"}}, status=self.voice_status)
        return web.json_response({"data": {"voice_id": request.match_info["voice_id"], "status": self.voice_state}})

    async def speak(self, request: web.Request) -> web.StreamResponse:
        body = await request.json()
        self._seen(request, body)
        mode = self.speech(body["text"])
        if mode in ("429", "503"):
            code = {"429": "rate_limit_exceeded", "503": "service_unavailable"}[mode]
            return web.json_response({"error": {"code": code, "message": code.replace("_", " ")}}, status=int(mode),
                                     headers={"Retry-After": "2"} if mode == "429" else None)
        rate = "44100" if mode == "rate" else str(body["output_format"]["sample_rate_hertz"])
        response = web.StreamResponse(headers={
            "Content-Type": "text/event-stream" if mode == "sse" else "audio/pcm",
            "X-Audio-Sample-Rate": rate, "X-Audio-Channels": "1", "X-Request-Id": "req-1", "Content-Language": "en"})
        await response.prepare(request)
        start = 0
        for size in HEYGEN_CHUNKS:
            await response.write(HEYGEN_PCM[start:start + size])
            start += size
            await asyncio.sleep(0.01)                         # separate reads on the client
        if mode == "half":
            await response.write(b"\x07")
        await response.write_eof()
        return response


@pytest.fixture
async def fake_heygen():
    fake = FakeHeyGen()
    app = web.Application()
    app.router.add_get("/v3/models/audio/voices/{voice_id}", fake.voice)
    app.router.add_post("/v3/models/audio/tts/stream", fake.speak)
    runner = web.AppRunner(app)
    await runner.setup()
    site = web.TCPSite(runner, "127.0.0.1", 0)
    await site.start()
    fake.base = f"http://127.0.0.1:{site._server.sockets[0].getsockname()[1]}"
    try:
        yield fake
    finally:
        await runner.cleanup()


@pytest.fixture(autouse=True)
def empty_heygen_request_window():
    """Each test starts with no HeyGen requests in the last minute, so none of them is paced by another."""
    heygen._SENT.clear()
    yield
    heygen._SENT.clear()


def heygen_adapter(base: str, tmp_path=None, model: str = "heygen-voice-1-turbo", **options: str) -> HeyGenTTSAdapter:
    clock = Clock()
    log = EventLog(clock, raw_path=tmp_path / "raw.jsonl") if tmp_path else EventLog(clock)
    instance = HeyGenTTSAdapter(TTSConfig(model=model, voice=NADINE, options=tuple(options.items())), "secret-key", log, clock)
    instance.base = base
    return instance


async def speak(instance: HeyGenTTSAdapter, text: str = "Your total is $42."):
    async with instance:
        await instance.open_context("main")
        await instance.send("main", text)
        await instance.finish("main")
        return await instance.wait("main", 5.0)


class TestHeyGen:
    def test_the_request_asks_for_raw_pcm_at_the_configured_rate_and_names_the_language(self):
        turbo = heygen_adapter(HeyGenTTSAdapter.base)
        assert f"{turbo.base}{turbo.speech_path}" == "https://api.heygen.com/v3/models/audio/tts/stream"
        assert turbo._prewarm_url() == f"https://api.heygen.com/v3/models/audio/voices/{NADINE}"
        assert turbo._headers() == {"X-Api-Key": "secret-key"}
        assert turbo._request_args("Your total is $42.")["json"] == {
            "model": "heygen-voice-1-turbo", "voice_id": NADINE, "text": "Your total is $42.", "language": "en",
            "output_format": {"encoding": "pcm", "sample_rate_hertz": 24000}}

        clock = Clock()
        tuned = HeyGenTTSAdapter(TTSConfig(model="heygen-voice-1", voice=NADINE, sample_rate=16000,
                                           options=(("expressiveness_boost", "0.5"), ("language", "es"))),
                                 "secret-key", EventLog(clock), clock)
        body = tuned._request_args("Hola.")["json"]
        assert body["expressiveness_boost"] == 0.5 and body["language"] == "es"
        assert body["output_format"] == {"encoding": "pcm", "sample_rate_hertz": 16000}

    def test_what_the_protocol_cannot_do_is_declared(self):
        config = TTSConfig(model="heygen-voice-1-turbo", voice=NADINE)
        assert HeyGenTTSAdapter.unsupported_reason(config, (StreamedInput.needs)) == "heygen-speech has no streamed input"
        assert HeyGenTTSAdapter.unsupported_reason(config, ("cancel",)) == "heygen-speech has no cancel"
        assert HeyGenTTSAdapter.unsupported_reason(config, ("continuation",)) == "heygen-speech has no continuation"
        assert HeyGenTTSAdapter.unsupported_reason(config) is None
        assert HeyGenTTSAdapter.unsupported_reason(TTSConfig("heygen-voice-1-turbo", NADINE, sample_rate=23000)) is not None
        assert HeyGenTTSAdapter.native_mulaw_8k and HeyGenTTSAdapter.transport == "http"

    async def test_one_request_streams_whole_samples_on_the_connection_the_prewarm_opened(self, fake_heygen, tmp_path):
        done = await speak(heygen_adapter(fake_heygen.base, tmp_path))
        assert done.error is None and done.meta["ended_by"] == "provider"
        assert bytes(done.pcm) == HEYGEN_PCM
        # An odd byte waits for the sample it starts, so the timeline counts exactly the samples received.
        assert done.timeline.n_samples * 2 == len(HEYGEN_PCM)
        assert len(done.timeline.chunks) >= 3 and done.t_first_chunk < done.t_last_chunk
        prewarm, speech = fake_heygen.requests
        assert (prewarm["method"], speech["method"]) == ("GET", "POST")
        assert prewarm["client_port"] == speech["client_port"]          # the handshake stayed before t0
        assert speech["key"] == "secret-key" and speech["body"]["language"] == "en"
        assert done.meta["headers"]["x-request-id"] == "req-1" and done.meta["headers"]["x-audio-sample-rate"] == "24000"
        raw = (tmp_path / "raw.jsonl").read_text()
        assert "secret-key" not in raw and "$42" not in raw and '"text": "<18 chars>"' in raw

    @pytest.mark.parametrize("mode, error", [
        ("rate", "asked for 24000 Hz, got 44100 Hz"),
        ("sse", "expected audio/pcm, got text/event-stream"),
        ("half", "stream ended inside a sample (1 trailing byte)"),
    ])
    async def test_audio_other_than_what_was_asked_for_is_an_error_not_a_measurement(self, fake_heygen, mode, error):
        fake_heygen.speech = lambda text: mode
        done = await speak(heygen_adapter(fake_heygen.base))
        assert done.error == error and done.done.is_set()
        assert not is_refusal(done.error)                     # the service's fault, not the account's

    async def test_a_rate_limit_is_a_refusal_and_a_busy_service_is_a_failure(self, fake_heygen):
        fake_heygen.speech = lambda text: "429"
        limited = await speak(heygen_adapter(fake_heygen.base))
        assert limited.error.startswith("HTTP 429") and "rate_limit_exceeded" in limited.error and is_refusal(limited.error)
        assert limited.meta["headers"]["retry-after"] == "2" and not limited.pcm

        fake_heygen.speech = lambda text: "503"
        busy = await speak(heygen_adapter(fake_heygen.base))
        assert busy.error.startswith("HTTP 503") and not is_refusal(busy.error)

    @pytest.mark.parametrize("voice_status, voice_state, key, message", [
        (200, "ACTIVE", "wrong-key", "rejected the key: HTTP 401"),
        (404, "ACTIVE", "secret-key", "is not available to this key"),
        (200, "PENDING", "secret-key", "is PENDING, not ACTIVE"),
    ])
    async def test_a_refused_key_or_an_unusable_voice_stops_the_cell_before_t0(self, fake_heygen, voice_status,
                                                                               voice_state, key, message):
        fake_heygen.voice_status, fake_heygen.voice_state = voice_status, voice_state
        instance = heygen_adapter(fake_heygen.base)
        instance.api_key = key
        with pytest.raises(AdapterError, match=message):
            await instance.connect()
        assert [r["method"] for r in fake_heygen.requests] == ["GET"]   # no speech request was sent
        assert instance._session.closed

    def test_a_cell_waits_until_two_more_requests_fit_in_the_last_minute(self):
        assert wait_for_room(deque(), 2, 30, now=100.0) == 0.0
        assert wait_for_room(deque(float(t) for t in range(28)), 2, 30, now=30.0) == 0.0          # 28 + 2 fit
        full = deque(float(t) for t in range(29))                                                 # sent at 0..28 s
        assert wait_for_room(full, 2, 30, now=30.0) == pytest.approx(31.0)                       # until 0 s leaves the window
        assert wait_for_room(full, 2, 30, now=61.0) == 0.0 and full[0] == 1.0                     # 0 s has left: 28 remain
        assert wait_for_room(deque([0.0] * 50), 2, 0, now=1.0) == 0.0                             # 0 turns pacing off
        assert wait_for_room(deque([10.0]), 2, 1, now=20.0) == pytest.approx(51.0)               # a limit of 1 still paces

    async def test_the_pacing_wait_happens_before_t0(self, fake_heygen, tmp_path, monkeypatch):
        monkeypatch.setattr(heygen, "WINDOW_S", 0.3)
        heygen._SENT.extend([time.monotonic()] * 29)          # the limit is all but used, and frees up in 0.3 s
        started = time.monotonic()
        done = await speak(heygen_adapter(fake_heygen.base, tmp_path))
        assert time.monotonic() - started >= 0.25
        assert done.error is None and (done.t_first_chunk - done.t0) < 0.25   # the wait is not in first audio
        assert '"paced_s"' in (tmp_path / "raw.jsonl").read_text()
        assert len(heygen._SENT) == 1                          # the expired 29 are gone; this request is recorded

    async def test_a_run_measures_what_heygen_can_do_excludes_the_rest_and_retries_refusals(self, fake_heygen,
                                                                                         tmp_path, monkeypatch):
        greet, hold = corpus.by_id()["prose.greet"], corpus.by_id()["prose.hold"]
        fake_heygen.speech = lambda text: "429" if text == hold.text else "ok"
        monkeypatch.setattr(HeyGenTTSAdapter, "base", fake_heygen.base)
        spec = RunSpec(provider="heygen", probes=[OneShot(), Repeat(), StreamedInput()], items=[greet, hold],
                       repeats=1, sentinel=False, store=str(tmp_path))
        runner = Runner(spec, api_key="secret-key")
        await runner.run()
        cells = {(c.probe, c.item): c for c in runner.cells}

        shot = cells[("one_shot", "prose.greet")]
        assert shot.verdict == "pass" and shot.values["ttfa_ms"] is not None
        assert shot.values["audio_ms"] == pytest.approx(len(HEYGEN_PCM) / 2 / 24000 * 1000, abs=1)
        repeat = cells[("repeat", "prose.greet")]
        assert repeat.verdict == "pass" and repeat.values["identical_pcm"] is True
        assert cells[("streamed_input", "prose.greet")].void == "configuration not supported: heygen-speech has no streamed input"
        refused = cells[("one_shot", "prose.hold")]
        assert refused.void.startswith("provider refused: HTTP 429")
        assert "one_shot/prose.hold/r1" in {p.cell_id for p in runner.pending()}          # a resume runs it again
        assert "one_shot/prose.greet/r1" not in {p.cell_id for p in runner.pending()}
        assert runner.config.model == "heygen-voice-1-turbo" and runner.config.voice == NADINE
        speech = [r for r in fake_heygen.requests if r["method"] == "POST"]
        assert len(speech) == 7                              # the warm-up, then one_shot once per item, repeat twice per item

    def test_the_lineup_and_the_sandbox_allowlist(self):
        entry = PROVIDERS["heygen"]
        assert entry.credential_env == "HEYGEN_API_KEY" and entry.default_model == "heygen-voice-1-turbo"
        assert [(m.model, m.voice, m.rate) for m in entry.models] == [
            ("heygen-voice-1-turbo", NADINE, 24000), ("heygen-voice-1", NADINE, 24000)]
        assert "heygen-voice-1-turbo-free" not in {m.model for m in entry.models}
        assert urlsplit(heygen_adapter(HeyGenTTSAdapter.base).base).hostname == "api.heygen.com"   # what sandbox.mjs allows

    def test_no_corpus_item_carries_text_heygen_reads_as_an_audio_tag_or_a_break(self):
        assert not [item.id for item in corpus.ITEMS if any(mark in item.text for mark in "[]<>")]


# -- HeyGen over the input-streaming websocket ---------------------------------

class FakeHeyGenSocket:
    """HeyGen's multi-context speech socket, scripted per test.

    Each context buffers its text; a flush speaks the buffer as ``frames`` audio
    frames whose ``alignment`` together covers exactly the characters spoken,
    ``gap_s`` apart, with ``last_gap_s`` before the final frame (a late tail).
    ``close_context`` lets a flushed context finish, then answers ``isFinal``,
    as HeyGen does. Frame sizes are odd on purpose, so a frame can end inside a
    sample.
    """

    def __init__(self, frames: int = 3, gap_s: float = 0.01, last_gap_s: float = 0.01,
                 unaligned_stop: bool = False, restart_after: int | None = None) -> None:
        self.frames, self.gap_s, self.last_gap_s = frames, gap_s, last_gap_s
        self.unaligned_stop = unaligned_stop        # speak the closing full stop but leave it out of the alignment
        self.restart_after = restart_after          # close 1012 after this many frames, as HeyGen's restarts do
        self.handshakes: list[dict] = []
        self.received: list[dict] = []
        self.error_on_text: str | None = None

    async def serve(self, ws) -> None:
        import base64
        import json
        from urllib.parse import parse_qs

        query = {k: v[0] for k, v in parse_qs(urlsplit(ws.request.path).query).items()}
        self.handshakes.append({"path": urlsplit(ws.request.path).path, "query": query,
                                "key": ws.request.headers.get("X-Api-Key")})
        buffers: dict[str, str] = {}
        speaking: dict[str, asyncio.Task] = {}

        async def speak(context_id: str, text: str) -> None:
            cuts = [round(len(text) * i / self.frames) for i in range(self.frames + 1)]
            for index in range(self.frames):
                await asyncio.sleep(self.last_gap_s if index == self.frames - 1 else self.gap_s)
                if index == self.restart_after:
                    await ws.close(1012, "Service restarting; reconnect")
                    return
                chars = list(text[cuts[index]:cuts[index + 1]])
                # One sample per character; frame 0 ends inside a sample and frame 1 completes it.
                pcm = b"\x01" * (2 * len(chars) + {0: 1, 1: -1}.get(index, 0))
                if self.unaligned_stop and index == self.frames - 1 and chars[-1:] == ["."]:
                    chars = chars[:-1]
                await ws.send(json.dumps({"audio": base64.b64encode(pcm).decode(), "isFinal": None, "contextId": context_id,
                                          "alignment": {"chars": chars, "charStartTimesMs": [0] * len(chars),
                                                        "charDurationsMs": [10] * len(chars)},
                                          "normalizedAlignment": None}))

        async for raw in ws:
            frame = json.loads(raw)
            self.received.append(frame)
            context_id = frame.get("context_id", "default")
            if self.error_on_text and frame.get("text", " ") != " ":
                await ws.send(json.dumps({"message": self.error_on_text,
                                          "error": {"code": self.error_on_text.split(":")[0], "message": self.error_on_text}}))
                await ws.close(1008, self.error_on_text)
                return
            if frame.get("text") not in (None, " "):
                buffers[context_id] = buffers.get(context_id, "") + frame["text"]
            if frame.get("flush"):
                speaking[context_id] = asyncio.create_task(speak(context_id, buffers.pop(context_id, "")))
            if frame.get("close_context"):
                if context_id in speaking:
                    await speaking[context_id]
                await ws.send(json.dumps({"audio": "", "isFinal": True, "contextId": context_id, "synthesizedChars": 0}))
            if frame.get("close_socket"):
                await ws.close()
                return


def heygen_streaming_adapter(base: str, tmp_path=None, **options: str):
    from tts_bench.adapters.heygen_ws import HeyGenStreamingAdapter

    clock = Clock()
    log = EventLog(clock, raw_path=tmp_path / "raw.jsonl") if tmp_path else EventLog(clock)
    instance = HeyGenStreamingAdapter(TTSConfig(model="heygen-voice-1-turbo", voice=NADINE, options=tuple(options.items())),
                                      "secret-key", log, clock)
    instance.base = base
    return instance


class TestHeyGenStreaming:
    def test_the_socket_is_configured_in_the_url_with_sentence_mode_and_timings_on(self):
        from urllib.parse import parse_qs

        from tts_bench.adapters.heygen_ws import HeyGenStreamingAdapter

        turbo = heygen_streaming_adapter(HeyGenStreamingAdapter.base)
        url = urlsplit(turbo.url)
        assert (url.scheme, url.hostname, url.path) == ("wss", "api.heygen.com", "/v3/models/audio/tts/multi-stream-input")
        assert {k: v[0] for k, v in parse_qs(url.query).items()} == {
            "voice_id": NADINE, "model": "heygen-voice-1-turbo", "output_format": "pcm_24000", "language": "en",
            "auto_mode": "true", "with_timestamps": "true", "inactivity_timeout": "60"}
        assert turbo._headers() == {"X-Api-Key": "secret-key"}
        tuned = heygen_streaming_adapter(HeyGenStreamingAdapter.base, auto_mode="false", expressiveness_boost="0.5")
        assert "auto_mode=false" in tuned.url and "expressiveness_boost=0.5" in tuned.url
        config = TTSConfig(model="heygen-voice-1-turbo", voice=NADINE)
        assert HeyGenStreamingAdapter.unsupported_reason(config, ("streamed_input", "cancel", "continuation")) is None
        assert not HeyGenStreamingAdapter.ends_on_quiet and HeyGenStreamingAdapter.transport == "websocket"

    async def test_a_context_is_done_when_every_character_sent_has_been_spoken(self):
        from tts_bench.adapters.heygen_ws import HeyGenStreamingAdapter

        heygen_ws, sent = adapter(HeyGenStreamingAdapter, "heygen-voice-1-turbo", NADINE)
        synthesis = await heygen_ws.open_context("main")
        await heygen_ws.send("main", "Hello there. ")
        await heygen_ws.send("main", "Bye.")
        # Sentence mode speaks the first sentence before the input is complete: not done, though every character so far is spoken.
        heygen_ws._on_message({"audio": "AQAB", "contextId": "main", "alignment": {"chars": list("Hello there. ")}})
        assert not synthesis.done.is_set() and bytes(synthesis.pcm) == b"\x01\x00"     # the odd byte waits
        heygen_ws._on_message({"audio": "AA==", "contextId": "main", "alignment": {"chars": list("Bye")}})
        assert bytes(synthesis.pcm) == b"\x01\x00\x01\x00"
        await heygen_ws.finish("main")
        assert sent[-1] == {"context_id": "main", "flush": True} and not synthesis.done.is_set()   # one character to go
        heygen_ws._on_message({"audio": "AgA=", "contextId": "main", "alignment": {"chars": ["."]}})
        assert synthesis.done.is_set() and synthesis.meta["aligned_chars"] == len("Hello there. Bye.")

        # Spoken in full before the flush: the flush itself ends it.
        early = await heygen_ws.open_context("early")
        await heygen_ws.send("early", "Hi.")
        heygen_ws._on_message({"audio": "AgA=", "contextId": "early", "alignment": {"chars": list("Hi.")}})
        assert not early.done.is_set()
        await heygen_ws.finish("early")
        assert early.done.is_set()

    async def test_close_context_is_the_cancel_and_is_final_acknowledges_it(self):
        from tts_bench.adapters.heygen_ws import HeyGenStreamingAdapter

        heygen_ws, sent = adapter(HeyGenStreamingAdapter, "heygen-voice-1-turbo", NADINE)
        synthesis = await heygen_ws.open_context("main")
        await heygen_ws.send("main", "A long answer.")
        await heygen_ws.finish("main")
        heygen_ws._on_message({"audio": "AgA=", "contextId": "main", "alignment": {"chars": list("A long")}})
        await heygen_ws.cancel("main")
        assert sent[-1] == {"context_id": "main", "close_context": True}
        heygen_ws._on_message({"audio": "AgA=", "contextId": "main", "alignment": {"chars": list(" answer.")}})
        assert not synthesis.done.is_set()          # after a stop, only HeyGen's isFinal (or quiet) ends it
        heygen_ws._on_message({"audio": "", "isFinal": True, "contextId": "main", "synthesizedChars": 14})
        assert synthesis.done.is_set() and synthesis.t_cancel_ack is not None and synthesis.meta["synthesized_chars"] == 14

    async def test_error_frames_are_recorded_and_a_rate_limit_is_a_refusal(self):
        from tts_bench.adapters.heygen_ws import HeyGenStreamingAdapter

        heygen_ws, _ = adapter(HeyGenStreamingAdapter, "heygen-voice-1-turbo", NADINE)
        limited = await heygen_ws.open_context("main")
        heygen_ws._on_message({"message": "Rate limit exceeded",
                               "error": {"code": "rate_limit_exceeded", "message": "Rate limit exceeded"}})
        assert limited.error == "rate_limit_exceeded: Rate limit exceeded" and is_refusal(limited.error)
        heygen_ws, _ = adapter(HeyGenStreamingAdapter, "heygen-voice-1-turbo", NADINE)
        broken = await heygen_ws.open_context("main")
        heygen_ws._on_message({"message": "Voice inference failed", "contextId": "main",
                               "error": {"code": "inference_failed", "message": "Voice inference failed"}})
        assert broken.error == "inference_failed: Voice inference failed" and not is_refusal(broken.error)
        slow = heygen_streaming_adapter(HeyGenStreamingAdapter.base)
        slow.config = TTSConfig(model="heygen-voice-1-turbo", voice=NADINE, speed=1.2)
        slow._send_json = None
        with pytest.raises(AdapterError, match="professional clones"):
            await slow.open_context("main")

    async def test_the_handshake_and_each_context_are_paced_before_t0(self, tmp_path, monkeypatch):
        import websockets

        from tts_bench.adapters import heygen_ws

        fake = FakeHeyGenSocket()
        monkeypatch.setattr(heygen, "WINDOW_S", 0.3)
        heygen._SENT.extend([time.monotonic()] * 28)          # three more do not fit until these leave the window
        async with websockets.serve(fake.serve, "127.0.0.1", 0) as server:
            instance = heygen_streaming_adapter(f"ws://127.0.0.1:{server.sockets[0].getsockname()[1]}", tmp_path)
            started = time.monotonic()
            async with instance:
                assert time.monotonic() - started >= 0.25
                for context_id in ("first", "second"):
                    await instance.open_context(context_id)
                    await instance.send(context_id, "Hello.")
                    await instance.finish(context_id)
                    done = await instance.wait(context_id, 5.0)
                    assert done.error is None and (done.t_first_chunk - done.t0) < 0.25   # the wait is not in first audio
        assert len(heygen._SENT) == 3 == heygen_ws.REQUESTS_PER_CELL       # the handshake and two contexts
        assert '"paced_s"' in (tmp_path / "raw.jsonl").read_text()

    async def test_a_late_tail_is_recorded_as_a_stall_not_cut_off(self, tmp_path):
        import websockets

        fake = FakeHeyGenSocket(frames=3, last_gap_s=2.0)     # longer than the 1.5 s quiet that would end ElevenLabs
        text = "So to summarize: you're booked for Thursday. I'll send the confirmation."
        async with websockets.serve(fake.serve, "127.0.0.1", 0) as server:
            instance = heygen_streaming_adapter(f"ws://127.0.0.1:{server.sockets[0].getsockname()[1]}", tmp_path)
            async with instance:
                await instance.open_context("main")
                await instance.send("main", text)
                await instance.finish("main")
                done = await instance.wait("main", 10.0)
        assert done.error is None and done.meta["ended_by"] == "provider" and done.meta["aligned_chars"] == len(text)
        assert len(done.pcm) == 2 * len(text) and done.t_last_chunk - done.t_first_chunk >= 1.9
        assert fake.handshakes[0]["key"] == "secret-key" and fake.handshakes[0]["query"]["with_timestamps"] == "true"
        raw = (tmp_path / "raw.jsonl").read_text()
        assert "secret-key" not in raw

    async def test_an_unaligned_closing_full_stop_ends_on_quiet_once_every_word_is_spoken(self, tmp_path):
        import websockets

        # The last frame is 2 s late: a pause before the last word is still waited out, not taken for the end.
        fake = FakeHeyGenSocket(frames=3, last_gap_s=2.0, unaligned_stop=True)
        text = "Your prescriptions for levothyroxine and metformin are ready for pickup."
        async with websockets.serve(fake.serve, "127.0.0.1", 0) as server:
            instance = heygen_streaming_adapter(f"ws://127.0.0.1:{server.sockets[0].getsockname()[1]}", tmp_path)
            async with instance:
                await instance.open_context("main")
                await instance.send("main", text)
                await instance.finish("main")
                done = await instance.wait("main", 10.0)
        assert done.error is None and done.meta["ended_by"] == "quiet" and done.t_done is None
        assert len(done.pcm) == 2 * len(text) and done.t_last_chunk - done.t_first_chunk >= 1.9

    async def test_a_close_while_speaking_is_an_error_not_the_end(self, tmp_path):
        import websockets

        fake = FakeHeyGenSocket(frames=3, restart_after=1)
        async with websockets.serve(fake.serve, "127.0.0.1", 0) as server:
            instance = heygen_streaming_adapter(f"ws://127.0.0.1:{server.sockets[0].getsockname()[1]}", tmp_path)
            async with instance:
                await instance.open_context("main")
                await instance.send("main", "So to summarize: you're booked for Thursday.")
                await instance.finish("main")
                done = await instance.wait("main", 10.0)
        assert done.error.startswith("closed while speaking") and "1012" in done.error and not is_refusal(done.error)
        assert 0 < len(done.pcm) < 2 * len("So to summarize: you're booked for Thursday.")

    async def test_a_run_measures_every_probe_over_the_socket(self, tmp_path, monkeypatch):
        import websockets

        from tts_bench.adapters.heygen_ws import HeyGenStreamingAdapter
        from tts_bench.probes import Cancel, Continuation

        greet, summary = corpus.by_id()["prose.greet"], corpus.by_id()["long.summary"]
        fake = FakeHeyGenSocket(frames=6, gap_s=0.05)
        async with websockets.serve(fake.serve, "127.0.0.1", 0) as server:
            monkeypatch.setattr(HeyGenStreamingAdapter, "base", f"ws://127.0.0.1:{server.sockets[0].getsockname()[1]}")
            spec = RunSpec(provider="heygen-streaming", items=[greet, summary], repeats=1, sentinel=False, store=str(tmp_path),
                           probes=[OneShot(), Repeat(), StreamedInput(words_per_s=200.0),
                                   Cancel(after_first_audio_ms=20.0, repeats=1), Continuation(frame_gap_ms=20.0)])
            runner = Runner(spec, api_key="secret-key")
            await runner.run()
        cells = {(c.probe, c.item): c for c in runner.cells}
        assert all(c.void is None for c in runner.cells), [(c.probe, c.item, c.void) for c in runner.cells]
        for item in (greet, summary):
            shot = cells[("one_shot", item.id)]
            assert shot.verdict == "pass" and shot.values["audio_ms"] == pytest.approx(len(item.text) / 24, abs=0.1)
            assert cells[("repeat", item.id)].values["identical_pcm"] is True
            assert cells[("streamed_input", item.id)].verdict == "pass"
        stopped = cells[("cancel", summary.id)].values
        assert stopped["audio_after_cancel_ms"] > 0 and stopped["cancel_ack_ms"] is not None   # HeyGen finishes a flushed answer
        assert cells[("continuation", summary.id)].values["framed"]["audio_ms"] == pytest.approx(len(summary.text) / 24, abs=0.1)
        assert {"close_context": True, "context_id": "main"} in fake.received
        assert all(h["path"] == "/v3/models/audio/tts/multi-stream-input" and h["query"]["auto_mode"] == "true"
                   for h in fake.handshakes)
        assert runner.config.model == "heygen-voice-1-turbo" and runner.config.voice == NADINE

    def test_the_lineup_and_the_sandbox_allowlist(self):
        from tts_bench.adapters.heygen_ws import HeyGenStreamingAdapter

        entry = PROVIDERS["heygen-streaming"]
        assert entry.adapter is HeyGenStreamingAdapter and entry.credential_env == PROVIDERS["heygen"].credential_env
        assert [(m.model, m.voice, m.rate) for m in entry.models] == [
            ("heygen-voice-1-turbo", NADINE, 24000), ("heygen-voice-1", NADINE, 24000)]
        assert urlsplit(heygen_streaming_adapter(HeyGenStreamingAdapter.base).url).hostname == "api.heygen.com"
class TestMistralRealtime:
    @staticmethod
    def floats(*values: float) -> bytes:
        import numpy as np

        return np.array(values, dtype="<f4").tobytes()

    @staticmethod
    def delta(audio: bytes) -> dict:
        import base64

        return {"type": "speech.audio.delta", "audio_data": base64.b64encode(audio).decode()}

    SESSION = {"request_id": "ws-1", "model": "voxtral-mini-tts-3-0-13", "voice": "voice_447", "is_ref_audio": False,
               "streaming_mode": "responsive", "response_format": "wav", "expressiveness": 2.0}

    def test_float32_is_converted_to_int16_and_clipped_not_wrapped(self):
        import numpy as np

        from tts_bench.adapters.mistral_realtime import to_int16

        out = np.frombuffer(to_int16(self.floats(0.0, 0.5, -0.5, 1.0, -1.0, 1.5, -2.0)), dtype="<i2")
        assert out.tolist() == [0, 16384, -16384, 32767, -32767, 32767, -32767]

    async def test_text_is_appended_the_flush_ends_it_and_a_float_split_across_deltas_is_carried(self):
        import numpy as np

        from tts_bench.adapters.mistral_realtime import MistralRealtimeAdapter
        from tts_bench.probes import Continuation

        mistral, sent = adapter(MistralRealtimeAdapter, "voxtral-mini-tts-3-0", "voice_447")
        synthesis = await mistral.open_context("main")
        assert synthesis.t0 is None and sent == []
        for frame in Continuation.frames("Hello there. How can I help?"):
            await mistral.send("main", frame)
        await mistral.finish("main")
        assert sent == [{"type": "input_text.append", "text": "Hello there. "},
                        {"type": "input_text.append", "text": "How can I help?"}, {"type": "input_text.flush"}]
        audio = self.floats(0.25, -0.25, 0.5)
        for part in (audio[:6], audio[6:]):                          # the second float straddles the two deltas
            mistral._on_message(self.delta(part))
        assert np.frombuffer(bytes(synthesis.pcm), dtype="<i2").tolist() == [8192, -8192, 16384]
        assert not synthesis.done.is_set()
        mistral._on_message({"type": "speech.audio.done", "usage": {"prompt_tokens": 9}})
        assert synthesis.done.is_set() and synthesis.meta["usage"] == {"prompt_tokens": 9}
        assert "trailing_bytes_dropped" not in synthesis.meta and synthesis.error is None

    async def test_a_partial_float_left_at_done_is_recorded_and_not_carried_into_the_next_generation(self):
        import numpy as np

        from tts_bench.adapters.mistral_realtime import MistralRealtimeAdapter

        mistral, _ = adapter(MistralRealtimeAdapter, "voxtral-mini-tts-3-0", "voice_447")
        first = await mistral.open_context("first")
        mistral._on_message(self.delta(self.floats(0.5) + b"\x00\x00"))
        mistral._on_message({"type": "speech.audio.done", "usage": {}})
        assert first.meta["trailing_bytes_dropped"] == 2 and len(first.pcm) == 2
        second = await mistral.open_context("second")
        mistral._on_message(self.delta(self.floats(-0.5)))
        assert np.frombuffer(bytes(second.pcm), dtype="<i2").tolist() == [-16384]
        failed = await mistral.open_context("failed")                # a generation that errors with half a float pending
        mistral._on_message(self.delta(b"\x00\x00"))
        mistral._on_message({"type": "error", "error": {"message": "Generation failed", "code": 3800}})
        assert failed.error and not failed.pcm
        third = await mistral.open_context("third")
        mistral._on_message(self.delta(self.floats(0.25)))
        assert np.frombuffer(bytes(third.pcm), dtype="<i2").tolist() == [8192]

    async def test_a_close_before_done_and_an_error_event_are_failures_not_the_end_of_the_utterance(self):
        from tts_bench.adapters.base import is_refusal
        from tts_bench.adapters.mistral_realtime import MistralRealtimeAdapter

        mistral, _ = adapter(MistralRealtimeAdapter, "voxtral-mini-tts-3-0", "voice_447")
        cut = await mistral.open_context("cut")
        mistral._on_message(self.delta(self.floats(0.5, 0.5)))
        mistral._on_closed("received 1011 (internal error) Upstream connection error")
        assert cut.done.is_set() and cut.error.startswith("closed before speech.audio.done") and cut.pcm
        assert not is_refusal(cut.error)
        failed = await mistral.open_context("failed")
        mistral._on_message({"type": "error", "error": {"message": "Generation failed", "code": 3800}})
        assert failed.done.is_set() and failed.error == "3800: Generation failed" and failed.t_done is None
        finished = await mistral.open_context("finished")
        mistral._on_message({"type": "speech.audio.done", "usage": {}})
        mistral._on_closed("received 1000 (OK)")
        assert finished.error is None                                # a close after done ends nothing

    def test_the_protocol_limits_are_declared_and_the_lineup_names_a_mistral_voice(self):
        import pytest
        from tts_bench.adapters.mistral_realtime import MistralRealtimeAdapter
        from tts_bench.registry import MARGARET, PENDING

        mistral, _ = adapter(MistralRealtimeAdapter, "voxtral-mini-tts-3-0", MARGARET)
        assert mistral.url == "wss://api.us.mistral.ai/v1/audio/speech/realtime?model=voxtral-mini-tts-3-0"
        assert mistral.region == "us"
        assert mistral._headers() == {"Authorization": "Bearer unused"}
        assert mistral._settings() == {"voice": "voice_447", "response_format": "pcm", "streaming_mode": "responsive"}
        config = TTSConfig("voxtral-mini-tts-3-0", MARGARET)
        assert MistralRealtimeAdapter.unsupported_reason(config, ("cancel",)) == "mistral-realtime has no cancel"
        assert MistralRealtimeAdapter.unsupported_reason(config, ("streamed_input", "continuation")) is None
        assert MistralRealtimeAdapter.unsupported_reason(TTSConfig("voxtral-mini-tts-3-0", MARGARET, sample_rate=8000))
        assert not MistralRealtimeAdapter.native_mulaw_8k and not MistralRealtimeAdapter.ends_on_quiet
        entry = PROVIDERS["mistral-realtime"]
        assert entry.credential_env == "MISTRAL_API_KEY" and entry.voice_for("voxtral-mini-tts-3-0") == MARGARET
        assert entry.rate_for("voxtral-mini-tts-3-0") == 24000 and "mistral-realtime" not in PENDING
        assert MistralRealtimeAdapter._without_audio(self.delta(b"\x00" * 300))["audio_data"] == "<400 b64 chars>"
        long_form = TTSConfig("voxtral-mini-tts-3-0", MARGARET, options=(("streaming_mode", "long_form"),))
        clock = Clock()
        assert MistralRealtimeAdapter(long_form, "k", EventLog(clock), clock)._settings()["streaming_mode"] == "long_form"
        global_host = TTSConfig("voxtral-mini-tts-3-0", MARGARET, options=(("region", "global"),))
        assert MistralRealtimeAdapter(global_host, "k", EventLog(clock), clock).url.startswith("wss://api.mistral.ai/")
        eu = TTSConfig("voxtral-mini-tts-3-0", MARGARET, options=(("region", "eu"),))
        assert MistralRealtimeAdapter(eu, "k", EventLog(clock), clock).url.startswith("wss://api.eu.mistral.ai/")
        with pytest.raises(ValueError):
            MistralRealtimeAdapter(TTSConfig("voxtral-mini-tts-3-0", MARGARET, options=(("region", "evil.example/x"),)),
                                   "k", EventLog(clock), clock)

    async def _serve(self, tmp_path, *, updated=None, on_update=None, on_text=None, reject=None):
        """A local stand-in for the realtime endpoint. Returns the frames it saw, its request headers and the log."""
        import json

        import websockets

        from tts_bench.adapters.mistral_realtime import MistralRealtimeAdapter

        seen: list[dict] = []
        headers: dict = {}
        test = self

        async def serve(ws):
            headers.update(ws.request.headers)
            headers["path"] = ws.request.path
            await ws.send(json.dumps({"type": "session.created", "session": test.SESSION}))
            async for raw in ws:
                frame = json.loads(raw)
                seen.append(frame)
                if frame["type"] == "session.update":
                    if on_update:
                        await on_update(ws)
                        continue
                    session = {**test.SESSION, **frame["session"], **(updated or {})}
                    await ws.send(json.dumps({"type": "session.updated", "session": session}))
                elif frame["type"] == "input_text.flush":
                    await (on_text or test._speak)(ws)

        def process_request(connection, request):
            return connection.respond(reject, "Unauthorized\n") if reject else None

        clock = Clock()
        log = EventLog(clock, raw_path=tmp_path / "raw.jsonl")
        mistral = MistralRealtimeAdapter(TTSConfig("voxtral-mini-tts-3-0", "voice_447"), "secret-key", log, clock)
        server = await websockets.serve(serve, "127.0.0.1", 0, process_request=process_request)
        mistral.base = f"ws://127.0.0.1:{server.sockets[0].getsockname()[1]}/v1/audio/speech/realtime"
        return server, mistral, seen, headers, log

    async def _speak(self, ws):
        import json

        audio = self.floats(0.25, -0.25, 0.5)
        await ws.send(json.dumps(self.delta(audio[:6])))
        await ws.send(json.dumps(self.delta(audio[6:])))
        await ws.send(json.dumps({"type": "speech.audio.done", "usage": {"prompt_tokens": 3}}))

    async def test_a_reusable_socket_sets_up_before_t0_and_speaks_two_generations_without_logging_the_key(self, tmp_path):
        import numpy as np

        server, mistral, seen, headers, log = await self._serve(tmp_path)
        async with server:
            async with mistral:
                for context_id in ("first", "repeat"):
                    synthesis = await mistral.open_context(context_id)
                    assert synthesis.t0 is None
                    await mistral.send(context_id, "Your total is ")
                    await mistral.send(context_id, "$42.")
                    await mistral.finish(context_id)
                    done = await mistral.wait(context_id, 5.0)
                    assert np.frombuffer(bytes(done.pcm), dtype="<i2").tolist() == [8192, -8192, 16384]
                    assert done.meta["ended_by"] == "provider" and done.error is None
                    assert done.meta["session"]["model"] == "voxtral-mini-tts-3-0-13"
                    assert done.meta["session"]["voice"] == "voice_447" and done.meta["usage"] == {"prompt_tokens": 3}
        assert seen[0] == {"type": "session.update",
                           "session": {"voice": "voice_447", "response_format": "pcm", "streaming_mode": "responsive"}}
        assert [f["type"] for f in seen[1:]] == ["input_text.append", "input_text.append", "input_text.flush"] * 2
        assert headers["authorization"] == "Bearer secret-key" and headers["path"].endswith("?model=voxtral-mini-tts-3-0")
        raw = (tmp_path / "raw.jsonl").read_text()
        assert "secret-key" not in raw and "secret-key" not in str(log.events)

    async def test_settings_the_server_did_not_apply_refuse_the_session_before_t0(self, tmp_path):
        import pytest

        from tts_bench.adapters.base import AdapterError

        for updated, named in (({"voice": "voice_478"}, "voice"), ({"response_format": "wav"}, "response_format"),
                               ({"model": "voxtral-mini-tts-2603"}, "model")):
            server, mistral, _, _, _ = await self._serve(tmp_path, updated=updated)
            async with server:
                with pytest.raises(AdapterError, match=f"did not apply the requested settings: {{'{named}'"):
                    await mistral.connect()

    async def test_a_rejected_setting_a_closed_socket_and_a_rejected_key_are_refused_sessions(self, tmp_path):
        import json

        import pytest

        from tts_bench.adapters.base import AdapterError, is_refusal

        async def invalid(ws):
            await ws.send(json.dumps({"type": "error", "error": {"message": "Input should be 'responsive' or 'long_form'", "code": 422}}))

        async def unknown_voice(ws):
            await ws.close(1008, "Voice 'voice_x' not found.")

        for kwargs, match in (({"on_update": invalid}, "422: Input should be"),
                              ({"on_update": unknown_voice}, "Voice 'voice_x' not found"),
                              ({"reject": 401}, "HTTP 401")):
            server, mistral, _, _, _ = await self._serve(tmp_path, **kwargs)
            async with server:
                with pytest.raises(AdapterError, match=match) as refused:
                    await mistral.connect()
            assert is_refusal(str(refused.value)) == ("reject" in kwargs)

    async def test_a_generation_the_server_drops_ends_as_an_error_with_its_audio_kept(self, tmp_path):
        import json

        async def drop(ws):
            await ws.send(json.dumps(self.delta(self.floats(0.5, 0.5))))
            await ws.close(1011, "Upstream connection error")

        server, mistral, _, _, _ = await self._serve(tmp_path, on_text=drop)
        async with server:
            async with mistral:
                await mistral.open_context("main")
                await mistral.send("main", "Hello.")
                await mistral.finish("main")
                done = await mistral.wait("main", 5.0)
        assert len(done.pcm) == 4 and done.t_done is None                       # the audio is kept, the utterance never finished
        assert done.error.startswith("closed before speech.audio.done") and "1011" in done.error
        from tts_bench.probes import _verdict

        assert _verdict(done) == "fail"


# -- Boson AI ------------------------------------------------------------------

def boson_audio(pcm: bytes) -> dict:
    return {"type": "audio", "data": base64.b64encode(pcm).decode()}


def boson() -> tuple[BosonLiveAdapter, list[dict]]:
    return adapter(BosonLiveAdapter, "higgs-tts-3", BOSON_DEFAULT)


class TestBosonLive:
    async def test_text_and_flush_make_a_turn_flushed_ends_it_and_a_sample_split_across_events_is_carried(self):
        live, sent = boson()
        first = await live.open_context("first")
        assert first.t0 is None and sent == []
        await live.send("first", "Sure thing. ")
        await live.send("first", "I can move it.")
        await live.finish("first")
        assert sent == [{"type": "text", "text": "Sure thing. "}, {"type": "text", "text": "I can move it."}, {"type": "flush"}]
        live._on_message(boson_audio(b"\x01\x00\x02"))                 # ends inside the second sample
        live._on_message(boson_audio(b"\x00\x03\x00"))
        assert bytes(first.pcm) == b"\x01\x00\x02\x00\x03\x00" and not first.done.is_set()
        live._on_message({"type": "flushed"})
        assert first.done.is_set() and first.error is None and "trailing_bytes_dropped" not in first.meta
        assert first.meta["request"] == {"model": "higgs-tts-3", "voice": "default", "normalize": True, "language": "eng"}
        live._on_message(boson_audio(b"\x09\x00"))                        # after flushed, before the next turn: no turn's
        assert bytes(first.pcm) == b"\x01\x00\x02\x00\x03\x00"

        second = await live.open_context("second")                         # the repeat probe's next turn, same socket
        live._on_message(boson_audio(b"\x04\x00\x05"))
        live._on_message({"type": "flushed"})
        assert bytes(second.pcm) == b"\x04\x00" and second.meta["trailing_bytes_dropped"] == 1
        third = await live.open_context("third")
        live._on_message(boson_audio(b"\x06\x00"))
        assert bytes(third.pcm) == b"\x06\x00"                             # the dropped byte is not carried over

    async def test_cancel_keeps_the_audio_that_still_arrives_and_cancelled_acknowledges_and_ends_the_turn(self):
        live, sent = boson()
        turn = await live.open_context("main")
        await live.send("main", "A long answer about your order.")
        await live.finish("main")
        live._on_message(boson_audio(b"\x01\x00" * 4))
        await live.cancel("main")
        assert sent[-1] == {"type": "cancel"}
        live._on_message(boson_audio(b"\x02\x00" * 2 + b"\x03"))           # already on its way when the cancel was sent
        assert not turn.done.is_set()
        live._on_message({"type": "cancelled"})
        assert turn.done.is_set() and turn.t_cancel_ack is not None and turn.meta["cancelled"] is True
        assert len(turn.pcm) == 12 and turn.error is None
        after = await live.open_context("after")
        live._on_message(boson_audio(b"\x04\x00"))
        assert bytes(after.pcm) == b"\x04\x00"                             # the half sample went with the cancelled turn
        cut = await live.open_context("cut")
        await live.cancel("cut")
        live._on_closed("received 1000 (OK)")
        assert cut.done.is_set() and cut.error is None                     # nothing more was owed after a cancel
        config = TTSConfig("higgs-tts-3", BOSON_DEFAULT)
        assert BosonLiveAdapter.unsupported_reason(config, ("streamed_input", "cancel", "continuation")) is None

    async def test_account_codes_are_refusals_and_other_errors_or_a_close_before_flushed_fail_the_turn(self):
        for code in ACCOUNT_REFUSALS:
            live, _ = boson()
            turn = await live.open_context("main")
            live._on_message({"type": "error", "code": code, "message": "refused"})
            assert turn.done.is_set() and is_refusal(turn.error), code
        live, _ = boson()
        voice = await live.open_context("voice")
        live._on_message({"type": "error", "code": "internal_error", "message": "Unknown voice 'x'. Upload a voice first "
                          "via POST /v1/audio/voices, or use ref_audio + ref_text."})
        assert voice.error.startswith("internal_error: Unknown voice") and not is_refusal(voice.error)
        live, _ = boson()
        cut = await live.open_context("cut")
        live._on_message(boson_audio(b"\x01\x00"))
        live._on_closed("received 1011 (internal error); then sent 1011 (internal error)")
        assert cut.error.startswith("closed before flushed") and "1011" in cut.error and bytes(cut.pcm) == b"\x01\x00"
        assert not is_refusal(cut.error) and _verdict(cut) == "fail"
        live, _ = boson()
        finished = await live.open_context("finished")
        live._on_message({"type": "flushed"})
        live._on_message({"type": "error", "code": "session_idle_timeout", "message": "idle"})
        live._on_closed("received 1000 (OK)")
        assert finished.error is None                                      # nothing after flushed reaches a finished turn
        with pytest.raises(AdapterError, match="session_idle_timeout"):
            await live.open_context("late")

    def test_options_are_checked_and_the_lineup_runs_higgs_tts_3_and_3_1_with_the_settings_boson_asked_for(self):
        clock = Clock()
        off = BosonLiveAdapter(TTSConfig("higgs-tts-3", BOSON_DEFAULT, options=(("normalize", "false"), ("language", "cmn"))),
                               "k", EventLog(clock), clock)
        assert off.request == {"model": "higgs-tts-3", "voice": "default", "normalize": False, "language": "cmn"}
        for bad in (("normalize", "yes"), ("language", "en"), ("language", "eng\n")):
            with pytest.raises(ValueError):
                BosonLiveAdapter(TTSConfig("higgs-tts-3", BOSON_DEFAULT, options=(bad,)), "k", EventLog(clock), clock)
        live, _ = boson()
        assert live.url == "wss://api.boson.ai/v1/audio/speech/live" and live._headers() == {"Authorization": "Bearer unused"}
        entry = PROVIDERS["boson-live"]
        assert entry.credential_env == "BOSON_API_KEY" and [m.model for m in entry.models] == ["higgs-tts-3", "higgs-tts-3.1"]
        assert all(entry.voice_for(m) == "default" and entry.rate_for(m) == 24000 and entry.options_for(m) == ()
                   for m in ("higgs-tts-3", "higgs-tts-3.1"))
        assert BosonLiveAdapter.unsupported_reason(TTSConfig("higgs-tts-3", BOSON_DEFAULT, sample_rate=8000))
        assert BosonLiveAdapter._without_audio(boson_audio(b"\x00" * 300))["data"] == "<400 b64 chars>"

    @staticmethod
    async def started(ws):
        await ws.send(json.dumps({"type": "started", "session_id": "speech-session-1"}))

    @staticmethod
    async def _serve(tmp_path, on_connect=None, on_start=None):
        """A local stand-in for the speech socket. Returns the server, the adapter, the frames it saw and its headers."""
        seen: list[dict] = []
        headers: dict = {}

        async def serve(ws):
            headers.update(ws.request.headers)
            if on_connect:
                await on_connect(ws)
                return
            async for raw in ws:
                frame = json.loads(raw)
                seen.append(frame)
                if frame["type"] == "start":
                    await (on_start or TestBosonLive.started)(ws)
                elif frame["type"] == "flush":
                    await ws.send(json.dumps(boson_audio(b"\x01\x00\x02")))
                    await ws.send(json.dumps(boson_audio(b"\x00")))
                    await ws.send(json.dumps({"type": "flushed"}))

        clock = Clock()
        log = EventLog(clock, raw_path=tmp_path / "raw.jsonl")
        live = BosonLiveAdapter(TTSConfig("higgs-tts-3", BOSON_DEFAULT), "secret-key", log, clock)
        server = await websockets.serve(serve, "127.0.0.1", 0)
        live.base = f"ws://127.0.0.1:{server.sockets[0].getsockname()[1]}/v1/audio/speech/live"
        return server, live, seen, headers

    async def test_start_goes_first_with_the_key_in_the_header_and_one_socket_speaks_two_turns(self, tmp_path):
        server, live, seen, headers = await self._serve(tmp_path)
        async with server:
            async with live:
                for context_id in ("first", "second"):
                    await live.open_context(context_id)
                    await live.send(context_id, "Your total is $42.")
                    await live.finish(context_id)
                    done = await live.wait(context_id, 5.0)
                    assert bytes(done.pcm) == b"\x01\x00\x02\x00" and done.meta["ended_by"] == "provider" and done.error is None
                    assert done.meta["session_id"] == "speech-session-1"          # started arrived before t0
        assert seen[0] == {"type": "start", "request": {"model": "higgs-tts-3", "voice": "default", "normalize": True, "language": "eng"}}
        assert [frame["type"] for frame in seen[1:]] == ["text", "flush"] * 2
        assert headers["authorization"] == "Bearer secret-key"
        assert "secret-key" not in (tmp_path / "raw.jsonl").read_text()

    async def test_a_rejected_key_is_a_refused_session_not_a_failed_turn(self, tmp_path):
        async def reject(ws):
            await ws.send(json.dumps({"type": "error", "code": "invalid_api_key", "message": "You didn't provide a valid API key."}))
            await ws.close(1008)

        server, live, _, _ = await self._serve(tmp_path, on_connect=reject)
        async with server:
            with pytest.raises(AdapterError, match="invalid_api_key") as refused:
                async with live:
                    await asyncio.sleep(0.2)
                    await live.open_context("main")
        assert is_refusal(str(refused.value))

    async def test_a_start_answered_by_an_error_a_close_or_silence_refuses_the_session_before_t0(self, tmp_path, monkeypatch):
        from tts_bench.adapters import boson_live

        monkeypatch.setattr(boson_live, "STARTED_TIMEOUT_S", 0.3)

        async def model_refused(ws):
            await ws.send(json.dumps({"type": "error", "code": "invalid_request_error",
                                      "message": "You don't have permission to access the model: higgs-tts-99"}))
            await ws.close(1008)

        async def closed(ws):
            await ws.close(1011)

        async def silent(ws):
            pass

        for on_start, match in ((model_refused, "permission to access the model"), (closed, "closed before started"),
                                (silent, "no started within")):
            server, live, seen, _ = await self._serve(tmp_path, on_start=on_start)
            async with server:
                with pytest.raises(AdapterError, match=match):
                    await live.connect()
                await live.close()
            assert [frame["type"] for frame in seen] == ["start"]                  # no text was ever sent


# -- Spero -------------------------------------------------------------------

SPERO_VOICES = {"object": "list", "data": [{"id": "spero-f1", "object": "voice"}, {"id": "spero-m1", "object": "voice"}]}


async def _spero_server(speak_reply):
    """A local stand-in for api.spero.audio: ``GET /v1/voices`` (no key) and ``POST /v1/audio/speech``."""
    requests: list[dict] = []

    async def voices(request):
        requests.append({"path": request.path, "auth": request.headers.get("Authorization")})
        return web.json_response(SPERO_VOICES)

    async def speak(request):
        body = await request.json()
        requests.append({"path": request.path, "auth": request.headers.get("Authorization"), "body": body})
        return await speak_reply(request, body)

    app = web.Application()
    app.router.add_get("/v1/voices", voices)
    app.router.add_post("/v1/audio/speech", speak)
    runner = web.AppRunner(app)
    await runner.setup()
    site = web.TCPSite(runner, "127.0.0.1", 0)
    await site.start()
    return runner, f"http://127.0.0.1:{site._server.sockets[0].getsockname()[1]}", requests


async def _spero_pcm(request, pcm: bytes, rate: int = 24000, pieces: tuple[int, ...] = (7, 333, 1, 4096)):
    """Stream ``pcm`` as Spero's chunked ``audio/pcm`` body, in pieces that cut through samples."""
    response = web.StreamResponse(headers={
        "Content-Type": f"audio/pcm;rate={rate};channels=1", "X-Request-Id": "req-1", "X-Queue-Wait-Ms": "3",
        "X-Model": "spero-v1", "X-Voice": "spero-f1"})
    await response.prepare(request)
    at, turn = 0, 0
    while at < len(pcm):
        size = pieces[turn % len(pieces)]
        await response.write(pcm[at:at + size])
        await asyncio.sleep(0)
        at, turn = at + size, turn + 1
    await response.write_eof()
    return response


class TestSpero:
    def test_a_stream_by_default_a_whole_file_when_asked_and_the_host_the_sandbox_allows(self):
        from tts_bench.adapters.spero import SperoAdapter
        from tts_bench.registry import SPERO_F1

        spero, _ = adapter(SperoAdapter, "spero-v1", SPERO_F1)
        assert f"{spero.base}{spero.speech_path}" == "https://api.spero.audio/v1/audio/speech"
        assert spero._prewarm_url() == "https://api.spero.audio/v1/voices"
        assert spero._headers() == {"Authorization": "Bearer unused"}
        assert spero._request_args("Your order ships on Tuesday.")["json"] == {
            "model": "spero-v1", "voice": SPERO_F1, "input": "Your order ships on Tuesday.", "response_format": "pcm",
            "stream": True}
        spero.config = TTSConfig("spero-v1", "spero-m1", sample_rate=16000, options=(("stream", "false"),))
        assert spero._request_args("Hello.")["json"] == {
            "model": "spero-v1", "voice": "spero-m1", "input": "Hello.", "response_format": "pcm", "sample_rate": 16000}
        assert not (spero.supports_streamed_input or spero.supports_cancel or spero.supports_continuation)

        entry = PROVIDERS["spero"]
        assert entry.adapter is SperoAdapter and entry.credential_env == "SPERO_API_KEY"
        assert [(m.model, m.voice, m.rate, m.options) for m in entry.models] == [
            ("spero-v1", SPERO_F1, 24000, (("normalize", "true"),))]
        assert urlsplit(SperoAdapter.base).hostname == "api.spero.audio"

    def test_normalize_is_sent_only_when_the_run_names_it_in_spero_s_order(self):
        from tts_bench.adapters.spero import SperoAdapter
        from tts_bench.registry import SPERO_F1

        spero, _ = adapter(SperoAdapter, "spero-v1", SPERO_F1)
        spero.config = TTSConfig("spero-v1", SPERO_F1, options=(("normalize", "true"),))
        body = spero._request_args("Your balance is $12.50.")["json"]
        assert list(body.items()) == [("model", "spero-v1"), ("voice", SPERO_F1), ("input", "Your balance is $12.50."),
                                      ("stream", True), ("normalize", True), ("response_format", "pcm")]
        spero.config = TTSConfig("spero-v1", SPERO_F1, options=(("normalize", "false"),))
        assert spero._request_args("Hi.")["json"]["normalize"] is False
        spero.config = TTSConfig("spero-v1", SPERO_F1)
        assert "normalize" not in spero._request_args("Hi.")["json"]
        with pytest.raises(AdapterError, match="normalize must be true or false"):
            SperoAdapter.unsupported_reason(TTSConfig("spero-v1", SPERO_F1, options=(("normalize", "on"),)))

    async def test_a_stream_too_long_once_normalized_is_void_with_spero_s_reason(self, tmp_path, monkeypatch):
        from tts_bench.adapters.spero import SperoAdapter

        items = corpus.by_id()
        greet, prep = items["prose.greet"], items["long.prep"]
        tone = (8000).to_bytes(2, "little", signed=True) + (-8000).to_bytes(2, "little", signed=True)

        async def speak(request, body):
            if body["input"] == prep.text:
                return web.json_response({"error": {"code": "invalid_request", "type": "invalid_request_error",
                                                    "message": "This text is too long once its numbers are written out. "
                                                               "Send it in smaller parts."}}, status=400)
            return await _spero_pcm(request, tone * 12 * len(body["input"]))

        server, base, requests = await _spero_server(speak)
        try:
            monkeypatch.setattr(SperoAdapter, "base", base)
            spec = RunSpec(provider="spero", items=[greet, prep], repeats=1, sentinel=False, probes=[OneShot()],
                           store=str(tmp_path))
            runner = Runner(spec, api_key="secret-key")
            await runner.run()
        finally:
            await server.cleanup()
        cells = {c.item: c for c in runner.cells}
        assert cells["prose.greet"].verdict == "pass"
        void = cells["long.prep"].void
        assert void.startswith("provider refused: HTTP 400") and "too long once its numbers are written out" in void
        assert "over the provider's input limit" in void and cells["long.prep"].verdict is None
        speech = [r for r in requests if r["path"] == "/v1/audio/speech"]
        assert speech and all(list(r["body"]) == ["model", "voice", "input", "stream", "normalize", "response_format"]
                              and r["body"]["normalize"] is True for r in speech)
        # Any other 400 is still the service's error, not a refusal.
        assert not is_refusal('HTTP 400: {"error":{"code":"invalid_request","message":"Bad."}}')

    def test_what_spero_refuses_with_400_is_an_exclusion_not_a_request(self):
        from tts_bench.adapters.spero import SperoAdapter

        reason = SperoAdapter.unsupported_reason
        assert reason(TTSConfig("spero-v1", "spero-f1")) is None
        assert reason(TTSConfig("spero-v1", "spero-m1")) == \
            "spero does not stream spero-m1 (files only; run it with option stream=false)"
        assert reason(TTSConfig("spero-v1", "spero-m1", options=(("stream", "false"),))) is None
        assert reason(TTSConfig("spero-v1", "spero-f1", sample_rate=16000)) == "spero streams only 24000 Hz PCM"
        assert reason(TTSConfig("spero-v1", "spero-f1", sample_rate=8000, options=(("stream", "false"),))) is None
        assert reason(TTSConfig("spero-v1", "spero-f1", speed=1.05)) == "spero takes no speed on a stream"
        assert reason(TTSConfig("spero-v1", "spero-f1", sample_rate=44100, options=(("stream", "false"),))) == \
            "spero does not emit 44100 Hz PCM"
        assert reason(TTSConfig("spero-v1", "spero-f1"), needs=("cancel",)) == "spero has no cancel"
        with pytest.raises(AdapterError, match="stream must be true or false"):
            reason(TTSConfig("spero-v1", "spero-f1", options=(("stream", "yes"),)))

    async def test_a_run_measures_one_shot_and_repeat_excludes_the_rest_and_retries_refusals(self, tmp_path,
                                                                                             monkeypatch):
        from tts_bench.adapters.spero import SperoAdapter
        from tts_bench.probes import Cancel, Continuation

        items = corpus.by_id()
        greet, hold, prep = items["prose.greet"], items["prose.hold"], items["long.prep"]
        tone = (8000).to_bytes(2, "little", signed=True) + (-8000).to_bytes(2, "little", signed=True)

        async def speak(request, body):
            if body["input"] == hold.text:
                return web.json_response({"error": {"code": "insufficient_balance", "type": "billing_error",
                                                    "message": "Your balance does not cover this request."}}, status=402)
            return await _spero_pcm(request, tone * 12 * len(body["input"]))   # 1 ms of audio per character

        server, base, requests = await _spero_server(speak)
        try:
            monkeypatch.setattr(SperoAdapter, "base", base)
            spec = RunSpec(provider="spero", items=[greet, hold, prep], repeats=1, sentinel=False,
                           probes=[OneShot(), Repeat(), StreamedInput(words_per_s=100), Continuation(frame_gap_ms=10),
                                   Cancel()], store=str(tmp_path))
            runner = Runner(spec, api_key="secret-key")
            await runner.run()
        finally:
            await server.cleanup()
        cells = {(c.probe, c.item): c for c in runner.cells}

        shot = cells[("one_shot", "prose.greet")]
        assert shot.verdict == "pass" and shot.values["ttfa_ms"] is not None
        assert shot.values["audio_ms"] == pytest.approx(len(greet.text), abs=1)
        assert cells[("repeat", "prose.greet")].verdict == "pass"
        for probe in ("streamed_input", "continuation", "cancel"):
            excluded = [c for c in runner.cells if c.probe == probe]
            assert excluded and all(c.void.startswith("configuration not supported") for c in excluded), probe
        for probe in ("one_shot", "repeat"):
            assert cells[(probe, "prose.hold")].void.startswith("provider refused: HTTP 402"), probe

        speech = [r for r in requests if r["path"] == "/v1/audio/speech"]
        assert speech and all(r["auth"] == "Bearer secret-key" for r in speech)
        assert all({k: v for k, v in r["body"].items() if k != "input"} ==
                   {"model": "spero-v1", "voice": "spero-f1", "response_format": "pcm", "stream": True, "normalize": True}
                   for r in speech)
        syntheses = json.dumps([json.loads(p.read_text()) for p in tmp_path.rglob("syntheses.json")])
        assert "req-1" in syntheses and "x-queue-wait-ms" in syntheses   # Spero's request id and queue wait kept
        assert not [p for p in tmp_path.rglob("*.json*") if "secret-key" in p.read_text()]

    async def test_an_unoffered_voice_stops_before_t0_and_a_refused_cut_odd_or_mislabelled_stream_is_an_error(self):
        from tts_bench.adapters.spero import SperoAdapter

        async def speak_reply(request, body):
            text = body["input"]
            if text == "busy":
                return web.json_response({"error": {"code": "rate_limited", "message": "Too many requests."}},
                                         status=429, headers={"Retry-After": "1"})
            if text == "odd":
                return await _spero_pcm(request, b"\x01\x00" * 100 + b"\x01")
            if text == "rate":
                return await _spero_pcm(request, b"\x01\x00" * 100, rate=16000)
            # Spero drops the connection when a stream fails after audio starts.
            response = web.StreamResponse(headers={"Content-Type": "audio/pcm;rate=24000;channels=1"})
            await response.prepare(request)
            await response.write(b"\x01\x00" * 100)
            await asyncio.sleep(0.05)
            request.transport.close()
            return response

        async def speak(base: str, text: str, voice: str = "spero-f1"):
            clock = Clock()
            spero = SperoAdapter(TTSConfig(model="spero-v1", voice=voice), "secret-key", EventLog(clock), clock)
            spero.base = base
            async with spero:
                await spero.open_context("main")
                await spero.send("main", text)
                await spero.finish("main")
                return await spero.wait("main", 5.0)

        server, base, requests = await _spero_server(speak_reply)
        try:
            with pytest.raises(AdapterError, match="voice spero-x9 is not offered"):
                await speak(base, "never sent", voice="spero-x9")
            busy = await speak(base, "busy")
            odd = await speak(base, "odd")
            rate = await speak(base, "rate")
            cut = await speak(base, "cut short")
        finally:
            await server.cleanup()
        assert busy.error.startswith("HTTP 429") and is_refusal(busy.error)
        assert odd.error == "stream ended inside a sample (1 trailing byte)" and len(odd.pcm) == 200
        assert rate.error == "asked for 24000 Hz, got 16000 Hz" and not rate.pcm
        assert cut.error is not None and cut.error.startswith("http: ") and not is_refusal(cut.error)
        assert [r["path"] for r in requests].count("/v1/audio/speech") == 4
        assert all(r["auth"] is None or r["auth"] == "Bearer secret-key" for r in requests)
