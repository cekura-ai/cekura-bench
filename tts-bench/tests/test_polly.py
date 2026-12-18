"""Polly's stream handling: t0 is the first TextEvent, the end is StreamClosedEvent, account errors void the cell."""

from __future__ import annotations

import pytest
from aws_sdk_polly.models import (
    AudioEvent, StartSpeechSynthesisStreamEventStreamAudioEvent as Audio,
    StartSpeechSynthesisStreamEventStreamStreamClosedEvent as Closed,
    StartSpeechSynthesisStreamEventStreamThrottlingException as Throttled, StreamClosedEvent, ThrottlingException,
)

from tts_bench.adapters.base import TTSConfig, is_refusal
from tts_bench.adapters.polly import PollyAdapter
from tts_bench.common.events import Clock, EventLog
from tts_bench.registry import PROVIDERS


class FakeInput:
    def __init__(self):
        self.sent, self.closed = [], False

    async def send(self, event):
        self.sent.append(type(event).__name__)

    async def close(self):
        self.closed = True


class FakeStream:
    def __init__(self):
        self.input_stream = FakeInput()


async def events(*items):
    for item in items:
        yield item


def polly():
    clock = Clock()
    return PollyAdapter(TTSConfig("generative", "Danielle", sample_rate=16000), "id:secret", EventLog(clock), clock)


async def start(adapter, *items):
    stream = FakeStream()

    async def fake_start():
        return stream, events(*items)

    adapter._start = fake_start
    synthesis = await adapter.open_context("main")
    return synthesis, stream


class TestPolly:
    async def test_text_then_close_ends_on_stream_closed_with_billed_characters(self):
        adapter = polly()
        synthesis, stream = await start(adapter, Audio(value=AudioEvent(audio_chunk=b"\x00\x01" * 800)),
                                        Closed(value=StreamClosedEvent(request_characters=12)))
        await adapter.send("main", "Hello there.")
        await adapter.finish("main")
        await adapter.wait("main", 2)
        assert stream.input_stream.sent == ["StartSpeechSynthesisStreamActionStreamTextEvent",
                                            "StartSpeechSynthesisStreamActionStreamCloseStreamEvent"]
        assert stream.input_stream.closed
        assert synthesis.meta["ended_by"] == "provider" and synthesis.meta["request_characters"] == 12
        assert len(synthesis.pcm) == 1600 and synthesis.t0 is not None and synthesis.t_first_chunk is not None

    async def test_a_throttle_reads_as_an_account_refusal_so_the_cell_is_void(self):
        adapter = polly()
        synthesis, _ = await start(adapter, Throttled(value=ThrottlingException(message="slow down")))
        await adapter.send("main", "Hello there.")
        await adapter.wait("main", 2)
        assert synthesis.error and is_refusal(synthesis.error)

    async def test_a_stream_that_ends_without_stream_closed_is_an_error(self):
        adapter = polly()
        synthesis, _ = await start(adapter, Audio(value=AudioEvent(audio_chunk=b"\x00\x01")))
        await adapter.send("main", "Hi.")
        await adapter.wait("main", 2)
        assert synthesis.error == "stream ended before StreamClosedEvent"

    def test_cancel_and_other_rates_are_declared_exclusions(self):
        config = TTSConfig("generative", "Danielle", sample_rate=16000)
        assert "no cancel" in PollyAdapter.unsupported_reason(config, ("cancel",))
        assert PollyAdapter.unsupported_reason(TTSConfig("generative", "Danielle", sample_rate=24000)) is not None
        assert PollyAdapter.unsupported_reason(config, ("streamed_input", "continuation")) is None

    def test_the_lineup_runs_generative_pcm_at_16khz(self):
        entry = PROVIDERS["polly"]
        assert entry.rate_for("generative") == 16000 and entry.voice_for("generative") == "Danielle"

    def test_the_sandbox_allows_the_regional_polly_host(self):
        assert polly().base == "https://polly.us-east-1.amazonaws.com"
