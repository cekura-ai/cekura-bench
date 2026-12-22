"""Offline tests for the Raon adapter: a fake binary socket stands in for the server."""

from __future__ import annotations

import asyncio

import numpy as np
import pytest

pytest.importorskip("websockets")  # the service bench's OpenAI adapter imports it

from turn_taking_bench.author import service_bridge  # noqa: E402

service_bridge._ensure_path()

from service import events as ev  # noqa: E402
from service.adapters.base import AdapterError, SessionConfig  # noqa: E402

from turn_taking_bench.s2s import raon  # noqa: E402


class BinarySocket:
    """Says READY on connect, answers CLOSE with CLOSE, and records every frame the adapter sends."""

    def __init__(self):
        self.sent: list[bytes] = []
        self.inbox: asyncio.Queue = asyncio.Queue()
        self.inbox.put_nowait(bytes([raon.READY]))
        self.close_code = self.close_reason = None

    async def send(self, data: bytes) -> None:
        self.sent.append(data)
        if data == bytes([raon.CLOSE]):
            self.inbox.put_nowait(bytes([raon.CLOSE]))
            self.inbox.put_nowait(None)

    def __aiter__(self):
        return self

    async def __anext__(self):
        item = await self.inbox.get()
        if item is None:
            raise StopAsyncIteration
        return item

    async def close(self) -> None:
        self.inbox.put_nowait(None)


def test_raon_needs_its_url(monkeypatch):
    monkeypatch.delenv(raon.URL_ENV, raising=False)
    with pytest.raises(AdapterError, match=raon.URL_ENV):
        raon.RaonAdapter(api_key="k", log=ev.EventLog(ev.Clock()), config=SessionConfig())


def test_raon_sends_whole_80ms_frames_while_model_audio_arrives(monkeypatch):
    monkeypatch.setenv(raon.URL_ENV, "wss://example.invalid/ws/chat")
    sock, seen = BinarySocket(), {}

    async def connect(url, headers):
        seen.update(url=url, headers=headers)
        return sock

    async def session():
        adapter = raon.RaonAdapter(api_key="k", log=ev.EventLog(ev.Clock()),
                                   config=SessionConfig(instructions="be brief"), connector=connect)
        await adapter.connect()
        chunk = np.full(480, 1000, dtype="<i2").tobytes()  # the harness's 20 ms at 24 kHz
        for _ in range(10):
            await adapter._send_audio_chunk(chunk)
            await adapter._on_frame(raon.AUDIO, np.full(480, 0.1, dtype="<f4").tobytes())
        await adapter.close()
        return adapter

    adapter = asyncio.run(session())
    assert "custom_system_prompt=be+brief" in seen["url"] and seen["headers"]["Authorization"] == "Bearer k"
    audio = [frame for frame in sock.sent if frame[0] == raon.AUDIO]
    assert [len(frame) for frame in audio] == [1 + 1920 * 4] * 2  # 200 ms in: two whole frames, the rest waits
    assert np.allclose(np.frombuffer(audio[1][1:], dtype="<f4"), 1000 / 32768)  # caller audio only
    assert len(adapter.agent_pcm) == 10 * 480 * 2  # every model sample recorded, none sent back
