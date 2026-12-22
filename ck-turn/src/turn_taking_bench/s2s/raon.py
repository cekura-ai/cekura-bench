"""KRAFTON Raon-SpeechChat-9B (full duplex) as a service-bench adapter.

Speaks the wire protocol of the open ``KRAFTON/Raon-SpeechChat-9B`` server
(github.com/krafton-ai/Raon-SpeechChat-Demo, README "WebSocket Protocol"). The server's websocket URL
comes from ``RAON_URL`` (``wss://<host>/ws/chat``); CK-Turn-Real's runs used a server KRAFTON hosted
for the benchmark.

* **Session.** ``wss://<host>/ws/chat?<query>``; the configuration is the query string
  (``prompt``, ``custom_system_prompt``, sampling); the server answers ``READY`` and only then
  takes audio. Sampling is left to the server's defaults, which KRAFTON recommends (temperature
  0.1, top_p 0.7, top_k 50, end-of-speech and backchannel penalties 0). ``prompt`` is
  ``eng:full_duplex:listen-first``: the caller opens every bench conversation.
* **Frames** are binary, ``[1 byte kind][payload]``: READY 0x00, AUDIO 0x01 (float32 LE PCM,
  24 kHz, both ways), TEXT 0x02 (the model's own words), 0x03/0x04 traces, ERROR 0x05,
  CLOSE 0x06, PING 0x07, PONG 0x08, QUEUE_STATUS 0x09 (JSON). The bench's int16 PCM is converted
  at the edge and sent as exact 80 ms frames (1,920 samples), one per 80 ms, as KRAFTON's guide
  requires; a faster sender is closed with ``overloaded_backlog``.
* **Full duplex, no turn events**, as GPT-Live: no VAD, commit, speech-started or interrupted
  event, so replies are delimited by the output audio's own energy (GPTLiveAdapter's voiced-frame
  gate) and a yield shows up only as the audio going quiet. No transcript of the caller, no tools.
* **Auth**: ``Authorization: Bearer <RAON_API_KEY>``.
"""

from __future__ import annotations

import asyncio
import json
import os
from typing import Any
from urllib.parse import urlencode

import numpy as np

from turn_taking_bench.s2s.gpt_live import CLOSE_TIMEOUT_S, GPTLiveAdapter

from service import events as ev  # noqa: E402  (path set up by gpt_live)
from service.adapters.base import AdapterError, SessionConfig  # noqa: E402

URL_ENV = "RAON_URL"
CREDENTIAL_ENV = "RAON_API_KEY"
DEFAULT_MODEL = "KRAFTON/Raon-SpeechChat-9B"
PROMPT = "eng:full_duplex:listen-first"
READY, AUDIO, TEXT, ERROR, CLOSE, PING, PONG, QUEUE_STATUS = 0x00, 0x01, 0x02, 0x05, 0x06, 0x07, 0x08, 0x09
FRAME_BYTES = 1920 * 2  # one 80 ms frame of the bench's int16 PCM at 24 kHz
READY_TIMEOUT_S = 300.0  # a busy GPU pool queues the call (QUEUE_STATUS) until one frees


class RaonAdapter(GPTLiveAdapter):
    name = "raon"

    @classmethod
    def unsupported_reason(cls, config: SessionConfig) -> str | None:
        reason = super().unsupported_reason(config)
        return "raon has no tool calling" if reason and config.tools else reason

    def __init__(self, *, model: str = DEFAULT_MODEL, url: str | None = None, **kwargs: Any) -> None:
        url = url or os.environ.get(URL_ENV)
        if not url:
            raise AdapterError(f"{self.name}: set {URL_ENV} to the server's websocket URL (wss://<host>/ws/chat)")
        super().__init__(model=model, url=url, **kwargs)
        self._send_buf = b""

    async def connect(self) -> None:
        self.session_sent = {"prompt": PROMPT}
        if self.config.instructions:
            self.session_sent["custom_system_prompt"] = self.config.instructions
        url = f"{self._url}?{urlencode(self.session_sent)}"
        try:
            self._ws = await self._connector(url, {"Authorization": f"Bearer {self._api_key}"})
        except Exception as exc:  # noqa: BLE001
            raise AdapterError(f"{self.name} connect failed: {type(exc).__name__}: {exc}") from exc
        self.log.raw({"session": self.session_sent}, direction="out")
        self._receiver = asyncio.create_task(self._receive_loop(), name=f"{self.name}-recv")
        waiter, closed = asyncio.ensure_future(self._started.wait()), asyncio.ensure_future(self.closed.wait())
        _done, pending = await asyncio.wait({waiter, closed}, timeout=READY_TIMEOUT_S, return_when=asyncio.FIRST_COMPLETED)
        for task in pending:
            task.cancel()
        if not self._started.is_set():
            reason = self._startup_error or ("socket closed" if self.closed.is_set() else "timeout")
            raise AdapterError(f"{self.name} never became ready: {reason}")

    async def close(self) -> None:
        if self._ws is not None and not self._closed_by_server.is_set():
            try:
                await self._ws.send(bytes([CLOSE]))
                await asyncio.wait_for(self._closed_by_server.wait(), CLOSE_TIMEOUT_S)
            except Exception:  # noqa: BLE001 -- best effort
                pass
        self._flush_gate(end_of_stream=True)
        if self._receiver:
            self._receiver.cancel()
        if self._ws is not None:
            try:
                await self._ws.close()
            except Exception:  # noqa: BLE001
                pass
        self.closed.set()
        self.log.emit(ev.SESSION_CLOSED, by="harness")

    async def _send_json(self, payload: dict[str, Any]) -> None:
        raise AdapterError(f"{self.name} takes no JSON messages")

    async def _send_audio_chunk(self, pcm: bytes) -> None:
        if self._ws is None:
            raise AdapterError("not connected")
        self._send_buf += pcm
        while len(self._send_buf) >= FRAME_BYTES:
            frame, self._send_buf = self._send_buf[:FRAME_BYTES], self._send_buf[FRAME_BYTES:]
            samples = np.frombuffer(frame, dtype="<i2").astype("<f4") / 32768.0
            await self._ws.send(bytes([AUDIO]) + samples.tobytes())

    async def _receive_loop(self) -> None:
        assert self._ws is not None
        try:
            async for frame in self._ws:
                if isinstance(frame, str) or not frame:
                    self.log.emit(ev.SESSION_ERROR, error="non-binary or empty frame")
                    continue
                await self._on_frame(frame[0], bytes(frame[1:]))
            self.log.emit(ev.SESSION_CLOSED, by="provider", code=getattr(self._ws, "close_code", None),
                          reason=getattr(self._ws, "close_reason", None))
        except asyncio.CancelledError:
            raise
        except Exception as exc:  # noqa: BLE001 -- includes websockets.ConnectionClosed
            self.log.emit(ev.SESSION_ERROR, error=f"{type(exc).__name__}: {exc}")
        finally:
            self.closed.set()

    async def _on_frame(self, kind: int, payload: bytes) -> None:
        if kind == AUDIO:
            pcm = np.clip(np.frombuffer(payload, dtype="<f4") * 32768.0, -32768, 32767).astype("<i2")
            self._on_output_audio(pcm.tobytes())
        elif kind == TEXT:
            self._reply_text.append(payload.decode("utf-8", "replace"))
        elif kind == READY:
            self.session_ack = {"ready": True}
            self.log.raw({"type": "READY"})
            self.log.emit(ev.SESSION_OPEN, session_id=None, model=self.model, resolved_model=None)
            self.log.emit(ev.SESSION_CONFIGURED, turn_detection="native")
            self._started.set()
        elif kind == ERROR:
            error = payload.decode("utf-8", "replace")
            if not self._started.is_set():
                self._startup_error = error
            self.log.emit(ev.SESSION_ERROR, error=error)
        elif kind == CLOSE:
            self._closed_by_server.set()
        elif kind == PING:
            await self._ws.send(bytes([PONG]))
        elif kind == QUEUE_STATUS:
            self.log.raw({"type": "QUEUE_STATUS", **json.loads(payload)})

    def state(self) -> dict[str, Any]:
        state = super().state()
        for key in ("backend", "prompt_addendum", "usage", "delegations"):
            state.pop(key, None)
        state["sampling"] = "server defaults (KRAFTON's recommended set)"
        return state


def provider_entry():
    from service.registry import ProviderEntry

    return ProviderEntry(
        key="raon",
        adapter=RaonAdapter,
        default_model=DEFAULT_MODEL,
        credential_env=CREDENTIAL_ENV,
        discloses=(
            "full duplex with no turn events: replies delimited by the output audio's own energy",
            "sampling at the server's defaults (KRAFTON's recommended set)",
        ),
    )
