"""Meta's Muse Realtime Voice (``muse-realtime-voice-1.0``, Meta Model API) as a service-bench adapter.

The events are OpenAI's GA Realtime ones inside an envelope: every frame, both
ways, is ``{"event_id", "type", "message": {"type", ...fields}}``. The first
client frame is a handshake holding the key, the model and the whole session
(nothing can change once it starts), answered by ``session.created`` with the
settings in effect. 16-bit PCM at 24 kHz. Turn detection is the provider's
default (nothing about it is sent; ``session.created`` records what it was) and
delegation is off, so the voice model answers on its own.
"""

from __future__ import annotations

import asyncio
import base64
import json
import uuid
from typing import Any

from turn_taking_bench.author import service_bridge

service_bridge._ensure_path()

import websockets  # noqa: E402

from service import events as ev  # noqa: E402
from service.adapters.base import AdapterError  # noqa: E402
from service.adapters.openai_realtime import OpenAIRealtimeAdapter  # noqa: E402

URL = "wss://api.meta.ai/v1/voice/realtime"
CREDENTIAL_ENV = "META_API_KEY"
DEFAULT_MODEL = "muse-realtime-voice-1.0"
SAMPLE_RATE = 24000
SETUP_TIMEOUT_S = 30.0


def _envelope(payload: dict[str, Any]) -> str:
    return json.dumps({"event_id": f"evt_{uuid.uuid4().hex}", "type": payload["type"], "message": payload})


class MuseRealtimeAdapter(OpenAIRealtimeAdapter):
    name = "muse-realtime"
    input_rate = SAMPLE_RATE
    output_rate = SAMPLE_RATE
    supports_manual_commit = False
    supports_text_modality = False

    def __init__(self, *, model: str = DEFAULT_MODEL, **kwargs: Any) -> None:
        super().__init__(model=model, **kwargs)

    async def connect(self) -> None:
        if self.config.tools:
            raise AdapterError(f"{self.name}: tools need delegation, which this adapter leaves off")
        try:
            self._ws = await websockets.connect(URL, open_timeout=SETUP_TIMEOUT_S, max_size=None)
        except Exception as exc:  # noqa: BLE001 -- the reason is what we want to publish
            raise AdapterError(f"{self.name} connect failed: {type(exc).__name__}: {exc}") from exc

        self.session_sent = self._session_payload()
        self.log.raw({"type": "handshake", "model": self.model, "session": self.session_sent}, direction="out")
        await self._ws.send(json.dumps({"model": self.model, "authorization": {"access_token": self._api_key},
                                        "session": self.session_sent}))
        first = json.loads(await asyncio.wait_for(self._ws.recv(), SETUP_TIMEOUT_S))
        self.log.raw(first)
        if first.get("type") != "session.created":
            raise AdapterError(f"{self.name} refused the session: {first}")
        message = first.get("message") or {}
        self.session_ack = message.get("session", message)
        self.session_id = self.session_ack.get("id")
        self.log.emit(ev.SESSION_OPEN, session_id=self.session_id, model=self.model)
        self.log.emit(ev.SESSION_CONFIGURED, turn_detection=self.config.turn_detection.label)
        self._configured.set()
        self._receiver = asyncio.create_task(self._receive_loop(), name=f"{self.name}-recv")
        if self.config.first_message:
            await self._send_json(
                {
                    "type": "conversation.item.create",
                    "item": {
                        "type": "message",
                        "role": "assistant",
                        "content": [{"type": "output_text", "text": self.config.first_message}],
                    },
                }
            )

    def _session_payload(self) -> dict[str, Any]:
        return {
            "instructions": self.config.instructions,
            "audio": {
                "input": {"format": {"type": "audio/pcm", "rate": SAMPLE_RATE}},
                "output": {"format": {"type": "audio/pcm", "rate": SAMPLE_RATE}},
            },
        }

    async def _send_json(self, payload: dict[str, Any]) -> None:
        if self._ws is None:
            raise AdapterError("not connected")
        self.log.raw(payload, direction="out")
        await self._ws.send(_envelope(payload))

    async def _send_audio_chunk(self, pcm: bytes) -> None:
        if self._ws is None:
            raise AdapterError("not connected")
        await self._ws.send(_envelope({"type": "input_audio_buffer.append", "audio": base64.b64encode(pcm).decode()}))

    def _handle(self, payload: dict[str, Any]) -> None:
        super()._handle({**(payload.get("message") or {}), "type": payload.get("type", "")})


def provider_entry():
    from service.registry import ProviderEntry

    return ProviderEntry(
        key="muse-realtime",
        adapter=MuseRealtimeAdapter,
        default_model=DEFAULT_MODEL,
        credential_env=CREDENTIAL_ENV,
        discloses=(
            "turn detection is the provider's default native VAD (its endpointing delay is in session.created); "
            "the turn_detection label is not applied",
            "delegation off: the voice model answers without a backing text model",
        ),
    )
