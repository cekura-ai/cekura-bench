"""NVIDIA's voice agent on Baseten (a Nemotron cascade) as a service-bench adapter.

One B200 deployment speaks OpenAI's GA Realtime events: Nemotron 3.5 Transcribe
hears the caller, Nemotron 3.5 Super talks, Magpie speaks, and with
``x_delegation`` a text model (GLM-5.3-Fast by default) answers behind the talker.
The adapter's ``model`` is that delegate; ``none`` runs the talker alone.

It differs from the OpenAI adapter in the URL (no model query), the ``Api-Key``
auth header, 16 kHz PCM both ways, a longer setup timeout (the deployment may be
cold) and the session document, which is the one the NVIDIA benchmark's bridge
sends. Turn detection is the deployment's own; nothing about it is sent. The
deployment's websocket URL comes from ``NEMOTRON_BASETEN_URL``
(``wss://model-<id>.api.baseten.co/environments/production/websocket``).

The delegate key travels inside ``session.update``, so every frame is logged and
recorded with ``api_key`` values replaced.
"""

from __future__ import annotations

import asyncio
import json
import os
from typing import Any

from turn_taking_bench.author import service_bridge

service_bridge._ensure_path()

import websockets  # noqa: E402

from service import events as ev  # noqa: E402
from service.adapters.base import AdapterError  # noqa: E402
from service.adapters.openai_realtime import OpenAIRealtimeAdapter  # noqa: E402

URL_ENV = "NEMOTRON_BASETEN_URL"
CREDENTIAL_ENV = "BASETEN_API_KEY"
DEFAULT_MODEL = "zai-org/GLM-5.3-Fast"
SAMPLE_RATE = 16000
SETUP_TIMEOUT_S = 60.0


def _scrub(value: Any) -> Any:
    if isinstance(value, dict):
        return {k: "<redacted>" if k == "api_key" else _scrub(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_scrub(v) for v in value]
    return value


class NemotronBasetenAdapter(OpenAIRealtimeAdapter):
    name = "nemotron-baseten"
    input_rate = SAMPLE_RATE
    output_rate = SAMPLE_RATE
    supports_manual_commit = False
    supports_text_modality = False

    def __init__(self, *, model: str = DEFAULT_MODEL, **kwargs: Any) -> None:
        super().__init__(model=model, **kwargs)
        self.url = os.environ.get(URL_ENV)
        if not self.url:
            raise AdapterError(f"{self.name}: set {URL_ENV} to the deployment's websocket URL")

    async def connect(self) -> None:
        try:
            self._ws = await websockets.connect(
                self.url,
                additional_headers={"Authorization": f"Api-Key {self._api_key}"},
                open_timeout=SETUP_TIMEOUT_S,
                max_size=None,
            )
        except Exception as exc:  # noqa: BLE001 -- the reason is what we want to publish
            raise AdapterError(f"{self.name} connect failed: {type(exc).__name__}: {exc}") from exc

        first = _scrub(json.loads(await asyncio.wait_for(self._ws.recv(), SETUP_TIMEOUT_S)))
        self.log.raw(first)
        if first.get("type") != "session.created":
            raise AdapterError(f"{self.name} refused the session: {first}")
        self.session_id = first["session"].get("id")
        self.log.emit(ev.SESSION_OPEN, session_id=self.session_id, model=self.model, resolved_model=first["session"].get("model"))

        self._receiver = asyncio.create_task(self._receive_loop(), name=f"{self.name}-recv")
        session = self._session_payload()
        self.session_sent = _scrub(session)
        self.log.raw({"type": "session.update", "session": self.session_sent}, direction="out")
        await self._ws.send(json.dumps({"type": "session.update", "session": session}))
        try:
            await asyncio.wait_for(self._configured.wait(), SETUP_TIMEOUT_S)
        except asyncio.TimeoutError as exc:
            raise AdapterError(f"{self.name} never acknowledged session.update") from exc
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
        config = self.config
        session: dict[str, Any] = {
            "instructions": config.instructions,
            "audio": {
                "input": {"format": {"type": "audio/pcm", "rate": SAMPLE_RATE}},
                "output": {"format": {"type": "audio/pcm", "rate": SAMPLE_RATE}},
            },
        }
        if self.model and self.model != "none":
            session["x_delegation"] = {"model": self.model, "api_key": self._api_key}
        if config.tools:
            session["tools"] = [
                {"type": "function", "name": t.name, "description": t.description, "parameters": t.parameters}
                for t in config.tools
            ]
            session["tool_choice"] = "auto"
        return session

    def _handle(self, payload: dict[str, Any]) -> None:
        if payload.get("type", "").startswith(("session.", "error")):
            payload = _scrub(payload)
        super()._handle(payload)


def provider_entry():
    from service.registry import ProviderEntry

    return ProviderEntry(
        key="nemotron-baseten",
        adapter=NemotronBasetenAdapter,
        default_model=DEFAULT_MODEL,
        credential_env=CREDENTIAL_ENV,
        discloses=(
            "a cascade on one B200, not one speech model: Nemotron 3.5 Transcribe, Nemotron 3.5 Super "
            "(talker) and Magpie TTS, with the named delegate model answering behind the talker",
            "turn detection is the deployment's own; the turn_detection label is not applied",
        ),
    )
