"""Gnani Timbre over the realtime TTS websocket (``wss://api.vachana.ai/api/v1/tts``).

The key rides the upgrade as ``X-API-Key-ID``. Each utterance is one JSON request
carrying the whole text, voice, model, language and audio format; the server
answers ``start``, then base64 ``audio`` chunks, then ``complete``, and keeps the
socket open for the next request, one at a time.

The endpoint takes no text in pieces for one utterance and has no cancel or
flush message, so streamed input, continuation and cancel are declared
exclusions. Audio is raw 16-bit PCM at the run's rate (``container: raw``).

Options: ``language`` (default ``en-IN``, Timbre's English).
"""

from __future__ import annotations

import base64
from typing import Any, ClassVar

from tts_bench.adapters._ws import WebSocketAdapter


class GnaniAdapter(WebSocketAdapter):
    name: ClassVar[str] = "gnani"
    supports_streamed_input: ClassVar[bool] = False
    supports_cancel: ClassVar[bool] = False
    supports_continuation: ClassVar[bool] = False
    native_rates: ClassVar[tuple[int, ...]] = (8000, 16000, 22050, 24000, 44100, 48000)
    native_mulaw_8k: ClassVar[bool] = True     # container mulaw at 8000
    setup_excluded: ClassVar[str] = "TCP, TLS and websocket upgrade"
    url = "wss://api.vachana.ai/api/v1/tts"

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self._active: str | None = None
        self._text: dict[str, str] = {}

    def _headers(self) -> dict[str, str]:
        return {"X-API-Key-ID": self.api_key}

    async def _open_context(self, context_id: str) -> None:
        self._active = context_id

    async def _send_text(self, context_id: str, text: str, first: bool) -> None:
        self._text[context_id] = self._text.get(context_id, "") + text

    async def _finish(self, context_id: str) -> None:
        request: dict[str, Any] = {
            "text": self._text.pop(context_id, ""),
            "voice": self.config.voice,
            "model": self.config.model,
            "language": self.config.option("language", "en-IN"),
            "audio_config": {"sample_rate": self.config.sample_rate, "num_channels": 1, "sample_width": 2,
                             "encoding": "linear_pcm", "container": "raw"},
        }
        if self.config.speed is not None:
            request["speed"] = self.config.speed
        await self._send_json(request)

    def _on_message(self, message: dict[str, Any]) -> None:
        context_id = self._active
        kind = message.get("type")
        if kind == "error":
            self._on_error(context_id, str(message.get("message") or message))
            return
        if context_id is None:
            return
        if kind == "start":
            self.contexts[context_id].meta.setdefault("request_id", message.get("request_id"))
        elif kind == "audio":
            audio = (message.get("data") or {}).get("audio")
            if audio:
                self._on_audio(context_id, base64.b64decode(audio))
        elif kind == "complete":
            # A request ends on two ``complete`` messages: the final chunk (``data.is_final``), then a
            # summary carrying its ``request_id``. The summary can land after the next request is sent,
            # so one naming another request (or arriving before the next ``start``) is not this one's end.
            request_id = message.get("request_id")
            if request_id is not None and request_id != self.contexts[context_id].meta.get("request_id"):
                return
            self._on_done(context_id)
