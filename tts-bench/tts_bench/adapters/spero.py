"""Spero TTS over HTTP: ``POST /v1/audio/speech``, one request per utterance.

The request is OpenAI's speech request (``model``, ``voice``, ``input``,
``response_format``) on Spero's host. By default it carries ``stream: true``
with ``response_format: pcm``: Spero then sends 24 kHz 16-bit mono PCM as it
is synthesised, as a chunked ``audio/pcm;rate=24000;channels=1`` body. That
is the mode Spero documents for voice agents, and the one the bench times.

Option ``stream=false`` asks for a whole file instead (``response_format:
pcm`` at the run's rate, 8, 16 or 24 kHz). Spero renders several takes and
returns one clean take only when it is finished, so the first audio arrives
when the whole file does: its first-audio time is the render time, not a
streaming latency, and is not comparable with a streamed row.

What Spero refuses with HTTP 400 is declared up front, so it is an exclusion
and never a failure of the service: only ``spero-f1`` streams, and a stream
takes neither ``sample_rate`` nor ``speed`` (so it is 24 kHz only). A stream
also takes one paragraph of at most 600 characters; every corpus item fits.

The whole text goes in one request, so streamed input, cancel and
continuation are declared exclusions, as for every whole-text HTTP adapter.
Before t0, each cell's session reads ``GET /v1/voices``. That needs no key:
it warms the connection the speech request reuses and turns a voice Spero
does not offer into a void. A refused key surfaces as HTTP 401 on the first
request, a refusal.

The body is cut wherever TCP cuts it, so a chunk can end inside a sample; the
odd byte is held for the next chunk, and a body that ends on a half sample is
an error. If a stream fails after audio starts, Spero drops the connection;
the unterminated chunked body raises here and is the cell's error. Its
response headers (``X-Request-Id``, ``X-Queue-Wait-Ms``, ``X-Characters``,
``X-Cost-USD``) are kept with the synthesis.

Option ``normalize`` (``true`` or ``false``) is sent as Spero's
``normalize`` field only when the run names it; the harness never changes
the text itself. With it on, Spero writes numbers, dates and symbols out as
words before it speaks, and the 600-character stream limit then applies to
the written-out text: Spero answers HTTP 400 ("too long once its numbers are
written out"). That cell is void with Spero's reason (``OVER_INPUT_LIMIT``),
never a pass and never counted as a failure of the voice.

Options: ``stream`` (``true`` or ``false``, default ``true``); ``normalize``
(``true`` or ``false``, sent only when set).

Reference: https://spero.audio/docs/speech , https://spero.audio/docs/errors
"""

from __future__ import annotations

import re
from typing import Any, ClassVar

import aiohttp

from tts_bench.adapters.base import OVER_INPUT_LIMIT, AdapterError, TTSConfig
from tts_bench.adapters.openai_tts import OpenAITTSAdapter
from tts_bench.common.audio import SAMPLE_WIDTH

STREAM_RATE = 24000                 # the only rate a stream comes in
STREAMING_VOICES = ("spero-f1",)    # spero-m1 is files only: a stream in it answers 400
_BOOLEANS = {"true": True, "false": False}


def streams(config: TTSConfig) -> bool:
    """Whether the run asks for Spero's stream (the default) or a whole file."""
    value = config.option("stream", "true")
    if value not in _BOOLEANS:
        raise AdapterError(f"spero: stream must be true or false, not {value!r}")
    return _BOOLEANS[value]


def normalize(config: TTSConfig) -> bool | None:
    """Spero's ``normalize`` field if the run names it; ``None`` leaves it out of the request."""
    value = config.option("normalize")
    if value is None:
        return None
    if value not in _BOOLEANS:
        raise AdapterError(f"spero: normalize must be true or false, not {value!r}")
    return _BOOLEANS[value]


# Spero's 400 for a stream whose written-out text is over the limit.
_TOO_LONG_WRITTEN_OUT = re.compile(r"too long once .{0,40}written out", re.IGNORECASE)


class SperoAdapter(OpenAITTSAdapter):
    name: ClassVar[str] = "spero"
    native_rates: ClassVar[tuple[int, ...]] = (8000, 16000, 24000)   # a stream is 24 kHz only; see unsupported_reason
    native_mulaw_8k: ClassVar[bool] = True       # response_format ulaw, files only
    setup_excluded: ClassVar[str] = "TCP, TLS (session pre-warmed with one request that checks the voice is offered)"
    base = "https://api.spero.audio"
    speech_path = "/v1/audio/speech"

    @classmethod
    def unsupported_reason(cls, config: TTSConfig, needs: tuple[str, ...] = ()) -> str | None:
        if reason := super().unsupported_reason(config, needs):
            return reason
        if not streams(config):
            return None
        if config.voice not in STREAMING_VOICES:
            return f"spero does not stream {config.voice} (files only; run it with option stream=false)"
        if config.sample_rate != STREAM_RATE:
            return f"spero streams only {STREAM_RATE} Hz PCM"
        if config.speed is not None:
            return "spero takes no speed on a stream"
        normalize(config)   # a bad value stops the run before any request
        return None

    def _prewarm_url(self) -> str:
        return f"{self.base}/v1/voices"

    def _request_args(self, text: str) -> dict[str, Any]:
        """The body of one synthesis request, logged without the text."""
        payload: dict[str, Any] = {"model": self.config.model, "voice": self.config.voice, "input": text}
        normalized = normalize(self.config)
        if streams(self.config):
            # In the order Spero's own example gives: {model, voice, input, stream, normalize, response_format}.
            payload["stream"] = True
            if normalized is not None:
                payload["normalize"] = normalized
            payload["response_format"] = "pcm"
        else:
            payload["response_format"] = "pcm"
            payload["sample_rate"] = self.config.sample_rate
            if self.config.speed is not None:
                payload["speed"] = self.config.speed
            if normalized is not None:
                payload["normalize"] = normalized
        self.log.raw({**payload, "input": f"<{len(text)} chars>"}, direction="out")
        return {"json": payload}

    async def _connect(self) -> None:
        self._session = aiohttp.ClientSession(headers=self._headers())
        try:
            async with self._session.get(self._prewarm_url()) as response:
                self.log.raw({"prewarm_status": response.status}, direction="in")
                if response.status == 200:
                    offered = [v.get("id") for v in (await response.json(content_type=None)).get("data", [])]
                    if self.config.voice not in offered:
                        raise AdapterError(f"{self.name}: voice {self.config.voice} is not offered ({', '.join(offered)})")
                # Any other answer still warmed the connection; the speech request decides.
        except (aiohttp.ClientError, ValueError, AttributeError) as exc:   # a voice list that is not the documented JSON
            await self._session.close()
            raise AdapterError(f"{self.name} prewarm failed: {exc!r}") from exc
        except AdapterError:
            await self._session.close()
            raise

    def _format_problem(self, headers: Any) -> str | None:
        """Why a 200 response is not the audio that was asked for, if it is not."""
        content_type = headers.get("Content-Type", "")
        kind, *params = [part.strip() for part in content_type.split(";")]
        if kind != "audio/pcm":
            return f"expected audio/pcm, got {content_type or 'no content type'}"
        named = dict(p.split("=", 1) for p in params if "=" in p)
        if "rate" in named and int(named["rate"]) != self.config.sample_rate:
            return f"asked for {self.config.sample_rate} Hz, got {named['rate']} Hz"
        if "channels" in named and int(named["channels"]) != 1:
            return f"expected mono, got {named['channels']} channels"
        return None

    async def _request(self, context_id: str, text: str) -> None:
        assert self._session is not None
        args = self._request_args(text)
        try:
            async with self._session.post(f"{self.base}{self.speech_path}", **args) as response:
                self._on_response(context_id, response.status, response.headers)
                if response.status != 200:
                    body = await response.text()
                    message = f"HTTP {response.status}: {body[:300]}"
                    if response.status == 400 and _TOO_LONG_WRITTEN_OUT.search(body):
                        message += f" [{OVER_INPUT_LIMIT}: 600 characters once normalized]"
                    self._on_error(context_id, message)
                    return
                if problem := self._format_problem(response.headers):
                    self._on_error(context_id, problem)
                    return
                carry = b""
                async for chunk in response.content.iter_any():
                    chunk = carry + chunk
                    whole = len(chunk) - len(chunk) % SAMPLE_WIDTH
                    carry = chunk[whole:]
                    self._on_audio(context_id, chunk[:whole])
            if carry:
                self._on_error(context_id, f"stream ended inside a sample ({len(carry)} trailing byte)")
                return
            self._on_done(context_id)
        except Exception as exc:  # noqa: BLE001 -- anything that stops the stream is the cell's error, never a silent timeout
            self._on_error(context_id, f"http: {exc!r}")
