"""Amazon Polly generative TTS over StartSpeechSynthesisStream, one stream per utterance.

``StartSpeechSynthesisStream`` is an HTTP/2 bidirectional event stream: the
engine, voice, output format and sample rate ride the request headers, text goes
in as ``TextEvent`` messages, ``CloseStreamEvent`` ends the input and Polly
answers with ``AudioEvent`` chunks and a final ``StreamClosedEvent`` (its
``request_characters`` is the billed count). A stream carries one utterance, so
``_open_context`` opens it and waits for the response headers, which Polly sends
before any text: the request, TLS (one client for the whole run; the runner's unscored warm-up stream opens the connection)
and the response headers all happen before t0, and t0 is the first
``TextEvent``. Text sent in several events is one utterance, so streamed input
and continuation are supported; ``finish`` sends ``CloseStreamEvent``.

There is no cancel event. The only way to stop an utterance is to drop the
stream, which would make "stop" read perfect without Polly doing anything, so
cancel is a declared exclusion, as it is for the other HTTP adapters.

Generative PCM streams only at 8 and 16 kHz (24 kHz is refused with
``Invalid SampleRate``; mp3 at 24 kHz would put a decoder between the audio
and the clock), so the lineup runs PCM at 16 kHz, Polly's maximum for PCM.

The harness hands an adapter one credential string, so AWS credentials are one
value, ``<access key id>:<secret access key>``, in ``POLLY_AWS_CREDENTIALS``.
The event-stream transport is the CRT client (``smithy-http[awscrt]``), the only
one that supports duplex streaming; signing is SigV4, per event.

Options: ``region`` (default ``us-east-1``, where Polly generative voices are
served and where the iad1 sandbox sits; recorded on every synthesis).

Reference: https://docs.aws.amazon.com/polly/latest/APIReference/API_StartSpeechSynthesisStream.html
"""

from __future__ import annotations

import asyncio
from typing import Any, ClassVar

from tts_bench.adapters.base import AdapterError, TTSAdapter

RATE = 16000
DEFAULT_REGION = "us-east-1"
OPEN_TIMEOUT_S = 20.0

# Exception names that say the account, not the service, stopped the request,
# with words that make them read as a refusal (``base.is_refusal``).
ACCOUNT_REFUSALS = {
    "ThrottlingException": "rate limit",
    "ServiceQuotaExceededException": "quota",
    "AccessDeniedException": "forbidden",
    "UnrecognizedClientException": "unauthorized",
    "InvalidSignatureException": "unauthorized",
    "ExpiredTokenException": "unauthorized",
}


def _describe(error: BaseException | Any) -> str:
    name = type(error).__name__
    for suffix_of in ACCOUNT_REFUSALS:
        if name.endswith(suffix_of):
            return f"{name}: {error} [account refusal: {ACCOUNT_REFUSALS[suffix_of]}]"[:500]
    return f"{name}: {error}"[:500]


class PollyAdapter(TTSAdapter):
    name: ClassVar[str] = "polly"
    transport: ClassVar[str] = "http2-eventstream"
    supports_cancel: ClassVar[bool] = False
    native_rates: ClassVar[tuple[int, ...]] = (RATE,)
    native_mulaw_8k: ClassVar[bool] = False
    setup_excluded: ClassVar[str] = "TCP, TLS (client kept warm), request and response headers of the stream"

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self.region = self.config.option("region", DEFAULT_REGION) or DEFAULT_REGION
        self._client: Any = None
        self._transport: Any = None
        self._streams: dict[str, Any] = {}
        self._readers: dict[str, asyncio.Task] = {}

    @property
    def base(self) -> str:
        """The regional endpoint; the sandbox launcher allows exactly this host."""
        return f"https://polly.{self.region}.amazonaws.com"

    def _request(self) -> dict[str, str]:
        return {"engine": self.config.model, "voice_id": self.config.voice, "output_format": "pcm",
                "sample_rate": str(self.config.sample_rate)}

    async def _connect(self) -> None:
        # Imported here so the harness runs every other provider without the AWS packages installed.
        from aws_sdk_polly.aio.client import AsyncPollyClient
        from aws_sdk_polly.aio.config import AsyncPollyConfig
        from smithy_aws_core.aio.identity.static import AsyncStaticCredentialsResolver
        from smithy_aws_core.identity.components import AWSCredentialsIdentity
        from smithy_http.aio.crt import AWSCRTHTTPClient

        key_id, _, secret = self.api_key.partition(":")
        if not key_id or not secret:
            raise AdapterError(f"{self.name}: the credential must be '<access key id>:<secret access key>'")
        self._transport = AWSCRTHTTPClient()
        config = await AsyncPollyConfig.resolve(
            transport=self._transport, region=self.region,
            aws_credentials_identity_resolver=AsyncStaticCredentialsResolver(
                AWSCredentialsIdentity(access_key_id=key_id, secret_access_key=secret)))
        self._client = AsyncPollyClient(config=config)

    async def _start(self) -> tuple[Any, Any]:
        from aws_sdk_polly.models import StartSpeechSynthesisStreamInput

        request = self._request()
        self.log.raw({"start_speech_synthesis_stream": request, "region": self.region}, direction="out")
        try:
            stream = await asyncio.wait_for(
                self._client.start_speech_synthesis_stream(StartSpeechSynthesisStreamInput(**request)), OPEN_TIMEOUT_S)
            _, output = await asyncio.wait_for(stream.await_output(), OPEN_TIMEOUT_S)
        except Exception as exc:  # noqa: BLE001 -- a refused session is void, anything else fails the cell
            raise AdapterError(f"{self.name} refused the session: {_describe(exc)}") from exc
        return stream, output

    async def _close(self) -> None:
        for task in self._readers.values():
            task.cancel()
        for stream in self._streams.values():
            try:
                await stream.input_stream.close()
            except Exception:  # noqa: BLE001 -- already closed
                pass

    async def _open_context(self, context_id: str) -> None:
        stream, output = await self._start()
        self._streams[context_id] = stream
        synthesis = self.contexts[context_id]
        synthesis.meta["request"] = {**self._request(), "region": self.region}
        self._readers[context_id] = asyncio.create_task(self._read(context_id, output))

    async def _send_text(self, context_id: str, text: str, first: bool) -> None:
        from aws_sdk_polly.models import StartSpeechSynthesisStreamActionStreamTextEvent, TextEvent

        self.log.raw({"TextEvent": f"<{len(text)} chars>"}, direction="out")
        try:
            await self._streams[context_id].input_stream.send(
                StartSpeechSynthesisStreamActionStreamTextEvent(value=TextEvent(text=text)))
        except Exception as exc:  # noqa: BLE001
            self._on_error(context_id, _describe(exc))

    async def _finish(self, context_id: str) -> None:
        from aws_sdk_polly.models import CloseStreamEvent, StartSpeechSynthesisStreamActionStreamCloseStreamEvent

        self.log.raw({"CloseStreamEvent": {}}, direction="out")
        try:
            input_stream = self._streams[context_id].input_stream
            await input_stream.send(StartSpeechSynthesisStreamActionStreamCloseStreamEvent(value=CloseStreamEvent()))
            await input_stream.close()
        except Exception as exc:  # noqa: BLE001
            self._on_error(context_id, _describe(exc))

    async def _read(self, context_id: str, output: Any) -> None:
        from aws_sdk_polly.models import (
            StartSpeechSynthesisStreamEventStreamAudioEvent as Audio,
            StartSpeechSynthesisStreamEventStreamStreamClosedEvent as Closed,
        )

        try:
            async for event in output:
                if isinstance(event, Audio):
                    chunk = event.value.audio_chunk or b""
                    self.log.raw({"AudioEvent": f"<{len(chunk)} bytes>"})
                    self._on_audio(context_id, chunk)
                elif isinstance(event, Closed):
                    self.log.raw({"StreamClosedEvent": {"request_characters": event.value.request_characters}})
                    self._on_done(context_id, request_characters=event.value.request_characters)
                    return
                else:
                    name = type(event).__name__
                    detail = getattr(event, "value", event)
                    text = f"{name}: {getattr(detail, 'message', detail)}"
                    for refusal, words in ACCOUNT_REFUSALS.items():
                        if refusal in name:
                            text += f" [account refusal: {words}]"
                    self.log.raw({"error_event": text})
                    self._on_error(context_id, text[:500])
                    return
            synthesis = self.contexts[context_id]
            if not synthesis.done.is_set():
                self._on_error(context_id, "stream ended before StreamClosedEvent")
        except asyncio.CancelledError:
            raise
        except Exception as exc:  # noqa: BLE001
            self._on_error(context_id, _describe(exc))
