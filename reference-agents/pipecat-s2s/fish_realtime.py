"""Fish Audio's speech-to-speech model (Realtime1-Mini), over Fish Realtime's OpenAI-style socket.

The service speaks the GA shape of OpenAI's realtime protocol with Fish's own
settings under ``session.fish``. The protocol is small enough to speak directly,
as ``azure_realtime`` does for the earlier shape, and this module follows that
one except where the service differs:

*The server opens the session.* It sends ``session.created`` as soon as the socket
opens; the configuration is sent only after it, and the call opens once the
service has answered with ``session.updated``.

*A tool result resumes the reply on its own.* Once every call has its result the
agent continues in a new response, and no ``response.create`` is needed. So a
result is sent as soon as it exists and nothing else is sent with it
(``results="immediate"`` on the row). One caller turn may span several
responses, one per round of tool calls.

*Turns are the server's.* Its own detector decides when the caller has finished
and when they have interrupted, whatever turn-detection type it is sent. It stops
its own reply when talked over and keeps only what had played in the history, so
no truncation is sent.

*A reply's words lead its sound.* Text arrives a phrase at a time, often well
before its audio, so words are held until their reply's first audio arrives and
dropped if it never does.

*The caller's words are asked for.* The model hears the audio itself;
``audio.input.transcription`` turns on Fish's own speech-to-text for the record.

*Settings.* ``clock`` "wall" and ``language`` "auto" are the documented defaults,
sent so the record can say what was measured. A Fish voice is a 32-hex id and is
sent only when the row names one; ``default`` leaves the service's own voice.

Protocol: https://docs.fish.audio/api-reference/endpoint/websocket/realtime
"""

from __future__ import annotations

import asyncio
import base64
import json
import re
import uuid
from dataclasses import fields
from typing import Any
from urllib.parse import urlencode, urlsplit, urlunsplit

from loguru import logger
from websockets.asyncio.client import connect as websocket_connect

from pipecat.adapters.schemas.tools_schema import ToolsSchema
from pipecat.frames.frames import (
    AggregationType,
    CancelFrame,
    EndFrame,
    Frame,
    InputAudioRawFrame,
    InterruptionFrame,
    LLMContextFrame,
    LLMFullResponseEndFrame,
    LLMFullResponseStartFrame,
    ProposedUserStartedSpeakingFrame,
    ProposedUserStoppedSpeakingFrame,
    StartFrame,
    TranscriptionFrame,
    TTSAudioRawFrame,
    TTSStartedFrame,
    TTSStoppedFrame,
    TTSTextFrame,
)
from pipecat.metrics.metrics import LLMTokenUsage
from pipecat.processors.aggregators.llm_context import LLMSpecificMessage
from pipecat.processors.frame_processor import FrameDirection
from pipecat.services.llm_service import FunctionCallFromLLM, LLMService
from pipecat.services.settings import LLMSettings
from pipecat.utils.time import time_now_iso8601

#: Fish's realtime endpoint.
DEFAULT_ENDPOINT = "wss://api.fish.audio/v1/realtime"

#: One rate each way, matching the service's 24 kHz PCM16.
SAMPLE_RATE = 24000

#: How long to wait for ``session.created`` and for ``session.updated``.
READY_TIMEOUT_S = 15.0

#: Fish's documented defaults, sent so that the record can name them.
TURN_DETECTION = {"type": "semantic_vad", "eagerness": "auto"}
FISH_SETTINGS = {"clock": "wall", "language": "auto"}

#: Fish voice ids are 32 lowercase hex characters; anything else leaves the server's default voice.
_FISH_VOICE_ID = re.compile(r"^[0-9a-f]{32}$")


def _event_id() -> str:
    return f"event_{uuid.uuid4().hex[:24]}"


def realtime_url(endpoint: str, model: str) -> str:
    """The endpoint with ``model`` added as a query parameter."""
    parts = urlsplit(endpoint.strip())
    model_param = urlencode({"model": model})
    query = f"{parts.query}&{model_param}" if parts.query else model_param
    return urlunsplit((parts.scheme, parts.netloc, parts.path, query, parts.fragment))


class FishRealtimeLLMService(LLMService):
    """One Fish Realtime session for the length of one call.

    The socket is opened with the pipeline; the session is configured, tools
    included, with the first context frame, and the call opens once the service
    has accepted that configuration.
    """

    def __init__(
        self,
        *,
        api_key: str,
        endpoint: str = DEFAULT_ENDPOINT,
        model: str = "realtime-1-mini",
        voice: str = "",
        instructions: str = "",
        tools: ToolsSchema | list | None = None,
        **kwargs,
    ):
        # The framework's settings object, filled in: the model and prompt are
        # what this service runs with, and the other fields have no counterpart.
        unsupported = {f.name: None for f in fields(LLMSettings) if f.name != "extra"}
        super().__init__(
            settings=LLMSettings(**{**unsupported, "model": model, "system_instruction": instructions}), **kwargs
        )
        self._api_key = api_key
        self._url = realtime_url(endpoint, model)
        self._voice = voice
        self._instructions = instructions
        self._tools = tools
        self._websocket = None
        self._closing = False
        self._receive_task = None
        self._open_task = None
        self._created = asyncio.Event()
        self._updated = asyncio.Event()
        self._context = None
        # The build record, when the pipeline hands it over: the server's session id is known only once connected.
        self.runtime_record: dict[str, Any] | None = None
        self.server_session_id: str | None = None
        # The response the service has open, if any.
        self._response_id: str | None = None
        self._speaking = False
        self._responding = False
        # Words that arrived ahead of their reply's audio, by response.
        self._held: dict[str, list[str]] = {}
        self._voiced: set[str] = set()
        # Replies the caller talked over: audio already in flight must not reopen them.
        self._cut: set[str] = set()
        self._audio_response: str | None = None
        # Calls the model has made whose results have not been sent yet, and the
        # results already sent: the context is pushed again for every tool, and
        # each result must be sent exactly once.
        self._outstanding: dict[str, str] = {}
        self._delivered: set[str] = set()

    def can_generate_metrics(self) -> bool:
        return True

    # -- lifecycle --------------------------------------------------------

    async def start(self, frame: StartFrame):
        await super().start(frame)
        await self._connect()

    async def stop(self, frame: EndFrame):
        await super().stop(frame)
        await self._disconnect()

    async def cancel(self, frame: CancelFrame):
        await super().cancel(frame)
        await self._disconnect()

    async def _connect(self):
        if self._websocket:
            return
        try:
            self._websocket = await websocket_connect(
                uri=self._url,
                additional_headers={"Authorization": f"Bearer {self._api_key}"},
                open_timeout=READY_TIMEOUT_S,
                max_size=None,
            )
            self._receive_task = self.create_task(self._receive())
        except Exception as exc:
            await self.push_error(error_msg=f"Error connecting to Fish Realtime: {exc}", exception=exc)
            self._websocket = None

    async def _disconnect(self):
        self._closing = True
        try:
            if self._open_task:
                await self.cancel_task(self._open_task, timeout=1.0)
                self._open_task = None
            if self._websocket:
                await self._websocket.close()
                self._websocket = None
            if self._receive_task:
                await self.cancel_task(self._receive_task, timeout=1.0)
                self._receive_task = None
        except Exception as exc:
            await self.push_error(error_msg=f"Error disconnecting from Fish Realtime: {exc}", exception=exc)

    # -- sending ----------------------------------------------------------

    async def _send(self, event: dict[str, Any]):
        if not self._websocket:
            return
        event.setdefault("event_id", _event_id())
        await self._websocket.send(json.dumps(event))

    def encoded_tools(self) -> list[dict]:
        """Tools in the realtime protocol's flat function shape."""
        if not self._tools:
            return []
        standard = self._tools.standard_tools if isinstance(self._tools, ToolsSchema) else self._tools
        encoded = []
        for tool in standard:
            schema = tool.to_default_dict() if hasattr(tool, "to_default_dict") else dict(tool)
            function = schema.get("function", schema)
            encoded.append(
                {
                    "type": "function",
                    "name": function["name"],
                    "description": function.get("description", ""),
                    "parameters": function.get("parameters") or {"type": "object", "properties": {}},
                }
            )
        return encoded

    def session(self) -> dict[str, Any]:
        """The GA ``session.update`` payload with Fish's settings."""
        output_audio: dict[str, Any] = {"format": {"type": "audio/pcm", "rate": SAMPLE_RATE}}
        if self._voice and _FISH_VOICE_ID.fullmatch(self._voice):
            output_audio["voice"] = self._voice
        session: dict[str, Any] = {
            "type": "realtime",
            "instructions": self._instructions,
            "audio": {
                "input": {
                    "format": {"type": "audio/pcm", "rate": SAMPLE_RATE},
                    "turn_detection": dict(TURN_DETECTION),
                    "transcription": {},
                },
                "output": output_audio,
            },
            "fish": dict(FISH_SETTINGS),
        }
        tools = self.encoded_tools()
        if tools:
            session["tools"] = tools
        return session

    async def _send_session_update(self):
        self._updated.clear()
        await self._send({"type": "session.update", "session": self.session()})

    async def _send_audio(self, frame: InputAudioRawFrame):
        # Audio sent before the configuration carrying the tools is accepted
        # would be answered by a session with no tools, so it is dropped.
        if self._open_task is None or not self._open_task.done():
            return
        await self._send({"type": "input_audio_buffer.append", "audio": base64.b64encode(frame.audio).decode("ascii")})

    # -- pipeline ---------------------------------------------------------

    async def process_frame(self, frame: Frame, direction: FrameDirection):
        await super().process_frame(frame, direction)

        if isinstance(frame, LLMContextFrame):
            await self._handle_context(frame.context)
        elif isinstance(frame, InputAudioRawFrame):
            await self._send_audio(frame)
        elif isinstance(frame, InterruptionFrame):
            await self._handle_interruption()

        await self.push_frame(frame, direction)

    async def _handle_context(self, context):
        """The first context opens the call; every later one may carry tool results."""
        first = self._context is None
        self._context = context
        if first:
            tools = getattr(context, "tools", None)
            if tools:
                self._tools = tools
            self._delivered.update(self._results(context))
            self._open_task = self.create_task(self._open(context))
            return
        for tool_call_id, output in self._results(context).items():
            if tool_call_id in self._delivered:
                continue
            self._delivered.add(tool_call_id)
            self._outstanding.pop(tool_call_id, None)
            # The service resumes its turn once the result arrives; no response.create follows.
            await self._send(
                {
                    "type": "conversation.item.create",
                    "item": {"type": "function_call_output", "call_id": tool_call_id, "output": output},
                }
            )

    @staticmethod
    def _results(context) -> dict[str, str]:
        """Completed tool results in the context, by call id, as the strings the service takes."""
        results = {}
        for message in context.get_messages():
            if isinstance(message, LLMSpecificMessage) or message.get("role") != "tool":
                continue
            tool_call_id, content = message.get("tool_call_id"), message.get("content")
            if not tool_call_id or content == "IN_PROGRESS":
                continue
            results[tool_call_id] = content if isinstance(content, str) else json.dumps(content)
        return results

    @staticmethod
    def _opening(context) -> list[str]:
        """The opening instruction(s) the pipeline put in the context for the agent's first turn."""
        texts = []
        for message in context.get_messages():
            if isinstance(message, LLMSpecificMessage) or message.get("role") != "user":
                continue
            content = message.get("content")
            if isinstance(content, str) and content.strip():
                texts.append(content)
        return texts

    async def _open(self, context):
        try:
            await asyncio.wait_for(self._created.wait(), READY_TIMEOUT_S)
        except asyncio.TimeoutError:
            await self.push_error(error_msg=f"Fish Realtime did not send session.created in {READY_TIMEOUT_S:.0f}s")
            return
        await self._send_session_update()
        try:
            await asyncio.wait_for(self._updated.wait(), READY_TIMEOUT_S)
        except asyncio.TimeoutError:
            await self.push_error(error_msg=f"Fish Realtime did not accept session.update in {READY_TIMEOUT_S:.0f}s")
            return
        for text in self._opening(context):
            await self._send(
                {
                    "type": "conversation.item.create",
                    "item": {"type": "message", "role": "user", "content": [{"type": "input_text", "text": text}]},
                }
            )
        await self._send({"type": "response.create"})

    async def _handle_interruption(self):
        for response_id in (self._response_id, self._audio_response):
            if response_id:
                self._cut.add(response_id)
                self._held.pop(response_id, None)
        await self._end_reply()
        await self.stop_all_metrics()

    async def _start_reply(self):
        if self._responding:
            return
        self._responding = True
        await self.push_frame(LLMFullResponseStartFrame())

    async def _end_reply(self):
        if self._speaking:
            self._speaking = False
            await self.push_frame(TTSStoppedFrame())
        if self._responding:
            self._responding = False
            await self.push_frame(LLMFullResponseEndFrame())

    # -- receiving --------------------------------------------------------

    async def _receive(self):
        ws = self._websocket
        assert ws is not None
        try:
            async for message in ws:
                # The socket keeps delivering through its close handshake; words
                # nobody heard must not reach the record.
                if self._closing:
                    break
                try:
                    event = json.loads(message)
                except json.JSONDecodeError:
                    logger.warning(f"{self} received a non-JSON frame")
                    continue
                try:
                    await self._dispatch(event)
                except Exception as exc:  # noqa: BLE001 -- one bad event must not end the call
                    logger.error(f"{self} failed on {event.get('type')}: {exc}")
        except Exception as exc:  # noqa: BLE001
            if not self._closing:
                await self.push_error(error_msg=f"Fish Realtime socket error: {exc}", exception=exc)
                return
        if not self._closing:
            # Closed from the far end while the call was still up. Not retried:
            # a new session would not know the conversation so far.
            await self.push_error(
                error_msg=(
                    f"Fish Realtime closed the session "
                    f"(code {getattr(ws, 'close_code', None)}, {getattr(ws, 'close_reason', None)!r})"
                )
            )

    async def _dispatch(self, event: dict[str, Any]):
        kind = event.get("type", "")

        if kind == "session.created":
            self.server_session_id = (event.get("session") or {}).get("id")
            if self.runtime_record is not None and self.server_session_id:
                self.runtime_record["fish_session_id"] = self.server_session_id
            logger.info("Fish Realtime session created: {}", self.server_session_id)
            self._created.set()

        elif kind == "session.updated":
            self._updated.set()

        elif kind == "response.created":
            self._response_id = (event.get("response") or {}).get("id")
            await self._start_reply()

        elif kind in ("response.output_audio.delta", "response.audio.delta"):
            await self._handle_audio(event)

        elif kind in ("response.output_audio_transcript.delta", "response.audio_transcript.delta"):
            text, response_id = event.get("delta", ""), event.get("response_id", "")
            if not text or response_id in self._cut:
                return
            if response_id in self._voiced:
                await self._push_text(text)
            else:
                self._held.setdefault(response_id, []).append(text)

        elif kind == "response.output_item.added":
            item = event.get("item") or {}
            if item.get("type") == "function_call":
                self._outstanding[item.get("call_id", "")] = item.get("name", "")

        elif kind == "response.function_call_arguments.done":
            await self._handle_function_call(event)

        elif kind == "response.done":
            await self._handle_response_done(event.get("response") or {})

        elif kind == "conversation.item.input_audio_transcription.completed":
            transcript = event.get("transcript", "")
            if transcript.strip():
                # Upstream: the context's user half sits before this service.
                await self.push_frame(
                    TranscriptionFrame(transcript, "", time_now_iso8601(), result=event), FrameDirection.UPSTREAM
                )

        elif kind == "conversation.item.input_audio_transcription.failed":
            logger.warning(f"{self} could not transcribe a caller turn: {event.get('error')}")

        elif kind == "input_audio_buffer.speech_started":
            await self.broadcast_frame(ProposedUserStartedSpeakingFrame)

        elif kind == "input_audio_buffer.speech_stopped":
            await self.start_ttfb_metrics()
            await self.start_processing_metrics()
            await self.broadcast_frame(ProposedUserStoppedSpeakingFrame)

        elif kind == "error":
            await self.push_error(error_msg=f"Fish Realtime error: {event.get('error')}")

    async def _handle_audio(self, event: dict[str, Any]):
        audio = base64.b64decode(event.get("delta") or "")
        if not audio:
            return
        response_id = event.get("response_id", "")
        if response_id in self._cut:
            return
        self._audio_response = response_id
        await self._start_reply()
        if not self._speaking:
            self._speaking = True
            await self.push_frame(TTSStartedFrame())
        if response_id not in self._voiced:
            self._voiced.add(response_id)
            for text in self._held.pop(response_id, []):
                await self._push_text(text)
        await self.stop_ttfb_metrics()
        await self.push_frame(TTSAudioRawFrame(audio=audio, sample_rate=SAMPLE_RATE, num_channels=1))

    async def _handle_response_done(self, response: dict[str, Any]):
        # Words of a reply that never made a sound were never heard.
        self._held.pop(response.get("id", ""), None)
        self._response_id = None
        await self._end_reply()
        await self.stop_processing_metrics()
        usage = response.get("usage")
        if usage:
            await self.start_llm_usage_metrics(token_usage(usage))
        if response.get("status") == "failed":
            await self.push_error(error_msg=f"Fish Realtime response failed: {response.get('status_details')}")

    async def _push_text(self, text: str):
        frame = TTSTextFrame(text, aggregated_by=AggregationType.SENTENCE)
        frame.includes_inter_frame_spaces = True
        await self.push_frame(frame)

    async def _handle_function_call(self, event: dict[str, Any]):
        call_id = event.get("call_id", "")
        name = event.get("name") or self._outstanding.get(call_id, "")
        if not call_id or not name:
            logger.warning(f"{self} function call without a name or id: {event}")
            return
        self._outstanding[call_id] = name
        try:
            arguments = json.loads(event.get("arguments") or "{}")
        except json.JSONDecodeError:
            logger.warning(f"{self} could not parse arguments for {name}")
            arguments = {"_unparsed": event.get("arguments")}
        await self.run_function_calls(
            [FunctionCallFromLLM(context=self._context, tool_call_id=call_id, function_name=name, arguments=arguments)]
        )


def token_usage(usage: dict[str, Any]) -> LLMTokenUsage:
    input_details = usage.get("input_token_details") or {}
    output_details = usage.get("output_token_details") or {}
    cached_details = input_details.get("cached_tokens_details") or {}
    return LLMTokenUsage(
        prompt_tokens=usage.get("input_tokens") or 0,
        completion_tokens=usage.get("output_tokens") or 0,
        total_tokens=usage.get("total_tokens") or 0,
        cache_read_input_tokens=input_details.get("cached_tokens"),
        input_audio_tokens=input_details.get("audio_tokens"),
        output_audio_tokens=output_details.get("audio_tokens"),
        cache_read_input_audio_tokens=cached_details.get("audio_tokens"),
    )
