"""Qwen-Audio-Live (``qwen-audio-3.1-live``), spoken directly rather than through a framework service.

Pipecat ships no service for this provider, so the protocol is spoken here, in the
benchmark: a row nobody can read is a row nobody can check. Live is a different
protocol from the earlier Qwen realtime audio model (``qwen_realtime``): other
endpoint (``/api-ws/v1/live``), ``session.*`` event names, and a foreground voice
model that hands reasoning to a background model.

*Two models answer one call.* The foreground voice model (``qwen-audio-4.0-realtime-preview``,
full duplex) listens, speaks and decides when to delegate. In Responses mode, which this row
runs, Alibaba calls the background model (``qwen4-max``) itself. A session cannot be opened
without a delegation mode, so the background model is part of every score and is disclosed on
the record. The business tools are declared on both models. The voice model can call one directly
(``session.tools``; the call arrives as ``session.event`` and the result goes back with
``session.item.create``), which is how every other row's model works, and a task it delegates can
call one on the background model (``session.delegation.responses.tools``; the finished call arrives
in ``response.event`` and the result goes back with ``response.item.create``). Either way the
harness runs the tool against its fixtures, so nothing outside the harness answers a tool call.
Declared on the background model alone, the voice model often announced a lookup and never
delegated it; declared on the voice model alone, it delegated to a background model that had no tools.

*No turn or response boundary events.* Live announces neither the caller's speech boundaries
nor the start and end of a reply, and the foreground model handles barge-in itself. The caller's
turns are therefore tracked locally (``turns="local"``). A reply is taken to have started with its
first audio chunk and to have ended after ``REPLY_IDLE_SECONDS`` without one. The caller's
words arrive as transcript deltas and are passed on as one utterance once they stop.

*The sample rates are not symmetric.* 16 kHz in, 24 kHz out, as for the earlier model.

Protocol: https://www.alibabacloud.com/help/en/model-studio/qwen-audio-live-api-reference
"""

from __future__ import annotations

import array
import asyncio
import base64
import json
import time
import uuid
from typing import Any

from loguru import logger
from websockets.asyncio.client import connect as websocket_connect

from pipecat.adapters.schemas.tools_schema import ToolsSchema
from pipecat.metrics.metrics import LLMTokenUsage, LLMUsageMetricsData
from pipecat.frames.frames import (
    CancelFrame,
    EndFrame,
    Frame,
    InputAudioRawFrame,
    InterruptionFrame,
    LLMContextFrame,
    LLMFullResponseEndFrame,
    LLMFullResponseStartFrame,
    LLMTextFrame,
    MetricsFrame,
    StartFrame,
    TranscriptionFrame,
    TTSAudioRawFrame,
    TTSStartedFrame,
    TTSStoppedFrame,
)
from pipecat.processors.aggregators.llm_context import LLMSpecificMessage
from pipecat.processors.frame_processor import FrameDirection
from pipecat.services.llm_service import FunctionCallFromLLM, LLMService
from pipecat.utils.time import time_now_iso8601

INPUT_SAMPLE_RATE = 16000
OUTPUT_SAMPLE_RATE = 24000

#: The Singapore workspace host is the only one documented for Live.
ENDPOINT = "wss://{workspace}.ap-southeast-1.maas.aliyuncs.com/api-ws/v1/live?model={service}"

#: Qwen-Audio-4-Live is its own endpoint: it takes no ``session.model`` and rejects the preview's id.
AUDIO_4_LIVE = "qwen-audio-4-live"


def service_model(model: str) -> str:
    """The endpoint that serves a row's model."""
    return AUDIO_4_LIVE if model == AUDIO_4_LIVE else "qwen-audio-3.1-live"


FOREGROUND_MODEL = "qwen-audio-4.0-realtime-preview"
BACKGROUND_MODEL = "qwen4-max"
#: Alibaba supplies no backend prompt; this one only says what the backend is for.
BACKGROUND_INSTRUCTIONS = "Handle the task you are delegated from the conversation and return the result briefly."

#: A reply is over this long after its last audio chunk; the caller's transcript is complete
#: this long after its last delta.
REPLY_IDLE_SECONDS = 0.6
# Live streams audio all the time, near-silent between replies (RMS 0 to 2, speech is in the thousands).
# A chunk quieter than this is silence: it is played only inside a reply, never what starts or extends one.
SILENCE_RMS = 40
GREETING_RETRY_SECONDS = 4.0
# With tools declared on the voice model, Qwen-Audio-4-Live left the bare opening instruction unanswered on
# most calls; told first that the call has connected, it answers. The instruction itself is unchanged.
CONNECTED_NOTE = "[The phone call has just connected.] "
CALLER_IDLE_SECONDS = 1.0


class _Usage:
    def __init__(self, seconds: float):
        self.seconds = seconds


def _event_id() -> str:
    return f"event_{uuid.uuid4().hex[:24]}"


class QwenLiveLLMService(LLMService):
    """One Qwen-Audio-Live session, for the length of one call."""

    def __init__(
        self,
        *,
        api_key: str,
        workspace_id: str,
        model: str = FOREGROUND_MODEL,
        background_model: str = BACKGROUND_MODEL,
        tool_placement: str = "both",
        voice: str = "zhixia",
        instructions: str = "",
        tools: ToolsSchema | list | None = None,
        **kwargs,
    ):
        super().__init__(**kwargs)
        self._api_key = api_key
        self._model = model
        self._background_model = background_model
        if tool_placement not in ('foreground', 'background', 'both'):
            raise ValueError(tool_placement)
        self._tool_placement = tool_placement
        self._backend_calls: set[str] = set()
        self._voice = voice
        self._instructions = instructions
        self._tools = tools
        self._url = ENDPOINT.format(workspace=workspace_id, service=service_model(model))
        self._websocket = None
        self._closing = False
        self._receive_task = None
        self._idle_task = None
        self._context = None
        self._session_ready = False
        self._heard_reply = False
        self._greeting_task = None
        self._speaking = False
        self._last_audio = 0.0
        self._caller_text = ""
        self._last_caller = 0.0
        self._calls_seen: set[str] = set()
        self._delivered: set[str] = set()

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
        self._closing = False
        try:
            self._websocket = await websocket_connect(
                uri=self._url,
                additional_headers={"Authorization": f"Bearer {self._api_key}"},
                max_size=None,
            )
            self._receive_task = self.create_task(self._receive())
            self._idle_task = self.create_task(self._watch_idle())
            # The session is configured once, from the first context frame, which carries the
            # tools: Live rejects a second session.update.
        except Exception as exc:
            await self.push_error(error_msg=f"Error connecting: {exc}", exception=exc)
            self._websocket = None

    async def _disconnect(self):
        self._closing = True
        try:
            if self._websocket:
                await self._websocket.close()
                self._websocket = None
            for task in (self._receive_task, self._idle_task, self._greeting_task):
                if task:
                    await self.cancel_task(task, timeout=1.0)
            self._receive_task = self._idle_task = self._greeting_task = None
            self._session_ready = False
        except Exception as exc:
            await self.push_error(error_msg=f"Error disconnecting: {exc}", exception=exc)

    # -- sending ----------------------------------------------------------

    async def _send(self, event: dict[str, Any]):
        if not self._websocket:
            return
        event.setdefault("event_id", _event_id())
        await self._websocket.send(json.dumps(event))

    def _encoded_tools(self) -> list[dict] | None:
        """Live takes the flat tool shape: ``name`` and ``parameters`` on the tool itself."""
        if not self._tools:
            return None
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
                    "parameters": function.get("parameters", {}),
                }
            )
        return encoded

    async def _send_session_update(self):
        session: dict[str, Any] = {
            "modalities": ["text", "audio"],
            "voice": self._voice,
            "turn_detection": {"type": "duplex"},
            "delegation": {
                "type": "responses",
                "responses": {"model": self._background_model, "instructions": BACKGROUND_INSTRUCTIONS},
            },
        }
        if self._model != AUDIO_4_LIVE:
            session["model"] = self._model
        if self._instructions:
            session["instructions"] = self._instructions
        tools = self._encoded_tools()
        if tools and self._tool_placement in ("foreground", "both"):
            session["tools"] = tools
        if tools and self._tool_placement in ("background", "both"):
            session["delegation"]["responses"]["tools"] = tools
        await self._send({"type": "session.update", "session": session})

    async def _send_audio(self, frame: InputAudioRawFrame):
        # Audio sent before the session is configured would be answered under default settings.
        if not self._session_ready:
            return
        await self._send({"type": "session.input_audio.append", "audio": base64.b64encode(frame.audio).decode()})

    # -- pipeline ---------------------------------------------------------

    async def process_frame(self, frame: Frame, direction: FrameDirection):
        await super().process_frame(frame, direction)

        if isinstance(frame, LLMContextFrame):
            await self._handle_context(frame.context)
        elif isinstance(frame, InputAudioRawFrame):
            await self._send_audio(frame)
        elif isinstance(frame, InterruptionFrame):
            await self._end_reply()

        await self.push_frame(frame, direction)

    async def _handle_context(self, context):
        """The first context frame carries the tools and the greeting instruction; later ones
        may carry tool results, each sent once.

        Live starts the reply to a tool result itself, so no response is requested here
        (``response.create`` in Live starts a *backend* task).
        """
        first = self._context is None
        self._context = context
        if first:
            tools = getattr(context, "tools", None)
            if tools:
                self._tools = tools
            await self._send_session_update()
            self._delivered.update(self._results(context))
            await self._send_greeting_request(context)
            return
        for tool_call_id, output in self._results(context).items():
            if tool_call_id in self._delivered:
                continue
            self._delivered.add(tool_call_id)
            item = {"type": "function_call_output", "call_id": tool_call_id, "output": output}
            if tool_call_id in self._backend_calls:
                await self._send({"type": "response.item.create", "item": item})
            else:
                await self._send({"type": "session.item.create", "item": item})

    async def _send_greeting_request(self, context):
        """The harness opens every call with the same instruction to greet; Live has no
        ``response.create`` for the foreground model, so the instruction goes in as user text.

        It waits for ``session.updated`` first: an item sent while the session is still being
        configured was, on some calls, never answered until the caller spoke (a greeting 24 s late)."""
        waited = 0.0
        while not self._session_ready and waited < 10:
            await asyncio.sleep(0.05)
            waited += 0.05
        for message in context.get_messages():
            if isinstance(message, LLMSpecificMessage) or message.get("role") != "user":
                continue
            content = message.get("content")
            if isinstance(content, list):
                content = " ".join(part.get("text", "") for part in content if isinstance(part, dict))
            if content:
                if self._model == AUDIO_4_LIVE:
                    content = CONNECTED_NOTE + content
                greeting = {
                    "type": "session.item.create",
                    "item": {"type": "message", "role": "user", "content": [{"type": "input_text", "text": content}]},
                }
                await self._send(greeting)
                self._greeting_task = asyncio.create_task(self._retry_greeting(greeting))

    async def _retry_greeting(self, greeting: dict):
        """Live may take the opening instruction in and stay silent (on some calls it greeted
        only after the caller spoke). If nothing has been heard after GREETING_RETRY_SECONDS,
        the instruction is sent once more; never a second time, and never once a reply has begun."""
        await asyncio.sleep(GREETING_RETRY_SECONDS)
        if not self._heard_reply and not self._caller_text:
            logger.warning(f"{self} no opening reply after {GREETING_RETRY_SECONDS:.0f} s: sending the greeting instruction again")
            await self._send(greeting)

    @staticmethod
    def _results(context) -> dict[str, str]:
        results = {}
        for message in context.get_messages():
            if isinstance(message, LLMSpecificMessage) or message.get("role") != "tool":
                continue
            tool_call_id, content = message.get("tool_call_id"), message.get("content")
            if not tool_call_id or content == "IN_PROGRESS":
                continue
            results[tool_call_id] = content if isinstance(content, str) else json.dumps(content)
        return results

    # -- reply and caller boundaries -------------------------------------

    async def _begin_reply(self):
        await self._flush_caller()
        if not self._speaking:
            self._speaking = True
            await self.push_frame(LLMFullResponseStartFrame())
            await self.push_frame(TTSStartedFrame())

    async def _end_reply(self):
        if self._speaking:
            self._speaking = False
            await self.push_frame(TTSStoppedFrame())
            await self.push_frame(LLMFullResponseEndFrame())
            await self.stop_all_metrics()

    async def _flush_caller(self):
        text, self._caller_text = self._caller_text.strip(), ""
        if text:
            await self.push_frame(
                TranscriptionFrame(text, "", time_now_iso8601(), result={"transcript": text}),
                FrameDirection.UPSTREAM,
            )

    async def _watch_idle(self):
        while True:
            await asyncio.sleep(0.1)
            now = time.monotonic()
            if self._speaking and now - self._last_audio > REPLY_IDLE_SECONDS:
                await self._end_reply()
            if self._caller_text and now - self._last_caller > CALLER_IDLE_SECONDS:
                await self._flush_caller()

    # -- receiving --------------------------------------------------------

    async def _receive(self):
        ws = self._websocket
        assert ws is not None
        async for message in ws:
            try:
                event = json.loads(message)
            except json.JSONDecodeError:
                logger.warning(f"{self} received a non-JSON frame")
                continue
            try:
                await self._dispatch(event)
            except Exception as exc:  # noqa: BLE001 -- one bad event must not end the call
                logger.error(f"{self} failed on {event.get('type')}: {exc}")
        if not self._closing:
            logger.warning(
                "{} Qwen closed the session (code {}, {!r})",
                self, getattr(ws, "close_code", None), getattr(ws, "close_reason", None),
            )

    async def _dispatch(self, event: dict[str, Any]):
        kind = event.get("type", "")

        if kind == "session.updated":
            self._session_ready = True

        elif kind == "session.output_audio.delta":
            chunk = base64.b64decode(event["delta"])
            samples = array.array("h", chunk[: len(chunk) // 2 * 2])
            loud = bool(samples) and (sum(x * x for x in samples) / len(samples)) ** 0.5 >= SILENCE_RMS
            if loud:
                self._heard_reply = True
                await self._begin_reply()
                await self.stop_ttfb_metrics()
                self._last_audio = time.monotonic()
            if loud or self._speaking:
                await self.push_frame(TTSAudioRawFrame(audio=chunk, sample_rate=OUTPUT_SAMPLE_RATE, num_channels=1))

        elif kind == "session.output_transcript.delta":
            await self._begin_reply()
            self._last_audio = time.monotonic()
            await self.push_frame(LLMTextFrame(event.get("delta", "")))

        elif kind == "session.input_transcript.delta":
            self._caller_text += event.get("delta", "")
            self._last_caller = time.monotonic()

        elif kind == "session.event":
            await self._handle_frontend_event(event.get("event") or {})

        elif kind == "session.usage.updated":
            # Live bills the session by the second; the harness's meter reads it from here.
            await self._report_usage(_Usage(seconds=float((event.get("usage") or {}).get("seconds", 0))))
            # The voice model is billed by the second and reports no tokens: a report with none, so the
            # record shows the model was reached (the seconds themselves are on the record as live_audio_seconds).
            await self.push_frame(
                MetricsFrame(
                    data=[
                        LLMUsageMetricsData(
                            processor=self.name,
                            model=FOREGROUND_MODEL,
                            value=LLMTokenUsage(prompt_tokens=0, completion_tokens=0, total_tokens=0),
                        )
                    ]
                )
            )

        elif kind == "response.event":
            await self._handle_backend_event(event.get("event") or {})

        elif kind == "session.delegation.created":
            logger.warning(f"{self} delegated: {event.get('summary')!r}")

        elif kind == "session.closed":
            logger.warning(f"{self} session closed: {event.get('reason')}")

        elif kind == "error":
            await self.push_error(error_msg=f"Qwen Live error: {event.get('error')}")

        elif kind not in ("session.created", "session.usage.updated", "session.thinking.appended",
                          "session.commentary.appended", "session.instructions.appended"):
            logger.warning(f"{self} event {kind}: {json.dumps(event)[:300]}")

    async def _report_usage(self, usage) -> None:
        """Where the session's billed seconds arrive; the harness wraps this to put them on the record."""

    async def _handle_backend_event(self, inner: dict[str, Any]):
        """A background model's finished function call: the harness answers it from its fixtures."""
        kind = inner.get("type", "")
        if kind in ("response.created", "response.completed", "response.failed", "response.incomplete", "error"):
            detail = (inner.get("response") or {}).get("error") or inner.get("error") or ""
            logger.warning(f"{self} backend {kind} {detail}")
        if inner.get("type") == "response.completed":
            used = (inner.get("response") or {}).get("usage") or {}
            if used:
                # The token counts are the background model's; the voice model reports none.
                prompt, completion = int(used.get("input_tokens", 0)), int(used.get("output_tokens", 0))
                await self.push_frame(
                    MetricsFrame(
                        data=[
                            LLMUsageMetricsData(
                                processor=self.name,
                                model=self._background_model,
                                value=LLMTokenUsage(
                                    prompt_tokens=prompt, completion_tokens=completion, total_tokens=prompt + completion
                                ),
                            )
                        ]
                    )
                )
            return
        item = inner.get("item") or {}
        if inner.get("type") != "response.output_item.done" or item.get("type") != "function_call":
            return
        if item.get("call_id"):
            self._backend_calls.add(item["call_id"])
        await self._handle_frontend_event(inner)

    async def _handle_frontend_event(self, inner: dict[str, Any]):
        item = inner.get("item") or {}
        if item.get("type") != "function_call":
            return
        call_id, name = item.get("call_id", ""), item.get("name", "")
        # The same call can be reported again as it completes; each call_id runs once.
        if not call_id or call_id in self._calls_seen or not name:
            return
        try:
            arguments = json.loads(item.get("arguments") or "{}")
        except json.JSONDecodeError:
            logger.error(f"{self} could not parse arguments for {name}")
            return
        self._calls_seen.add(call_id)
        logger.warning(f"{self} tool call {name} {item.get('arguments')}")
        await self._flush_caller()
        await self.run_function_calls(
            [FunctionCallFromLLM(context=self._context, tool_call_id=call_id, function_name=name, arguments=arguments)]
        )
