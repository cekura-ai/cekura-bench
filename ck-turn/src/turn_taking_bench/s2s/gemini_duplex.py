"""Google's Gemini Live Duplex 1 (``gemini-live-duplex-1``, Live Interactions API, v1beta) as a service-bench adapter.

The session is created over REST (``POST /v1beta/interactions``, ``store: false``) and
attached over a WebSocket with ``interaction.connect``. Input is 16 kHz PCM sent as
``input.audio.append``; the model is full duplex and needs that stream unbroken (the
harness already sends real-time frames and trailing silence). Output is one continuous
24 kHz stream for the whole session whose gaps carry faint noise (about -67 dBFS), so
there are no reply events: ``ReplySplitter`` marks a reply where the stream turns to
speech after a gap and both readouts time it on the playout clock, since a listener
hears the stream behind whatever is already queued. There is no interruption signal,
so nothing is cut from playout: what the model sent is what a caller would hear.
"""

from __future__ import annotations

import asyncio
import base64
import json
import urllib.error
import urllib.request
from typing import Any

import numpy as np

from turn_taking_bench.author import service_bridge
from turn_taking_bench.s2s.onsets import MERGE_GAP_S

service_bridge._ensure_path()

import websockets  # noqa: E402

from service import events as ev  # noqa: E402
from service.adapters.base import AdapterError, RealtimeAdapter, SessionConfig  # noqa: E402

HOST = "generativelanguage.googleapis.com"
CREATE_URL = f"https://{HOST}/v1beta/interactions"
WS_URL = f"wss://{HOST}/v1beta/interactions/live"
CREDENTIAL_ENV = "GEMINI_AUTHORIZATION"
DEFAULT_MODEL = "gemini-live-duplex-1"
SETUP_TIMEOUT_S = 30.0
COMPLETE_WAIT_S = 3.0
QUIET_DBFS = -50.0  # the bench's silence level (track2.QUIET_DBFS)
FRAME_S = 0.01
START_FRAMES = 3  # the service detector's onset evidence: 30 ms of speech


class ReplySplitter:
    """Reply boundaries in a continuous output stream, fed chunk by chunk as received.

    A reply starts at the first of START_FRAMES frames at or above QUIET_DBFS once the
    previous reply has ended, and ends where MERGE_GAP_S of quieter frames begins (the
    readout's own merge gap, so a reply is never split inside what it calls one segment).
    """

    def __init__(self, rate: int) -> None:
        self.frame = int(rate * FRAME_S)
        self.gap = round(MERGE_GAP_S / FRAME_S)
        self.speaking = False
        self._carry = np.zeros(0, dtype=np.int16)
        self._frames = 0
        self._loud_run = 0
        self._quiet_run = 0
        self._speech_end = 0

    def feed(self, pcm: bytes) -> list[tuple[str, int]]:
        """("start" | "end", sample index) marks this chunk completes."""
        x = np.concatenate([self._carry, np.frombuffer(pcm, dtype="<i2")])
        n = len(x) // self.frame
        self._carry = x[n * self.frame :]
        frames = x[: n * self.frame].reshape(n, self.frame).astype(np.float64)
        levels = 20 * np.log10(np.maximum(np.sqrt((frames**2).mean(axis=1)) / 32768, 1e-9))
        marks = []
        for level in levels:
            index, self._frames = self._frames, self._frames + 1
            if level >= QUIET_DBFS:
                self._loud_run, self._quiet_run = self._loud_run + 1, 0
                if self.speaking:
                    self._speech_end = (index + 1) * self.frame
                elif self._loud_run == START_FRAMES:
                    self.speaking, self._speech_end = True, (index + 1) * self.frame
                    marks.append(("start", (index + 1 - START_FRAMES) * self.frame))
            else:
                self._loud_run, self._quiet_run = 0, self._quiet_run + 1
                if self.speaking and self._quiet_run == self.gap:
                    self.speaking = False
                    marks.append(("end", self._speech_end))
        return marks


class GeminiDuplexAdapter(RealtimeAdapter):
    name = "gemini-duplex"
    input_rate = 16000
    output_rate = 24000
    supports_manual_commit = False
    supports_text_modality = False
    continuous_output = True  # replies are timed on the playout clock

    def __init__(self, *, model: str = DEFAULT_MODEL, **kwargs: Any) -> None:
        super().__init__(model=model, **kwargs)
        self._splitter = ReplySplitter(self.output_rate)
        self._ws: Any = None
        self._transcripts: dict[str, tuple[str, list[str]]] = {}
        self._completed = asyncio.Event()
        self.usage: dict[str, Any] | None = None

    @classmethod
    def unsupported_reason(cls, config: SessionConfig) -> str | None:
        if config.tools:
            return "tools are not wired for gemini-live-duplex-1 in this adapter"
        return super().unsupported_reason(config)

    async def connect(self) -> None:
        self.session_sent = {
            "model": self.model,
            "store": False,
            "system_instruction": self.config.instructions,
            "generation_config": {"audio_config": {"input_stream": f"audio/pcm;rate={self.input_rate}"}},
        }
        self.log.raw({"type": "interactions.create", "body": self.session_sent}, direction="out")
        created = await asyncio.to_thread(self._create)
        self.log.raw({"type": "interactions.created", **created})
        self.session_id = created.get("id")
        self.session_ack = {k: v for k, v in created.items() if k != "id"}
        try:
            self._ws = await websockets.connect(
                WS_URL, additional_headers={"x-goog-api-key": self._api_key}, open_timeout=SETUP_TIMEOUT_S, max_size=None
            )
        except Exception as exc:  # noqa: BLE001 -- the reason is what we want to publish
            raise AdapterError(f"{self.name} connect failed: {type(exc).__name__}: {exc}") from exc
        await self._send_json({"event_type": "interaction.connect", "id": self.session_id})
        try:
            first = _events(await asyncio.wait_for(self._ws.recv(), SETUP_TIMEOUT_S))
        except asyncio.TimeoutError as exc:
            raise AdapterError(f"{self.name} never confirmed the connection") from exc
        for event in first:
            self.log.raw(_without_audio(event))
        if not first or first[0].get("event_type") != "interaction.connected":
            raise AdapterError(f"{self.name} refused the connection: {first}")
        self.log.emit(ev.SESSION_OPEN, session_id=self.session_id, model=self.model)
        self.log.emit(ev.SESSION_CONFIGURED, turn_detection="provider (full duplex)")
        for event in first[1:]:
            self._handle(event)
        self._receiver = asyncio.create_task(self._receive_loop(), name=f"{self.name}-recv")

    def _create(self) -> dict[str, Any]:
        request = urllib.request.Request(
            CREATE_URL, data=json.dumps(self.session_sent).encode(),
            headers={"x-goog-api-key": self._api_key, "Content-Type": "application/json"},
        )
        try:
            with urllib.request.urlopen(request, timeout=SETUP_TIMEOUT_S) as response:
                created = json.load(response)
        except urllib.error.HTTPError as exc:
            raise AdapterError(f"{self.name} create failed: HTTP {exc.code}: {exc.read().decode(errors='replace')[:500]}") from exc
        except Exception as exc:  # noqa: BLE001
            raise AdapterError(f"{self.name} create failed: {type(exc).__name__}: {exc}") from exc
        if not created.get("id"):
            raise AdapterError(f"{self.name} create returned no id: {created}")
        return created

    async def close(self) -> None:
        if self._ws is not None and not self.closed.is_set():
            # A complete interaction stops the session meter; an abandoned one idles for 60 s first.
            try:
                await self._send_json({"event_type": "interaction.complete"})
                await asyncio.wait_for(self._completed.wait(), COMPLETE_WAIT_S)
            except Exception:  # noqa: BLE001 -- closing anyway
                pass
        if self._receiver:
            self._receiver.cancel()
        if self._ws is not None:
            await self._ws.close()
        self._flush_transcripts()
        self.closed.set()
        self.log.emit(ev.SESSION_CLOSED, by="harness")

    # ── sending ──────────────────────────────────────────────────────────────

    async def _send_json(self, payload: dict[str, Any]) -> None:
        if self._ws is None:
            raise AdapterError("not connected")
        self.log.raw(payload, direction="out")
        await self._ws.send(json.dumps(payload))

    async def _send_audio_chunk(self, pcm: bytes) -> None:
        if self._ws is None:
            raise AdapterError("not connected")
        await self._ws.send(json.dumps({"event_type": "input.audio.append", "data": base64.b64encode(pcm).decode()}))

    async def _commit(self) -> None:
        raise AdapterError(f"{self.name} has no manual commit")

    async def _send_tool_result(self, call_id: str, output: Any) -> None:
        raise AdapterError(f"{self.name}: tools are not wired")

    # ── receiving ────────────────────────────────────────────────────────────

    async def _receive_loop(self) -> None:
        assert self._ws is not None
        try:
            async for message in self._ws:
                for event in _events(message):
                    self.log.raw(_without_audio(event))
                    self._handle(event)
            self.log.emit(ev.SESSION_CLOSED, by="provider", code=self._ws.close_code, reason=self._ws.close_reason)
        except websockets.ConnectionClosed:
            self.log.emit(ev.SESSION_CLOSED, code=self._ws.close_code, reason=self._ws.close_reason)
        except Exception as exc:  # noqa: BLE001
            self.log.emit(ev.SESSION_ERROR, error=repr(exc))
        self.closed.set()

    def _handle(self, event: dict[str, Any]) -> None:
        kind = event.get("event_type", "")
        if kind == "output.audio.append" and event.get("data"):
            self._on_stream_audio(base64.b64decode(event["data"]))
        elif kind == "output.audio.stop":
            self._splitter.speaking = False
            self._on_agent_audio_done()
        elif kind == "output.transcript.start":
            self._transcripts[event.get("transcript_id", "")] = (event.get("source", "model"), [])
        elif kind == "output.transcript.delta" and event.get("transcription_type") != "interim":
            entry = self._transcripts.get(event.get("transcript_id", ""))
            if entry is not None and event.get("text"):
                entry[1].append(event["text"])
        elif kind == "output.transcript.stop":
            self._emit_transcript(event.get("transcript_id", ""))
        elif kind == "interaction.status_update" and event.get("usage"):
            self.usage = event["usage"]
        elif kind in ("interaction.completed", "interaction.cancelled"):
            self.usage = event.get("usage") or self.usage
            self._completed.set()
        elif kind == "error":
            self.log.emit(ev.SESSION_ERROR, error=json.dumps(event.get("error") or event)[:500])

    def _on_stream_audio(self, pcm: bytes) -> None:
        chunk = self.agent_timeline.record_pcm(pcm, self.log.clock.now())
        self.agent_pcm.extend(pcm)
        for mark, sample in self._splitter.feed(pcm):
            self._speaking = mark == "start"
            if self._speaking:
                self.log.emit(ev.AGENT_AUDIO_START, sample=sample, chunk_ms=round(1000 * chunk.n_samples / self.output_rate, 2))
            else:
                self.log.emit(ev.AGENT_AUDIO_END, sample=sample, reason="quiet")

    def _emit_transcript(self, transcript_id: str) -> None:
        source, parts = self._transcripts.pop(transcript_id, ("model", []))
        text = "".join(parts).strip()
        if not text:
            return
        if source == "user":
            self.caller_text.append(text)
            self.log.emit(ev.CALLER_TRANSCRIPT, text=text)
        else:
            self.agent_text.append(text)
            self.log.emit(ev.AGENT_TRANSCRIPT, text=text)

    def _flush_transcripts(self) -> None:
        for transcript_id in list(self._transcripts):
            self._emit_transcript(transcript_id)


def _events(message: str | bytes) -> list[dict[str, Any]]:
    """A server frame holds one event or a batch under ``events``."""
    payload = json.loads(message.decode("utf-8") if isinstance(message, (bytes, bytearray)) else message)
    if isinstance(payload, dict) and isinstance(payload.get("events"), list):
        return payload["events"]
    return [payload]


def _without_audio(event: dict[str, Any]) -> dict[str, Any]:
    """The event with its audio payload replaced by the byte count, for the raw log."""
    if event.get("event_type") == "output.audio.append" and "data" in event:
        return {**event, "data": len(base64.b64decode(event["data"]))}
    return event


def provider_entry():
    from service.registry import ProviderEntry

    return ProviderEntry(
        key="gemini-duplex",
        adapter=GeminiDuplexAdapter,
        default_model=DEFAULT_MODEL,
        credential_env=CREDENTIAL_ENV,
        discloses=(
            "full duplex: turn-taking is the model's own (no VAD or endpointing settings exist); the turn_detection label is not applied",
            "output is one continuous stream: a reply starts at 30 ms of audio at or above -50 dBFS after 0.5 s below it, and is timed on the playout clock",
            "no interruption signal exists, so playout is never cut: stop times include audio the model had already sent",
            "default voice (Fola)",
        ),
    )
