"""EQ call relay: our server sits between the caller's browser and the agent, and records both sides.

    ~/cekura-bench/.venv/bin/python relay.py [--port 8000] [--upstream 8002]

(The cekura-bench venv has aiohttp, numpy and daily-python. Never source that repo's .env.)

The relay is what the load balancer reaches. It forwards every ordinary request to serve.py
(on --upstream), so the sign-in, call pages and API work as before, and adds one route:

    /relay/ws?t=<token>   websocket from the call page

For a relay call, serve.py's /api/start fetches the agent connection (an ElevenLabs signed
websocket URL, or a Pipecat Cloud Daily room) and leaves it in service-data/relay-jobs/<token>.json
(single use, 2-minute life); the page only gets the token. The relay then connects to the agent
in the caller's place:
  - ElevenLabs agents over their agent websocket (the way Cekura's own caller bot dials them);
  - Pipecat Cloud agents by joining their Daily room as the caller (daily-python).

Audio between page and relay is raw 16-bit mono PCM at 48 kHz in 20 ms frames (960 samples):
the caller's mic up, the agent's voice down. The relay paces the agent's audio in real time, so
what it records is what the caller heard, when they heard it.

Recording: service-data/recordings/<batch>/<call code>/<attempt>-<conversation>.wav, stereo
48 kHz 16-bit, caller on the left channel, agent on the right, plus a .json with the tags.
"""
import argparse
import asyncio
import base64
import json
import logging
import os
import secrets
import sys
import time
import wave
from collections import deque
from pathlib import Path

import aiohttp
import numpy as np
from aiohttp import web

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "service-data"
JOBS = DATA / "relay-jobs"
RECS = DATA / "recordings"
RATE = 48000
FRAME = 960                 # 20 ms at 48 kHz
# Mock tools: the ElevenLabs agents' webhook tools call /mock/<secret>/<definition>/<tool>. Answers
# come from the same files and the same MockToolServer the Pipecat harness uses, so every model
# gets byte-identical tool results. Definitions are exported by export_harness_defs.py.
# On the hosted box these come from the environment (see full-set/relay-us-migration.md).
DEFINITIONS = Path(os.environ.get("EQ_DEFINITIONS") or ROOT / "out" / "definitions")
HARNESS_REPO = Path(os.environ.get("EQ_HARNESS_REPO") or "/home/ubuntu/cekura-bench-eq")  # provides mock_tools.server
MOCK_LOG = DATA / "mock-calls.jsonl"
MOCK_TOKEN_FILE = DATA / "mock-token"
JOB_TTL = 120               # seconds a job waits for its websocket
MAX_CALL = 15 * 60          # seconds
MAX_SESSIONS = 30
HOP = {"connection", "keep-alive", "proxy-authenticate", "proxy-authorization", "te", "trailers",
       "transfer-encoding", "upgrade", "content-length", "content-encoding", "host"}

log = logging.getLogger("relay")
SESSIONS: set = set()


# ---- resampling --------------------------------------------------------------------------------

def _lowpass(cutoff: float, taps: int = 63) -> np.ndarray:
    """Windowed-sinc low-pass; cutoff as a fraction of the sample rate (0..0.5)."""
    n = np.arange(taps) - (taps - 1) / 2
    h = 2 * cutoff * np.sinc(2 * cutoff * n) * np.hamming(taps)
    return (h / h.sum()).astype(np.float32)


class Resampler:
    """Streaming integer-ratio resampler (e.g. 48k->16k, 16k->48k, 24k->48k); falls back to linear
    interpolation for other ratios (e.g. 44.1k). Keeps filter state across frames, so no clicks."""

    def __init__(self, src: int, dst: int):
        self.src, self.dst = src, dst
        self.up = dst // src if dst % src == 0 else 0
        self.down = src // dst if src % dst == 0 else 0
        rate = max(src, dst)
        self.h = _lowpass(0.45 * min(src, dst) / rate)
        self.tail = np.zeros(len(self.h) - 1, np.float32)
        self.phase = 0

    def __call__(self, pcm: bytes) -> bytes:
        x = np.frombuffer(pcm, np.int16).astype(np.float32)
        if self.src == self.dst or not len(x):
            return pcm
        if self.up:
            z = np.zeros(len(x) * self.up, np.float32)
            z[::self.up] = x * self.up
            x = z
        elif not self.down:  # odd ratio: linear interpolation per frame
            n = int(round(len(x) * self.dst / self.src))
            y = np.interp(np.linspace(0, len(x) - 1, n), np.arange(len(x)), x)
            return np.clip(y, -32768, 32767).astype(np.int16).tobytes()
        buf = np.concatenate([self.tail, x])
        y = np.convolve(buf, self.h, mode="valid")
        self.tail = buf[-(len(self.h) - 1):]
        if self.down:
            y = y[self.phase::self.down]
            self.phase = (self.phase - len(buf) + len(self.h) - 1) % self.down
        return np.clip(y, -32768, 32767).astype(np.int16).tobytes()


# ---- one call ----------------------------------------------------------------------------------

class Call:
    def __init__(self, ws: web.WebSocketResponse, job: dict):
        self.ws, self.job = ws, job
        self.loop = asyncio.get_running_loop()
        self.agent_buf = bytearray()       # 48 kHz, waiting to be played
        self.caller_buf = bytearray()      # 48 kHz, waiting to be recorded
        self.rec_caller: list[bytes] = []
        self.rec_agent: list[bytes] = []
        self.to_agent: asyncio.Queue = asyncio.Queue(maxsize=200)   # caller frames, 48 kHz
        self.conv_id = job.get("session_id") or ""
        self.ended = asyncio.Event()
        self.end_reason = "user"
        self.end_message = ""
        self.mode = "listening"
        self.silent_ticks = 0
        self.started = time.time()

    async def send_json(self, msg: dict) -> None:
        if not self.ws.closed:
            try:
                await self.ws.send_str(json.dumps(msg))
            except (ConnectionResetError, RuntimeError):
                pass

    def finish(self, reason: str, message: str = "") -> None:
        if not self.ended.is_set():
            self.end_reason, self.end_message = reason, message
            self.ended.set()

    def agent_audio(self, pcm48: bytes) -> None:
        self.agent_buf.extend(pcm48)
        if len(self.agent_buf) > RATE * 2 * 120:        # never hold more than 2 minutes
            del self.agent_buf[: len(self.agent_buf) - RATE * 2 * 120]

    def flush_agent(self) -> None:
        self.agent_buf.clear()
        asyncio.ensure_future(self.send_json({"type": "flush"}))

    async def ticker(self) -> None:
        """Every 20 ms: play one agent frame to the page and record one frame of each side."""
        nbytes, t0, k = FRAME * 2, time.monotonic(), 0
        silence = bytes(nbytes)
        while not self.ended.is_set():
            k += 1
            await asyncio.sleep(max(0.0, t0 + k * 0.02 - time.monotonic()))
            if self.agent_buf:
                out = bytes(self.agent_buf[:nbytes]).ljust(nbytes, b"\0")
                del self.agent_buf[:nbytes]
            else:
                out = silence
            # Daily delivers a continuous stream (silence included), so "speaking" is judged by level.
            level = float(np.sqrt(np.mean(np.frombuffer(out, np.int16).astype(np.float32) ** 2)))
            if out != silence and not self.ws.closed:
                try:
                    await self.ws.send_bytes(out)
                except (ConnectionResetError, RuntimeError):
                    pass
            if level > 200:
                self.silent_ticks = 0
                if self.mode != "speaking":
                    self.mode = "speaking"
                    await self.send_json({"type": "mode", "mode": "speaking"})
            else:
                self.silent_ticks += 1
                if self.mode != "listening" and self.silent_ticks > 15:
                    self.mode = "listening"
                    await self.send_json({"type": "mode", "mode": "listening"})
            self.rec_agent.append(out)
            # The caller's side is recorded on the same clock. A short jitter buffer absorbs
            # network bursts; if it grows past 300 ms (clock drift), the oldest audio is dropped.
            if len(self.caller_buf) > nbytes * 15:
                del self.caller_buf[: len(self.caller_buf) - nbytes * 5]
            if len(self.caller_buf) >= nbytes:
                self.rec_caller.append(bytes(self.caller_buf[:nbytes]))
                del self.caller_buf[:nbytes]
            else:
                self.rec_caller.append(silence)
            if time.time() - self.started > MAX_CALL:
                self.finish("error", "call too long")

    def save(self) -> Path | None:
        if not self.rec_agent:
            return None
        n = min(len(self.rec_caller), len(self.rec_agent))
        caller = np.frombuffer(b"".join(self.rec_caller[:n]), np.int16)
        agent = np.frombuffer(b"".join(self.rec_agent[:n]), np.int16)
        j = self.job
        folder = RECS / j.get("batch", "unknown") / j.get("code", "unknown")
        folder.mkdir(parents=True, exist_ok=True)
        stem = f"{j.get('attempt', 0)}-{self.conv_id or secrets.token_hex(4)}"
        path = folder / f"{stem}.wav"
        with wave.open(str(path), "wb") as w:
            w.setnchannels(2)
            w.setsampwidth(2)
            w.setframerate(RATE)
            w.writeframes(np.stack([caller, agent], axis=1).tobytes())
        # Root-level fields, so recordings can be filtered without opening anything else.
        meta = {k: j.get(k) for k in ("batch", "caller", "participant", "key_id", "code", "option", "attempt",
                                      "scenario", "scenario_ref", "variant", "domain", "tests", "model", "kind", "agent")}
        meta.update({"conversation_id": self.conv_id,
                     "started_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(self.started)),
                     "seconds": round(n * 0.02, 2), "end_reason": self.end_reason, "file": path.name,
                     "sample_rate": RATE, "channels": {"left": "caller", "right": "agent"}})
        (folder / f"{stem}.json").write_text(json.dumps(meta, indent=1))
        return path


# ---- agent side: ElevenLabs --------------------------------------------------------------------

async def run_elevenlabs(call: Call, http: aiohttp.ClientSession) -> None:
    job = call.job
    async with http.ws_connect(job["url"], max_msg_size=0, heartbeat=None) as ews:
        await ews.send_json({"type": "conversation_initiation_client_data",
                             "dynamic_variables": job.get("dynamic_variables") or {}})
        up = down = None

        async def pump_up():
            while True:
                frame = await call.to_agent.get()
                pcm = up(frame) if up else frame
                await ews.send_json({"user_audio_chunk": base64.b64encode(pcm).decode()})

        pump = None
        try:
            async for msg in ews:
                if msg.type != aiohttp.WSMsgType.TEXT:
                    if msg.type in (aiohttp.WSMsgType.CLOSE, aiohttp.WSMsgType.CLOSED, aiohttp.WSMsgType.ERROR):
                        break
                    continue
                m = json.loads(msg.data)
                t = m.get("type")
                if t == "conversation_initiation_metadata":
                    meta = m.get("conversation_initiation_metadata_event", {})
                    call.conv_id = meta.get("conversation_id", "")
                    in_rate = int(str(meta.get("user_input_audio_format", "pcm_16000")).split("_")[-1])
                    out_rate = int(str(meta.get("agent_output_audio_format", "pcm_16000")).split("_")[-1])
                    up, down = Resampler(RATE, in_rate), Resampler(out_rate, RATE)
                    pump = asyncio.ensure_future(pump_up())
                    await call.send_json({"type": "connected", "id": call.conv_id})
                elif t == "audio" and down:
                    call.agent_audio(down(base64.b64decode(m["audio_event"]["audio_base_64"])))
                elif t == "interruption":
                    call.flush_agent()
                elif t == "ping":
                    ev = m.get("ping_event", {})
                    await ews.send_json({"type": "pong", "event_id": ev.get("event_id")})
                if call.ended.is_set():
                    break
        finally:
            if pump:
                pump.cancel()
    # The websocket closed: either we hung up, or the agent ended the call.
    if not call.ended.is_set():
        # Let the agent's last words play out before telling the page.
        while call.agent_buf and not call.ended.is_set():
            await asyncio.sleep(0.1)
        call.finish("agent")


# ---- agent side: Pipecat Cloud (Daily room) ----------------------------------------------------

_daily_ready = False


async def run_daily(call: Call) -> None:
    global _daily_ready
    from daily import CallClient, CustomAudioSource, CustomAudioTrack, Daily, EventHandler

    if not _daily_ready:
        Daily.init()
        _daily_ready = True
    loop, job = call.loop, call.job
    source = CustomAudioSource(RATE, 1)
    track = CustomAudioTrack(source)
    joined: asyncio.Future = loop.create_future()
    rendering: set = set()

    def on_audio(participant_id, audio_data, audio_source):
        pcm = audio_data.audio_frames
        if audio_data.sample_rate != RATE:
            return  # asked for 48 kHz below; ignore anything else
        loop.call_soon_threadsafe(call.agent_audio, bytes(pcm))

    class Handler(EventHandler):
        def on_participant_joined(self, participant):
            loop.call_soon_threadsafe(render, participant)

        def on_participant_left(self, participant, reason):
            if participant.get("id") in rendering:
                loop.call_soon_threadsafe(call.finish, "agent")

        def on_error(self, message):
            loop.call_soon_threadsafe(call.finish, "error", str(message))

    client = CallClient(event_handler=Handler())

    def render(p: dict) -> None:
        pid = p.get("id")
        if not pid or p.get("info", {}).get("isLocal") or pid in rendering:
            return
        rendering.add(pid)
        client.update_subscriptions(participant_settings={pid: {"media": {"microphone": "subscribed"}}})
        client.set_audio_renderer(pid, on_audio, audio_source="microphone", sample_rate=RATE, callback_interval_ms=20)

    def on_join(data, error):
        loop.call_soon_threadsafe(lambda: joined.done() or joined.set_result((data, error)))

    client.update_subscription_profiles({"base": {"camera": "unsubscribed", "screenVideo": "unsubscribed"}})
    client.set_user_name("caller")
    client.join(job["room"], job["token"], completion=on_join, client_settings={
        "inputs": {"camera": {"isEnabled": False},
                   "microphone": {"isEnabled": True, "settings": {"customTrack": {"id": track.id}}}},
        "publishing": {"camera": {"isPublishing": False},
                       "microphone": {"isPublishing": True, "sendSettings": {"channelConfig": "mono"}}}})
    try:
        data, error = await asyncio.wait_for(joined, 20)
        if error:
            call.finish("error", f"couldn't join: {error}")
            return
        for pid, p in (client.participants() or {}).items():
            if pid != "local":
                render(p)
        await call.send_json({"type": "connected", "id": call.conv_id})

        async def pump_up():
            while True:
                frame = await call.to_agent.get()
                source.write_frames(frame, completion=lambda n: None)

        pump = asyncio.ensure_future(pump_up())
        await call.ended.wait()
        pump.cancel()
    finally:
        left: asyncio.Future = loop.create_future()
        client.leave(completion=lambda *a: loop.call_soon_threadsafe(lambda: left.done() or left.set_result(None)))
        try:
            await asyncio.wait_for(left, 5)
        except asyncio.TimeoutError:
            pass
        client.release()


# ---- web ---------------------------------------------------------------------------------------

def take_job(token: str) -> dict | None:
    if not token or not all(c.isalnum() or c in "-_" for c in token) or len(token) > 64:
        return None
    path = JOBS / f"{token}.json"
    try:
        job = json.loads(path.read_text())
    except (OSError, ValueError):
        return None
    path.unlink(missing_ok=True)               # single use
    if time.time() - job.get("created", 0) > JOB_TTL:
        return None
    return job


async def relay_ws(request: web.Request) -> web.StreamResponse:
    origin = request.headers.get("Origin", "")
    if origin and origin.split("://", 1)[-1] != request.headers.get("Host", ""):
        return web.Response(status=403, text="bad origin")
    if len(SESSIONS) >= MAX_SESSIONS:
        return web.Response(status=503, text="busy")
    job = take_job(request.query.get("t", ""))
    if not job:
        return web.Response(status=404, text="no such call")
    ws = web.WebSocketResponse(max_msg_size=1 << 20, heartbeat=20)
    await ws.prepare(request)
    call = Call(ws, job)
    SESSIONS.add(call)
    log.info("call %s %s attempt %s (%s)", job.get("code"), job.get("kind"), job.get("attempt"), job.get("caller"))
    http = request.app["http"]
    agent = asyncio.ensure_future(run_elevenlabs(call, http) if job.get("kind") == "elevenlabs" else run_daily(call))
    agent.add_done_callback(lambda f: f.cancelled() or not f.exception() or call.finish("error", repr(f.exception())[:200]))
    tick = asyncio.ensure_future(call.ticker())
    try:
        async def from_page():
            async for msg in ws:
                if msg.type == aiohttp.WSMsgType.BINARY:
                    frame = msg.data
                    if len(frame) % 2:
                        continue
                    call.caller_buf.extend(frame)
                    try:
                        call.to_agent.put_nowait(frame)
                    except asyncio.QueueFull:
                        pass
                elif msg.type == aiohttp.WSMsgType.TEXT:
                    try:
                        if json.loads(msg.data).get("type") == "hangup":
                            call.finish("user")
                            return
                    except ValueError:
                        pass
            call.finish("user")

        page = asyncio.ensure_future(from_page())
        await call.ended.wait()
        page.cancel()
        await call.send_json({"type": "ended", "reason": call.end_reason, "message": call.end_message})
    finally:
        tick.cancel()
        agent.cancel()
        try:
            await asyncio.wait_for(asyncio.gather(agent, return_exceptions=True), 8)
        except asyncio.TimeoutError:
            pass
        # Off the event loop: writing a long call's WAV takes ~0.1-0.3 s, which would stall every
        # other live call. The call's tasks are finished by now, so its buffers no longer change.
        path = await asyncio.get_running_loop().run_in_executor(None, call.save)
        SESSIONS.discard(call)
        log.info("call %s ended (%s) %s", job.get("code"), call.end_reason, path or "no recording")
        if not ws.closed:
            await ws.close()
    return ws


_mock_servers: dict = {}


def mock_server(definition: str):
    """One MockToolServer per definition, reloaded when its files change."""
    sys.path.insert(0, str(HARNESS_REPO)) if str(HARNESS_REPO) not in sys.path else None
    from mock_tools.server import MockToolServer
    d = DEFINITIONS / definition
    stamp = max((f.stat().st_mtime for f in d.iterdir()), default=0)
    cached = _mock_servers.get(definition)
    if not cached or cached[0] != stamp:
        _mock_servers[definition] = (stamp, MockToolServer(definition, root=DEFINITIONS))
    return _mock_servers[definition][1]


async def mock_tool(request: web.Request) -> web.StreamResponse:
    token, definition, tool = (request.match_info[k] for k in ("token", "definition", "tool"))
    expected = MOCK_TOKEN_FILE.read_text().strip() if MOCK_TOKEN_FILE.exists() else ""
    if not expected or not secrets.compare_digest(token, expected):
        return web.json_response({"error": "not found"}, status=404)
    if not all(c.isalnum() or c in "-_" for c in definition + tool) or not (DEFINITIONS / definition).is_dir():
        return web.json_response({"error": "unknown definition"}, status=404)
    try:
        args = await request.json() if request.can_read_body else {}
    except ValueError:
        return web.json_response({"error": "body must be JSON"}, status=400)
    args = args if isinstance(args, dict) else {}
    conversation_id = str(args.pop("conversation_id", "") or "")
    server = mock_server(definition)
    result = server.call(tool, args)
    record = server.calls[-1] if server.calls else None
    with open(MOCK_LOG, "a") as f:
        f.write(json.dumps({"ts": time.time(), "definition": definition, "tool": tool, "arguments": args,
                            "conversation_id": conversation_id,
                            "resolution": getattr(record, "resolution", None), "result": result}, default=str) + "\n")
    del server.calls[:]   # the log above is the record; don't grow memory per call
    return web.json_response(result if isinstance(result, (dict, list)) else {"result": result})


async def proxy(request: web.Request) -> web.StreamResponse:
    """Everything else goes to serve.py unchanged (Host, cookies, Origin, X-Forwarded-For kept)."""
    up = request.app["upstream"]
    headers = {k: v for k, v in request.headers.items() if k.lower() not in HOP - {"host"}}
    if "X-Forwarded-For" not in request.headers:
        headers["X-Forwarded-For"] = request.remote or ""
    body = await request.read()
    try:
        async with request.app["http"].request(request.method, f"http://127.0.0.1:{up}{request.rel_url}",
                                               headers=headers, data=body or None, allow_redirects=False,
                                               auto_decompress=False) as r:
            resp = web.Response(status=r.status, body=await r.read())
            for k, v in r.headers.items():
                if k.lower() not in HOP:
                    resp.headers.add(k, v)
            return resp
    except aiohttp.ClientError:
        return web.Response(status=502, text="service unavailable")


async def on_startup(app: web.Application) -> None:
    app["http"] = aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=60))


async def on_cleanup(app: web.Application) -> None:
    await app["http"].close()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default="0.0.0.0")
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--upstream", type=int, default=8002, help="port serve.py listens on")
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, stream=sys.stderr, format="%(asctime)s relay %(message)s")
    JOBS.mkdir(parents=True, exist_ok=True)
    RECS.mkdir(parents=True, exist_ok=True)
    os.chmod(JOBS, 0o700)
    if not MOCK_TOKEN_FILE.exists():
        MOCK_TOKEN_FILE.write_text(secrets.token_urlsafe(18))
        os.chmod(MOCK_TOKEN_FILE, 0o600)
    app = web.Application(client_max_size=1 << 20)
    app["upstream"] = args.upstream
    app.on_startup.append(on_startup)
    app.on_cleanup.append(on_cleanup)
    app.router.add_get("/relay/ws", relay_ws)
    app.router.add_post("/mock/{token}/{definition}/{tool}", mock_tool)
    app.router.add_route("*", "/{tail:.*}", proxy)
    web.run_app(app, host=args.host, port=args.port, access_log=None, print=lambda *a: None)


if __name__ == "__main__":
    main()
