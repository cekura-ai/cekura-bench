"""EQ study call service: the caller page, sign-in by access key, and calls started server-side.

    python3 serve.py run [--port 8000] [--cover experiment-2]
    python3 serve.py key add <batch> <caller-id> --order 1-4 --label "Full name" [--days 21]
    python3 serve.py key list
    python3 serve.py key revoke <key-id>
    python3 serve.py status [<batch>]     # who has done what, with completion codes
    python3 serve.py log [<batch>]

What a visitor can see without a key: one page with the study's intro and a sign-in form. No
call data, agent ids, model names or API keys are in it.

Signing in takes a name and an access key. A key opens exactly one caller in one batch (the
same callers build.py uses, e.g. experiment-2 / tm-1). The server then sets a signed,
HttpOnly session cookie and returns only that caller's calls, with the agent details removed.

Starting a call: the server checks that the call code belongs to the caller and that its
attempts aren't used up. It then asks ElevenLabs for a one-time conversation token with our
key, and returns the token plus the dynamic variables that tag the call (call_code,
participant, batch, page, attempt). The page reports connected / ended / finished back, so
the attempt log lives here (service-data/events.jsonl), and recordings.py still matches
recordings by their tags.

One key per person: each key gets its own caller (`key add` creates it in the batch from
--order), so every person's call codes are unique. When a caller finishes their last call,
the page shows a completion code (EQ-XXXX-XXXX, fixed per key). They send it to whoever gave
them the key, and `status` maps it back to the person.

Access keys are stored as SHA-256 hashes. `key add` prints a new key once; it can't be shown
again, only revoked. The ElevenLabs key comes from ELEVENLABS_BENCH_API_KEY, or from
~/cekura-bench/.env, and is never logged.
"""
import argparse
import base64
import hashlib
import hmac
import json
import os
import re
import secrets
import sys
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from datetime import datetime, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import build

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "service-data"
KEYS = DATA / "access.json"
EVENTS = DATA / "events.jsonl"
SECRET = DATA / "session-secret"
ENV_FILE = Path(os.environ.get("EQ_ENV_FILE") or Path.home() / "cekura-bench" / ".env")

COOKIE = "eq_session"
SESSION_DAYS = 14
MAX_ATTEMPTS = 8           # per call code, across all of a caller's sessions
LOGIN_FAILS = 10           # failed sign-ins per IP...
LOGIN_WINDOW = 15 * 60     # ...per this many seconds
MAX_BODY = 8 * 1024
EVENTS_ALLOWED = {"connected", "ended", "error", "finished"}
CONV_ID = re.compile(r"^[A-Za-z0-9_-]{6,80}$")  # ElevenLabs conv_… or a harness session id

# Pipecat-harness models run on Pipecat Cloud (agent cekura-eq-bench, deployed from the
# cekura-bench harness with the northfield-bank definition). The service starts each session with
# its own public key (service-data/pipecat-public-key, never sent to a page), naming the provider
# and model; the page gets only the Daily room address and a caller token.
PIPECAT_AGENT = "cekura-eq-bench"
PIPECAT_KEY_FILE = DATA / "pipecat-public-key"

lock = threading.Lock()
login_fails: dict[str, list[float]] = {}


def utcnow() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%f")[:-3] + "Z"


# ---- storage ---------------------------------------------------------------------------------

def ensure_data() -> None:
    DATA.mkdir(mode=0o700, exist_ok=True)
    if not SECRET.exists():
        SECRET.write_text(secrets.token_hex(32))
        SECRET.chmod(0o600)
    if not KEYS.exists():
        KEYS.write_text(json.dumps({"keys": []}, indent=2))
        KEYS.chmod(0o600)


def load_keys() -> list[dict]:
    return json.loads(KEYS.read_text())["keys"]


def save_keys(keys: list[dict]) -> None:
    KEYS.write_text(json.dumps({"keys": keys}, indent=2) + "\n")


def key_hash(key: str) -> str:
    return hashlib.sha256(re.sub(r"[^a-z0-9]", "", key.lower()).encode()).hexdigest()


def key_usable(k: dict) -> bool:
    return not k.get("revoked") and (not k.get("expires") or k["expires"] > time.time())


def find_key(key_id: str) -> dict | None:
    return next((k for k in load_keys() if k["id"] == key_id), None)


def append_event(ev: dict) -> None:
    with lock, open(EVENTS, "a") as f:
        f.write(json.dumps(ev) + "\n")


def read_events() -> list[dict]:
    if not EVENTS.exists():
        return []
    return [json.loads(line) for line in EVENTS.read_text().splitlines() if line.strip()]


# ---- batches ---------------------------------------------------------------------------------

# Callers created by `key add` live here, not in the batch files, so the batch files stay
# exactly as committed and the hosted box can `git pull` them. {batch: [caller, ...]}
CALLERS = DATA / "callers.json"


def load_callers() -> dict:
    return json.loads(CALLERS.read_text()) if CALLERS.exists() else {}


def load_batch(name: str) -> dict:
    for p in (ROOT / "batches").glob("*.json"):
        b = json.loads(p.read_text())
        if b.get("batch") == name:
            added = load_callers().get(name, [])
            ids = {c["id"] for c in added}  # a caller re-created by `key add` replaces the file's entry
            b["callers"] = [c for c in b.get("callers", []) if c["id"] not in ids] + added
            return b
    raise KeyError(name)


def caller_kit(batch_name: str, caller_id: str) -> tuple[dict, dict]:
    """The caller's page data with agent details removed, and code -> full call (server only)."""
    batch = load_batch(batch_name)
    caller = next(c for c in batch["callers"] if c["id"] == caller_id)
    kit, _ = build.build_kit(batch, caller, build.load_scenarios())
    kit["batch"].pop("before", None)  # the hosted cover replaces the checklist
    full = {}
    for call in kit["caller"]["calls"]:
        full[call["code"]] = dict(call)
        agent = call.pop("agent", None)
        call.pop("url", None)
        call["live"] = bool(agent and ((agent.get("provider") == "elevenlabs" and agent.get("agent_id"))
                                       or (agent.get("provider") == "pipecat-cloud" and agent.get("s2s_provider"))))
    return kit, full


def progress(batch: str, caller: str) -> dict:
    """Per call code: its attempts (as the page shows them) and when it was marked finished."""
    out: dict[str, dict] = {}
    for ev in read_events():
        if ev.get("batch") != batch or ev.get("caller") != caller:
            continue
        p = out.setdefault(ev["code"], {"attempts": [], "finished_at": None})
        if ev["event"] == "finished":
            p["finished_at"] = ev["ts"]
            continue
        if ev["event"] == "start":
            p["attempts"].append({"n": ev["attempt"], "started_at": ev["ts"], "conversation_id": None,
                                  "connected_at": None, "ended_at": None, "end_reason": None})
            continue
        a = next((a for a in p["attempts"] if a["n"] == ev.get("attempt")), None)
        if not a:
            continue
        if ev["event"] == "connected":
            a["conversation_id"] = ev.get("conversation_id"); a["connected_at"] = ev["ts"]
        elif ev["event"] == "ended" and not a["ended_at"]:
            a["ended_at"] = ev["ts"]; a["end_reason"] = ev.get("reason")
    return out


def completion_code(key_id: str) -> str:
    """A short code, fixed per key, that a caller shares when done. Not guessable without the secret."""
    mac = hmac.new(SECRET.read_bytes(), f"completion:{key_id}".encode(), hashlib.sha256).digest()
    s = base64.b32encode(mac).decode()[:8]
    return f"EQ-{s[:4]}-{s[4:]}"


def all_finished(batch: str, caller: str) -> bool:
    _, full = caller_kit(batch, caller)
    p = progress(batch, caller)
    return all(p.get(code, {}).get("finished_at") for code in full)


# ---- sessions --------------------------------------------------------------------------------

def sign(payload: dict) -> str:
    body = base64.urlsafe_b64encode(json.dumps(payload, separators=(",", ":")).encode()).decode().rstrip("=")
    mac = hmac.new(SECRET.read_bytes(), body.encode(), hashlib.sha256).hexdigest()
    return f"{body}.{mac}"


def unsign(token: str) -> dict | None:
    try:
        body, mac = token.split(".", 1)
        if not hmac.compare_digest(mac, hmac.new(SECRET.read_bytes(), body.encode(), hashlib.sha256).hexdigest()):
            return None
        payload = json.loads(base64.urlsafe_b64decode(body + "=" * (-len(body) % 4)))
    except Exception:
        return None
    if payload.get("iat", 0) + SESSION_DAYS * 86400 < time.time():
        return None
    return payload


# ---- ElevenLabs ------------------------------------------------------------------------------

def elevenlabs_key() -> str:
    key = os.environ.get("ELEVENLABS_BENCH_API_KEY")
    if not key and ENV_FILE.exists():
        for line in ENV_FILE.read_text().splitlines():
            if line.startswith("ELEVENLABS_BENCH_API_KEY="):
                key = line.split("=", 1)[1].strip().strip('"').strip("'")
    if not key:
        raise RuntimeError("ELEVENLABS_BENCH_API_KEY is not set")
    return key


def conversation_token(agent_id: str) -> str:
    url = "https://api.elevenlabs.io/v1/convai/conversation/token?" + urllib.parse.urlencode({"agent_id": agent_id})
    req = urllib.request.Request(url, headers={"xi-api-key": elevenlabs_key()})
    with urllib.request.urlopen(req, timeout=15) as r:
        return json.load(r)["token"]


def signed_ws_url(agent_id: str) -> str:
    """A signed agent-websocket URL for a private ElevenLabs agent (the relay dials it)."""
    url = "https://api.elevenlabs.io/v1/convai/conversation/get-signed-url?" + urllib.parse.urlencode({"agent_id": agent_id})
    req = urllib.request.Request(url, headers={"xi-api-key": elevenlabs_key()})
    with urllib.request.urlopen(req, timeout=15) as r:
        return json.load(r)["signed_url"]


RELAY_JOBS = DATA / "relay-jobs"


def relay_job(job: dict) -> str:
    """Leave the agent connection for relay.py; the page only ever sees the token."""
    RELAY_JOBS.mkdir(mode=0o700, exist_ok=True)
    token = secrets.token_urlsafe(24)
    path = RELAY_JOBS / f"{token}.json"
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(fd, "w") as f:
        json.dump({**job, "created": time.time()}, f)
    return token


def start_pipecat_session(agent: dict, tags: dict) -> dict:
    """Start one Pipecat Cloud session; return its room, caller token and session id."""
    # observe: the harness's Cekura tracer also uploads the call audio (the EQ Cekura agent is in the secret set).
    body = {"s2s_provider": agent["s2s_provider"], "agent_dir": agent.get("agent_dir", "northfield-bank"),
            "cekura_mode": agent.get("cekura_mode", "observe"), **tags}
    if agent.get("model"):
        body["s2s_model"] = agent["model"]
    req = urllib.request.Request(
        f"https://api.pipecat.daily.co/v1/public/{agent.get('pipecat_agent', PIPECAT_AGENT)}/start",
        data=json.dumps({"createDailyRoom": True, "body": body}).encode(),
        headers={"Authorization": f"Bearer {PIPECAT_KEY_FILE.read_text().strip()}", "Content-Type": "application/json"},
        method="POST")
    with urllib.request.urlopen(req, timeout=30) as r:
        info = json.load(r)
    return {"room": info["dailyRoom"], "token": info["dailyToken"], "session_id": info.get("sessionId", "")}


# ---- HTTP ------------------------------------------------------------------------------------

class Handler(BaseHTTPRequestHandler):
    server_version = "eq-calls"
    sys_version = ""
    cover_batch = "experiment-2"

    def log_message(self, fmt, *args):
        sys.stderr.write(f"{utcnow()} {self.client_ip()} {fmt % args}\n")

    def client_ip(self) -> str:
        # The load balancer appends the client's address last; earlier entries can be forged.
        fwd = self.headers.get("X-Forwarded-For", "")
        return fwd.split(",")[-1].strip() if fwd else self.client_address[0]

    def send(self, status: int, body: bytes, ctype: str, cookie: str | None = None) -> None:
        self.send_response(status)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("X-Frame-Options", "DENY")
        self.send_header("Referrer-Policy", "no-referrer")
        self.send_header("Permissions-Policy", "microphone=(self), camera=(), geolocation=()")
        if cookie is not None:
            self.send_header("Set-Cookie", cookie)
        self.end_headers()
        if self.command != "HEAD":
            self.wfile.write(body)

    def json(self, status: int, data: dict, cookie: str | None = None) -> None:
        self.send(status, json.dumps(data).encode(), "application/json", cookie)

    def session(self) -> tuple[dict, dict] | None:
        """(session payload, its access key) for a valid cookie whose key is still usable."""
        for part in self.headers.get("Cookie", "").split(";"):
            name, _, value = part.strip().partition("=")
            if name == COOKIE:
                s = unsign(value)
                k = find_key(s["k"]) if s else None
                if s and k and key_usable(k):
                    return s, k
        return None

    def body(self) -> dict | None:
        if self.headers.get("Content-Type", "").split(";")[0].strip() != "application/json":
            return None
        n = int(self.headers.get("Content-Length") or 0)
        if n > MAX_BODY:
            return None
        try:
            data = json.loads(self.rfile.read(n) or b"{}")
        except ValueError:
            return None
        return data if isinstance(data, dict) else None

    def same_origin(self) -> bool:
        origin = self.headers.get("Origin")
        return not origin or urllib.parse.urlparse(origin).netloc == self.headers.get("Host")

    # -- routes --

    def do_HEAD(self):
        self.do_GET()

    def do_GET(self):
        path = urllib.parse.urlparse(self.path).path
        if path == "/healthz":
            return self.send(200, b"ok", "text/plain")
        if path == "/":
            return self.page()
        if path == "/api/kit":
            s = self.session()
            if not s:
                return self.json(401, {"error": "not signed in"})
            return self.json(200, self.kit_payload(*s))
        self.send(404, b"Not found", "text/plain")

    def do_POST(self):
        path = urllib.parse.urlparse(self.path).path
        if not self.same_origin():
            return self.json(403, {"error": "wrong origin"})
        data = self.body()
        if data is None:
            return self.json(400, {"error": "bad request"})
        if path == "/api/login":
            return self.login(data)
        if path == "/api/logout":
            return self.json(200, {}, f"{COOKIE}=; Path=/; Max-Age=0; HttpOnly; Secure; SameSite=Strict")
        s = self.session()
        if not s:
            return self.json(401, {"error": "not signed in"})
        if path == "/api/start":
            return self.start(*s, data)
        if path == "/api/event":
            return self.event(*s, data)
        self.json(404, {"error": "not found"})

    def page(self):
        try:
            b = load_batch(self.cover_batch)
            cover = {"title": b.get("title", ""), "intro": b.get("intro", ""), "how": b.get("how", [])}
        except KeyError:
            cover = {"title": "Calls", "intro": "", "how": []}
        data = json.dumps({"service": True, "cover": cover}, ensure_ascii=False).replace("</", "<\\/")
        html = (ROOT / "template.html").read_text().replace("/*KIT_DATA*/null", data)
        self.send(200, html.encode(), "text/html; charset=utf-8")

    def kit_payload(self, s: dict, k: dict) -> dict:
        kit, _ = caller_kit(k["batch"], k["caller"])
        done = all_finished(k["batch"], k["caller"])
        return {"kit": kit, "participant": s["n"], "progress": progress(k["batch"], k["caller"]),
                "completion_code": completion_code(k["id"]) if done else None}

    def login(self, data: dict):
        ip = self.client_ip()
        with lock:
            recent = [t for t in login_fails.get(ip, []) if t > time.time() - LOGIN_WINDOW]
            login_fails[ip] = recent
        if len(recent) >= LOGIN_FAILS:
            return self.json(429, {"error": "too many tries"})
        name = re.sub(r"[\x00-\x1f\x7f]", "", str(data.get("name", ""))).strip()[:60]
        key = str(data.get("key", ""))[:80]
        h = key_hash(key)
        k = next((k for k in load_keys() if hmac.compare_digest(k["hash"], h)), None)
        if not name or not k or not key_usable(k):
            with lock:
                login_fails.setdefault(ip, []).append(time.time())
            return self.json(401, {"error": "invalid key"})
        try:
            caller_kit(k["batch"], k["caller"])
        except (KeyError, StopIteration):
            return self.json(401, {"error": "invalid key"})
        s = {"k": k["id"], "n": name, "iat": int(time.time())}
        cookie = f"{COOKIE}={sign(s)}; Path=/; Max-Age={SESSION_DAYS * 86400}; HttpOnly; Secure; SameSite=Strict"
        append_event({"ts": utcnow(), "event": "login", "key_id": k["id"], "batch": k["batch"], "caller": k["caller"],
                      "participant": name, "ip": ip, "code": ""})
        self.json(200, self.kit_payload(s, k), cookie)

    def start(self, s: dict, k: dict, data: dict):
        code = str(data.get("code", ""))
        _, full = caller_kit(k["batch"], k["caller"])
        call = full.get(code)
        agent = (call or {}).get("agent") or {}
        provider = agent.get("provider")
        if not call or not ((provider == "elevenlabs" and agent.get("agent_id"))
                            or (provider == "pipecat-cloud" and agent.get("s2s_provider"))):
            return self.json(404, {"error": "no such call"})
        with lock:
            n = len(progress(k["batch"], k["caller"]).get(code, {}).get("attempts", [])) + 1
            if n > MAX_ATTEMPTS:
                return self.json(429, {"error": "You've used all the attempts for this call. Message the Cekura team."})
            ev = {"ts": utcnow(), "event": "start", "key_id": k["id"], "batch": k["batch"], "caller": k["caller"],
                  "participant": s["n"], "code": code, "attempt": n}
            with open(EVENTS, "a") as f:  # reserve the attempt number before the slow token call
                f.write(json.dumps(ev) + "\n")
        tags = {"call_code": code, "participant": s["n"], "batch": k["batch"], "page": k["caller"], "attempt": n,
                "key_id": k["id"]}
        if load_batch(k["batch"]).get("relay"):
            return self.start_relay(ev, n, code, agent, provider, tags, k, call)
        if provider == "pipecat-cloud":
            try:
                room = start_pipecat_session(agent, tags)
            except Exception as e:
                sys.stderr.write(f"{utcnow()} pipecat start error for {code}: {type(e).__name__}: {str(e)[:200]}\n")
                append_event({**ev, "ts": utcnow(), "event": "ended", "reason": "failed: couldn't start the session"})
                return self.json(502, {"error": "couldn't start the call"})
            append_event({**ev, "ts": utcnow(), "event": "session", "session_id": room["session_id"]})
            return self.json(200, {"attempt": n, "transport": "daily", "room": room["room"], "token": room["token"],
                                   "session_id": room["session_id"]})
        try:
            token = conversation_token(agent["agent_id"])
        except (urllib.error.URLError, KeyError, ValueError, RuntimeError) as e:
            sys.stderr.write(f"{utcnow()} token error for {code}: {type(e).__name__}\n")
            append_event({**ev, "ts": utcnow(), "event": "ended", "reason": "failed: couldn't get a call token"})
            return self.json(502, {"error": "couldn't start the call"})
        self.json(200, {"attempt": n, "transport": "elevenlabs", "token": token, "dynamic_variables": tags})

    def start_relay(self, ev: dict, n: int, code: str, agent: dict, provider: str, tags: dict, k: dict, call: dict):
        """Relay calls (batch "relay": true): relay.py connects to the agent in the caller's place
        and records both sides; the page streams its mic to the relay and plays what comes back."""
        # Everything needed to file the recording on its own: who, which scenario, which model.
        batch = load_batch(k["batch"])
        option = call.get("option") or ""
        scen = build.load_scenarios().get(call.get("scenario", ""), {})
        job = {"batch": k["batch"], "caller": k["caller"], "code": code, "attempt": n, "participant": tags["participant"],
               "key_id": k["id"], "dynamic_variables": tags, "option": option,
               "scenario": call.get("scenario"), "scenario_ref": call.get("scenario_ref"), "variant": call.get("variant"),
               "domain": scen.get("domain"), "tests": scen.get("tests"),
               "model": (batch.get("options", {}).get(option) or {}).get("link")}
        try:
            if provider == "pipecat-cloud":
                room = start_pipecat_session(agent, tags)
                append_event({**ev, "ts": utcnow(), "event": "session", "session_id": room["session_id"]})
                job.update(kind="daily", room=room["room"], token=room["token"], session_id=room["session_id"],
                           agent=f"pipecat:{agent.get('s2s_provider')}/{agent.get('model', '')}")
            else:
                job.update(kind="elevenlabs", url=signed_ws_url(agent["agent_id"]), agent=f"elevenlabs:{agent['agent_id']}")
        except Exception as e:
            sys.stderr.write(f"{utcnow()} relay start error for {code}: {type(e).__name__}: {str(e)[:200]}\n")
            append_event({**ev, "ts": utcnow(), "event": "ended", "reason": "failed: couldn't start the call"})
            return self.json(502, {"error": "couldn't start the call"})
        self.json(200, {"attempt": n, "transport": "relay", "relay": "/relay/ws?t=" + relay_job(job)})

    def event(self, s: dict, k: dict, data: dict):
        code, event = str(data.get("code", "")), str(data.get("event", ""))
        _, full = caller_kit(k["batch"], k["caller"])
        if code not in full or event not in EVENTS_ALLOWED:
            return self.json(400, {"error": "bad event"})
        ev = {"ts": utcnow(), "event": event, "key_id": k["id"], "batch": k["batch"], "caller": k["caller"],
              "participant": s["n"], "code": code}
        if event != "finished":
            attempt = data.get("attempt")
            if not isinstance(attempt, int) or not 1 <= attempt <= MAX_ATTEMPTS:
                return self.json(400, {"error": "bad attempt"})
            ev["attempt"] = attempt
        cid = str(data.get("conversation_id", ""))
        if event == "connected":
            if not CONV_ID.match(cid):
                return self.json(400, {"error": "bad conversation id"})
            ev["conversation_id"] = cid
        if data.get("reason"):
            ev["reason"] = re.sub(r"[\x00-\x1f\x7f]", " ", str(data["reason"]))[:200]
        append_event(ev)
        if event == "finished" and all_finished(k["batch"], k["caller"]):
            code_ = completion_code(k["id"])
            append_event({**ev, "ts": utcnow(), "event": "completed", "code": "", "completion_code": code_})
            return self.json(200, {"completion_code": code_})
        self.json(200, {})


# ---- CLI -------------------------------------------------------------------------------------

def cmd_key(args) -> None:
    keys = load_keys()
    if args.action == "add":
        batch = load_batch(args.batch)
        if args.order:
            cid = re.sub(r"[^a-z0-9-]+", "-", args.caller.lower()).strip("-")
            caller = {"id": cid, "name": args.label or cid, "calls": "-".join(build.parse_order(args.order))}
            build.resolve_calls(batch, caller)  # fail early on a bad order
            store = load_callers()
            mine = [c for c in store.get(args.batch, []) if c["id"] != cid] + [caller]
            store[args.batch] = mine
            CALLERS.parent.mkdir(parents=True, exist_ok=True)
            CALLERS.write_text(json.dumps(store, indent=2, ensure_ascii=False) + "\n")
            batch["callers"] = [c for c in batch["callers"] if c["id"] != cid] + [caller]
            args.caller = cid
        if not any(c["id"] == args.caller for c in batch["callers"]):
            raise SystemExit(f"no caller {args.caller!r} in {args.batch}; pass --order to create it "
                             f"(callers: {', '.join(c['id'] for c in batch['callers'])})")
        # One person per caller, so each person's call codes (and recordings) are their own.
        taken = [k for k in keys if k["batch"] == args.batch and k["caller"] == args.caller and key_usable(k)]
        if taken and not args.force:
            raise SystemExit(f"{args.batch}/{args.caller} already has an active key ({taken[0]['id']}, "
                             f"{taken[0]['label']}). Use a new caller id, or revoke it first.")
        raw = secrets.token_hex(10)
        key = "-".join(raw[i:i + 4] for i in range(0, 20, 4))
        kid = "k" + secrets.token_hex(3)
        keys.append({"id": kid, "hash": key_hash(key), "batch": args.batch, "caller": args.caller,
                     "label": args.label or args.caller, "created": utcnow(),
                     "expires": int(time.time() + args.days * 86400) if args.days else None, "revoked": False})
        save_keys(keys)
        print(f"{kid}  {args.batch}/{args.caller}  calls {resolve_order(batch, args.caller)}  access key: {key}")
        print(f"Completion code when they finish: {completion_code(kid)}")
        print("Shown once. Send it to the caller privately; revoke with: python3 serve.py key revoke " + kid)
    elif args.action == "list":
        for k in keys:
            exp = datetime.fromtimestamp(k["expires"], timezone.utc).strftime("%Y-%m-%d") if k.get("expires") else "never"
            state = "revoked" if k.get("revoked") else ("expired" if not key_usable(k) else "active")
            print(f"{k['id']}  {state:<8} {k['batch']}/{k['caller']:<16} {k['label']:<16} expires {exp}")
    elif args.action == "revoke":
        k = next((k for k in keys if k["id"] == args.key_id), None)
        if not k:
            raise SystemExit(f"no key {args.key_id}")
        k["revoked"] = True
        save_keys(keys)
        print(f"revoked {k['id']} ({k['batch']}/{k['caller']}); its sessions stop working now")


def resolve_order(batch: dict, caller_id: str) -> str:
    caller = next(c for c in batch["callers"] if c["id"] == caller_id)
    return "-".join(o or "?" for o, _ in build.resolve_calls(batch, caller))


def cmd_status(args) -> None:
    """One line per key: who, which calls, how far they got, and their completion code."""
    events = read_events()
    for k in load_keys():
        if args.batch and k["batch"] != args.batch:
            continue
        try:
            _, full = caller_kit(k["batch"], k["caller"])
        except (KeyError, StopIteration):
            continue
        p = progress(k["batch"], k["caller"])
        done = sum(1 for code in full if p.get(code, {}).get("finished_at"))
        mine = [e for e in events if e.get("key_id") == k["id"]]
        names = sorted({e["participant"] for e in mine if e.get("participant")})
        last = mine[-1]["ts"][:16].replace("T", " ") if mine else "never signed in"
        state = "revoked" if k.get("revoked") else ("expired" if not key_usable(k) else "active")
        code = completion_code(k["id"]) if done == len(full) else "-"
        print(f"{k['id']}  {state:<7} {k['label']:<18} {k['batch']}/{k['caller']:<14} done {done}/{len(full)}  "
              f"{code:<12} last {last}  typed name: {', '.join(names) or '-'}")


def cmd_log(args) -> None:
    for ev in read_events():
        if args.batch and ev.get("batch") != args.batch:
            continue
        extra = " ".join(f"{f}={ev[f]}" for f in ("attempt", "conversation_id", "reason", "completion_code", "ip") if ev.get(f))
        print(f"{ev['ts']}  {ev['event']:<9} {ev.get('participant', ''):<14} {ev.get('code', ''):<20} {extra}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--host", default="0.0.0.0")
    r.add_argument("--port", type=int, default=8000)
    r.add_argument("--cover", default="experiment-2", help="batch whose intro the sign-in page shows")
    k = sub.add_parser("key")
    ks = k.add_subparsers(dest="action", required=True)
    ka = ks.add_parser("add")
    ka.add_argument("batch")
    ka.add_argument("caller")
    ka.add_argument("--label", help="the person's name, as you know them")
    ka.add_argument("--order", help="create the caller with these options, e.g. 1-4")
    ka.add_argument("--force", action="store_true", help="allow a second active key for the same caller")
    ka.add_argument("--days", type=int, default=21, help="days until the key expires (0 = never)")
    ks.add_parser("list")
    kr = ks.add_parser("revoke")
    kr.add_argument("key_id")
    stt = sub.add_parser("status")
    stt.add_argument("batch", nargs="?")
    lg = sub.add_parser("log")
    lg.add_argument("batch", nargs="?")
    args = ap.parse_args()

    ensure_data()
    if args.cmd == "key":
        return cmd_key(args)
    if args.cmd == "log":
        return cmd_log(args)
    if args.cmd == "status":
        return cmd_status(args)
    elevenlabs_key()  # fail at startup, not on the first call
    load_batch(args.cover)
    Handler.cover_batch = args.cover
    srv = ThreadingHTTPServer((args.host, args.port), Handler)
    srv.daemon_threads = True
    print(f"{utcnow()} serving on {args.host}:{args.port} (cover: {args.cover})", file=sys.stderr, flush=True)
    srv.serve_forever()


if __name__ == "__main__":
    main()
