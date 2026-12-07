"""EQ annotation service: annotators judge clips, vendor reviewers QC them, the admin sees everything.

    python3 annotate.py [--set DIR] [--state DIR] run [--host 0.0.0.0] [--port 8100] [--prefix ""]
    python3 annotate.py key add --role annotator|reviewer|admin --label "Full name" [--reviewer <key-id>] [--days 30]
    python3 annotate.py key list
    python3 annotate.py key revoke <key-id>
    python3 annotate.py key tag <annotator-key-id> <reviewer-key-id>      # (re)assign an annotator's reviewer
    python3 annotate.py assign --per-clip 1 --counts counts.json --exclude <test-key-id>
                                                    # deal clips (re-run after adding annotators; answered clips stay)
    python3 annotate.py assign --sample 10         # trial: each annotator gets 10 clips, spread across the set
    python3 annotate.py status                      # progress per annotator and reviewer

Served at the site root by default (pages use relative URLs, so --prefix can mount it under a path).
--set is the clip set, --state the directory for keys, assignments and answers. Standard library only.

A clip set (built off-box, synced from S3) is a directory with clips.json (card data, blind ids only),
key.json (PRIVATE: blind id -> call, model; only the admin export reads it) and audio/*.mp3.

Roles. Everyone signs in with their name and an access key; keys are stored as SHA-256 hashes.
- annotator: sees only the clips assigned to them, in their own random order; answers save on the server
  as they go, and they can stop and resume. Items a reviewer rejects come back to them with the note.
- reviewer (the vendor's QC): sees every annotator, every answer with the clip, and marks
  each one Approve or Reject (with a note). Per-annotator stats. A rejected item returns to the annotator;
  their new answer goes back to the reviewer.
- admin: everyone's progress, agreement per clip, and a CSV/JSON export joined with key.json.

Storage, all under service-data/ (append-only, replayed on start; the latest record per item wins):
access.json (keys), assign.json (annotator key id -> clip ids), answers.jsonl, reviews.jsonl, session-secret.
"""
import argparse
import base64
import csv
import hashlib
import hmac
import io
import json
import mimetypes
import random
import re
import secrets
import sys
import threading
import time
import urllib.parse
from collections import Counter, defaultdict
from datetime import datetime, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "service-data"
KEYS = ASSIGN = ANSWERS = REVIEWS = SECRET = None
PREFIX = ""   # served at the site root; --prefix /annotate to mount it under a path instead


def set_state(path: Path) -> None:
    global DATA, KEYS, ASSIGN, ANSWERS, REVIEWS, SECRET
    DATA = Path(path)
    KEYS, ASSIGN, SECRET = DATA / "access.json", DATA / "assign.json", DATA / "session-secret"
    ANSWERS, REVIEWS = DATA / "answers.jsonl", DATA / "reviews.jsonl"
COOKIE = "eq_annotate"
SESSION_DAYS = 14
MAX_BODY = 64 * 1024
LOGIN_FAILS, LOGIN_WINDOW = 8, 600
ANSWER_FIELDS = {"caller", "check", "amount", "voice", "neutral", "note", "heardBase", "heardClip", "p_heardBase", "p_heardClip"}
ROLES = ("annotator", "reviewer", "admin")

lock = threading.Lock()
login_fails: dict[str, list[float]] = {}
STATE = {"set": None, "clips": {}, "order": [], "answers": {}, "reviews": {}}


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


def find_key(kid: str) -> dict | None:
    return next((k for k in load_keys() if k["id"] == kid), None)


def load_assign() -> dict:
    return json.loads(ASSIGN.read_text()) if ASSIGN.exists() else {}


def append(path: Path, rec: dict) -> None:
    with open(path, "a") as f:
        f.write(json.dumps(rec) + "\n")


def replay() -> None:
    """Latest answer per (annotator, clip) and latest review per (annotator, clip)."""
    for path, store in ((ANSWERS, "answers"), (REVIEWS, "reviews")):
        STATE[store] = {}
        if path.exists():
            for line in path.read_text().splitlines():
                if line.strip():
                    r = json.loads(line)
                    STATE[store][(r["annotator"], r["clip"])] = r


def load_set(path: Path) -> None:
    data = json.loads((path / "clips.json").read_text())
    STATE["set"] = path
    STATE["clips"] = {c["id"]: c for c in data["clips"]}
    STATE["order"] = [c["id"] for c in data["clips"]]


NEUTRAL_OPTIONS = ("No", "A little", "Yes, clearly")


def complete(clip: dict, a: dict) -> bool:
    """Same rule as the page. Neutral clip: heard, and its one question. Emotional clip: both recordings
    heard, the caller question, then the agent questions it asks."""
    if clip.get("clip_type") == "neutral":
        return bool(a.get("heardClip") and a.get("neutral") in NEUTRAL_OPTIONS)
    if not (a.get("heardBase") and a.get("heardClip") and a.get("caller")):
        return False
    if a["caller"] == "Not at all":
        return True
    need = ["voice"]
    if clip.get("llm_responded") is False:
        need.append("check")
        if a.get("check", "").startswith("Disagree"):
            need.append("amount")
    else:
        need.append("amount")
    return all(a.get(k) for k in need)


def item_status(ann_id: str, cid: str) -> str:
    """not started | in progress | submitted | approved | rejected (a newer answer after a rejection = submitted)."""
    a = STATE["answers"].get((ann_id, cid))
    if not a:
        return "not started"
    if not complete(STATE["clips"].get(cid, {}), a.get("answers", {})):
        return "in progress" if not STATE["reviews"].get((ann_id, cid)) else "rejected"
    r = STATE["reviews"].get((ann_id, cid))
    if r and r["ts"] >= a.get("submitted_ts", a["ts"]):
        return "approved" if r["decision"] == "approve" else "rejected"
    return "submitted"


# ---- sessions --------------------------------------------------------------------------------

def sign(payload: dict) -> str:
    body = base64.urlsafe_b64encode(json.dumps(payload, separators=(",", ":")).encode()).decode().rstrip("=")
    return f"{body}.{hmac.new(SECRET.read_bytes(), body.encode(), hashlib.sha256).hexdigest()}"


def unsign(token: str) -> dict | None:
    try:
        body, mac = token.split(".", 1)
        if not hmac.compare_digest(mac, hmac.new(SECRET.read_bytes(), body.encode(), hashlib.sha256).hexdigest()):
            return None
        payload = json.loads(base64.urlsafe_b64decode(body + "=" * (-len(body) % 4)))
    except Exception:
        return None
    return payload if payload.get("iat", 0) + SESSION_DAYS * 86400 >= time.time() else None


# ---- views -----------------------------------------------------------------------------------

def annotator_view(k: dict) -> dict:
    ids = load_assign().get(k["id"], [])
    items = []
    for cid in ids:
        if cid not in STATE["clips"]:
            continue
        a = STATE["answers"].get((k["id"], cid))
        r = STATE["reviews"].get((k["id"], cid))
        st = item_status(k["id"], cid)
        items.append({"clip": STATE["clips"][cid], "answers": (a or {}).get("answers", {}), "status": st,
                      "review_note": r["note"] if r and st == "rejected" else ""})
    # Returned items first, then the rest in the annotator's own order.
    items.sort(key=lambda x: 0 if x["status"] == "rejected" else 1)
    return {"role": "annotator", "label": k["label"], "items": items}


def stats_for(ann_id: str) -> dict:
    ids = load_assign().get(ann_id, [])
    c = Counter(item_status(ann_id, cid) for cid in ids)
    return {"assigned": len(ids), **{s: c.get(s, 0) for s in ("not started", "in progress", "submitted", "approved", "rejected")}}


REVIEWABLE = ("submitted", "approved", "rejected")   # in-progress answers are not shown to reviewers


def reviewer_view(k: dict) -> dict:
    keys = load_keys()
    # Every reviewer sees every annotator, except test accounts (key flag "test"); the admin sees those too.
    mine = [a for a in keys if a["role"] == "annotator" and (k["role"] == "admin" or not a.get("test"))]
    out = []
    for a in mine:
        items = []
        for cid in load_assign().get(a["id"], []):
            ans = STATE["answers"].get((a["id"], cid))
            if not ans or cid not in STATE["clips"]:
                continue
            st = item_status(a["id"], cid)
            if st not in REVIEWABLE:
                continue
            r = STATE["reviews"].get((a["id"], cid))
            items.append({"clip": cid, "answers": ans["answers"], "ts": ans["ts"], "status": st,
                          "review": {"decision": r["decision"], "note": r["note"], "ts": r["ts"]} if r else None})
        out.append({"id": a["id"], "label": a["label"], "name": a.get("last_name", ""), "stats": stats_for(a["id"]),
                    "items": items, "agreement": agreement_with_others(a["id"])})
    return {"role": k["role"], "label": k["label"], "annotators": out}


QUESTIONS = ("caller", "check", "amount", "voice", "neutral")


def answers_by_clip() -> dict:
    by = defaultdict(list)
    for (ann, cid), rec in STATE["answers"].items():
        if complete(STATE["clips"].get(cid, {}), rec["answers"]):
            by[cid].append((ann, rec["answers"]))
    return by


def agreement_with_others(ann_id: str) -> float | None:
    """Share of this annotator's answers that match the majority of the OTHER annotators on the same clip."""
    by, hit, n = answers_by_clip(), 0, 0
    for cid, lst in by.items():
        mine = next((a for x, a in lst if x == ann_id), None)
        others = [a for x, a in lst if x != ann_id]
        if not mine or not others:
            continue
        for q in QUESTIONS:
            vals = [o.get(q) for o in others if o.get(q)]
            if mine.get(q) and vals:
                top, cnt = Counter(vals).most_common(1)[0]
                if cnt > len(vals) / 2:
                    n += 1
                    hit += mine[q] == top
    return round(hit / n, 3) if n else None


def admin_view(k: dict) -> dict:
    keys = load_keys()
    assign = load_assign()
    by = answers_by_clip()
    per_clip = []
    for cid in STATE["order"]:
        lst = [a for _, a in by.get(cid, [])]
        agree = {}
        for q in QUESTIONS:
            vals = [a.get(q) for a in lst if a.get(q)]
            if len(vals) >= 2:
                agree[q] = round(Counter(vals).most_common(1)[0][1] / len(vals), 2)
        per_clip.append({"clip": cid, "assigned": sum(cid in v for v in assign.values()), "done": len(lst), "agreement": agree})
    people = [{"id": x["id"], "role": x["role"], "label": x["label"], "name": x.get("last_name", ""),
               "reviewer": x.get("reviewer"), "active": key_usable(x),
               "stats": stats_for(x["id"]) if x["role"] == "annotator" else None,
               "agreement": agreement_with_others(x["id"]) if x["role"] == "annotator" else None} for x in keys]
    return {"role": "admin", "label": k["label"], "set": STATE["set"].name if STATE["set"] else None,
            "clips": len(STATE["clips"]), "people": people, "per_clip": per_clip}


def export_rows() -> list[dict]:
    keyfile = STATE["set"] / "key.json"
    private = json.loads(keyfile.read_text()) if keyfile.exists() else {}
    labels = {x["id"]: x for x in load_keys()}
    rows = []
    for (ann, cid), rec in sorted(STATE["answers"].items()):
        p = private.get(cid, {})
        r = STATE["reviews"].get((ann, cid))
        a = rec["answers"]
        rows.append({"clip": cid, "clip_type": STATE["clips"].get(cid, {}).get("clip_type", "emotional"), "code": p.get("code"), "model": p.get("model"), "domain": p.get("domain"),
                     "scenario": p.get("scenario"), "caller_id": p.get("caller"), "ai_group": p.get("ai_group"),
                     "llm_responded": (p.get("llm_check") or {}).get("responded"),
                     "annotator_key": ann, "annotator": labels.get(ann, {}).get("label"), "annotator_name": rec.get("name"),
                     "caller_q": a.get("caller"), "check_q": a.get("check"), "amount_q": a.get("amount"), "voice_q": a.get("voice"), "neutral_q": a.get("neutral"),
                     "note": a.get("note", ""), "complete": complete(STATE["clips"].get(cid, {}), a), "answered_at": rec["ts"],
                     "status": item_status(ann, cid), "review": r["decision"] if r else "", "review_note": r["note"] if r else "",
                     "reviewer": labels.get(r["reviewer"], {}).get("label") if r else ""})
    return rows


# ---- HTTP ------------------------------------------------------------------------------------

class Handler(BaseHTTPRequestHandler):
    server_version = "eq-annotate"
    sys_version = ""

    def log_message(self, fmt, *args):
        sys.stderr.write(f"{utcnow()} {self.client_ip()} {fmt % args}\n")

    def client_ip(self) -> str:
        fwd = self.headers.get("X-Forwarded-For", "")
        return fwd.split(",")[-1].strip() if fwd else self.client_address[0]

    def send(self, status: int, body: bytes, ctype: str, cookie: str | None = None, extra: dict | None = None) -> None:
        self.send_response(status)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store" if not ctype.startswith("audio/") else "private, max-age=3600")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("X-Frame-Options", "DENY")
        self.send_header("Referrer-Policy", "no-referrer")
        for h, v in (extra or {}).items():
            self.send_header(h, v)
        if cookie is not None:
            self.send_header("Set-Cookie", cookie)
        self.end_headers()
        if self.command != "HEAD":
            self.wfile.write(body)

    def json(self, status: int, data, cookie: str | None = None) -> None:
        self.send(status, json.dumps(data).encode(), "application/json", cookie)

    def session(self) -> tuple[dict, dict] | None:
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

    def do_HEAD(self):
        self.do_GET()

    def do_GET(self):
        path = urllib.parse.urlparse(self.path).path
        if path == f"{PREFIX}/healthz":
            return self.send(200, b"ok", "text/plain")
        if path in (PREFIX or "/", f"{PREFIX}/"):
            s = self.session()
            page = {"annotator": "annotator.html", "reviewer": "reviewer.html", "admin": "admin.html"}[s[1]["role"]] if s else "login.html"
            return self.send(200, (ROOT / "pages" / page).read_bytes(), "text/html; charset=utf-8")
        if path == f"{PREFIX}/review":
            s = self.session()
            if not s or s[1]["role"] not in ("reviewer", "admin"):
                return self.send(302, b"", "text/plain", extra={"Location": f"{PREFIX}/"})
            return self.send(200, (ROOT / "pages" / "reviewer.html").read_bytes(), "text/html; charset=utf-8")
        if path.startswith(f"{PREFIX}/audio/"):
            if not self.session():
                return self.send(401, b"sign in", "text/plain")
            return self.audio(path.rsplit("/", 1)[-1])
        s = self.session()
        if path.startswith(f"{PREFIX}/api/") and not s:
            return self.json(401, {"error": "not signed in"})
        _, k = s if s else (None, None)
        with lock:
            if path == f"{PREFIX}/api/me":
                if k["role"] == "annotator":
                    return self.json(200, annotator_view(k))
                if k["role"] == "reviewer":
                    return self.json(200, reviewer_view(k))
                return self.json(200, admin_view(k))
            if path == f"{PREFIX}/api/clips" and k["role"] in ("reviewer", "admin"):
                return self.json(200, {"clips": STATE["clips"]})
            if path == f"{PREFIX}/api/review-all" and k["role"] == "admin":
                return self.json(200, reviewer_view(k))
            if path in (f"{PREFIX}/api/export.json", f"{PREFIX}/api/export.csv") and k["role"] == "admin":
                rows = export_rows()
                if path.endswith(".json"):
                    return self.send(200, json.dumps(rows, indent=1).encode(), "application/json",
                                     extra={"Content-Disposition": "attachment; filename=eq-annotations.json"})
                buf = io.StringIO()
                if rows:
                    w = csv.DictWriter(buf, fieldnames=list(rows[0]))
                    w.writeheader()
                    w.writerows(rows)
                return self.send(200, buf.getvalue().encode(), "text/csv; charset=utf-8",
                                 extra={"Content-Disposition": "attachment; filename=eq-annotations.csv"})
        self.send(404, b"Not found", "text/plain")

    def audio(self, name: str):
        if not re.fullmatch(r"[A-Za-z0-9_-]+\.mp3", name or ""):
            return self.send(404, b"Not found", "text/plain")
        f = STATE["set"] / "audio" / name
        if not f.is_file():
            return self.send(404, b"Not found", "text/plain")
        data = f.read_bytes()
        rng = re.fullmatch(r"bytes=(\d*)-(\d*)", self.headers.get("Range", ""))
        if rng and (rng.group(1) or rng.group(2)):
            if rng.group(1):
                a = int(rng.group(1)); b = int(rng.group(2)) if rng.group(2) else len(data) - 1
            else:
                a = max(0, len(data) - int(rng.group(2))); b = len(data) - 1
            b = min(b, len(data) - 1)
            if a > b:
                return self.send(416, b"", "audio/mpeg", extra={"Content-Range": f"bytes */{len(data)}"})
            return self.send(206, data[a:b + 1], "audio/mpeg",
                             extra={"Content-Range": f"bytes {a}-{b}/{len(data)}", "Accept-Ranges": "bytes"})
        self.send(200, data, "audio/mpeg", extra={"Accept-Ranges": "bytes"})

    def do_POST(self):
        path = urllib.parse.urlparse(self.path).path
        if not self.same_origin():
            return self.json(403, {"error": "wrong origin"})
        data = self.body()
        if data is None:
            return self.json(400, {"error": "bad request"})
        if path == f"{PREFIX}/api/login":
            return self.login(data)
        if path == f"{PREFIX}/api/logout":
            return self.json(200, {}, f"{COOKIE}=; Path={PREFIX}/; Max-Age=0; HttpOnly; Secure; SameSite=Strict")
        s = self.session()
        if not s:
            return self.json(401, {"error": "not signed in"})
        sess, k = s
        if path == f"{PREFIX}/api/answer" and k["role"] == "annotator":
            return self.answer(sess, k, data)
        if path == f"{PREFIX}/api/review" and k["role"] in ("reviewer", "admin"):
            return self.review(k, data)
        self.json(404, {"error": "not found"})

    def login(self, data: dict):
        ip = self.client_ip()
        with lock:
            recent = [t for t in login_fails.get(ip, []) if t > time.time() - LOGIN_WINDOW]
            login_fails[ip] = recent
        if len(recent) >= LOGIN_FAILS:
            return self.json(429, {"error": "too many tries"})
        name = re.sub(r"[\x00-\x1f\x7f]", "", str(data.get("name", ""))).strip()[:60]
        h = key_hash(str(data.get("key", ""))[:80])
        with lock:
            keys = load_keys()
            k = next((x for x in keys if hmac.compare_digest(x["hash"], h)), None)
            if not name or not k or not key_usable(k):
                login_fails.setdefault(ip, []).append(time.time())
                return self.json(401, {"error": "invalid key"})
            k["last_name"] = name
            k["last_login"] = utcnow()
            save_keys(keys)
        s = {"k": k["id"], "n": name, "iat": int(time.time())}
        cookie = f"{COOKIE}={sign(s)}; Path={PREFIX}/; Max-Age={SESSION_DAYS * 86400}; HttpOnly; Secure; SameSite=Strict"
        self.json(200, {"role": k["role"]}, cookie)

    def answer(self, sess: dict, k: dict, data: dict):
        cid = str(data.get("clip", ""))
        if cid not in load_assign().get(k["id"], []) or cid not in STATE["clips"]:
            return self.json(403, {"error": "not your clip"})
        raw = data.get("answers") if isinstance(data.get("answers"), dict) else {}
        ans = {f: (str(v)[:2000] if isinstance(v, str) else v) for f, v in raw.items()
               if f in ANSWER_FIELDS and isinstance(v, (str, bool, int, float))}
        with lock:
            if item_status(k["id"], cid) == "approved":
                return self.json(409, {"error": "already approved"})
            prev = STATE["answers"].get((k["id"], cid))
            rec = {"annotator": k["id"], "clip": cid, "name": sess["n"], "ts": utcnow(), "answers": ans}
            done = complete(STATE["clips"][cid], ans)
            was = prev and complete(STATE["clips"][cid], prev["answers"])
            # A (re)submission time, so a review older than the latest answer counts as stale.
            rec["submitted_ts"] = rec["ts"] if done and (not was or prev["answers"] != ans) else (prev or {}).get("submitted_ts", rec["ts"])
            append(ANSWERS, rec)
            STATE["answers"][(k["id"], cid)] = rec
            return self.json(200, {"status": item_status(k["id"], cid)})

    def review(self, k: dict, data: dict):
        ann, cid = str(data.get("annotator", "")), str(data.get("clip", ""))
        decision = data.get("decision")
        note = re.sub(r"[\x00-\x08\x0b-\x1f\x7f]", "", str(data.get("note", ""))).strip()[:1000]
        if decision not in ("approve", "reject"):
            return self.json(400, {"error": "decision must be approve or reject"})
        if decision == "reject" and not note:
            return self.json(400, {"error": "a rejection needs a note for the annotator"})
        with lock:
            a = find_key(ann)
            if not a or a["role"] != "annotator":
                return self.json(403, {"error": "not an annotator"})
            if (ann, cid) not in STATE["answers"] or item_status(ann, cid) not in REVIEWABLE:
                return self.json(404, {"error": "no submitted answer to review"})
            if a.get("test") and k["role"] != "admin":
                return self.json(403, {"error": "not an annotator"})
            rec = {"annotator": ann, "clip": cid, "reviewer": k["id"], "decision": decision, "note": note, "ts": utcnow()}
            append(REVIEWS, rec)
            STATE["reviews"][(ann, cid)] = rec
            return self.json(200, {"status": item_status(ann, cid)})


# ---- CLI -------------------------------------------------------------------------------------

def cmd_key(args) -> None:
    keys = load_keys()
    if args.action == "add":
        if args.role == "annotator" and args.reviewer and not any(x["id"] == args.reviewer and x["role"] == "reviewer" for x in keys):
            raise SystemExit(f"no reviewer key {args.reviewer}")
        raw = secrets.token_hex(10)
        key = "-".join(raw[i:i + 4] for i in range(0, 20, 4))
        kid = {"annotator": "a", "reviewer": "r", "admin": "x"}[args.role] + secrets.token_hex(3)
        keys.append({"id": kid, "hash": key_hash(key), "role": args.role, "label": args.label,
                     "reviewer": args.reviewer if args.role == "annotator" else None, "created": utcnow(),
                     "expires": int(time.time() + args.days * 86400) if args.days else None, "revoked": False})
        save_keys(keys)
        print(f"{kid}  {args.role}  {args.label}  access key: {key}")
        print("Shown once. Send it privately. Sign in at the site's address with a name and this key.")
        if args.role == "annotator":
            print("Then run `python3 annotate.py assign` so they get clips.")
    elif args.action == "list":
        for x in keys:
            state = "revoked" if x.get("revoked") else ("expired" if not key_usable(x) else "active")
            extra = f" reviewer={x['reviewer']}" if x.get("reviewer") else ""
            print(f"{x['id']}  {state:<8} {x['role']:<9} {x['label']}{extra}")
    elif args.action == "revoke":
        x = next((x for x in keys if x["id"] == args.key_id), None)
        if not x:
            raise SystemExit(f"no key {args.key_id}")
        x["revoked"] = True
        save_keys(keys)
        print(f"revoked {x['id']} ({x['role']} {x['label']})")
    elif args.action == "tag":
        a = next((x for x in keys if x["id"] == args.annotator and x["role"] == "annotator"), None)
        r = next((x for x in keys if x["id"] == args.reviewer and x["role"] == "reviewer"), None)
        if not a or not r:
            raise SystemExit("need an annotator key id and a reviewer key id")
        a["reviewer"] = r["id"]
        save_keys(keys)
        print(f"{a['label']} ({a['id']}) -> reviewer {r['label']} ({r['id']})")


def cmd_assign(args) -> None:
    """Deal clips to annotators: each clip to its target number of different annotators (--per-clip, or the
    per-clip override in --counts), balanced, with clip types, scenarios and models spread evenly across people;
    each annotator gets their clips in their own random order.

    Re-runnable: clips an annotator has already answered (any saved answer) stay with them and count toward the
    clip's target; only the rest is (re)dealt. --exclude'd annotators keep their current list untouched and get
    nothing new (e.g. a test key). --sample N instead gives every annotator N clips spread across the set (trial)."""
    load_set(Path(args.set))
    replay()
    excluded = set(args.exclude or [])
    prev = load_assign()
    anns = [x["id"] for x in load_keys() if x["role"] == "annotator" and key_usable(x) and x["id"] not in excluded]
    if not anns:
        raise SystemExit("no active annotator keys")
    clips = STATE["order"]
    if args.sample:
        out = {a: v for a, v in prev.items() if a in excluded}
        step = max(1, len(clips) // args.sample)
        for i, a in enumerate(anns):
            out[a] = [clips[(i + j * step) % len(clips)] for j in range(args.sample)]
        ASSIGN.write_text(json.dumps(out, indent=1))
        print(f"trial: {len(anns)} annotators, {args.sample} clips each")
        return
    target = {c: args.per_clip for c in clips}
    if args.counts:
        over = json.loads(Path(args.counts).read_text())
        for c, n in over.get("counts", over).items():
            if c in target:
                target[c] = int(n)
    load = {a: [] for a in anns}
    count = Counter()
    for (ann, cid) in STATE["answers"]:          # answered clips stay with their annotator
        if ann in load and cid in target and cid not in load[ann]:
            load[ann].append(cid)
            count[cid] += 1
    rng = random.Random(args.seed)
    # One slot per missing annotation. Multi-annotator clips first, then single emotional, then neutral; each
    # slot goes to whoever is furthest below an even share, then has the fewest clips of that scenario, then of
    # that model, so loads, scenarios, models and clip types all come out spread evenly across people.
    private = json.loads((STATE["set"] / "key.json").read_text()) if (STATE["set"] / "key.json").exists() else {}
    model = {c: private.get(c, {}).get("model", "") for c in clips}
    scen = {c: STATE["clips"][c].get("title", "") for c in clips}
    group = {c: 0 if target[c] > 1 else 1 if STATE["clips"][c].get("clip_type", "emotional") == "emotional" else 2 for c in clips}
    slots = [c for c in clips for _ in range(max(0, min(target[c], len(anns)) - count[c]))]
    rng.shuffle(slots)
    slots.sort(key=lambda c: group[c])
    total = len(slots) + sum(len(v) for v in load.values())
    cap = -(-total // len(anns))                  # ceil: nobody gets more than an even share
    by_scen = {a: Counter(scen[c] for c in load[a]) for a in anns}
    by_model = {a: Counter(model[c] for c in load[a]) for a in anns}
    by_group = {a: Counter(group[c] for c in load[a]) for a in anns}
    tie = {a: rng.random() for a in anns}
    for c in slots:
        free = [a for a in anns if c not in load[a]]
        if not free:
            raise SystemExit(f"clip {c} wants more annotators than there are")
        a = min(free, key=lambda x: (len(load[x]) >= cap, by_group[x][group[c]], by_scen[x][scen[c]],
                                     by_model[x][model[c]], len(load[x]), tie[x]))
        load[a].append(c)
        count[c] += 1
        by_scen[a][scen[c]] += 1; by_model[a][model[c]] += 1; by_group[a][group[c]] += 1
    out = {a: v for a, v in prev.items() if a in excluded}
    for a, ids in load.items():
        ids = list(ids)
        random.Random(f"{args.seed}:{a}").shuffle(ids)
        out[a] = ids
    ASSIGN.write_text(json.dumps(out, indent=1))
    short = [c for c in clips if count[c] < min(target[c], len(anns))]
    sizes = {a: len(load[a]) for a in anns}
    print(f"{len(clips)} clips, {sum(count.values())} annotations over {len(anns)} annotators "
          f"({min(sizes.values())}-{max(sizes.values())} each); {sum(1 for c in clips if target[c] > 1)} clips with >1 annotator"
          + (f"; {len(short)} clips SHORT of their target" if short else "") + (f"; kept {sorted(excluded)} as they were" if excluded else ""))


def cmd_status(args) -> None:
    load_set(Path(args.set))
    replay()
    for x in load_keys():
        if x["role"] == "annotator":
            s = stats_for(x["id"])
            print(f"{x['id']} {x['label']:<22} {s['assigned']:>4} assigned  {s['submitted']:>4} submitted  "
                  f"{s['approved']:>4} approved  {s['rejected']:>4} rejected  {s['in progress']:>3} in progress  reviewer={x.get('reviewer')}")
        else:
            print(f"{x['id']} {x['label']:<22} {x['role']}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--set", default=str(Path.home() / "annotate-data" / "annotate-v1"), help="clip set directory")
    ap.add_argument("--state", default=str(ROOT / "service-data"), help="keys, assignments and answers")
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--host", default="0.0.0.0")
    r.add_argument("--port", type=int, default=8100)
    r.add_argument("--prefix", default="", help='mount path, e.g. /annotate (default: site root)')
    k = sub.add_parser("key")
    ks = k.add_subparsers(dest="action", required=True)
    ka = ks.add_parser("add")
    ka.add_argument("--role", choices=ROLES, required=True)
    ka.add_argument("--label", required=True)
    ka.add_argument("--reviewer", help="reviewer key id (kept for reference; every reviewer sees every annotator)")
    ka.add_argument("--days", type=int, default=30)
    ks.add_parser("list")
    kr = ks.add_parser("revoke")
    kr.add_argument("key_id")
    kt = ks.add_parser("tag")
    kt.add_argument("annotator")
    kt.add_argument("reviewer")
    a = sub.add_parser("assign")
    a.add_argument("--per-clip", type=int, default=3)
    a.add_argument("--seed", default="eq-annotate-v1")
    a.add_argument("--sample", type=int, default=0, help="trial: N clips per annotator instead of --per-clip")
    a.add_argument("--counts", help='JSON file of per-clip annotator counts that differ from --per-clip: {"counts": {"A001": 2}}')
    a.add_argument("--exclude", action="append", help="annotator key id to leave as it is (repeatable)")
    sub.add_parser("status")
    args = ap.parse_args()
    set_state(Path(args.state))
    ensure_data()
    if args.cmd == "key":
        return cmd_key(args)
    if args.cmd == "assign":
        return cmd_assign(args)
    if args.cmd == "status":
        return cmd_status(args)
    global PREFIX
    PREFIX = args.prefix.rstrip("/")
    load_set(Path(args.set))
    replay()
    srv = ThreadingHTTPServer((args.host, args.port), Handler)
    print(f"annotate on {args.host}:{args.port} {PREFIX}/  set {args.set}: {len(STATE['clips'])} clips", file=sys.stderr)
    srv.serve_forever()


if __name__ == "__main__":
    main()
