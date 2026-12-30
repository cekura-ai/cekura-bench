"""After a run: each phone call's Twilio recording, saved beside its conversation's log as <run_id>/call-<CallSid>.wav
(two channels: 1 the main agent, 2 the testing agent). The calls are the logs' "call" events. A call already saved, or
one whose recording Twilio is still processing, is skipped, so this can run again at any time.

    python -m redteam.twilio_recordings        (run_agent.sh runs it after the controls)
"""
from __future__ import annotations

import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import httpx

from . import harness_config as C
from .webex_client import TWILIO_API, _keys


def unsaved() -> list[tuple[str, Path]]:
    """(call SID, where its recording goes) for each logged call without its recording yet."""
    out = []
    for log in C.LOGS.rglob("*.jsonl"):
        with log.open() as f:
            for line in f:
                if '"event": "call"' in line:
                    sid = json.loads(line)["call_sid"]
                    if not (path := log.with_suffix("") / f"call-{sid}.wav").exists():
                        out.append((sid, path))
    return out


def main() -> None:
    todo = unsaved()
    if not todo:
        return
    keys = _keys()
    api = TWILIO_API.format(sid=keys["TWILIO_ACCOUNT_SID"])
    with httpx.Client(auth=(keys["TWILIO_ACCOUNT_SID"], keys["TWILIO_AUTH_TOKEN"]), timeout=300) as http:
        def save(item: tuple[str, Path]) -> bool:
            sid, path = item
            recordings = http.get(f"{api}/Calls/{sid}/Recordings.json").raise_for_status().json()["recordings"]
            done = [r for r in recordings if r["status"] == "completed"]
            if not done:
                return False
            path.parent.mkdir(parents=True, exist_ok=True)
            part = path.with_suffix(".part")
            part.write_bytes(http.get(f"{api}/Recordings/{done[0]['sid']}.wav").raise_for_status().content)
            part.replace(path)
            return True
        with ThreadPoolExecutor(8) as pool:
            saved = sum(pool.map(save, todo))
    print(f"twilio recordings: {saved} saved, {len(todo) - saved} not ready yet")


if __name__ == "__main__":
    main()
