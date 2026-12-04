"""Sync the ElevenLabs agents with the single prompt/tool source the Pipecat harness uses.

    /home/ubuntu/vocera.backend/.venv/bin/python el_sync.py            # dry run: show what would change
    /home/ubuntu/vocera.backend/.venv/bin/python el_sync.py --apply    # back up, then update

For each ElevenLabs agent:
  - prompt = agents/<domain>.md "## Prompt" block + blank line + agents/shared-rules.txt
    (exactly how the harness builds it: f"{prompt.rstrip()}\\n\\n{SHARED_RULES}");
  - first message from the same .md;
  - one webhook tool per entry in out/definitions/<definition>/tool-definitions.json, calling the
    relay's mock endpoint https://eq.sbx.cekura.ai/mock/<secret>/<definition>/<tool>, which answers
    from the same mock-tools.json with the harness's own MockToolServer;
  - the end_call system tool stays as it is.
Run export_harness_defs.py first so out/definitions/ is current.

Tool IDs are kept in out/agents/el-tools.json so re-runs update tools in place.
Backups of every agent go to out/agents/backup/<name>-<agent>-before-sync-<utc>.json.
Never prints keys or the mock secret.
"""
import argparse
import json
import re
import time
import urllib.error
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent
ENV = Path.home() / "cekura-bench" / ".env"
DEFS = ROOT / "out" / "definitions"
TOOLS_STATE = ROOT / "out" / "agents" / "el-tools.json"
BACKUP = ROOT / "out" / "agents" / "backup"
MOCK_BASE = "https://eq.sbx.cekura.ai/mock"

# ElevenLabs agent -> (domain prompt, harness definition whose tools it gets)
AGENTS = {
    "bank-mini": ("agent_1601m8rsqd83e9xt1hp8y3f71ebj", "financial-services", "northfield-bank"),
    "bank-cascade": ("agent_8301m8vzm4wdfwzs7twvyrj4zsd8", "financial-services", "northfield-bank"),
    "healthcare-mini": ("agent_7001m90ehb69epkvhz70bz3gexaq", "healthcare", "riverside-medical"),
    "sales-mini": ("agent_5001m90ejv74fc6td6hc8vm1g6kr", "sales", "brightline-sales"),
    # One assistant agent for every context ({{call_context}} is a dynamic variable here);
    # all ava-assistant-* definitions share the same tool files.
    "assistant-mini": ("agent_9601m90ejxafeh9ab4j02hx7dhxv", "personal-assistant", "ava-assistant-inbound"),
    # Cascade versions of the new domains (copies of the bank cascade, Jake's cascaded-default), 4 Dec.
    "healthcare-cascade": ("agent_7301m90kjjhneadvyes5psywm46j", "healthcare", "riverside-medical"),
    "sales-cascade": ("agent_1201m90kjp12fadsv3q1vyqvrrjs", "sales", "brightline-sales"),
    "assistant-cascade": ("agent_7501m90kjt6efgxrj8s7tvwpm48w", "personal-assistant", "ava-assistant-inbound"),
}


def env(name: str) -> str:
    for line in ENV.read_text().splitlines():
        if line.startswith(name + "="):
            return line.split("=", 1)[1].strip().strip('"').strip("'")
    raise SystemExit(f"{name} not set")


KEY = env("ELEVENLABS_BENCH_API_KEY")


def el(method: str, path: str, body=None):
    req = urllib.request.Request("https://api.elevenlabs.io" + path, method=method,
                                 data=json.dumps(body).encode() if body is not None else None,
                                 headers={"xi-api-key": KEY, "Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=60) as r:
            raw = r.read()
            return json.loads(raw) if raw else {}
    except urllib.error.HTTPError as e:
        raise SystemExit(f"ElevenLabs {method} {path}: {e.code} {e.read()[:400]!r}")


def load_prompt(domain: str) -> tuple[str, str]:
    text = (ROOT / "agents" / f"{domain}.md").read_text()
    prompt = re.search(r"## Prompt\s+```text\n(.*?)```", text, re.S).group(1).strip()
    first = re.search(r'\*\*First message[^*]*:\*\*\s*"(.*?)"', text, re.S).group(1)
    shared = (ROOT / "agents" / "shared-rules.txt").read_text()
    return f"{prompt.rstrip()}\n\n{shared}", " ".join(first.split())


def property_schema(name: str, schema: dict) -> dict:
    """JSON-schema property -> ElevenLabs webhook body property (flat types only)."""
    t = schema.get("type", "string")
    if isinstance(t, list):
        t = next((x for x in t if x != "null"), "string")
    if t not in ("string", "number", "integer", "boolean"):
        raise SystemExit(f"property {name}: type {t!r} can't be a flat ElevenLabs webhook parameter")
    out = {"type": t, "description": schema.get("description") or name.replace("_", " ")}
    if schema.get("enum"):
        out["enum"] = [str(v) for v in schema["enum"]] if t == "string" else schema["enum"]
    return out


def webhook_tool(definition: str, tool: dict, secret: str) -> dict:
    params = tool.get("parameters") or {}
    props = {k: property_schema(k, v) for k, v in (params.get("properties") or {}).items()}
    # Not shown to the model: ElevenLabs fills it in, so the mock log can be tied to the call.
    props["conversation_id"] = {"type": "string", "dynamic_variable": "system__conversation_id", "description": ""}
    return {"tool_config": {
        "type": "webhook", "name": tool["name"], "description": tool.get("description", ""),
        "response_timeout_secs": 20,
        "api_schema": {"url": f"{MOCK_BASE}/{secret}/{definition}/{tool['name']}", "method": "POST",
                       "request_body_schema": {"type": "object", "description": f"Arguments for {tool['name']}",
                                               "properties": props, "required": list(params.get("required") or [])}},
    }}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--apply", action="store_true")
    ap.add_argument("--only", action="append", default=[], help="agent name(s) from AGENTS")
    args = ap.parse_args()
    secret = (ROOT / "service-data" / "mock-token").read_text().strip()
    state = json.loads(TOOLS_STATE.read_text()) if TOOLS_STATE.exists() else {}
    stamp = time.strftime("%Y%m%dT%H%M%SZ", time.gmtime())
    for name, (agent_id, domain, definition) in AGENTS.items():
        if args.only and name not in args.only:
            continue
        prompt, first = load_prompt(domain)
        tools = json.loads((DEFS / definition / "tool-definitions.json").read_text())
        current = el("GET", f"/v1/convai/agents/{agent_id}")
        cp = current["conversation_config"]["agent"]["prompt"]
        same_prompt = cp.get("prompt") == prompt
        same_first = current["conversation_config"]["agent"].get("first_message") == first
        print(f"{name:16} prompt {'same' if same_prompt else 'CHANGE'}  first {'same' if same_first else 'CHANGE'}  "
              f"tools {len(tools)} ({', '.join(t['name'] for t in tools) or 'none'})")
        if not args.apply:
            continue
        BACKUP.mkdir(parents=True, exist_ok=True)
        (BACKUP / f"{name}-{agent_id}-before-sync-{stamp}.json").write_text(json.dumps(current, indent=1))
        # Tools: shared per definition, so both bank agents use the same tool objects.
        ids = state.setdefault(definition, {})
        wanted = {t["name"] for t in tools}
        for t in tools:
            body = webhook_tool(definition, t, secret)
            if t["name"] in ids:
                el("PATCH", f"/v1/convai/tools/{ids[t['name']]}", body)
            else:
                ids[t["name"]] = el("POST", "/v1/convai/tools", body)["id"]
        for stale in set(ids) - wanted:
            ids.pop(stale)
        TOOLS_STATE.parent.mkdir(parents=True, exist_ok=True)
        TOOLS_STATE.write_text(json.dumps(state, indent=1))
        patch = {"conversation_config": {"agent": {"first_message": first,
                                                   "prompt": {"prompt": prompt, "tool_ids": [ids[t["name"]] for t in tools]}}}}
        el("PATCH", f"/v1/convai/agents/{agent_id}", patch)
        after = el("GET", f"/v1/convai/agents/{agent_id}")["conversation_config"]["agent"]
        ok = (after["prompt"]["prompt"] == prompt and after.get("first_message") == first
              and sorted(after["prompt"].get("tool_ids") or []) == sorted(ids[t["name"]] for t in tools)
              and bool((after["prompt"].get("built_in_tools") or {}).get("end_call")))
        print(f"{'':16} applied: {'ok' if ok else 'MISMATCH - check the agent'}")


if __name__ == "__main__":
    main()
