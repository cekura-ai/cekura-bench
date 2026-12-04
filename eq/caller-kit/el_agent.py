"""Assemble an ElevenLabs agent config from Jake's base config and one of our domain prompts.

    python3 el_agent.py financial-services cascaded-default "Northfield Bank (EQ, cascade)"
    python3 el_agent.py financial-services realtime-mini "Northfield Bank (EQ, realtime mini)"

Writes out/agents/<domain>-<base>.json and prints the request that creates the
agent. Nothing is sent from here: creating agents is a separate, deliberate step. Agents live in the
ElevenLabs benchmarks workspace (key ELEVENLABS_BENCH_API_KEY in ~/cekura-bench/.env), which keeps
conversation audio; the other workspace has zero data retention and can't run Realtime models.
The base configs are ElevenLabs' recommendation, used exactly as given. Only the
name, prompt and first message are added.
"""
import copy
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def load_prompt(domain: str) -> tuple[str, str]:
    text = (ROOT / "agents" / f"{domain}.md").read_text()
    prompt = re.search(r"## Prompt\s+```text\n(.*?)```", text, re.S).group(1).strip()
    first = re.search(r'\*\*First message \(inbound\):\*\* "(.*?)"', text).group(1)
    return prompt, first


def main(domain: str, base: str, name: str) -> None:
    config = json.loads((ROOT / "agents" / "elevenlabs" / f"base-{base}.json").read_text())
    prompt, first = load_prompt(domain)
    payload = copy.deepcopy(config)
    payload["name"] = name
    agent = payload["conversation_config"]["agent"]
    agent["prompt"]["prompt"] = prompt
    agent["first_message"] = first
    # Jake's export carries the realtime model inside the prompt block, but the agents API reads
    # it from conversation_config.realtime_model and silently drops it elsewhere.
    realtime = agent["prompt"].pop("realtime_model", None)
    if realtime:
        payload["conversation_config"]["realtime_model"] = realtime
    out = ROOT / "out" / "agents" / f"{domain}-{base}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, indent=2) + "\n")
    print(f"wrote {out}")
    print("to create it (not run):")
    print(f'  curl -s -X POST https://api.elevenlabs.io/v1/convai/agents/create '
          f'-H "xi-api-key: $ELEVENLABS_BENCH_API_KEY" -H "Content-Type: application/json" --data @{out}')


if __name__ == "__main__":
    main(*sys.argv[1:4])
