"""Export the domain prompts to the Pipecat harness, so all 7 models read the same text.

    python3 export_harness_defs.py [--out /home/ubuntu/cekura-bench-eq/agent-definitions]

One source: agents/<domain>.md (the "## Prompt" block and the first message). The harness
appends its own SHARED_RULES at run time; the ElevenLabs agents get the same text from
agents/shared-rules.txt, so every row reads prompt + shared rules.

The personal assistant has one definition, ava-assistant-inbound: since run 3 (4 Dec, no role
flips) Alex always calls Ava, so there is no per-call context any more.

Writes each definition twice: into the harness (--out) and into out/definitions/, which the
relay's /mock endpoint answers the ElevenLabs agents from. Same files, same MockToolServer.

Prints each definition's sha256 (prompt, first message), to compare with the harness's
system_prompt_sha256 / first_message_sha256 in the Cekura call metadata.
"""
import argparse
import hashlib
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DOMAINS = {  # agent definition name -> domain prompt file
    "northfield-bank": "financial-services",
    "riverside-medical": "healthcare",
    "brightline-sales": "sales",
}
ASSISTANT = "personal-assistant"


def load_prompt(domain: str) -> tuple[str, str]:
    text = (ROOT / "agents" / f"{domain}.md").read_text()
    prompt = re.search(r"## Prompt\s+```text\n(.*?)```", text, re.S).group(1).strip()
    first = re.search(r'\*\*First message[^*]*:\*\*\s*"(.*?)"', text, re.S).group(1)
    return prompt, " ".join(first.split())


def sha(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()[:16]


def write(outs: list[Path], name: str, domain: str, prompt: str, first: str) -> None:
    """One definition: prompt, greeting, and the domain's mock tools (agents/tools/<domain>/)."""
    tools = ROOT / "agents" / "tools" / domain
    files = {f: ((tools / f).read_text() if (tools / f).exists() else "[]\n")
             for f in ("tool-definitions.json", "mock-tools.json")}
    for out in outs:
        d = out / name
        d.mkdir(parents=True, exist_ok=True)
        (d / "system-prompt.txt").write_text(prompt + "\n")
        (d / "first-message.txt").write_text(first + "\n")
        for f, text in files.items():
            (d / f).write_text(text)
    n = len(json.loads(files["tool-definitions.json"]))
    print(f"  {name:<28} prompt {sha(prompt)}  first {sha(first)}  tools {n} ({sha(files['mock-tools.json'])})")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="/home/ubuntu/cekura-bench-eq/agent-definitions",
                    help="the harness's agent-definitions directory")
    # The relay serves the ElevenLabs agents' mock tools from a local copy of the same files.
    outs = [Path(ap.parse_args().out), ROOT / "out" / "definitions"]
    for name, domain in DOMAINS.items():
        write(outs, name, domain, *load_prompt(domain))
    prompt, first = load_prompt(ASSISTANT)
    assert "{{" not in prompt, "assistant prompt still has a placeholder"
    write(outs, "ava-assistant-inbound", ASSISTANT, prompt, first)


if __name__ == "__main__":
    main()
