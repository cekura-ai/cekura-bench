"""Write batches/eq-full-set.json: the full set for 20 human callers (Atul, 4 Dec).

    python3 make_full_set_batch.py            # writes the batch and prints the allocation

20 scenarios x 7 models x 2 calls = 280 calls; 20 callers x 14 calls.
- Each caller gets 4 scenarios, one per domain, on 4, 4, 3 and 3 different models (14 calls).
- Each scenario's 14 calls go to 4 callers (4 + 4 + 3 + 3), and the 2 calls of every
  scenario-model pair are made by 2 different callers.
- A caller does one scenario's calls back to back (models in random order); the order of their
  4 scenarios is random too. Each model is a caller's first take, and last take, of a script
  about equally often (11-12 times out of 80).
- Options are plain numbers (scenario index * 7 + model index + 1), so call codes don't show
  the model. Fixed seed, so the file can be regenerated exactly.
"""
import json
import random
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent
SEED = 20261204
N_CALLERS = 20
DOMAINS = {
    "fs": ("financial-services", "northfield-bank", ["fs1-suspicious-charges", "fs2-charged-twice", "fs3-joint-card", "fs4-loan-approved", "fs5-worn-card"]),
    "hc": ("healthcare", "riverside-medical", ["hc1-test-results", "hc2-appointment-friday", "hc3-surgery-cancelled", "hc4-twins-scan", "hc5-check-up"]),
    "sl": ("sales", "brightline-sales", ["sl1-eager-lead", "sl2-take-me-off", "sl3-sceptic", "sl4-account-holder-died", "sl5-prospect-questions"]),
    "pa": ("personal-assistant", "ava-assistant-inbound", ["pa1-table-saturday", "pa2-near-miss", "pa3-cancel-rome-trip", "pa4-third-bad-order", "pa5-book-haircut"]),
}
# ElevenLabs agent per (domain, model); the same ids as el_sync.py.
EL = {("fs", "em"): "agent_1601m8rsqd83e9xt1hp8y3f71ebj", ("fs", "ec"): "agent_8301m8vzm4wdfwzs7twvyrj4zsd8",
      ("hc", "em"): "agent_7001m90ehb69epkvhz70bz3gexaq", ("hc", "ec"): "agent_7301m90kjjhneadvyes5psywm46j",
      ("sl", "em"): "agent_5001m90ejv74fc6td6hc8vm1g6kr", ("sl", "ec"): "agent_1201m90kjp12fadsv3q1vyqvrrjs",
      ("pa", "em"): "agent_9601m90ejxafeh9ab4j02hx7dhxv", ("pa", "ec"): "agent_7501m90kjt6efgxrj8s7tvwpm48w"}
MODELS = [  # (short, name, pipecat s2s_provider, model id) ; ElevenLabs rows have no provider
    ("rt", "GPT Realtime 2.1", "openai-realtime", "gpt-realtime-2.1"),
    ("gl", "GPT-Live 1.1", "gpt-live", "gpt-live-1.1"),
    ("gk", "Grok Voice 3.0", "grok-realtime", "grok-voice-3.0"),
    ("gm", "Gemini 3.8 Live", "gemini-live", "models/gemini-3.8-live-extended-thinking"),
    ("ph", "Phonic 1.1", "phonic", "phonic-1.1"),
    ("em", "EL Realtime Mini", None, None),
    ("ec", "EL cascade", None, None),
]


def draw(rng, cols):
    plan = {c: [] for c in range(N_CALLERS)}  # caller -> [(scenario, [model shorts])]
    for d in DOMAINS:
        fours = rng.sample(cols[d], len(cols[d]))
        threes = rng.sample([c for c in range(N_CALLERS) if c not in cols[d]], N_CALLERS // 2)
        for i, scen in enumerate(DOMAINS[d][2]):
            m = [x[0] for x in MODELS]
            rng.shuffle(m)
            # 14 calls = every model twice; the two calls of a model go to different callers.
            slots = [m[0:4], m[4:7] + [m[0]], m[1:4], m[4:7]]
            for caller, models in zip([fours[2 * i], fours[2 * i + 1], threes[2 * i], threes[2 * i + 1]], slots):
                plan[caller].append((scen, rng.sample(models, len(models))))

    return plan


def main() -> None:
    rng = random.Random(SEED)
    src = json.loads((ROOT / "batches" / "relay-test.json").read_text())  # the approved cover text
    links, options, opt_of = {}, {}, {}
    scenarios = [s for d in DOMAINS for s in DOMAINS[d][2]]
    for si, scen in enumerate(scenarios):
        dom = scen[:2]
        for mi, (short, name, prov, model) in enumerate(MODELS):
            key = f"{dom}-{short}"
            if key not in links:
                links[key] = ({"provider": "elevenlabs", "agent_id": EL[(dom, short)]} if prov is None else
                              {"provider": "pipecat-cloud", "s2s_provider": prov, "model": model,
                               "agent_dir": DOMAINS[dom][1]})
            opt = str(si * 7 + mi + 1)
            options[opt] = {"scenario": scen, "variant": "scripted", "link": key,
                            "label": f"{scen.split('-')[0].upper()} on {name}"}
            opt_of[(scen, short)] = opt

    # The redesigned PA1 (8 Dec): new options 141-147, one per model, used by the redo callers.
    # PA1's original options (106-112) stay, so the first round's recordings keep their codes.
    for mi, (short, name, prov, model) in enumerate(MODELS):
        options[str(141 + mi)] = {"scenario": "pa1-celebration", "variant": "scripted", "link": f"pa-{short}",
                                  "label": f"PA1v2 on {name}"}

    # Which callers take a 4-model or a 3-model slot in each domain: each domain column has ten 4s,
    # and each caller (row) has exactly two 4s. Shuffle a valid pattern.
    # Row r takes its 4s in domains r % 4 and (r + 1) % 4: every domain then has ten 4s and every
    # caller two. Callers are shuffled onto rows.
    doms = list(DOMAINS)
    rows = rng.sample(range(N_CALLERS), N_CALLERS)
    cols = {d: [] for d in doms}
    for r, caller in enumerate(rows):
        for d in (doms[r % 4], doms[(r + 1) % 4]):
            cols[d].append(caller)
    assert all(len(v) == N_CALLERS // 2 for v in cols.values())

    # No caller gets more than one control or more than two tone-only scenarios: retry the draw.
    CONTROL = {"fs5-worn-card", "hc5-check-up", "sl5-prospect-questions", "pa5-book-haircut"}
    TONE = {"fs3-joint-card", "hc1-test-results", "sl2-take-me-off", "pa1-table-saturday"}
    while True:
        plan = draw(rng, cols)
        if all(sum(s in CONTROL for s, _ in v) <= 1 and sum(s in TONE for s, _ in v) <= 2 for v in plan.values()):
            break

    # A caller's first take of a script is their warm-up and the last is the most practised. Set
    # each block's first and last model so every model gets them about equally often (80 blocks,
    # 7 models: 11-12 each); the models in between stay in random order.
    first, last = Counter(), Counter()
    order = [(c, i) for c in plan for i in range(len(plan[c]))]
    rng.shuffle(order)
    for c, i in order:
        scen, models = plan[c][i]
        f = min(models, key=lambda m: (first[m], rng.random()))
        rest = [m for m in models if m != f]
        l = min(rest, key=lambda m: (last[m], rng.random()))
        mid = [m for m in rest if m != l]
        rng.shuffle(mid)
        first[f] += 1; last[l] += 1
        plan[c][i] = (scen, [f] + mid + [l])

    callers = []
    for c in range(N_CALLERS):
        blocks = plan[c][:]
        rng.shuffle(blocks)
        order = [opt_of[(scen, short)] for scen, shorts in blocks for short in shorts]
        assert len(order) == 14 and len(set(order)) == 14
        callers.append({"id": f"c{c + 1:02d}", "name": f"Caller {c + 1:02d}", "calls": "-".join(order)})

    # Every scenario-model pair exactly twice, by two different callers.
    seen = {}
    for c in callers:
        for o in c["calls"].split("-"):
            seen.setdefault(o, []).append(c["id"])
    assert len(seen) == 140 and len(options) == 147 and all(len(v) == 2 and v[0] != v[1] for v in seen.values())

    batch = {"batch": "eq-full-set", "title": "EQ benchmark calls", "intro": src["intro"], "how": src["how"],
             "after": src["after"], "links": links, "options": options, "callers": callers, "relay": True}
    (ROOT / "batches" / "eq-full-set.json").write_text(json.dumps(batch, indent=2, ensure_ascii=False) + "\n")
    name = {x[0]: x[1] for x in MODELS}
    for c in callers:
        blocks = []
        for scen, shorts in [(s, m) for s, m in plan[int(c["id"][1:]) - 1]]:
            blocks.append(f"{scen.split('-')[0].upper()}×{len(shorts)}")
        print(c["id"], "14 calls:", ", ".join(sorted(blocks)))


if __name__ == "__main__":
    main()
