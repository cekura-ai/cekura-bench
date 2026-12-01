"""Update only Cisco audio using complete response VAD boundaries."""

import copy
import importlib.util
import json
import pathlib
import sys

P = pathlib.Path(__file__).resolve().parent
PREVIOUS = P.parent / "2026-11-27-elevenlabs"
BUILDER = P.parent / "2026-11-24"
sys.path.insert(0, str(BUILDER))
spec = importlib.util.spec_from_file_location(
    "published_quality_aggregate", BUILDER / "build_results.py"
)
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)
aggregate = module.aggregate


def build():
    data = copy.deepcopy(json.loads((PREVIOUS / "results.json").read_text()))
    cisco = next(p for p in data["providers"] if p["provider"] == "Cisco")
    calls = json.loads((P / "cisco-calls.json").read_text())
    number = cisco["numbers"][0]
    number["calls"] = calls
    number["metrics"] = aggregate(calls, data["metrics"])
    cisco["metrics"] = {
        key: {
            "value": m["value"],
            "normalized": m["normalized"],
            "scored_calls": m["scored_calls"],
            "eligible_numbers": int(m["value"] is not None),
            "events": m["events"],
        }
        for key, m in number["metrics"].items()
    }
    cisco["composite"] = sum(
        weight * cisco["metrics"][key]["normalized"]
        for key, weight in data["weights"].items()
        if weight
    )
    data["providers"].sort(key=lambda p: -p["composite"])
    data["snapshot_date"] = "2026-11-30"
    data["cisco_audio_source"] = "nisqa"
    data["cisco_audio_boundaries"] = "recording_vad"
    data["cisco_audio_rescored_at"] = "2026-11-30"
    # provider_snapshot_dates still identifies when the calls were made.
    return data


if __name__ == "__main__":
    data = build()
    (P / "results.json").write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
    cisco = next(p for p in data["providers"] if p["provider"] == "Cisco")
    print(
        f"Cisco audio{cisco['metrics']['audio']['value']:.8f}/5;composite{cisco['composite']:.8f}/100."
    )
