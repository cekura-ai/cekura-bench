"""Reconcile audio-only changes and replay every selection from recording VAD."""

import collections
import importlib.util
import json
import math
import pathlib
import statistics

P = pathlib.Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("response_audio", P / "response_audio.py")
selector = importlib.util.module_from_spec(spec)
spec.loader.exec_module(selector)
mean = lambda values: statistics.mean(values) if values else None


def validate():
    data = json.loads((P / "results.json").read_text())
    old = json.loads((P.parent / "2026-11-27-elevenlabs/results.json").read_text())
    assert {
        p["provider"]: p for p in data["providers"] if p["provider"] != "Cisco"
    } == {p["provider"]: p for p in old["providers"] if p["provider"] != "Cisco"}
    for key in (
        "weights",
        "metrics",
        "categories",
        "scenarios",
        "repetitions",
        "provider_count",
        "phone_number_count",
        "selected_call_count",
        "audio_model",
        "stop_anchors_ms",
        "aggregation",
        "provider_snapshot_dates",
        "cisco_execution_lineage",
        "elevenlabs_execution_lineage",
    ):
        assert data[key] == old[key], key
    row = next(p for p in data["providers"] if p["provider"] == "Cisco")
    previous = next(p for p in old["providers"] if p["provider"] == "Cisco")
    calls = row["numbers"][0]["calls"]
    assert calls == json.loads((P / "cisco-calls.json").read_text())
    assert len(calls) == len({c["run_id"] for c in calls}) == 45
    assert collections.Counter(c["scenario"] for c in calls) == {
        s: 3 for s in data["scenarios"]
    }
    original = {c["run_id"]: c for c in previous["numbers"][0]["calls"]}
    for call in calls:
        before = original[call["run_id"]]
        assert {k: v for k, v in call.items() if k != "metrics"} == {
            k: v for k, v in before.items() if k != "metrics"
        }
        assert {k: v for k, v in call["metrics"].items() if k != "audio"} == {
            k: v for k, v in before["metrics"].items() if k != "audio"
        }
    for key in data["weights"]:
        if key != "audio":
            assert row["metrics"][key] == previous["metrics"][key]
            assert (
                row["numbers"][0]["metrics"][key]
                == previous["numbers"][0]["metrics"][key]
            )
    assert "phone_number" not in row["numbers"][0]
    assert (
        data["cisco_audio_source"] == "nisqa"
        and data["cisco_audio_boundaries"] == "recording_vad"
    )
    proof = json.loads((P / "cisco-nisqa-validation.json").read_text())
    assert proof["scored_calls"] == 45 and len(proof["scores"]) == 45
    assert proof["checkpoint_sha256"] == data["audio_model"]["checkpoint_sha256"]
    assert {r["run_id"]: r["score"] for r in proof["scores"]} == {
        c["run_id"]: c["metrics"]["audio"] for c in calls
    }
    for r in proof["scores"]:
        assert r["boundary_source"] == "recording_vad"
        assert r["unique_active_seconds"] >= 5 and r["source_seconds"] >= 5
        assert 30 <= r["model_seconds"] <= 60
        assert r["spans"] == selector.response_spans(
            r["source_vad_segments"],
            r["first_request_seconds"],
            r["first_goodbye_seconds"],
            r["recording_seconds"],
        )
        frames = sum(
            int(b * r["sample_rate"]) - int(a * r["sample_rate"]) for a, b in r["spans"]
        )
        assert math.isclose(
            frames / r["sample_rate"], r["source_seconds"], abs_tol=1e-10
        )
        assert all(
            r["first_request_seconds"] <= a < b <= r["first_goodbye_seconds"]
            for a, b in r["spans"]
        )
        assert len(r["recording_sha256"]) == len(r["model_input_samples_sha256"]) == 64
    groups = collections.defaultdict(list)
    for c in calls:
        groups[c["scenario"]].append(c["metrics"]["audio"])
    audio = mean([mean(v) for v in groups.values()])
    assert math.isclose(row["metrics"]["audio"]["value"], audio, abs_tol=1e-10)
    assert math.isclose(
        row["metrics"]["audio"]["normalized"], 20 * audio, abs_tol=1e-10
    )
    composite = sum(
        w * row["metrics"][k]["normalized"] for k, w in data["weights"].items() if w
    )
    assert math.isclose(row["composite"], composite, abs_tol=1e-10)
    assert data["weights"]["latency"] == 0 and all(
        m["metric_id"] != 276247 for m in data["metrics"]
    )
    assert [p["composite"] for p in data["providers"]] == sorted(
        (p["composite"] for p in data["providers"]), reverse=True
    )
    print(
        f"Validated45Cisco calls:audio{audio:.8f},composite{composite:.8f};initial messages excluded,16peers unchanged."
    )


if __name__ == "__main__":
    validate()
