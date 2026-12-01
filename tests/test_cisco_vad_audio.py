import importlib.util
import json
import pathlib
import pytest

P = (
    pathlib.Path(__file__).resolve().parents[1]
    / "results/production-voice-quality/2026-11-30"
)


def load(name, filename):
    spec = importlib.util.spec_from_file_location(name, P / filename)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_initial_message_and_closing_stay_outside_the_audio_sample():
    selector = load("scope_boundaries", "response_audio.py")
    spans = selector.response_spans(
        [[0, 2], [2.3, 4], [10, 12], [12.5, 13], [21, 24]], 8, 20, 25
    )
    assert spans == [[10, 13]]


def test_actual_endpoint_kept_without_merging_a_new_closing():
    selector = load("terminal_boundaries", "response_audio.py")
    assert selector.response_spans([[20, 24], [24.5, 26]], 10, 23, 30) == [[20, 24]]


def test_entry_only_recording_has_no_eligible_response():
    selector = load("no_responses", "response_audio.py")
    assert selector.response_spans([[0, 5]], 8, 20, 25) == []


def test_invalid_recording_boundary_is_rejected():
    selector = load("invalid_boundaries", "response_audio.py")
    with pytest.raises(ValueError):
        selector.response_spans([[10, 31]], 8, 20, 25)


def test_committed_audio_changes_and_selection_reconcile():
    load("cisco_vad_validator", "validate.py").validate()


def test_snapshot_rebuild_is_reproducible():
    assert load("cisco_vad_builder", "build_results.py").build() == json.loads(
        (P / "results.json").read_text()
    )


def test_short_interruption_samples_use_recording_boundaries():
    proof = json.loads((P / "cisco-nisqa-validation.json").read_text())
    scores = {r["run_id"]: r for r in proof["scores"]}
    assert scores[4840846]["spans"] == [[27.54, 31.92], [37.44, 44.31]]
    assert scores[4840861]["spans"] == [[27.19, 31.87], [36.47, 52.08]]
    assert scores[4840846]["score"] > 4.4 and scores[4840861]["score"] > 4.3
    assert all(r["initial_message_excluded"] for r in scores.values())
