"""Kuroko adapter: the resampler against scipy's numbers, the rules on scripted
detector output and answers, the runner's two-channel hook, and (with the
assets from `turn-taking-bench setup kuroko`) causality by truncation."""

import io

import numpy as np
import pytest
import soundfile as sf
from turnbench.data import Conversation

from turn_taking_bench import assets, runner
from turn_taking_bench.adapters import kuroko
from turn_taking_bench.adapters.kuroko import (
    ANSWER_S, POLICY, SR, STEP, VAD_CHUNK, VAD_CHUNK_S, PolyphaseResampler, Rules,
)
from turn_taking_bench.model import FRAME_S
from turn_taking_bench.runner import stream_speaker

K = POLICY["eot"]["known_s"]


# ---- resampler ----------------------------------------------------------------------

def _ramp() -> np.ndarray:
    return (np.sin(np.arange(300) * 0.05) * np.linspace(0, 1, 300)).astype(np.float32)


@pytest.mark.parametrize("orig,new,expected", [
    # scipy.signal.resample_poly(_ramp(), up, down) at indices [0, 7, 50, last] (scipy 1.16.3)
    (48000, 16000, (100, [-3.1439398298971355e-05, 0.06093112379312515, 0.47082534432411194, 0.8015046119689941])),
    (8000, 16000, (600, [-5.292949409554962e-21, 0.0020232168026268482, 0.0793875977396965, 0.34039783477783203])),
    (16000, 16000, (300, [0.0, 0.008027708157896996, 0.10007895529270172, 0.687443733215332])),
])
def test_streamed_resampler_matches_scipy_resample_poly(orig, new, expected):
    x = _ramp()
    length, values = expected
    for frame in (1, 7, 64, 300):
        r = PolyphaseResampler(orig, new)
        y = np.concatenate([r.push(x[i:i + frame]) for i in range(0, len(x), frame)] + [r.flush()])
        assert len(y) == length
        assert np.allclose(y[[0, 7, 50, length - 1]], values, atol=2e-7)


def test_resampler_never_reads_ahead_more_than_its_half_filter():
    r = PolyphaseResampler(48000, 16000)
    out = r.push(np.ones(960, np.float32))  # 20 ms
    # output m needs input 3 m + 30: 960 samples give m <= 309
    assert len(out) == 310


# ---- rules on scripted detector output and answers --------------------------------------

def simulate(seconds, own=(), partner=(), own_claim=lambda t: 0.0, partner_claim=lambda t: 0.0, **policy):
    """Feed Rules as the adapter does: at each 20 ms frame end, the VAD chunks and
    model steps that ended by then in time order, then evaluate. ``own`` and
    ``partner`` are speech intervals; claims are functions of answer time."""
    rules = Rules({**POLICY["eot"], **policy.get("eot", {})}, {**POLICY["int"], **policy.get("int", {})})
    speaking = lambda spans, a, b: any(s < b and e > a for s, e in spans)  # noqa: E731
    events, chunk, step = [], 0, 0
    frames = round(seconds / FRAME_S)
    for i in range(frames):
        now = (i + 1) * FRAME_S
        n16 = round(now * SR)
        work = []
        while (chunk + 1) * VAD_CHUNK <= n16:
            work.append(((chunk + 1) * VAD_CHUNK, 0, chunk)); chunk += 1
        while (step + 1) * STEP <= n16:
            work.append(((step + 1) * STEP, 1, step)); step += 1
        for _end, kind, index in sorted(work):
            if kind == 0:
                a, b = index * VAD_CHUNK_S, (index + 1) * VAD_CHUNK_S
                rules.vad("own", index, speaking(own, a, b))
                rules.vad("partner", index, speaking(partner, a, b))
            else:
                t = (index + 1) * ANSWER_S
                rules.answer("partner", index, partner_claim(t))
                rules.answer("own", index, own_claim(t))
        events += rules.evaluate(now)
    events += rules.finish(frames * FRAME_S)
    return events, rules


def test_a_stop_in_silence_commits_at_the_deadline_then_again_at_confirmation():
    events, _ = simulate(8.0, own=[(1.0, 2.0)])
    stop = 2.016  # end of the last speech chunk (chunks are 32 ms)
    eot = [e for e in events if e[0] == "eot"]
    assert [r for _, r, _ in eot] == ["deadline", "confirm"]
    assert eot[0][2] == pytest.approx(stop + K + 2.45, abs=1e-6)
    assert eot[1][2] == pytest.approx(stop + K + 2.75, abs=1e-6)


def test_the_partner_taking_over_commits_after_the_wait():
    # the partner starts 0.1 s after the stop and the model hears a claim at once
    events, _ = simulate(8.0, own=[(1.0, 2.0)], partner=[(2.1, 5.0)],
                         partner_claim=lambda t: 0.8 if t > 2.3 else 0.0)
    first = next(e for e in events if e[0] == "eot")
    assert first[1] == "partner_claim"
    # partner onset 2.08 + begun 0.32 = 2.40 > gate 2.016 + 0.26 + 0.35 = 2.626 -> the gate
    assert first[2] == pytest.approx(2.016 + K + 0.35, abs=1e-6)


def test_partner_heard_without_a_claim_commits_after_partner_s():
    events, _ = simulate(8.0, own=[(1.0, 2.0)], partner=[(2.5, 6.0)])
    first = next(e for e in events if e[0] == "eot")
    assert first[1] == "partner_heard"
    assert first[2] == pytest.approx(2.496 + 1.5 + K, abs=1e-6)


def test_resuming_for_resumed_s_drops_the_candidate():
    events, rules = simulate(6.0, own=[(1.0, 2.0), (2.6, 3.6)])
    eot = [e for e in events if e[0] == "eot"]
    # first stop dropped (resumed 0.55 s known at 2.592 + 0.55 + 0.26 = 3.40 < deadline 4.73);
    # the second stop (3.616) goes to its deadline (6.33) only after the audio ends
    assert rules.counts.get("candidates:dropped") == 1
    assert [r for _, r, _ in eot] == ["end_of_stream"]


def test_a_short_resumption_does_not_drop():
    events, _ = simulate(8.0, own=[(1.0, 2.0), (2.6, 2.9)])
    eot = [e for e in events if e[0] == "eot"]
    assert eot[0][1] == "deadline" and eot[0][2] == pytest.approx(2.016 + K + 2.45, abs=1e-6)


def test_held_floor_commits_at_the_gate_whatever_the_speaker_does():
    # the partner has talked 3 s when the speaker stops, and goes on
    events, _ = simulate(8.0, own=[(3.5, 4.0), (4.5, 6.0)], partner=[(1.0, 7.0)])
    first = next(e for e in events if e[0] == "eot")
    assert first[1] == "held"
    assert first[2] == pytest.approx(4.0 + K + 0.35, abs=1e-6)


def test_interruption_by_claim_from_claim_from_s():
    events, _ = simulate(4.0, own=[(1.0, 3.0)], own_claim=lambda t: 0.95 if t > 1.2 else 0.0)
    ints = [e for e in events if e[0] == "interruption"]
    assert ints[0][1] == "claim"
    assert ints[0][2] == pytest.approx(1.32, abs=1e-6)  # first answer at/after onset 0.992 + 0.32 (16 kHz: no reach)


def test_interruption_by_length_alone_comes_at_sustained_plus_known():
    events, _ = simulate(4.0, own=[(1.0, 3.0)])
    ints = [e for e in events if e[0] == "interruption"]
    assert [r for _, r, _ in ints] == ["length"]
    assert ints[0][2] == pytest.approx(0.992 + 1.3 + K, abs=1e-6)


def test_short_sound_with_low_claim_is_no_interruption():
    events, _ = simulate(4.0, own=[(1.0, 1.5)], own_claim=lambda t: 0.5)
    assert not [e for e in events if e[0] == "interruption"]


def test_claim_rising_through_claim_rise_commits_again_in_one_unit():
    claim = lambda t: 0.995 if 1.5 < t < 2.0 or 3.0 < t < 3.5 else 0.2  # noqa: E731
    events, _ = simulate(5.0, own=[(1.0, 4.5)], own_claim=claim)
    ints = [r for k, r, _ in events if k == "interruption"]
    assert ints == ["claim", "claim_rise"]


def test_policy_constants_are_the_pinned_policy_json():
    directory = assets.assets_dir(kuroko.MODEL_NAME)
    path = directory / kuroko.KUROKO_POLICY.name
    if not path.is_file() or assets.verify(directory, [kuroko.KUROKO_POLICY]):
        pytest.skip("`turn-taking-bench setup kuroko` required")
    import json

    pinned = json.loads(path.read_text())
    assert pinned["eot"] == POLICY["eot"] and pinned["int"] == POLICY["int"]


# ---- runner hook -------------------------------------------------------------------------

def _wav(samples: np.ndarray, rate: int) -> bytes:
    buf = io.BytesIO()
    sf.write(buf, samples, rate, format="WAV", subtype="PCM_16")
    return buf.getvalue()


def test_runner_hands_a_two_channel_model_the_conversation(monkeypatch):
    rate = 16000
    conv = Conversation(conversation_id="1", duration_s=1.0, annotations={},
                        audio_bytes={1: _wav(np.zeros(rate), rate), 2: _wav(np.zeros(rate), rate)})
    seen = []

    class TwoChannel:
        def begin_conversation(self, conversation):
            seen.append(("conversation", conversation.conversation_id))

        def begin_channel(self, conversation_id, speaker, artifacts_dir=None):
            seen.append(("channel", speaker))
            return True

        def reset(self, sample_rate):
            pass

        def push(self, frame, t_end_s):
            return []

        def flush(self, t_end_s):
            return []

    monkeypatch.setattr(runner, "load_audio_conversation", lambda *a: conv)
    monkeypatch.setattr(runner, "build_model", lambda name, config: TwoChannel())
    job = runner.ConversationJob("1", "kuroko", {}, location=None, duration_s=1.0, realtime=False)
    result = runner.run_conversation(job)
    assert result.error is None
    assert seen == [("conversation", "1"), ("channel", 1), ("channel", 2)]


# ---- the whole adapter (assets required) -----------------------------------------------------

def _ready() -> bool:
    try:
        import onnxruntime  # noqa: F401
    except ImportError:
        return False
    return not assets.verify(assets.assets_dir(kuroko.MODEL_NAME), [kuroko.KUROKO_STREAM, kuroko.KUROKO_SILERO])


needs_assets = pytest.mark.skipif(not _ready(), reason="onnxruntime and `turn-taking-bench setup kuroko` required")


def _speech(seconds: float, f0: float) -> np.ndarray:
    from tests.test_smart_turn_v3 import vowel_like  # 48 kHz, formant-shaped: Silero hears it as speech

    return vowel_like(seconds, f0=f0)


def _dialogue(rate: int = 48000) -> tuple[np.ndarray, np.ndarray]:
    """A talks, B answers, A talks again, B cuts in over A's last stretch."""
    a, b = np.zeros(int(12 * rate), np.float32), np.zeros(int(12 * rate), np.float32)
    for start, dur in ((0.5, 2.5), (6.0, 3.5)):
        s = int(start * rate); a[s:s + int(dur * rate)] += _speech(dur, 120.0)
    for start, dur in ((3.6, 2.0), (8.0, 3.0)):
        s = int(start * rate); b[s:s + int(dur * rate)] += _speech(dur, 210.0)
    return a, b


def _run(own, other, rate, **config):
    model = kuroko.build({**kuroko.DEFAULT_CONFIG, **config})
    model.set_partner(other, rate)
    return stream_speaker(model, own, rate), model


@needs_assets
def test_adapter_runs_both_channels_and_reports_diagnostics():
    rate = 48000
    a, b = _dialogue(rate)
    run, model = _run(a, b, rate)
    diag = run.diagnostics
    assert len(diag["claim"]) == int(12 * SR) // STEP
    assert all(0.0 <= c <= 1.0 for c in diag["claim"])
    assert diag["units"], "Silero should find the synthetic speech"
    assert all(e.commit_time_s <= run.audio_time_s for e in run.events)


@needs_assets
def test_events_before_a_cut_do_not_change_with_the_audio_after_it():
    rate = 48000
    a, b = _dialogue(rate)
    full, _ = _run(a, b, rate)
    cut_s = 7.0
    n = int(cut_s * rate)
    short, _ = _run(a[:n], b[:n], rate)
    before = lambda run: [(e.kind, e.commit_time_s) for e in run.events if e.commit_time_s < cut_s - FRAME_S]  # noqa: E731
    assert before(full), "the dialogue should commit events before the cut"
    assert before(short) == before(full)
    m = int(cut_s * SR) // STEP
    assert short.diagnostics["claim"][: m - 1] == full.diagnostics["claim"][: m - 1]


@needs_assets
def test_without_the_partner_channel_the_adapter_refuses():
    model = kuroko.build(dict(kuroko.DEFAULT_CONFIG))
    with pytest.raises(RuntimeError, match="both channels"):
        model.reset(48000)


@needs_assets
def test_a_silent_partner_hears_nothing_of_the_other_channel():
    rate = 48000
    a, b = _dialogue(rate)
    muted, _ = _run(a, b, rate, partner="silence")
    alone, _ = _run(a, np.zeros_like(b), rate)
    assert muted.diagnostics["partner"] == "silence"
    assert [(e.kind, e.commit_time_s) for e in muted.events] == [(e.kind, e.commit_time_s) for e in alone.events]
    assert muted.diagnostics["claim"] == alone.diagnostics["claim"]
