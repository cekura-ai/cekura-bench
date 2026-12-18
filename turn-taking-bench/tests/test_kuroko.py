"""Kuroko adapter: the resampler against scipy's numbers, units and rules on
scripted detector probabilities and answers, the runner's two-channel hook, and
(with the assets from `turn-taking-bench setup kuroko`) settings read from
Spero's files and causality by truncation."""

import io
import json
import re

import numpy as np
import pytest
import soundfile as sf
from turnbench.data import Conversation

from turn_taking_bench import assets, runner
from turn_taking_bench.adapters import kuroko
from turn_taking_bench.adapters.kuroko import (
    ANSWER_HZ, SR, STEP, VAD_CHUNK, VAD_CHUNK_S, Answers, Ends, PolyphaseResampler, Takes, TwoPersonEnds, Units,
)
from turn_taking_bench.model import FRAME_S
from turn_taking_bench.runner import stream_speaker

# Settings as in Spero's files at the pinned revision (the file-backed tests below
# check the adapter reads exactly these); kept here so the rule tests run without assets.
TAKE = {"known_s": 0.26, "begun_s": 0.32, "sustained_s": 1.3, "claim_fire": 0.9, "claim_from_s": 0.32,
        "claim_rise": 0.99}
SEAT = {"wait_s": 0.5, "fire": 0.7, "deadline_s": 2.5, "resumed_s": 0.5, "known_s": 0.26}
EOT = {"known_s": 0.26, "begun_s": 0.32, "wait_s": 0.35000000000000003, "partner_s": 1.5, "deadline_s": 2.45,
       "resumed_s": 0.55, "held_s": 2.9000000000000004, "confirm_s": 2.75, "partner_claim": 0.5,
       "claim_from_s": 0.16}
K = 0.26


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
    assert r.reach_samples / 48000 == pytest.approx(0.000625)  # kuroko_live.py LOOKAHEAD_S
    assert PolyphaseResampler(24000, 16000).reach_samples / 24000 == pytest.approx(0.000625)


# ---- units ------------------------------------------------------------------------

def _units(probabilities):
    units = Units()
    for p in probabilities:
        units.push(p)
    return units


def test_units_open_at_half_and_close_below_0_35():
    # 0.4 keeps a run open (hysteresis); 0.3 closes it
    assert _units([0.6, 0.4, 0.4, 0.4, 0.3, 0.0]).get() == [(0, 4)]
    assert _units([0.4, 0.4, 0.4, 0.4]).get() == []  # never reached 0.5


def test_one_chunk_blips_and_units_under_three_chunks_are_dropped():
    assert _units([0.9, 0.0, 0.0]).get() == []  # a blip
    assert _units([0.9, 0.9, 0.0, 0.0]).get() == []  # two chunks: a run, not a unit
    assert _units([0.9, 0.9, 0.9, 0.0]).get() == [(0, 3)]


def test_gaps_of_six_chunks_are_joined_and_seven_are_not():
    on, off = [0.9] * 3, [0.0]
    assert _units(on + off * 6 + on + off).get() == [(0, 12)]
    assert _units(on + off * 7 + on + off).get() == [(0, 3), (10, 13)]
    # a blip inside the gap does not join or count
    assert _units(on + off * 3 + [0.9] + off * 4 + off).get() == [(0, 3)]


def test_a_run_under_way_shows_once_it_has_two_chunks():
    units = _units([0.9, 0.9, 0.9, 0.0, 0.0, 0.0, 0.9])
    assert units.get() == [(0, 3)] and units.closed() == [(0, 3)]
    units.push(0.9)  # two chunks: joined to the unit before
    assert units.get() == [(0, 8)] and units.closed() == []


# ---- rules on scripted probabilities and answers -----------------------------------

def _speaking(spans, a, b):
    return any(s < b and e > a for s, e in spans)


def simulate(seconds, own=(), partner=(), claim=lambda t: 0.0, hold=lambda t: 1.0, partner_claim=lambda t: 0.0,
             rule="seat", seat=None, eot=None, take=None):
    """Drive the rules as the adapter does: detector chunks and answers in the
    order their blocks end, the rules asked after each (16 kHz: no lookahead).
    ``own``/``partner`` are speech intervals in seconds, the answers functions of
    the answer's end time. Returns the decisions and whether a stop is pending."""
    units = {"own": Units(), "partner": Units()}
    claims, holds, partner_claims = Answers(), Answers(), []
    takes = Takes({**TAKE, **(take or {})}, 0.0)
    ends = Ends({**SEAT, **(seat or {})}, 0.0) if rule == "seat" else TwoPersonEnds({**EOT, **(eot or {})}, 0.0)
    decided, heard, answered = [], 0, 0
    total = round(seconds * SR)
    while True:
        chunk, step = (heard + 1) * VAD_CHUNK, (answered + 1) * STEP
        if min(chunk, step) > total:
            break
        if chunk <= step:
            a, b = heard * VAD_CHUNK_S, (heard + 1) * VAD_CHUNK_S
            units["own"].push(0.9 if _speaking(own, a, b) else 0.0)
            units["partner"].push(0.9 if _speaking(partner, a, b) else 0.0)
            heard += 1
        else:
            t = (answered + 1) / ANSWER_HZ
            claims.push(claim(t))
            holds.push(hold(t))
            partner_claims.append(float(np.float32(partner_claim(t))))
            answered += 1
        now = min(chunk, step) / SR
        got = units["own"].get()
        decided += takes.poll(got, claims, now)
        if rule == "seat":
            decided += ends.poll(got, holds, now)
        else:
            decided += ends.poll(got, units["partner"].get(), partner_claims, now)
    pending = ends.pending(units["own"].get(), units["own"].closed()) if rule == "policy" else None
    return decided, pending


def _eot(decided):
    return [(reason, at) for kind, reason, at in decided if kind == "eot"]


def _ints(decided):
    return [(reason, at) for kind, reason, at in decided if kind == "interruption"]


STOP = 2.016  # speech to 2.0 s ends with the chunk that ends at 63 x 32 ms


def test_seat_commits_at_the_first_low_hold_from_wait_after_the_stop_is_known():
    decided, _ = simulate(6.0, own=[(1.0, 2.0)], hold=lambda t: 0.5 if t > 2.4 else 0.9)
    # stop 2.016 + known 0.26 + wait 0.5 = 2.776: the first answer ending at or after it is 2.80
    assert _eot(decided) == [("hold", pytest.approx(2.80))]


def test_seat_falls_back_to_the_deadline():
    decided, _ = simulate(6.0, own=[(1.0, 2.0)], hold=lambda t: 0.9)
    assert _eot(decided) == [("deadline", pytest.approx(STOP + 2.5 + K))]


def test_seat_hold_must_be_at_or_under_fire():
    decided, _ = simulate(6.0, own=[(1.0, 2.0)], hold=lambda t: 0.7)
    assert _eot(decided)[0][0] == "hold"  # 0.7 <= fire 0.7 (float32 on both sides)


def test_seat_drops_a_stop_the_speaker_comes_back_from():
    # back at 2.4 for 0.5 s before the deadline (4.776): no end for the first stop
    decided, _ = simulate(7.0, own=[(1.0, 2.0), (2.4, 3.2)], hold=lambda t: 0.9)
    assert [k for k, r, _ in decided if k == "dropped"] == ["dropped"]
    assert _eot(decided) == [("deadline", pytest.approx(3.200 + 2.5 + K, abs=0.02))]


def test_seat_a_short_return_does_not_drop():
    decided, _ = simulate(7.0, own=[(1.0, 2.0), (2.5, 2.8)], hold=lambda t: 0.9)
    assert _eot(decided)[0] == ("deadline", pytest.approx(STOP + 2.5 + K))


def test_two_person_a_stop_still_open_at_the_end_is_pending():
    _, pending = simulate(3.0, own=[(1.0, 2.0)], rule="policy")
    assert pending
    _, pending = simulate(3.5, own=[(1.0, 2.0), (2.4, 3.5)], rule="policy")
    assert not pending  # the speaker is back, and still talking


def test_interruption_by_claim_from_claim_from_s():
    decided, _ = simulate(4.0, own=[(1.0, 3.0)], claim=lambda t: 0.95 if t > 1.2 else 0.0)
    # onset 0.992: answers read from 1.312, the first ends at 1.32; begun_s gives 1.312
    assert _ints(decided)[0] == ("claim", pytest.approx(1.32))


def test_interruption_by_claim_is_read_until_sustained_s_even_after_the_unit_ends():
    decided, _ = simulate(4.0, own=[(1.0, 1.3)], claim=lambda t: 0.95 if 1.8 < t < 2.0 else 0.0)
    assert _ints(decided) == [("claim", pytest.approx(1.84))]
    # past onset + sustained_s (2.292) it no longer counts, and the sound is let pass
    decided, _ = simulate(4.0, own=[(1.0, 1.3)], claim=lambda t: 0.95 if 2.4 < t < 2.6 else 0.0)
    assert _ints(decided) == []
    assert [k for k, _, _ in decided if k == "pass"] == ["pass"]


def test_interruption_by_length_alone_comes_at_sustained_plus_known():
    decided, _ = simulate(4.0, own=[(1.0, 3.0)])
    assert _ints(decided) == [("length", pytest.approx(0.992 + 1.3 + K))]


def test_claim_rise_commits_once_per_rise_and_rearms_under_half():
    claim = lambda t: 0.995 if 1.5 < t < 2.0 or 3.0 < t < 3.5 else (0.6 if 2.0 <= t <= 3.0 else 0.2)  # noqa: E731
    decided, _ = simulate(5.0, own=[(1.0, 4.5)], claim=claim)
    # the unit fires on claim at 1.52 (also the first rise: one event); 0.6 between does not
    # rearm (>= 0.495), so the second rise at 3.04 stays silent
    assert _ints(decided) == [("claim", pytest.approx(1.52))]
    claim = lambda t: 0.995 if 1.5 < t < 2.0 or 3.0 < t < 3.5 else 0.2  # noqa: E731
    decided, _ = simulate(5.0, own=[(1.0, 4.5)], claim=claim)
    assert _ints(decided) == [("claim", pytest.approx(1.52)), ("claim_rise", pytest.approx(3.04))]


def test_claim_rise_needs_no_unit():
    decided, _ = simulate(3.0, claim=lambda t: 0.995 if 1.0 < t < 1.2 else 0.0)
    assert _ints(decided) == [("claim_rise", pytest.approx(1.04))]


# ---- two-person end of turn (policy.json eot) ------------------------------------------

GATE = STOP + K + EOT["wait_s"]


def test_two_person_deadline_then_confirmation():
    decided, _ = simulate(8.0, own=[(1.0, 2.0)], rule="policy")
    assert _eot(decided) == [("deadline", pytest.approx(STOP + K + 2.45)), ("confirm", pytest.approx(STOP + K + 2.75))]


def test_two_person_partner_heard_counts_from_the_partner_onset():
    # the partner started before the stop and talks on: 1.5 s from its onset (1.6), not from the stop
    decided, _ = simulate(8.0, own=[(1.0, 2.0)], partner=[(1.6, 6.0)], rule="policy")
    assert _eot(decided)[0] == ("partner_heard", pytest.approx(1.6 + 1.5 + K, abs=0.02))
    # a partner who started long enough before the stop commits at the gate
    decided, _ = simulate(8.0, own=[(1.0, 2.0)], partner=[(0.3, 6.0)], rule="policy")
    assert _eot(decided)[0] == ("partner_heard", pytest.approx(GATE))


def test_two_person_partner_claim_is_read_past_the_partner_unit_end():
    # a 0.2 s partner sound; the claim reaches 0.5 only after the sound has ended
    decided, _ = simulate(8.0, own=[(1.0, 2.0)], partner=[(2.1, 2.3)], rule="policy",
                          partner_claim=lambda t: 0.6 if 2.6 < t < 2.8 else 0.0)
    assert _eot(decided)[0] == ("partner_claim", pytest.approx(2.64))


def test_two_person_held_floor_commits_at_the_gate_whatever_the_speaker_does():
    decided, _ = simulate(8.0, own=[(3.5, 4.0), (4.5, 6.0)], partner=[(0.5, 7.0)], rule="policy")
    assert _eot(decided)[0] == ("held", pytest.approx(4.0 + K + EOT["wait_s"], abs=0.02))


def test_two_person_resuming_drops_and_a_short_return_does_not():
    decided, pending = simulate(5.0, own=[(1.0, 2.0), (2.6, 3.6)], rule="policy")
    assert [k for k, _, _ in decided if k == "dropped"] == ["dropped"]
    assert _eot(decided) == [] and pending  # the second stop is still open when the audio ends
    decided, _ = simulate(8.0, own=[(1.0, 2.0), (2.6, 2.9)], rule="policy")
    assert _eot(decided)[0] == ("deadline", pytest.approx(STOP + K + 2.45))


# ---- the runner hook ---------------------------------------------------------------------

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


# ---- Spero's files (assets required) ---------------------------------------------------------

DIRECTORY = assets.assets_dir(kuroko.MODEL_NAME)


def _have(*files) -> bool:
    return not assets.verify(DIRECTORY, list(files))


needs_files = pytest.mark.skipif(not _have(kuroko.KUROKO_POLICY, kuroko.KUROKO_SEAT, kuroko.KUROKO_TONE),
                                 reason="`turn-taking-bench setup kuroko` required")


@needs_files
def test_the_rule_tests_use_the_settings_in_spero_files():
    settings = kuroko.load_settings(DIRECTORY)
    assert {k: settings["policy"]["int"][k] for k in TAKE} == TAKE
    assert {k: settings["policy"]["eot"][k] for k in EOT} == EOT
    assert {k: settings["seat"]["base_wideband"][k] for k in SEAT} == SEAT
    assert settings["seat"]["phone_wideband"]["model"] == kuroko.KUROKO_PHONE_STREAM.filename
    assert settings["seat"]["base_wideband"]["model"] == kuroko.KUROKO_STREAM.filename
    assert len(settings["tone"]["mean"]) == len(settings["tone"]["std"]) == kuroko.MELS


@pytest.mark.skipif(not _have(kuroko.KUROKO_LIVE), reason="`turn-taking-bench setup kuroko` required")
def test_unit_constants_are_kuroko_live_constants():
    # read as text: the reference is never imported by the adapter or the tests
    source = (DIRECTORY / kuroko.KUROKO_LIVE.name).read_text(encoding="utf-8")
    line = re.search(r"^_ON, _OFF, _MAX_GAP, _MIN_RUN, _MIN_CHUNKS = (.+?)  #", source, re.M).group(1)
    assert tuple(json.loads(f"[{line}]")) == (kuroko.UNIT_ON, kuroko.UNIT_OFF, kuroko.UNIT_MAX_GAP,
                                               kuroko.UNIT_MIN_RUN, kuroko.UNIT_MIN_CHUNKS)
    assert re.search(r"^_KEPT = 64\b", source, re.M) and re.search(r"^_REMEMBERED = 256\b", source, re.M)
    assert re.search(r"^_READ = round\(3\.6 \* ANSWER_HZ\)", source, re.M)


# ---- the whole adapter (assets required) -----------------------------------------------------

def _ready() -> bool:
    try:
        import onnxruntime  # noqa: F401
    except ImportError:
        return False
    return _have(*[a for a in kuroko.ASSETS if a is not kuroko.KUROKO_DEV_PREDICTIONS])


needs_assets = pytest.mark.skipif(not _ready(), reason="onnxruntime and `turn-taking-bench setup kuroko` required")


def _speech(seconds: float, f0: float) -> np.ndarray:
    from tests.test_smart_turn_v3 import vowel_like  # 48 kHz, formant-shaped: Silero hears it as speech

    return vowel_like(seconds, f0=f0)


def _dialogue(rate: int = 48000) -> tuple[np.ndarray, np.ndarray]:
    """A talks, B answers, A talks again, B cuts in over A's last stretch."""
    a, b = np.zeros(int(12 * rate), np.float32), np.zeros(int(12 * rate), np.float32)
    for start, dur in ((0.5, 2.5), (6.0, 3.5)):
        s = int(start * rate)
        a[s:s + int(dur * rate)] += _speech(dur, 120.0)
    for start, dur in ((3.6, 2.0), (8.0, 3.0)):
        s = int(start * rate)
        b[s:s + int(dur * rate)] += _speech(dur, 210.0)
    return a, b


def _run(own, other, rate, **config):
    model = kuroko.build({**kuroko.DEFAULT_CONFIG, **config})
    if other is not None:
        model.set_partner(other, rate)
    return stream_speaker(model, own, rate), model


def _times(run):
    return [(e.kind, e.commit_time_s) for e in run.events]


@needs_assets
@pytest.mark.parametrize("config", [
    {}, {"checkpoint": "phone"}, {"partner": "channel"}, {"partner": "channel", "end_rule": "seat"},
])
def test_adapter_runs_and_reports_diagnostics(config):
    rate = 48000
    a, b = _dialogue(rate)
    run, _ = _run(a, b, rate, **config)
    diag = run.diagnostics
    assert len(diag["claim"]) == len(diag["hold"]) == int(12 * SR) // STEP
    assert all(0.0 <= c <= 1.0 for c in diag["claim"] + diag["hold"])
    assert diag["units"], "Silero should find the synthetic speech"
    assert all(e.commit_time_s <= run.audio_time_s for e in run.events)
    assert any(e.kind == "eot" for e in run.events)
    assert (diag["partner_claim"] != []) == (diag["end_rule"] == "policy")


@needs_assets
@pytest.mark.parametrize("config", [{}, {"partner": "channel"}])
def test_events_before_a_cut_do_not_change_with_the_audio_after_it(config):
    rate = 48000
    a, b = _dialogue(rate)
    full, _ = _run(a, b, rate, **config)
    cut_s = 7.0
    n = int(cut_s * rate)
    short, _ = _run(a[:n], b[:n], rate, **config)
    before = lambda run: [t for t in _times(run) if t[1] < cut_s - FRAME_S]  # noqa: E731
    assert before(full), "the dialogue should commit events before the cut"
    assert before(short) == before(full)
    m = int(cut_s * SR) // STEP
    assert short.diagnostics["claim"][: m - 1] == full.diagnostics["claim"][: m - 1]


@needs_assets
def test_with_a_recorded_partner_the_adapter_needs_the_other_channel():
    model = kuroko.build({**kuroko.DEFAULT_CONFIG, "partner": "channel"})
    with pytest.raises(RuntimeError, match="both channels"):
        model.reset(48000)


@needs_assets
def test_a_silent_partner_needs_no_other_channel_and_ignores_it():
    rate = 48000
    a, b = _dialogue(rate)
    with_other, _ = _run(a, b, rate)
    alone, _ = _run(a, None, rate)
    assert with_other.diagnostics["partner"] == "silence" and with_other.diagnostics["tone"] is True
    assert _times(with_other) == _times(alone)
    assert with_other.diagnostics["claim"] == alone.diagnostics["claim"]


@needs_assets
def test_the_room_tone_is_seeded_and_changes_the_answers():
    rate = 48000
    a, _ = _dialogue(rate)
    first, _ = _run(a, None, rate)
    again, _ = _run(a, None, rate)
    other_seed, _ = _run(a, None, rate, tone_seed=1)
    zeros, _ = _run(a, None, rate, tone=False)
    assert first.diagnostics["hold"] == again.diagnostics["hold"]
    assert first.diagnostics["hold"] != other_seed.diagnostics["hold"]
    assert first.diagnostics["hold"] != zeros.diagnostics["hold"]


@needs_assets
def test_a_seat_entry_must_match_the_checkpoint():
    with pytest.raises(ValueError, match="chosen for"):
        kuroko.build({**kuroko.DEFAULT_CONFIG, "checkpoint": "studio", "seat": "phone_wideband"})
    model = kuroko.build({**kuroko.DEFAULT_CONFIG, "checkpoint": "phone", "seat": "phone_8khz"})
    assert model.seat["fire"] == 0.2 and model.seat["wait_s"] == 0.5
    with pytest.raises(KeyError, match="unknown kuroko seat keys"):
        kuroko.build({**kuroko.DEFAULT_CONFIG, "seat_override": {"bogus": 1}})
