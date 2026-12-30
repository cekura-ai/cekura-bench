"""Gemini Transcribe Live 1: registration and pause-aligned private sessions. No provider hosts."""
import asyncio
import json

import pytest

from stt_bench import full_benchmark as full
from stt_bench import turn_batch
from stt_bench.catalog import model_config
from stt_bench.providers import validate
from stt_bench.provider_protocol import Protocol
from stt_bench.turn_runner import validate_profile

MODEL = 'gemini-transcribe-live-1'


def config():
    return json.loads(model_config(MODEL).read_text())


def words_between(start, end, step=.5, length=.4, gaps=()):
    out, t = [], start
    while t + length <= end:
        if not any(a - length < t < b for a, b in gaps):
            out.append(dict(text='w', start=round(t, 3), end=round(t + length, 3), timing_valid=True))
        t += step
    return out


def inside_word(words, frame):
    return any(w['start'] * 50 < frame < w['end'] * 50 for w in words)


class Log:
    origin = 0

    def __init__(self):
        self.events = []

    def now(self):
        return 0

    def emit(self, kind, **fields):
        self.events.append(dict(kind=kind, **fields))


def test_model_is_registered_for_full_and_turn_runs():
    c = config()
    validate(c)
    assert c['private_variant'] == full.GEMINI_PRIVATE_VARIANT
    assert MODEL in full.FULL_MODELS and MODEL in turn_batch.OPT_IN
    profile = validate_profile(json.loads(open(f'config/profiles/private-turns-v1/{MODEL}.json').read()))
    assert profile['model'] == MODEL and profile['base_config'] == f'config/models/{MODEL}.json'
    setup = Protocol(c).setup()['setup']
    assert setup['model'] == 'models/' + MODEL
    assert setup['inputAudioTranscription'] == {'languageCodes': ['en-US'], 'mode': 'VERBATIM'}


def test_windows_stay_under_the_activity_limit_and_cut_mid_pause():
    words = words_between(0, 905, gaps=[(150, 152.5), (180, 181), (300, 302), (420, 421.5), (700, 703)])
    windows = full.gemini_windows(words, 905 * 50)
    assert sum(w['frames'] for w in windows) == 905 * 50
    assert all(w['frames'] <= full.GEMINI_SESSION_MAX_FRAMES for w in windows)
    assert all(w['frames'] >= full.GEMINI_SESSION_MIN_FRAMES for w in windows[:-1])
    assert not any(w['forced_cut'] for w in windows[:-1])
    assert not any(inside_word(words, w['offset']) for w in windows[1:])
    assert abs(windows[1]['offset'] - (149.9 + 152.5) / 2 * 50) <= 1
    assert all(w['frames'] <= 200 * 50 for w in windows)


@pytest.mark.skipif(not full.PRIVATE_MANIFEST.exists(), reason='private recordings are not in this checkout')
def test_windows_on_the_private_recordings_cut_only_at_real_pauses():
    for clip in json.loads(full.PRIVATE_MANIFEST.read_text())['clips']:
        windows = full.gemini_windows(clip['words'], clip['speech_frames'])
        assert len(windows) >= 2 and sum(w['frames'] for w in windows) == clip['speech_frames']
        assert all(w['frames'] <= full.GEMINI_SESSION_MAX_FRAMES for w in windows)
        cuts = windows[:-1]
        assert not any(w['forced_cut'] for w in cuts)
        assert min(w['cut_pause_seconds'] for w in cuts) >= .3
        assert not any(inside_word(clip['words'], w['offset']) for w in windows[1:])


def test_private_recordings_use_gemini_sessions_and_public_clips_one_stream():
    c = config()
    transport, _ = full.transport_for({}, dict(cohort='private', words=[]), c)
    assert transport.func is full.gemini_sessions
    assert full.transport_for({}, dict(cohort='public'), c)[0] is full.transcribe
    with pytest.raises(ValueError, match='pause sessions'):
        full.transport_for(dict(private_variant='gradium-consecutive-v1'), dict(cohort='private', words=[]), c)
    older = json.loads(model_config('gemini-3.5-transcribe-live').read_text())
    assert full.transport_for({}, dict(cohort='private', words=[]), older)[0] is full.transcribe


def test_gemini_sessions_send_every_source_frame_once_in_order(monkeypatch):
    captures = []

    async def fake(pcm, frames, config, key, log):
        captures.append((pcm, frames))
    monkeypatch.setattr(full, 'transcribe', fake)
    seconds = 905
    frames = seconds * 50
    words = words_between(0, seconds, gaps=[(150, 152), (300, 302), (450, 452), (600, 602), (750, 752)])
    source = bytes(range(256)) * (frames * 640 // 256)
    log = Log()
    asyncio.run(full.gemini_sessions(source + bytes(32000), frames, config(), 'fixture', log, words=words))
    windows = full.gemini_windows(words, frames)
    assert [n for _, n in captures] == [w['frames'] for w in windows]
    assert b''.join(pcm[:n * 640] for pcm, n in captures) == source
    assert all(pcm[n * 640:] == bytes(32000) for pcm, n in captures)
    header = log.events[0]
    assert header['kind'] == 'longform_sessions' and header['variant'] == full.GEMINI_PRIVATE_VARIANT
    assert header['windows'] == windows and header['additional_tail_seconds'] == len(windows) - 1
    assert log.events[-1]['kind'] == 'longform_complete'
