"""Gnani Prisma fixtures and local WebSocket tests. No provider hosts."""
import asyncio
import json
from pathlib import Path

import pytest
from websockets.asyncio.server import serve

from stt_bench import full_benchmark, gnani
from stt_bench.credentials import credential
from stt_bench.providers import reduce_events, transcript_at, validate
from stt_bench.streaming import EventLog, read_events
from stt_bench.turn_batch import OPT_IN
from stt_bench.turn_metrics import transcript_timeline
from stt_bench.turn_runner import validate_profile


def config():
    return json.loads(Path('config/models/gnani-prisma-v3.json').read_text())


def connected():
    return {'type': 'connected', 'request_id': 'r1',
            'config': {'sample_rate': 16000, 'chunk_size': 512, 'partials_enabled': False,
                       'language_code': 'en-IN', 'format': 'transcribe'}}


def start(utterance):
    return {'type': 'speech_start', 'utterance_id': utterance, 't_ms': 0}


def transcript(index, utterance, text):
    return {'type': 'transcript', 'text': text, 'segment_index': index, 'segment_id': f'r1-seg-{index}',
            'utterance_id': utterance, 'is_final': True, 'latency': 120, 'audio_duration_ms': 900.0}


def event(value, at):
    return {'kind': 'provider_message', 'time_seconds': at, 'message': value}


def test_config_headers_and_credentials():
    c = validate(config())
    assert credential('gnani', {'GNANI_API_KEY': 'fixture'}, None) == ('fixture', 'GNANI_API_KEY')
    assert gnani.headers(c, 'fixture') == {
        'x-api-key-id': 'fixture', 'model': 'prisma-v3.0', 'language_code': 'en-IN',
        'format': 'transcribe', 'x-sample-rate': '16000', 'x-idle-timeout-sec': '900'}
    for key, value in [('language', 'en-US'), ('format', 'verbatim'), ('model', 'prisma-v2.5'),
                       ('sample_rate', 8000), ('finalization', 'stream_end_after_tail'),
                       ('idle_timeout_seconds', 1000)]:
        with pytest.raises(ValueError):
            validate(dict(c, **{key: value}))


def test_turn_profile_is_the_model_config_with_controlled_turn_fields():
    profile = json.loads(Path('config/profiles/private-turns-v1/gnani-prisma-v3.json').read_text())
    assert {k: v for k, v in profile.items() if k in config()} == config()
    assert profile['turn_finalization_class'] == 'controlled'
    validate_profile(profile)
    assert 'gnani-prisma-v3' in OPT_IN and 'gnani-prisma-v3' in full_benchmark.FULL_MODELS


def test_replay_joins_segments_and_completes_when_every_utterance_is_transcribed():
    c = config()
    events = [event(connected(), .05),
              event(start('u1'), .5), event(transcript(1, 'u1', 'Hello there.'), 1.0),
              event(start('u2'), 1.2),
              dict(kind='speech_end', time_seconds=2.0),
              dict(kind='finalize_requested', time_seconds=2.0),
              event(transcript(2, 'u2', 'How are you?'), 2.3),
              dict(kind='model_accepted', time_seconds=2.3, model=c['model']),
              dict(kind='audio_complete', time_seconds=3.0),
              dict(kind='close_stream_requested', time_seconds=3.0),
              dict(kind='provider_terminal', time_seconds=3.0)]
    assert transcript_at(events, 2.0, c)['final_text'] == 'Hello there.'
    result = reduce_events(events, c)
    assert result['transcript'] == 'Hello there. How are you?' and result['transcript_complete']
    assert result['model_verified']
    assert result['completion_latency_ms'] == pytest.approx(1000)
    assert [s['text'] for s in full_benchmark.final_snapshots(events, c)] == [
        '', 'Hello there.', 'Hello there. How are you?']
    assert transcript_timeline(events, c)[-1]['text'] == 'Hello there. How are you?'


def test_an_open_utterance_at_close_leaves_the_stream_incomplete():
    c = config()
    events = [event(connected(), .05), event(start('u1'), .5),
              dict(kind='model_accepted', time_seconds=.5, model=c['model']),
              dict(kind='speech_end', time_seconds=1.0), dict(kind='finalize_requested', time_seconds=1.0),
              dict(kind='audio_complete', time_seconds=2.0),
              dict(kind='close_stream_requested', time_seconds=2.0),
              dict(kind='provider_terminal', time_seconds=2.0)]
    assert not reduce_events(events, c)['transcript_complete']


@pytest.mark.parametrize('payload', [
    {'type': 'error', 'message': 'Only 20 active connections are allowed at a time.'},
    {'type': 'transcript', 'text': 'x', 'segment_index': 0, 'is_final': True},
    {'type': 'transcript', 'text': 'x', 'segment_index': 1, 'is_final': False},
    {'type': 'speech_start'},
    {'type': 'connected', 'config': {'sample_rate': 16000, 'language_code': 'hi-IN', 'format': 'transcribe'}},
    {'type': 'mystery'},
])
def test_error_and_malformed_messages_fail(payload):
    with pytest.raises(gnani.shared.ProviderError):
        gnani.Protocol(config()).feed(payload)


def test_v2_5_fallback_is_a_model_mismatch():
    protocol = gnani.Protocol(config())
    protocol.feed(dict(transcript(1, 'u1', 'hello'), output={'literal': 'hello'}))
    assert protocol.model_mismatch


def test_transcribe_loopback_sends_headers_audio_and_two_commits(tmp_path):
    async def check():
        received, headers = [], []

        async def server(ws):
            headers.append({k: ws.request.headers[k] for k in ('x-api-key-id', 'model', 'language_code', 'format')})
            await ws.send(json.dumps(connected()))
            async for raw in ws:
                received.append(json.loads(raw) if isinstance(raw, str) else len(raw))
                if raw == b'\1' * 640:
                    await ws.send(json.dumps(start('u1')))
                if isinstance(raw, str) and len([r for r in received if isinstance(r, dict)]) == 1:
                    await ws.send(json.dumps(transcript(1, 'u1', 'hello world')))

        async with serve(server, '127.0.0.1', 0) as local:
            c = dict(config(), endpoint=f'ws://127.0.0.1:{local.sockets[0].getsockname()[1]}')
            log = EventLog(tmp_path / 'events.jsonl')
            try:
                await gnani.transcribe(b'\1' * 640 + bytes(640 * 50), 1, c, 'fixture-secret', log)
            finally:
                log.close()
        assert headers == [{'x-api-key-id': 'fixture-secret', 'model': 'prisma-v3.0',
                            'language_code': 'en-IN', 'format': 'transcribe'}]
        assert received[0] == 640 and received[1] == {'type': 'commit'}
        assert received[2:-1] == [640] * 50 and received[-1] == {'type': 'commit'}
        events = read_events(tmp_path / 'events.jsonl')
        result = reduce_events(events, config())
        assert result['transcript'] == 'hello world' and result['transcript_complete']
        assert 'fixture-secret' not in (tmp_path / 'events.jsonl').read_text()

    asyncio.run(check())


def test_private_windows_stay_under_the_session_limit():
    words = [{'word': 'w', 'start': i * 0.5, 'end': i * 0.5 + 0.3} for i in range(1800)]
    windows = full_benchmark.pause_windows(words, 906 * 50, full_benchmark.GNANI_SESSION_MIN_FRAMES,
                                           full_benchmark.GNANI_SESSION_MAX_FRAMES,
                                           full_benchmark.GNANI_FINAL_SESSION_MIN_FRAMES)
    assert len(windows) == 2 and sum(w['frames'] for w in windows) == 906 * 50
    assert all(w['frames'] / 50 + 1 < 900 for w in windows)
    transport, _ = full_benchmark.transport_for({}, {'cohort': 'private', 'words': words}, config())
    assert transport.func is full_benchmark.gnani_sessions
