"""Spero Odesa-1 offline fixtures and local WebSocket tests. No provider hosts."""
import asyncio
import json
import pytest
from websockets.asyncio.server import serve
from test_providers import fast_audio
from stt_bench import spero as wire
from stt_bench import full_benchmark, provider_protocol
from stt_bench.catalog import model_config
from stt_bench.credentials import command_environment
from stt_bench.provider_protocol import ProviderError
from stt_bench.providers import validate, reduce_events, transcript_at
from stt_bench.streaming import EventLog, read_events
from stt_bench.turn_metrics import transcript_timeline

NAMES = ['spero-odesa-1-pro', 'spero-odesa-1-fast', 'spero-odesa-1-mini']
USAGE = {'type': 'usage', 'audio_seconds': 4.0, 'cost_usd': '0.000100', 'total_audio_seconds': 4.0,
         'total_cost_usd': '0.000100'}
SUMMARY = {'type': 'session_summary', 'total_audio_s': 4.0, 'turns': 2}


def config(name='spero-odesa-1-pro'):
    return json.loads(model_config(name).read_text())


def ready(c):
    return {'type': 'ready', 'model': c['model'], 'language': 'en', 'transcription_mode': 'verbatim',
            'smart_format': False}


def msg(value, at):
    return dict(kind='provider_message', time_seconds=at, message=value)


def partial(text):
    return {'type': 'partial', 'text': text, 'stable': text.rsplit(' ', 1)[0], 'audio_s': 1.0, 'latency_ms': 20.0}


def final(turn, text):
    return {'type': 'final', 'turn_id': turn, 'text': text, 'audio_s': 1.5, 'total_audio_s': 3.0, 'latency_ms': 600.0}


def stream(c=None):
    c = c or config()
    return [dict(kind='model_accepted', time_seconds=0, model=c['model']), msg(ready(c), .02),
            msg(partial('Hello there'), 1.0), msg(final(1, 'Hello there.'), 1.6),
            msg(partial('How are'), 2.4),
            dict(kind='speech_end', time_seconds=3), dict(kind='finalize_requested', time_seconds=3),
            msg(final(2, 'How are you?'), 3.2),
            dict(kind='audio_complete', time_seconds=4), dict(kind='close_stream_requested', time_seconds=4),
            msg(USAGE, 4.1), msg(SUMMARY, 4.2), dict(kind='provider_terminal', time_seconds=4.2)]


@pytest.mark.parametrize('name', NAMES)
def test_config_credentials_connection_and_messages(name):
    c = validate(config(name))
    assert c['provider'] == 'spero' and c['model'] == name.removeprefix('spero-')
    assert command_environment('spero', environ={'SPERO_API_KEY': 'fixture', 'ZOOM_API_KEY': 'x'},
                               env_file=None) == {'SPERO_API_KEY': 'fixture'}
    url, headers = wire.connection(c, 'fixture')
    assert url == f'wss://api.spero.audio/v1/audio/stream?model={c["model"]}&language=en'
    assert headers == {'Authorization': 'Bearer fixture'} and 'fixture' not in url
    p = wire.Protocol(c)
    assert p.setup() is None and p.finalize() == {'type': 'flush'} and p.finish(0) == {'type': 'stop'}
    for key, value in [('language', 'en-US'), ('model', 'odesa-2'), ('sample_rate', 24000),
                       ('finalize_ack_supported', True), ('completion_basis', 'session_closed_after_close'),
                       ('endpoint', 'wss://example.test/v1/audio/stream')]:
        with pytest.raises(ValueError):
            validate(dict(c, **{key: value}))


def test_turn_finals_join_in_order_and_session_summary_completes():
    c, events = config(), stream()
    r = reduce_events(events, c)
    assert r['transcript'] == 'Hello there. How are you?'
    assert r['transcript_complete'] and r['model_verified']
    assert r['final_transcript_received_seconds'] == 3.2
    assert r['finalize_latency_status'] == 'unsupported'
    assert r['first_partial_after_t0'] is None
    snap = transcript_at(events, 2.4, c)
    assert (snap['final_text'], snap['partial_text']) == ('Hello there.', 'How are')
    assert transcript_at(events, 1.0, c)['partial_text'] == 'Hello there'


def test_completion_requires_session_summary_after_our_stop():
    c = config()
    missing = [e for e in stream() if e.get('message', {}).get('type') != 'session_summary']
    assert not reduce_events(missing, c)['transcript_complete']
    early = missing[:4] + [msg(SUMMARY, 1.7)] + missing[4:]
    assert not reduce_events(early, c)['transcript_complete']


@pytest.mark.parametrize('field,value', [('model', 'odesa-1-mini'), ('language', 'es')])
def test_server_reported_model_and_language_must_match(field, value):
    c, events = config(), stream()
    events[1] = msg(dict(ready(c), **{field: value}), .02)
    assert not reduce_events(events, c)['model_verified']


def test_turns_out_of_order_or_rewritten_fail_closed():
    c = config()
    events = stream()
    events.insert(8, msg(final(1, 'Hello their.'), 3.3))
    assert not reduce_events(events, c)['transcript_complete']
    events = stream()
    events[3] = msg(final(2, 'Hello there.'), 1.6)
    events[7] = msg(final(1, 'How are you?'), 3.2)
    assert not reduce_events(events, c)['transcript_complete']


def test_partial_never_committed_by_stop_is_dropped_at_session_summary():
    c = config()
    events = stream()
    events.insert(11, msg(partial('And'), 4.15))
    assert transcript_at(events, 4.15, c)['partial_text'] == 'And'
    r = reduce_events(events, c)
    assert r['transcript_complete'] and r['transcript'] == 'Hello there. How are you?'


def test_filler_turn_with_no_final_completes_empty():
    # Seen live on a "Mhm." clip: a partial, no final after flush or stop, then session_summary.
    c = config()
    events = [dict(kind='model_accepted', time_seconds=0, model=c['model']), msg(ready(c), .28),
              msg(partial('Mm.'), .84), dict(kind='speech_end', time_seconds=1.04),
              dict(kind='finalize_requested', time_seconds=1.04), dict(kind='audio_complete', time_seconds=2.04),
              dict(kind='close_stream_requested', time_seconds=2.04),
              msg({'type': 'session_summary', 'total_audio_s': 1.76, 'turns': 1}, 2.12),
              dict(kind='provider_terminal', time_seconds=2.12)]
    r = reduce_events(events, c)
    assert r['transcript_complete'] and r['transcript'] == ''
    assert transcript_at(events, 2.0, c)['partial_text'] == 'Mm.'


def test_open_partial_without_session_summary_stays_incomplete():
    c = config()
    events = [e for e in stream() if e.get('message', {}).get('type') != 'session_summary']
    events.insert(10, msg(partial('And'), 4.15))
    assert not reduce_events(events, c)['transcript_complete']


def test_empty_final_completes_with_no_text():
    c = config()
    events = [e for e in stream() if e.get('message', {}).get('type') not in ('partial', 'final')]
    events.insert(5, msg(final(1, ''), 3.2))
    r = reduce_events(events, c)
    assert r['transcript_complete'] and r['transcript'] == ''


def test_errors_and_malformed_events_fail_closed():
    c = config()
    events = stream()
    events.insert(5, msg({'type': 'error', 'code': 'session_limit', 'message': 'Session limit reached.'}, 2.5))
    r = reduce_events(events, c)
    assert r['transport_failed'] and not r['transcript_complete']
    for bad in [{'type': 'final', 'text': 'hi'}, {'type': 'final', 'turn_id': '1', 'text': 'hi'},
                {'type': 'final', 'turn_id': 1, 'text': None}, {'type': 'partial', 'stable': 'hi'}]:
        with pytest.raises(ProviderError):
            wire.Protocol(c).feed(bad)


@pytest.mark.parametrize('code,failure', [(4401, 'authentication'), (4402, 'credits'), (4429, 'concurrency'),
                                          (4503, 'transient'), (4400, 'transient')])
def test_close_codes_are_classified(code, failure):
    from websockets.exceptions import ConnectionClosedError
    from websockets.frames import Close
    error = wire.closed_error(ConnectionClosedError(Close(code, ''), None))
    assert full_benchmark.classify([{'kind': 'error', 'error_message': str(error)}]) == failure
    assert wire.closed_error(ConnectionClosedError(Close(1011, ''), None)) is None


@pytest.mark.parametrize('code,failure', [('insufficient_balance', 'credits'), ('rate_limited', 'concurrency')])
def test_error_events_are_classified(code, failure):
    events = [msg({'type': 'error', 'code': code}, 1)]
    assert full_benchmark.classify(events) == failure


def test_full_benchmark_and_turn_reconstruction_use_the_spero_protocol():
    c, events = config(), stream()
    texts = [s['text'] for s in full_benchmark.final_snapshots(events, c)]
    assert texts == ['', 'Hello there.', 'Hello there. How are you?']
    assert transcript_timeline(events, c)[-1]['text'] == 'Hello there. How are you?'


async def fake_spero(ws, said, c, fault=None):
    assert ws.request.headers['Authorization'] == 'Bearer fixture-secret'
    query = dict(p.split('=') for p in ws.request.path.split('?', 1)[1].split('&'))
    assert query == {'model': c['model'], 'language': 'en'}
    if fault == 'balance':
        await ws.close(4402, 'Insufficient balance'); return
    await ws.send(json.dumps(dict(ready(c), model='other' if fault == 'model' else query['model'])))
    frames, turn = 0, 0
    async for raw in ws:
        if isinstance(raw, bytes):
            frames += 1
            if said and frames == 2:
                await ws.send(json.dumps(partial(said.split()[0])))
            continue
        kind = json.loads(raw)['type']
        if kind == 'flush' and said:
            turn += 1
            await ws.send(json.dumps(final(turn, said)))
        elif kind == 'stop':
            if fault == 'disconnect':
                await ws.close(); return
            await ws.send(json.dumps(USAGE))
            await ws.send(json.dumps(SUMMARY))
            await ws.close(); return


def run_local(tmp_path, monkeypatch, handler, c):
    monkeypatch.setattr(provider_protocol, 'stream_audio', fast_audio)
    async def scenario():
        async with serve(handler, '127.0.0.1', 0) as server:
            url = f'ws://127.0.0.1:{server.sockets[0].getsockname()[1]}/v1/audio/stream'
            log = EventLog(tmp_path / 'events.jsonl'); log.emit('clip_start')
            try:
                await wire.transcribe(bytes(640 * 60), 10, dict(c, endpoint=url), 'fixture-secret', log)
            except Exception as exc:
                log.emit('error', error_type=type(exc).__name__, error_message=str(exc)); raise
            finally:
                log.emit('clip_end'); log.close()
    asyncio.run(scenario())
    assert 'fixture-secret' not in (tmp_path / 'events.jsonl').read_text()
    return reduce_events(read_events(tmp_path / 'events.jsonl'), c)


@pytest.mark.parametrize('name', NAMES)
@pytest.mark.parametrize('said', ['hello world', ''])
def test_local_websocket_success(name, said, tmp_path, monkeypatch):
    c = config(name)
    r = run_local(tmp_path, monkeypatch, lambda ws: fake_spero(ws, said, c), c)
    assert r['transcript_complete'] and r['model_verified'] and r['transcript'] == said


@pytest.mark.parametrize('fault', ['model', 'disconnect', 'balance'])
def test_local_websocket_faults_never_become_success(fault, tmp_path, monkeypatch):
    c = config()
    with pytest.raises(ProviderError):
        run_local(tmp_path, monkeypatch, lambda ws: fake_spero(ws, 'hello', c, fault), c)
    events = read_events(tmp_path / 'events.jsonl')
    assert not reduce_events(events, c)['transcript_complete']
    if fault == 'balance':
        assert full_benchmark.classify(events) == 'credits'
