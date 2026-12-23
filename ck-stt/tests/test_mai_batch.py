"""MAI-Transcribe batch: request shape, transcript reading and resume without a provider."""
import asyncio
import json

from stt_bench import mai_batch
from stt_bench.data import sha256

CONFIG = mai_batch.load_config()


def test_request_carries_the_model_and_the_audio():
    boundary, body = mai_batch.request_body(CONFIG, b'RIFFdata')
    assert boundary.encode() in body and b'RIFFdata' in body
    assert b'"model": "MAI-Transcribe-2.5"' in body and b'"locales": ["en"]' in body


def test_run_scores_once_and_resumes(tmp_path, monkeypatch):
    audio = tmp_path / 'a.wav'
    audio.write_bytes(b'RIFFdata')
    item = dict(clip_id='c1', cohort='public', reference='hello there', audio=str(audio),
                audio_sha256=sha256(audio), seconds=1.0)
    calls = []
    monkeypatch.setattr(mai_batch, 'items', lambda *a: [item])
    monkeypatch.setattr(mai_batch, 'post', lambda *a: calls.append(1) or (
        200, json.dumps({'combinedPhrases': [{'text': 'Hello there.'}]})))
    for _ in range(2):
        summary = asyncio.run(mai_batch.run('public', tmp_path / 'out', CONFIG, 'secret', 1))
    assert len(calls) == 1
    assert summary['cohorts']['public']['errors']['wer'] == 0
    assert 'secret' not in (tmp_path / 'out' / 'attempts.jsonl').read_text()


def test_refusal_is_recorded_with_the_key_removed(tmp_path, monkeypatch):
    audio = tmp_path / 'a.wav'
    audio.write_bytes(b'RIFFdata')
    item = dict(clip_id='c1', cohort='public', reference='hello', audio=str(audio), audio_sha256=sha256(audio),
                seconds=1.0)
    monkeypatch.setattr(mai_batch, 'post', lambda *a: (400, 'bad request secret'))
    row = asyncio.run(mai_batch.transcribe_one(CONFIG, 'secret', item, 1))
    assert not row['valid'] and row['error'] == 'bad request [REDACTED]'


def test_export_writes_one_file_per_cohort(tmp_path, monkeypatch):
    audio = tmp_path / 'a.wav'
    audio.write_bytes(b'RIFFdata')
    rows = [dict(clip_id=c, cohort=c, reference='hello', audio=str(audio), audio_sha256=sha256(audio), seconds=1.0)
            for c in ('public', 'private')]
    monkeypatch.setattr(mai_batch, 'items', lambda *a: rows)
    monkeypatch.setattr(mai_batch, 'TURNS', tmp_path / 'turns')
    (tmp_path / 'turns').mkdir()
    (tmp_path / 'turns' / 'manifest.json').write_text(json.dumps({'clips': []}))
    monkeypatch.setattr(mai_batch, 'post', lambda *a: (200, json.dumps({'combinedPhrases': [{'text': 'hello'}]})))
    asyncio.run(mai_batch.run('all', tmp_path / 'out', CONFIG, 'secret', 1, turns=tmp_path / 'turns'))
    assert mai_batch.export(tmp_path / 'out') == ['results-private.json', 'results-public.json']
    public = json.loads((tmp_path / 'out' / 'results-public.json').read_text())
    assert public['models'][mai_batch.MODEL]['items'][0]['status'] == 'valid'
    assert json.loads((tmp_path / 'out' / 'results-private.json').read_text())['clips'][0]['transcript'] == 'hello'


def test_throttling_does_not_use_up_attempts(tmp_path, monkeypatch):
    audio = tmp_path / 'a.wav'
    audio.write_bytes(b'RIFFdata')
    monkeypatch.setattr(mai_batch, 'items', lambda *a: [dict(clip_id='c', cohort='public', reference='hello',
                        audio=str(audio), audio_sha256=sha256(audio), seconds=1.0)])
    replies = [(429, 'slow'), (429, 'slow'), (429, 'slow'), (200, json.dumps({'combinedPhrases': [{'text': 'hello'}]}))]
    monkeypatch.setattr(mai_batch, 'post', lambda *a: replies.pop(0))

    async def nothing(_):
        return None
    monkeypatch.setattr(mai_batch.asyncio, 'sleep', nothing)
    summary = asyncio.run(mai_batch.run('public', tmp_path / 'out', CONFIG, 'secret', 1))
    assert summary['cohorts']['public']['usable'] == 1
