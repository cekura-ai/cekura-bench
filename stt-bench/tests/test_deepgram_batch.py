import asyncio
import json
from pathlib import Path

import pytest

from stt_bench import deepgram_batch as db


def config():
    return db.load_config()


def test_config_pins_exact_version():
    c = config()
    assert c['version'] not in ('latest', 'beta') and c['expected_model_uuid']
    with pytest.raises(ValueError):
        bad = dict(c, version='latest')
        p = Path('/tmp/dg-batch-bad.json')
        p.write_text(json.dumps(bad))
        db.load_config(p)


def test_failure_classes():
    assert [db.failure_class(s) for s in (401, 429, 503, 400, None)] == [
        'authentication', 'rate_limit', 'server', 'request', 'transport']


def _item(tmp_path):
    import wave
    wav = tmp_path / 'a.wav'
    with wave.open(str(wav), 'wb') as w:
        w.setnchannels(1); w.setsampwidth(2); w.setframerate(16000); w.writeframes(b'\0\0' * 1600)
    return dict(clip_id='c', cohort='public', reference='hello world', audio=str(wav), audio_sha256=db.sha256(wav))


def _reply(config, version, uuid, transcript):
    return 200, json.dumps({'metadata': {'request_id': 'r', 'model_info': {uuid: {'version': version}}},
                            'results': {'channels': [{'alternatives': [{'transcript': transcript}]}]}})


def test_valid_and_model_identity(tmp_path, monkeypatch):
    c = config()
    item = _item(tmp_path)
    monkeypatch.setattr(db, 'post', lambda *a: _reply(c, c['version'], c['expected_model_uuid'], 'hello world'))
    row = asyncio.run(db.transcribe_one('t', c, item, 1))
    assert row['valid'] and row['word_errors']['substitutions'] + row['word_errors']['deletions'] + row['word_errors']['insertions'] == 0
    monkeypatch.setattr(db, 'post', lambda *a: _reply(c, 'other', c['expected_model_uuid'], 'hello world'))
    row = asyncio.run(db.transcribe_one('t', c, item, 1))
    assert not row['valid'] and row['failure_class'] == 'model_identity'
    monkeypatch.setattr(db, 'post', lambda *a: (503, 'busy'))
    row = asyncio.run(db.transcribe_one('t', c, item, 1))
    assert not row['valid'] and row['failure_class'] == 'server'
