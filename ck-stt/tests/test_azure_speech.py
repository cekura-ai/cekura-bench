"""Azure LLM Speech: configuration contract and reconstruction from SDK events."""
import asyncio
import json
from pathlib import Path

import pytest

from stt_bench import azure_speech
from stt_bench.providers import validate
from stt_bench.streaming import EventLog, read_events
from stt_bench.turn_runner import controlled_profile

BASE = json.loads(Path('config/models/azure-llm-speech.json').read_text())
PROFILE = json.loads(Path('config/profiles/private-turns-v1/azure-llm-speech.json').read_text())


class FakeSession:
    """Answers commit with a tokened final and stream close with session_stopped."""

    def __init__(self):
        self.events = asyncio.Queue()
        self.frames = 0

    async def send(self, value):
        if isinstance(value, (bytes, bytearray)):
            self.frames += 1
            if self.frames == 1:
                self.events.put_nowait({'type': 'recognizing', 'text': 'hello'})
            return
        if json.loads(value)['type'] == azure_speech.COMMIT:
            self.events.put_nowait({'type': 'recognized', 'text': 'Hello there.', 'commit_token': 1})
        else:
            self.events.put_nowait({'type': 'recognized', 'text': '', 'commit_token': 0})
            self.events.put_nowait({'type': 'session_stopped'})

    async def __aiter__(self):
        while True:
            event = await self.events.get()
            yield json.dumps(event)
            if event['type'] == 'session_stopped':
                return


def test_configs_validate_and_profile_is_controlled():
    assert validate(BASE) and validate(PROFILE)
    assert controlled_profile(PROFILE) == PROFILE
    assert PROFILE['turn_finalization_class'] == 'controlled'
    for bad in (dict(BASE, segmentation_silence_timeout_ms=500), dict(PROFILE, segmentation_silence_timeout_ms=1000)):
        with pytest.raises(ValueError):
            azure_speech.validate(bad)


def test_commit_exchange_replays_to_a_complete_transcript(tmp_path):
    async def go():
        log = EventLog(tmp_path / 'events.jsonl')
        log.emit('model_accepted', model=PROFILE['model'])
        await azure_speech.exchange(FakeSession(), bytes(640 * 53), 3, PROFILE, log)
        log.close()

    asyncio.run(go())
    events = read_events(tmp_path / 'events.jsonl')
    snap, result = azure_speech.replay(events, PROFILE)
    assert snap['text'] == 'Hello there.'
    assert result['transcript_complete'] and result['model_verified']
    assert result['finalize_latency_ms'] is not None


def test_segments_join_in_order_and_errors_fail():
    protocol = azure_speech.Protocol(BASE)
    for event in ({'type': 'recognizing', 'text': 'one'}, {'type': 'recognized', 'text': 'One.'},
                  {'type': 'recognizing', 'text': 'noise'}, {'type': 'recognized', 'text': ''},
                  {'type': 'recognized', 'text': 'Two.'}):
        protocol.feed(event)
    assert protocol.snapshot()['final_text'] == 'One. Two.'
    assert protocol.snapshot()['partial_text'] == ''
    with pytest.raises(Exception):
        protocol.feed({'type': 'error', 'details': 'refused'})
