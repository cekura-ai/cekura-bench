"""Gemini Live Duplex 1: reply boundaries in its continuous output stream, with no provider involved."""

import numpy as np

from turn_taking_bench.author import service_bridge
from turn_taking_bench.s2s.gemini_duplex import ReplySplitter
from turn_taking_bench.s2s.onsets import output_onsets

RATE = 24000


def tone(seconds: float) -> np.ndarray:
    return 0.25 * np.sin(2 * np.pi * 220.0 * np.arange(int(RATE * seconds)) / RATE)


def hiss(seconds: float) -> np.ndarray:  # the stream's gaps: about -67 dBFS
    return np.random.default_rng(0).normal(0.0, 10 ** (-67 / 20), int(RATE * seconds))


def chunks(audio: np.ndarray, ms: int = 40):
    data = service_bridge.audio().to_pcm(audio * 32767.0)
    step = RATE * ms // 1000 * 2
    return [data[i : i + step] for i in range(0, len(data), step)]


def test_replies_start_at_speech_after_a_half_second_gap():
    # speech 1.0-2.0 and 2.3-2.8 (a 0.3 s gap: one reply), then 3.6-4.1 after 0.8 s
    stream = np.concatenate([hiss(1.0), tone(1.0), hiss(0.3), tone(0.5), hiss(0.8), tone(0.5), hiss(0.6)])
    splitter = ReplySplitter(RATE)
    marks = [m for c in chunks(stream) for m in splitter.feed(c)]
    assert marks == [("start", 24000), ("end", 67200), ("start", 86400), ("end", 98400)]


def test_continuous_replies_are_timed_on_the_playout_clock():
    # The first 1.0 s of hiss arrives at once; the reply after it arrives at t=0.5 but plays at 1.0.
    audio, ev = service_bridge.audio(), service_bridge.events()
    timeline, events, buffer, splitter = audio.AudioTimeline(RATE), [], bytearray(), ReplySplitter(RATE)
    pieces = chunks(np.concatenate([hiss(1.0), tone(0.5)]))
    for index, data in enumerate(pieces):
        timeline.record_pcm(data, 0.0 if index < 25 else 0.5 + (index - 25) * 0.04)
        buffer.extend(data)
        events += [ev.Event(0.0, ev.AGENT_AUDIO_START, {"sample": s}) for mark, s in splitter.feed(data) if mark == "start"]
    played = output_onsets(bytes(buffer), timeline, events, first_anchor="playout")
    assert [(o.anchor, round(o.t, 3)) for o in played] == [("playout", 1.0)]
    assert [round(o.t, 3) for o in output_onsets(bytes(buffer), timeline, events)] == [0.5]
