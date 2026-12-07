"""Kuroko (Spero / PatientDesk AI) as a streaming turn detector.

Kuroko is three parts (model card, write-up and ``kuroko_live.py``, see ``SOURCES``):

1. **Detector.** Silero VAD 6.2.3 on each channel in 32 ms chunks. Its
   probabilities become *units*: a run opens at 0.5 and closes below 0.35, runs
   are joined across gaps of up to six chunks, one-chunk blips and units under
   three chunks are dropped. A unit's end is certain ``known_s`` (0.26 s) after
   it and its onset ``begun_s`` (0.32 s) after it.
2. **Model.** A 14.9M-parameter causal transformer that hears two channels and
   answers 25 times a second about the first: ``claim`` (this sound claims the
   floor) and ``hold`` (the speaker holds the floor, pauses included) are the two
   the rules read. It runs as Spero's one-step ONNX export (40 ms a step, 20 s
   remembered). Two checkpoints: ``studio`` (``onnx/kuroko-stream.onnx``, the one
   entered on TurnBench) and ``phone`` (``onnx/kuroko-phone-stream.onnx``, tuned
   with agent-seat masking and 8 kHz G.711 line augmentation).
3. **Rules.**

   * *Interruption* (``Takes``, ``policy.json`` ``int``): a unit is committed once,
     when its claim reaches ``claim_fire`` between ``claim_from_s`` and
     ``sustained_s`` after its onset (no sooner than ``begun_s``), or else when it
     has lasted ``sustained_s`` (known ``known_s`` later). The claim rising to
     ``claim_rise`` from under half of it commits too, unit or none.
   * *End of turn, agent seat* (``Ends``, ``phone/seat.json``), the default: one
     speaker heard alone, as a voice agent hears its caller before it replies.
     Every stop opens a candidate, committed at the first answer at or after
     ``stop + known_s + wait_s`` whose ``hold`` is at or under ``fire``, else at
     ``stop + known_s + deadline_s``, unless the speaker is back for
     ``resumed_s`` first.
   * *End of turn, two people* (``policy.json`` ``eot``, ``end_rule="policy"``):
     the turn-1-mini rules Kuroko was entered with, which wait for the partner to
     take over. They need the partner's recorded channel (``partner="channel"``).

The detector, ``Units``, ``Takes`` and ``Ends`` follow Spero's streaming reference
``kuroko_live.py`` (Apache-2.0, pinned below) line for line, and every setting is
read from Spero's pinned files (``policy.json``, ``phone/seat.json``,
``onnx/tone-openyap.json``), never typed here. ``scripts/kuroko_live_parity.py``
runs the pinned reference beside this adapter and compares event times. The
two-person end-of-turn rules have no published code; they are implemented from
the write-up and Spero's review of this adapter (``TwoPersonEnds``).

**Partner channel.** ``partner="silence"`` (default) gives the model a digitally
silent second channel with a room tone drawn from ``onnx/tone-openyap.json``
under it (the model has only heard rooms), so the streamed channel is all it
hears, as with every other detector here. ``partner="channel"`` feeds the other
recorded channel in lockstep: the runner's ``begin_conversation`` hook hands the
adapter the conversation, and frame ``i`` of the partner is read only when frame
``i`` of the streamed channel is pushed.

**Timing.** Events carry the times ``kuroko_live.py`` gives them: detector times
plus ``known_s``/``begun_s``, answer times ``(k + 1) x 40 ms`` plus how far the
resampler reads ahead (0.625 ms at 48 kHz). The rules are asked after every
detector chunk and every answer, in the order their blocks end, so each event is
committed no later than the audio pushed (TurnBench's causality rule).
"""

from __future__ import annotations

import json
import math
from collections.abc import Sequence
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np

from turn_taking_bench import assets
from turn_taking_bench.assets import HfFile
from turn_taking_bench.model import FRAME_S, Event

MODEL_NAME = "kuroko"

SOURCES = {
    "weights": "https://huggingface.co/cloud0day3/kuroko",
    "write_up": "https://spero.patientdesk.ai/blog/kuroko",
    "rules_origin": "https://github.com/P99Lab/turn-1-mini (README, section 3)",
    "streaming_reference": "kuroko_live.py in the weights repository",
}

# ---- pinned assets -------------------------------------------------------------

KUROKO_HF_REPO = "cloud0day3/kuroko"
KUROKO_HF_REVISION = "d60fe92c332ce2171a5774bb1635b33eddfd4d26"  # 2026-12-07: phone checkpoint, seat, tone


def _hf(name: str, filename: str, sha256: str) -> HfFile:
    return HfFile(name=name, repo_id=KUROKO_HF_REPO, filename=filename, revision=KUROKO_HF_REVISION, sha256=sha256)


KUROKO_STREAM = _hf("kuroko-stream.onnx", "onnx/kuroko-stream.onnx",
                    "b234ddd786d9d4703b7e878b9bbe5deb17ea11bb6080c7652c63d3ae9f8ef82d")
KUROKO_PHONE_STREAM = _hf("kuroko-phone-stream.onnx", "onnx/kuroko-phone-stream.onnx",
                          "e2704eacd1098d5a9f084b5ae5648882bf70cfc5b02abb083907b9319a67975c")
# Silero VAD 6.2.3 as Spero ships it beside the model (MIT); the same bytes as the
# Silero file Smart Turn v3's adapter pins.
KUROKO_SILERO = _hf("silero_vad.onnx", "onnx/silero_vad.onnx",
                    "1a153a22f4509e292a94e67d6f9b85e8deb25b4988682b7e174c65279d8788e3")
KUROKO_POLICY = _hf("policy.json", "policy.json",
                    "4b072f610cd18bfce156946f4f0bfcc947f51ab995bc92cdfa510223d1af2a2f")
KUROKO_SEAT = _hf("seat.json", "phone/seat.json",
                  "4e05f4039ac7c714675626883b7b7b61a4a440c22dc11d201ca2e31582e6a90c")
KUROKO_TONE = _hf("tone-openyap.json", "onnx/tone-openyap.json",
                  "b28059a14ae1707cde411c94b09e53e008b8f3342daf6c9808fb510f714f2788")
# Spero's streaming reference: read by the tests (its unit constants) and run,
# sandboxed, by scripts/kuroko_live_parity.py. Never imported by the adapter.
KUROKO_LIVE = _hf("kuroko_live.py", "kuroko_live.py",
                  "3558ce04ae7a2c6557a23752aa027cb66df4b4e28b0c6d1f92182114f703b518")
# Kuroko's events on TurnBench's 38 dev conversations (scripts/kuroko_parity.py).
KUROKO_DEV_PREDICTIONS = _hf("predictions-dev.json", "predictions-dev.json",
                             "3e53aa305820f1e2ab04112f1d987dac944ab1e131c6b92234a8c6c279512573")

ASSETS: list[assets.Asset] = [KUROKO_STREAM, KUROKO_PHONE_STREAM, KUROKO_SILERO, KUROKO_POLICY, KUROKO_SEAT,
                              KUROKO_TONE, KUROKO_LIVE, KUROKO_DEV_PREDICTIONS]
CHECKPOINTS: dict[str, HfFile] = {"studio": KUROKO_STREAM, "phone": KUROKO_PHONE_STREAM}
DEFAULT_SEAT = {"studio": "base_wideband", "phone": "phone_wideband"}  # entries of phone/seat.json

# ---- the model's stream (model card, "One step at a time") ----------------------

SR = 16_000
STEP = 640  # 40 ms of 16 kHz audio per answer
HOP = 320  # the 20 ms before a step the next step hears again
ANSWER_HZ = 25
ANSWER_S = STEP / SR
ANSWERS = (
    "voice", "claim", "hold",
    *(f"{who} speaks {start:g} to {end:g} s ahead"
      for who in ("own", "partner") for start, end in ((0.0, 0.2), (0.2, 0.6), (0.6, 1.2), (1.2, 2.0))),
)
CLAIM, HOLD = ANSWERS.index("claim"), ANSWERS.index("hold")
CONTEXT = 500  # answers remembered: 20 s
FLOOR = 1e-10  # added to each mel band's energy before the log, as in training
MELS = 80

# ---- the detector and the rules' bookkeeping (kuroko_live.py) ---------------------

VAD_CHUNK = 512  # Silero's 32 ms step at 16 kHz
VAD_CHUNK_S = VAD_CHUNK / SR
# how detector chunks become units: open, close, longest gap joined, shortest run, shortest unit
UNIT_ON, UNIT_OFF, UNIT_MAX_GAP, UNIT_MIN_RUN, UNIT_MIN_CHUNKS = 0.5, 0.35, 6, 2, 3
UNITS_KEPT = 64  # units remembered: the rules look back a few seconds
REMEMBERED = 256  # answers, and decisions, remembered
SEAT_READ = round(3.6 * ANSWER_HZ)  # answers read after a stop
_EDGE, _SEAT_EDGE = 1e-9, 1e-6
_EPS = 1e-9

TAKE_KEYS = ("known_s", "begun_s", "sustained_s", "claim_fire", "claim_from_s", "claim_rise")
SEAT_KEYS = ("wait_s", "fire", "deadline_s", "resumed_s", "known_s")
EOT_KEYS = ("known_s", "begun_s", "wait_s", "partner_s", "deadline_s", "resumed_s", "held_s", "confirm_s",
            "partner_claim", "claim_from_s")

DEFAULT_CONFIG: dict[str, Any] = {
    # "studio": onnx/kuroko-stream.onnx, as entered on TurnBench. "phone": onnx/kuroko-phone-stream.onnx,
    # tuned for the agent seat and 8 kHz phone lines.
    "checkpoint": "studio",
    # "silence": the streamed channel alone, with a room tone on the model's second channel (an agent
    # before it replies). "channel": the other recorded channel, read in lockstep.
    "partner": "silence",
    # end-of-turn rule: "seat" (hold head, phone/seat.json) or "policy" (two people, policy.json eot).
    # None: "seat" with a silent partner, "policy" with the partner's channel.
    "end_rule": None,
    "seat": None,  # entry of phone/seat.json; None: base_wideband for studio, phone_wideband for phone
    "seat_override": None,  # overrides of the seat entry's keys, e.g. {"deadline_s": 2.0}
    "eot": None,  # overrides of policy.json eot keys (end_rule="policy")
    "interruption": None,  # overrides of policy.json int keys
    # room tone (onnx/tone-openyap.json) under the model's second channel. None: on for a silent partner,
    # off for a recorded one (the model was trained on rooms, floor 1e-10).
    "tone": None,
    "tone_seed": 0,  # the tone is drawn again every step, from this seed per channel
    "context": CONTEXT,  # answers the stream remembers (model card: 500 = 20 s)
    "floor": FLOOR,  # mel floor of a channel with a room
    "int16": True,  # quantise to 16 bits before the model, as it was trained (card: floats move answers up to 0.02)
    "onnx_threads": 1,  # intra-op threads per session
    "assets_dir": None,  # default: <turn-taking-bench>/.assets/kuroko or $TURN_TAKING_BENCH_ASSETS_DIR
}


# ---- settings, from Spero's pinned files ------------------------------------------------


def load_settings(directory: Path) -> dict[str, Any]:
    """policy.json, phone/seat.json and the room tone, from the verified assets."""
    assets.require(directory, [KUROKO_POLICY, KUROKO_SEAT, KUROKO_TONE], MODEL_NAME)
    policy = json.loads((directory / KUROKO_POLICY.name).read_text(encoding="utf-8"))
    seat = json.loads((directory / KUROKO_SEAT.name).read_text(encoding="utf-8"))
    tone = json.loads((directory / KUROKO_TONE.name).read_text(encoding="utf-8"))
    return {"policy": policy, "seat": seat, "tone": tone}


def _pick(block: dict[str, Any], keys: Sequence[str], overrides: dict[str, Any] | None, what: str) -> dict[str, float]:
    unknown = set(overrides or {}) - set(keys)
    if unknown:
        raise KeyError(f"unknown kuroko {what} keys: {sorted(unknown)}; known: {sorted(keys)}")
    missing = [key for key in keys if key not in block]
    if missing:
        raise KeyError(f"kuroko {what} settings lack {missing}")
    return {key: float((overrides or {}).get(key, block[key])) for key in keys}


# ---- streaming resampler: scipy.signal.resample_poly, sample for sample ----------


def resample_poly_filter(up: int, down: int) -> np.ndarray:
    """The FIR filter ``scipy.signal.resample_poly(x, up, down)`` builds with its
    default ``window=('kaiser', 5.0)``: ``firwin(2 * half_len + 1, 1 / max_rate)``
    (sinc lowpass, Kaiser window, unit DC gain) times ``up``. kuroko_live.py's
    ``Decimator`` uses the same taps for 48 and 24 kHz."""
    max_rate = max(up, down)
    half_len = 10 * max_rate
    taps = 2 * half_len + 1
    cutoff = 1.0 / max_rate
    m = np.arange(taps) - (taps - 1) / 2.0
    h = cutoff * np.sinc(cutoff * m) * np.kaiser(taps, 5.0)
    h /= h.sum()
    return h * up


class PolyphaseResampler:
    """``resample_poly`` (what ``kuroko.features`` uses) one frame at a time.

    resample_poly's output ``m`` is the centred filter over the zero-stuffed
    input: ``y[m] = sum_i h[i] * xu[m * down + half_len - i]``. It is computable
    once input sample ``(m * down + half_len) // up`` has arrived (30 samples,
    0.625 ms, ahead at 48 kHz -> 16 kHz); ``flush`` supplies the zeros past the
    end and truncates to ``ceil(len * up / down)`` samples, as resample_poly does.
    """

    def __init__(self, orig_freq: int, new_freq: int) -> None:
        g = math.gcd(int(orig_freq), int(new_freq))
        self.up, self.down = int(new_freq) // g, int(orig_freq) // g
        self.identity = self.up == 1 and self.down == 1
        self.h = resample_poly_filter(self.up, self.down) if not self.identity else np.ones(1)
        self.half_len = (len(self.h) - 1) // 2
        self.reset()

    @property
    def reach_samples(self) -> int:
        """Input samples an output sample reads past its own moment."""
        return self.half_len // self.up

    def reset(self) -> None:
        self._x = np.zeros(0, dtype=np.float64)  # input kept from index self._x0
        self._x0 = 0
        self._n_in = 0
        self._next = 0  # next output index

    def _xu(self, q: np.ndarray) -> np.ndarray:
        """Zero-stuffed input at upsampled indices ``q`` (zeros outside the signal)."""
        flat = q.reshape(-1)
        out = np.zeros(flat.shape, dtype=np.float64)
        on = (flat >= 0) & (flat % self.up == 0)
        idx = flat[on] // self.up - self._x0
        valid = (idx >= 0) & (idx < len(self._x))
        out[np.flatnonzero(on)[valid]] = self._x[idx[valid]]
        return out.reshape(q.shape)

    def _emit(self, last_m: int) -> np.ndarray:
        if last_m < self._next:
            return np.zeros(0, dtype=np.float32)
        i = np.arange(len(self.h))
        parts = []
        for first in range(self._next, last_m + 1, 4096):  # bounded memory for long pushes
            ms = np.arange(first, min(first + 4096, last_m + 1))
            q = ms[:, None] * self.down + self.half_len - i[None, :]
            parts.append((self._xu(q) * self.h[None, :]).sum(axis=1))
        y = np.concatenate(parts)
        self._next = last_m + 1
        keep_from = max(0, (self._next * self.down - self.half_len) // self.up - 1)  # oldest input still needed
        if keep_from > self._x0:
            self._x = self._x[keep_from - self._x0:]
            self._x0 = keep_from
        return y.astype(np.float32)

    def push(self, samples: np.ndarray) -> np.ndarray:
        if self.identity:
            self._n_in += len(samples)
            return samples.astype(np.float32, copy=True)
        self._x = np.concatenate([self._x, samples.astype(np.float64)])
        self._n_in += len(samples)
        # output m needs input index (m * down + half_len) // up <= n_in - 1
        last_m = ((self._n_in - 1) * self.up + self.up - 1 - self.half_len) // self.down
        n_out = math.ceil(self._n_in * self.up / self.down)
        return self._emit(min(last_m, n_out - 1))

    def flush(self) -> np.ndarray:
        if self.identity:
            return np.zeros(0, dtype=np.float32)
        return self._emit(math.ceil(self._n_in * self.up / self.down) - 1)


# ---- the model, one 40 ms step at a time -------------------------------------------


@lru_cache(maxsize=None)
def _stream_session(path: str, threads: int):
    import onnxruntime as ort

    so = ort.SessionOptions()
    so.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    so.inter_op_num_threads = 1
    if threads:
        so.intra_op_num_threads = int(threads)
    return ort.InferenceSession(path, sess_options=so, providers=["CPUExecutionProvider"])


class KurokoStream:
    """The model card's ``answer(k, audio)`` loop (kuroko_live.py ``Stream``): one
    memory, the 11 answers about channel 0 of the (2, 640) audio it is given,
    sized by what the ONNX file takes in. A second instance fed the channels the
    other way round answers about the other speaker."""

    def __init__(self, onnx_path: Path, *, context: int = CONTEXT, threads: int = 1) -> None:
        self.session = _stream_session(str(onnx_path), int(threads))
        shapes = {given.name: given.shape for given in self.session.get_inputs()}
        self.layers = sum(name.startswith("key") for name in shapes)
        self.heads, self.size = int(shapes["key0"][0]), int(shapes["key0"][1])
        pairs = int(shapes["cos"][0])
        self.context = int(context)
        self.turns = 1.0 / 10_000 ** (np.arange(pairs) / pairs)
        self.reset()

    def reset(self) -> None:
        c = self.context
        self.k = 0
        self.audio = np.zeros((2, HOP + STEP), np.float32)
        self.heard = np.zeros((2, 4, MELS), np.float32)
        self.mask = np.full(c, -1e30, np.float32)
        self.keys = [np.zeros((self.heads, self.size, c), np.float32) for _ in range(self.layers)]
        self.values = [np.zeros((self.heads, c, self.size), np.float32) for _ in range(self.layers)]

    def step(self, mine: np.ndarray, theirs: np.ndarray, floor: np.ndarray) -> np.ndarray:
        self.audio[:, :HOP] = self.audio[:, STEP:]
        self.audio[0, HOP:], self.audio[1, HOP:] = mine, theirs
        angle = self.k * self.turns
        feeds = {
            "audio": self.audio,
            "floor": floor,
            "heard": self.heard,
            "cos": np.cos(angle).astype(np.float32),
            "sin": np.sin(angle).astype(np.float32),
            "mask": self.mask,
        }
        for layer in range(self.layers):
            feeds[f"key{layer}"] = self.keys[layer]
            feeds[f"value{layer}"] = self.values[layer]
        answers, heard, made_keys, made_values = self.session.run(["answers", "heard_next", "keys", "values"], feeds)
        place = self.k % self.context
        for layer in range(self.layers):
            self.keys[layer][:, :, place] = made_keys[layer]
            self.values[layer][:, place] = made_values[layer]
        self.mask[place] = 0.0
        self.heard = np.asarray(heard, np.float32)
        self.k += 1
        return np.asarray(answers, np.float32)


# ---- units and answers (kuroko_live.py Units, Answers, _Once) ---------------------------


class Units:
    """Stretches of sound from the detector's probabilities as they arrive: a run
    of chunks opens at 0.5 and closes below 0.35, runs are joined across gaps of up
    to six chunks, and one-chunk blips and units under three chunks are dropped."""

    def __init__(self) -> None:
        self.joined: list[list[int]] = []  # closed runs of two chunks or more, joined across short gaps
        self.open = -1  # where the run under way began, or -1
        self.heard = 0

    def push(self, probability: float) -> None:
        if self.open < 0:
            if probability >= UNIT_ON:
                self.open = self.heard
        elif probability < UNIT_OFF:
            if self.heard - self.open >= UNIT_MIN_RUN:
                self._join(self.joined, self.open, self.heard)
                del self.joined[:-UNITS_KEPT]
            self.open = -1
        self.heard += 1

    def get(self) -> list[tuple[int, int]]:
        """The units so far as (first chunk, the chunk after the last), oldest
        first. The last may be under way."""
        runs = self.joined
        if self.open >= 0 and self.heard - self.open >= UNIT_MIN_RUN:
            runs = [list(run) for run in runs]
            self._join(runs, self.open, self.heard)
        return [(start, end) for start, end in runs if end - start >= UNIT_MIN_CHUNKS]

    def closed(self) -> list[tuple[int, int]]:
        """``get()`` without a last unit that is still sounding."""
        units = self.get()
        if units and self.open >= 0 and units[-1][1] == self.heard:
            return units[:-1]
        return units

    @staticmethod
    def _join(runs: list[list[int]], start: int, end: int) -> None:
        if runs and start - runs[-1][1] <= UNIT_MAX_GAP:
            runs[-1][1] = end
        else:
            runs.append([start, end])


class Answers:
    """One of the model's answers over time; the last few seconds are kept."""

    def __init__(self) -> None:
        self.kept = np.zeros(REMEMBERED, np.float32)
        self.count = 0

    def push(self, value: float) -> None:
        self.kept[self.count % REMEMBERED] = value
        self.count += 1

    def at(self, k: int) -> np.float32:
        return self.kept[k % REMEMBERED]

    @property
    def oldest(self) -> int:
        return max(0, self.count - REMEMBERED)


class _Once:
    """Keys seen, the oldest forgotten: a unit is decided once, and two rules that
    land on one moment commit one event."""

    def __init__(self, size: int) -> None:
        self.size = size
        self.seen: dict[Any, None] = {}

    def __contains__(self, key: Any) -> bool:
        return key in self.seen

    def add(self, key: Any) -> bool:
        if key in self.seen:
            return False
        self.seen[key] = None
        if len(self.seen) > self.size:
            del self.seen[next(iter(self.seen))]
        return True


Decision = tuple[str, str, float]  # (event kind, reason, time)


# ---- the rules -----------------------------------------------------------------------


class Takes:
    """The interruption rule (kuroko_live.py ``Takes``, policy.json ``int``). A
    sound is committed once: when it has lasted ``sustained_s``, or sooner, when
    the claim reaches ``claim_fire`` between ``claim_from_s`` and ``sustained_s``
    after its onset (no sooner than ``begun_s``), even if the unit has closed. The
    claim rising to ``claim_rise`` from under half of it commits too, unit or
    none. A sound that ends without either is let pass (no event)."""

    def __init__(self, take: dict[str, float], lookahead_s: float) -> None:
        self.take = take
        self.lookahead_s = lookahead_s
        self.fire, self.rise = np.float32(take["claim_fire"]), np.float32(take["claim_rise"])
        self.rearm = np.float32(take["claim_rise"] / 2)
        self.settled = _Once(REMEMBERED)
        self.said = _Once(32)
        self.armed = True
        self.read = 0  # answers looked at for a rise

    def _reached(self, claim: Answers, since: float, until: float) -> float:
        """When the claim first reaches the level among the answers whose 40 ms end from ``since`` to ``until``."""
        first = max(claim.oldest, math.ceil(since * ANSWER_HZ - _EDGE) - 1)
        last = min(claim.count, math.floor(until * ANSWER_HZ + _EDGE))
        for k in range(first, last):
            if claim.at(k) >= self.fire:
                return (k + 1) / ANSWER_HZ + self.lookahead_s
        return math.inf

    def poll(self, units: Sequence[tuple[int, int]], claim: Answers, now: float) -> list[Decision]:
        take = self.take
        found: list[Decision] = []
        for first, after in units:
            if first in self.settled:
                continue
            onset, offset = first * VAD_CHUNK_S, after * VAD_CHUNK_S
            lasted = offset - onset >= take["sustained_s"]
            length = onset + take["sustained_s"] + take["known_s"] if lasted else math.inf
            said = max(self._reached(claim, onset + take["claim_from_s"], onset + take["sustained_s"]),
                       onset + take["begun_s"])
            when = min(length, said)
            if when <= now:
                self.settled.add(first)
                if self.said.add(when):
                    found.append(("interruption", "claim" if said <= length else "length", when))
            elif now >= max(onset + take["sustained_s"], offset) + take["known_s"]:
                self.settled.add(first)
                found.append(("pass", "pass", offset))
        for k in range(max(self.read, claim.oldest), claim.count):
            value = claim.at(k)
            if not self.armed and value < self.rearm:
                self.armed = True
            if self.armed and value >= self.rise:
                self.armed = False
                at = (k + 1) / ANSWER_HZ + self.lookahead_s
                if self.said.add(at):
                    found.append(("interruption", "claim_rise", at))
        self.read = max(self.read, claim.count)
        return found


def _back(units: Sequence[tuple[int, int]], index: int, resumed_s: float) -> float:
    """When the speaker is known to be back after unit ``index``: the onset plus
    ``resumed_s`` of the first later unit lasting that long, as known now."""
    for onset, offset in units[index + 1:]:
        if offset * VAD_CHUNK_S - onset * VAD_CHUNK_S >= resumed_s:
            return onset * VAD_CHUNK_S + resumed_s
    return math.inf


class Ends:
    """The end of a turn from the speaker alone (kuroko_live.py ``Ends``, the
    agent seat, settings from phone/seat.json). Every stop opens a candidate,
    committed ``deadline_s`` after the stop, or sooner, once ``hold`` is at or
    under ``fire``, read from ``wait_s`` after the stop is known; unless the
    speaker is back by then, heard again for ``resumed_s``. One event per stop:
    seat.json's ``confirm_s`` is not used (its own note: as kuroko_live.py)."""

    def __init__(self, seat: dict[str, float], lookahead_s: float) -> None:
        self.seat = seat
        self.lookahead_s = lookahead_s
        self.fire = np.float32(seat["fire"])
        self.settled = _Once(REMEMBERED)  # the chunks at which the units decided so far stopped
        self.said = _Once(32)

    def poll(self, units: Sequence[tuple[int, int]], hold: Answers, now: float) -> list[Decision]:
        seat = self.seat
        found: list[Decision] = []
        for index, (_, after) in enumerate(units):
            if after in self.settled:
                continue
            stop = after * VAD_CHUNK_S
            limit = stop + max(seat["deadline_s"], seat["wait_s"])
            commit, reason = limit, "deadline"
            first = math.floor(stop * ANSWER_HZ)
            for k in range(max(hold.oldest, first), min(hold.count, first + SEAT_READ)):
                time = (k + 1) / ANSWER_HZ + self.lookahead_s
                if time > limit + seat["known_s"] + _SEAT_EDGE:
                    break
                if time >= stop + seat["wait_s"] + seat["known_s"] - _SEAT_EDGE and hold.at(k) <= self.fire:
                    if time - seat["known_s"] < limit:
                        commit, reason = time - seat["known_s"], "hold"
                    break
            at = commit + seat["known_s"]
            if at > now:
                continue
            self.settled.add(after)
            if commit >= _back(units, index, seat["resumed_s"]):
                found.append(("dropped", "resumed", at))
                continue
            if self.said.add(at):
                found.append(("eot", reason, at))
        return found

    def pending(self, units: Sequence[tuple[int, int]], closed: Sequence[tuple[int, int]]) -> bool:
        """At the end of the audio: a stop not yet decided whose speaker never came back."""
        return any(after not in self.settled and _back(units, index, self.seat["resumed_s"]) == math.inf
                   for index, (_, after) in enumerate(closed))


@dataclass
class _Candidate:
    first_at: float | None = None
    closed: bool = False


class TwoPersonEnds:
    """The end of a turn between two people: turn-1-mini's rules with Kuroko's
    ``policy.json`` ``eot`` settings (write-up, "The rules"; no published code).

    Every stop of the speaker opens a candidate, committed no sooner than
    ``wait_s`` after the stop is known (the gate, ``stop + known_s + wait_s``), at
    the first of: (a) the partner heard for ``partner_s`` without a break,
    counted from the partner unit's onset (``onset + partner_s + known_s``); (b)
    the partner's claim reaching ``partner_claim``, read from ``claim_from_s``
    after the partner unit's onset and on past the unit's end; (c) ``deadline_s``
    after the stop. Dropped if the speaker is back for ``resumed_s`` first. If the
    partner had been talking ``held_s`` at the stop and still is ``wait_s`` later,
    committed at the gate whatever the speaker does. A candidate still standing
    ``confirm_s`` after the stop is committed again. Partner units that ended
    before the stop are not read. Readings of (a), (b) and the end of the audio
    are Spero's review of this adapter (PR #120)."""

    def __init__(self, eot: dict[str, float], lookahead_s: float) -> None:
        self.eot = eot
        self.lookahead_s = lookahead_s
        self.partner_claim = np.float32(eot["partner_claim"])
        self.candidates: dict[int, _Candidate] = {}
        self._claim_scan: dict[int, tuple[int, float]] = {}  # partner unit -> (next answer to read, first claim)

    def _claim_time(self, first: int, claims: list[float]) -> float:
        """The first partner answer at or over ``partner_claim`` from ``claim_from_s``
        after the partner unit that begins at chunk ``first``, if any yet."""
        onset = first * VAD_CHUNK_S
        k, found = self._claim_scan.get(first, (max(0, math.ceil((onset + self.eot["claim_from_s"]) * ANSWER_HZ
                                                                     - _EDGE) - 1), math.inf))
        while found == math.inf and k < len(claims):
            if claims[k] >= self.partner_claim:
                found = (k + 1) / ANSWER_HZ + self.lookahead_s
            k += 1
        self._claim_scan[first] = (k, found)
        return found

    def poll(self, own: Sequence[tuple[int, int]], partner: Sequence[tuple[int, int]], claims: list[float],
             now: float) -> list[Decision]:
        e = self.eot
        k = e["known_s"]
        found: list[Decision] = []
        for index, (_, after) in enumerate(own):
            cand = self.candidates.get(after)
            if cand is not None and cand.closed:
                continue
            stop = after * VAD_CHUNK_S
            gate = stop + k + e["wait_s"]
            if now < gate - _EPS:
                continue
            cand = self.candidates.setdefault(after, _Candidate())
            back = _back(own, index, e["resumed_s"]) + k  # known resumed_s after it began, plus the detector's delay
            if cand.first_at is None:
                times: list[tuple[float, str]] = []
                held = False
                for p_first, p_after in partner:
                    onset, offset = p_first * VAD_CHUNK_S, p_after * VAD_CHUNK_S
                    if offset < stop - _EPS:
                        continue  # ended before the stop
                    if onset <= stop - e["held_s"] + _EPS and offset >= stop + e["wait_s"] - _EPS:
                        held = True
                        times.append((gate, "held"))
                    if offset - onset >= e["partner_s"] - _EPS:
                        times.append((max(onset + e["partner_s"] + k, gate), "partner_heard"))
                    claim_at = self._claim_time(p_first, claims)
                    if claim_at < math.inf:
                        times.append((max(claim_at, onset + e["begun_s"], gate), "partner_claim"))
                times.append((stop + k + e["deadline_s"], "deadline"))
                due = [t for t in times if t[0] <= now + _EPS]
                if due:
                    when, reason = min(due)
                    if held or when < back:
                        cand.first_at = when
                        found.append(("eot", reason, when))
                    else:
                        cand.closed = True
                        found.append(("dropped", "resumed", back))
                    continue
                if back <= now:
                    cand.closed = True
                    found.append(("dropped", "resumed", back))
                continue
            confirm_at = stop + k + e["confirm_s"]
            if back <= confirm_at and back <= now:
                cand.closed = True
            elif now >= confirm_at - _EPS:
                cand.closed = True
                found.append(("eot", "confirm", confirm_at))
        if len(self.candidates) > REMEMBERED:
            for key in sorted(self.candidates)[: len(self.candidates) - REMEMBERED]:
                del self.candidates[key]
        return found

    def pending(self, own: Sequence[tuple[int, int]], closed: Sequence[tuple[int, int]]) -> bool:
        """At the end of the audio: a candidate still standing that the speaker never came back to."""
        for index, (_, after) in enumerate(closed):
            cand = self.candidates.get(after)
            if cand is not None and cand.closed:
                continue
            if _back(own, index, self.eot["resumed_s"]) == math.inf:
                return True
        return False


# ---- the adapter ----------------------------------------------------------------------


class Kuroko:
    """One speaker channel of a conversation through Kuroko (module docstring)."""

    def __init__(self, *, checkpoint: str = "studio", partner: str = "silence", end_rule: str | None = None,
                 seat: str | None = None, seat_override: dict[str, float] | None = None,
                 eot: dict[str, float] | None = None, interruption: dict[str, float] | None = None,
                 tone: bool | None = None, tone_seed: int = 0, context: int = CONTEXT, floor: float = FLOOR,
                 int16: bool = True, onnx_threads: int = 1, assets_dir: str | None = None) -> None:
        if checkpoint not in CHECKPOINTS:
            raise ValueError(f"checkpoint must be one of {sorted(CHECKPOINTS)}, got {checkpoint!r}")
        if partner not in ("channel", "silence"):
            raise ValueError(f"partner must be 'channel' or 'silence', got {partner!r}")
        end_rule = end_rule or ("seat" if partner == "silence" else "policy")
        if end_rule not in ("seat", "policy"):
            raise ValueError(f"end_rule must be 'seat' or 'policy', got {end_rule!r}")
        self.checkpoint, self.partner_mode, self.end_rule = checkpoint, partner, end_rule
        self.directory = assets.assets_dir(MODEL_NAME, assets_dir)
        settings = load_settings(self.directory)
        self.seat_name = seat or DEFAULT_SEAT[checkpoint]
        if self.seat_name not in settings["seat"] or not isinstance(settings["seat"][self.seat_name], dict):
            raise KeyError(f"no seat entry {self.seat_name!r} in phone/seat.json")
        seat_block = settings["seat"][self.seat_name]
        if seat_block.get("model") != CHECKPOINTS[checkpoint].filename:
            raise ValueError(f"seat entry {self.seat_name!r} was chosen for {seat_block.get('model')}, "
                             f"not the {checkpoint} checkpoint ({CHECKPOINTS[checkpoint].filename})")
        self.seat = _pick(seat_block, SEAT_KEYS, seat_override, "seat")
        self.take = _pick(settings["policy"]["int"], TAKE_KEYS, interruption, "interruption")
        self.eot = _pick(settings["policy"]["eot"], EOT_KEYS, eot, "eot")
        self.tone = (partner == "silence") if tone is None else bool(tone)
        tone_json = settings["tone"]
        self.tone_bands = (np.array(tone_json["mean"], np.float32), np.array(tone_json["std"], np.float32))
        self.tone_seed = int(tone_seed)
        self.floor = float(floor)
        self.int16 = bool(int16)
        stream_file = CHECKPOINTS[checkpoint]
        assets.require(self.directory, [stream_file, KUROKO_SILERO], MODEL_NAME)
        from turn_taking_bench.adapters.smart_turn_v3 import SileroVad

        self._vad_factory = lambda: SileroVad(self.directory / KUROKO_SILERO.name, reset_s=0.0)
        # the partner's own answers and detector are read only by the two-person rules
        self.two_person = end_rule == "policy"
        sides = ("own", "partner") if self.two_person else ("own",)
        self.streams = {side: KurokoStream(self.directory / stream_file.name, context=context, threads=onnx_threads)
                        for side in sides}
        self._conversation = None
        self._speaker: int | None = None
        self._partner_audio: tuple[np.ndarray, int] | None = None

    # -- harness hooks

    def begin_conversation(self, conversation) -> None:
        """Runner hook: the TurnBench ``Conversation`` whose channels follow."""
        self._conversation = conversation

    def begin_channel(self, conversation_id: str, speaker: int, artifacts_dir: Path | None = None) -> bool:
        self._speaker = int(speaker)
        if self._conversation is not None and self.partner_mode == "channel":
            other = 2 if self._speaker == 1 else 1
            self._partner_audio = self._conversation.audio(other)
        return True

    def set_partner(self, samples: np.ndarray, sample_rate: int) -> None:
        """The other channel, for driving the adapter without the runner."""
        self._partner_audio = (np.asarray(samples, dtype=np.float32), int(sample_rate))

    # -- TurnModel

    def reset(self, sample_rate: int) -> None:
        self._sample_rate = int(sample_rate)
        self._partner = None
        if self.partner_mode == "channel":
            if self._partner_audio is None:
                raise RuntimeError("kuroko with partner=channel hears both channels: the runner's "
                                   "begin_conversation hook (or set_partner) must supply the other channel")
            partner, partner_rate = self._partner_audio
            if int(partner_rate) != self._sample_rate:
                raise ValueError(f"channels differ in sample rate: {sample_rate} vs partner {partner_rate}")
            self._partner = partner
        self._spf = int(FRAME_S * self._sample_rate)
        self._frames = 0
        self._resamplers = {"own": PolyphaseResampler(self._sample_rate, SR)}
        if self._partner is not None:
            self._resamplers["partner"] = PolyphaseResampler(self._sample_rate, SR)
        reach = self._resamplers["own"]
        self.lookahead_s = reach.reach_samples / self._sample_rate
        self._mine = np.zeros(0, np.float32)
        self._theirs = np.zeros(0, np.float32)
        self._dropped = 0  # 16 kHz samples no longer kept
        self._heard = 0  # detector chunks
        self._answered = 0  # model steps
        self._vads = {side: self._vad_factory() for side in self.streams}
        for vad in self._vads.values():
            vad.reset()
        for stream in self.streams.values():
            stream.reset()
        self._random = np.random.default_rng(self.tone_seed)
        self._floor = np.full((2, 2, MELS), self.floor, np.float32)
        self.units = {side: Units() for side in self.streams}
        self.claim, self.hold = Answers(), Answers()
        self.takes = Takes(self.take, self.lookahead_s)
        self.ends: Ends | TwoPersonEnds = (TwoPersonEnds(self.eot, self.lookahead_s) if self.two_person
                                           else Ends(self.seat, self.lookahead_s))
        self._last = {"eot": 0.0, "interruption": 0.0}
        self._claims: list[float] = []
        self._holds: list[float] = []
        self._partner_claims: list[float] = []
        self.counts: dict[str, int] = {}

    def _prepare(self, x: np.ndarray) -> np.ndarray:
        if not self.int16:
            return x.astype(np.float32, copy=False)
        return (np.clip(np.round(x.astype(np.float64) * 32768.0), -32768, 32767) / 32768.0).astype(np.float32)

    def _partner_frame(self, index: int) -> np.ndarray:
        frame = self._partner[index * self._spf:(index + 1) * self._spf]
        if len(frame) < self._spf:
            frame = np.concatenate([frame, np.zeros(self._spf - len(frame), np.float32)])
        return frame

    def push(self, frame: np.ndarray, t_end_s: float) -> list[Event]:
        own16 = self._resamplers["own"].push(self._prepare(frame))
        theirs16 = None
        if self._partner is not None:  # the partner's frame i, with ours
            theirs16 = self._resamplers["partner"].push(self._prepare(self._partner_frame(self._frames)))
        self._frames += 1
        return self._hear(own16, theirs16, t_end_s)

    def flush(self, t_end_s: float) -> list[Event]:
        theirs16 = self._resamplers["partner"].flush() if self._partner is not None else None
        events = self._hear(self._resamplers["own"].flush(), theirs16, t_end_s)
        own = self.units["own"]
        if self.ends.pending(own.get(), own.closed()):
            self.counts["eot:end_of_audio"] = 1
            events.extend(self._events([("eot", "end_of_audio", t_end_s)], t_end_s))
        return events

    def diagnostics(self) -> dict[str, Any]:
        return {
            "checkpoint": self.checkpoint,
            "partner": self.partner_mode,
            "end_rule": self.end_rule,
            "seat": self.seat_name if self.end_rule == "seat" else None,
            "tone": self.tone,
            "answer_hz": ANSWER_HZ,
            "claim": [round(c, 4) for c in self._claims],  # own claim answer per 40 ms step
            "hold": [round(c, 4) for c in self._holds],
            "partner_claim": [round(c, 4) for c in self._partner_claims],
            "units": [[round(a * VAD_CHUNK_S, 3), round(b * VAD_CHUNK_S, 3)] for a, b in self.units["own"].get()],
            "partner_units": len(self.units["partner"].get()) if "partner" in self.units else None,
            "rules": dict(sorted(self.counts.items())),
        }

    # -- detector and model in the order their blocks end (kuroko_live.py Listener.hear)

    def _hear(self, own16: np.ndarray, theirs16: np.ndarray | None, t_end_s: float) -> list[Event]:
        if theirs16 is None:
            theirs16 = np.zeros(len(own16), np.float32)  # digital silence on the partner's channel
        assert len(own16) == len(theirs16)
        self._mine = np.concatenate([self._mine, own16])
        self._theirs = np.concatenate([self._theirs, theirs16])
        total = self._dropped + len(self._mine)
        decided: list[Decision] = []
        while True:
            chunk, step = (self._heard + 1) * VAD_CHUNK, (self._answered + 1) * STEP
            if chunk <= step:
                if total < chunk:
                    break
                span = slice(chunk - VAD_CHUNK - self._dropped, chunk - self._dropped)
                for side, audio in (("own", self._mine), ("partner", self._theirs)):
                    if side in self._vads:
                        self.units[side].push(self._vads[side].prob(audio[span], chunk / SR))
                self._heard += 1
            else:
                if total < step:
                    break
                self._answer(step)
            now = min(chunk, step) / SR + self.lookahead_s
            decided += self._poll(now)
        done = min(self._heard * VAD_CHUNK, self._answered * STEP) - self._dropped  # heard out by both
        self._mine, self._theirs, self._dropped = self._mine[done:], self._theirs[done:], self._dropped + done
        return self._events(decided, t_end_s)

    def _answer(self, step: int) -> None:
        span = slice(step - STEP - self._dropped, step - self._dropped)
        mine, theirs = self._mine[span], self._theirs[span]
        if self.tone:  # a room for the partner's channel, drawn again for every step
            mean, spread = self.tone_bands
            self._floor[1] = np.exp(mean + spread * self._random.standard_normal((2, MELS), np.float32))
        answers = self.streams["own"].step(mine, theirs, self._floor)
        self.claim.push(float(answers[CLAIM]))
        self.hold.push(float(answers[HOLD]))
        self._claims.append(float(answers[CLAIM]))
        self._holds.append(float(answers[HOLD]))
        if "partner" in self.streams:
            other = self.streams["partner"].step(theirs, mine, np.ascontiguousarray(self._floor[::-1]))
            self._partner_claims.append(float(np.float32(other[CLAIM])))
        self._answered += 1

    def _poll(self, now: float) -> list[Decision]:
        own = self.units["own"].get()
        decided = self.takes.poll(own, self.claim, now)
        if self.two_person:
            decided += self.ends.poll(own, self.units["partner"].get(), self._partner_claims, now)
        else:
            decided += self.ends.poll(own, self.hold, now)
        for kind, reason, _ in decided:
            self.counts[f"{kind}:{reason}"] = self.counts.get(f"{kind}:{reason}", 0) + 1
        return decided

    def _events(self, decided: list[Decision], t_end_s: float) -> list[Event]:
        """The committed decisions in time order, each at the moment the rules
        give it (never past the audio heard, never before an earlier event of its
        kind)."""
        events = []
        for kind, _reason, when in sorted(decided, key=lambda d: d[2]):
            if kind not in self._last:
                continue  # a sound let pass, a candidate dropped
            when = min(max(when, self._last[kind]), t_end_s)
            self._last[kind] = when
            events.append(Event(kind, when))
        return events


def build(config: dict[str, Any]) -> Kuroko:
    known = set(DEFAULT_CONFIG)
    unknown = set(config) - known
    if unknown:
        raise KeyError(f"unknown kuroko config keys: {sorted(unknown)}; known: {sorted(known)}")
    return Kuroko(**{key: config[key] for key in config})


def provenance(config: dict[str, Any]) -> dict[str, Any]:
    """What ``run.json`` records: the pinned files as installed, the settings in
    force and the library that runs them."""
    directory = assets.assets_dir(MODEL_NAME, config.get("assets_dir"))
    record = assets.load_record(directory).get("assets", {})

    def entry(asset: HfFile) -> dict[str, Any]:
        return record.get(asset.name) or {"repo_id": asset.repo_id, "filename": asset.filename,
                                           "revision": asset.revision, "sha256": asset.sha256, "installed": False}

    checkpoint = config.get("checkpoint") or "studio"
    partner = config.get("partner") or "silence"
    end_rule = config.get("end_rule") or ("seat" if partner == "silence" else "policy")
    info: dict[str, Any] = {
        "assets_dir": str(directory),
        "checkpoint": checkpoint,
        "stream_onnx": entry(CHECKPOINTS.get(checkpoint, KUROKO_STREAM)),
        "silero_vad": entry(KUROKO_SILERO),
        "policy": entry(KUROKO_POLICY),
        "seat": entry(KUROKO_SEAT),
        "tone": entry(KUROKO_TONE),
        "end_rule": end_rule,
        "seat_entry": (config.get("seat") or DEFAULT_SEAT.get(checkpoint)) if end_rule == "seat" else None,
        "rules": ("Units, Takes and Ends after Spero's kuroko_live.py; settings read from policy.json and "
                  "phone/seat.json" + ("; two-person end-of-turn rules from the write-up" if end_rule == "policy"
                                       else "")),
        "sources": SOURCES,
        "libraries": {},
    }
    from importlib import metadata

    try:
        info["libraries"]["onnxruntime"] = metadata.version("onnxruntime")
    except metadata.PackageNotFoundError:
        info["libraries"]["onnxruntime"] = None
    return info
