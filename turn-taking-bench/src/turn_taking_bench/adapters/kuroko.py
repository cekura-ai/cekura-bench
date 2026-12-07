"""Kuroko (Spero / PatientDesk AI) as a streaming two-channel turn detector.

Kuroko is three parts (model card and write-up, see ``SOURCES``):

1. **Detector.** Silero VAD 6.2.3 on each channel in 32 ms steps marks stretches
   of sound ("units"). A unit's end is certain ``known_s`` (0.26 s) after its
   last sound and its start ``begun_s`` (0.32 s) after its first.
2. **Rules.** p99lab's turn-1-mini timing rules, without its learned parts, with
   the numbers Spero chose on TurnBench's dev split (``policy.json``).
3. **Model.** A 14.9M-parameter causal transformer that hears both speakers and
   answers 25 times a second, per speaker, whether the sound that speaker is
   making claims the floor (``claim``). Here it runs as Spero's one-step ONNX
   export (``onnx/kuroko-stream.onnx``, 40 ms per step, 20 s remembered), the
   configuration Spero recommended to us.

Spero publishes the model and the rules' settings, not the rules' code. The
rules below are implemented from the write-up's prose and the settings' names;
where the prose leaves a choice, the choice is written next to the code. The
public dev predictions (``predictions-dev.json``) are the check for this reading
once TurnBench's dev audio is available (``scripts/kuroko_parity.py``).

**Both channels.** Kuroko is a two-channel model: the end-of-turn rules for a
speaker wait for the *partner* to take over, and the model hears both channels
for every answer. The harness streams one channel at a time, so the runner's
``begin_conversation`` hook hands the adapter the conversation and, while the
harness streams channel ``s``, the adapter feeds the other channel's samples in
lockstep: frame ``i`` of the partner is read only when frame ``i`` of the
streamed channel is pushed, so every event uses audio up to its commit time and
no later (``tests/test_kuroko.py`` checks this by truncation). Each pass runs
the whole pipeline (both detectors, the model once per direction) and emits the
streamed speaker's events only; the two passes do not share state.

**Timing.** Everything the rules read from the detector is known ``known_s``
after it happened (``begun_s`` for a start), as the write-up's figure has it:
an end of turn 0.61 s after a stop is "a 0.35 s wait and the detector's
0.26 s", and an interruption by length alone comes at 1.3 s + 0.26 s = 1.56 s.
Model answers are read when they are made. Every event is stamped with the
moment it became known, never later than the audio pushed so far (TurnBench's
causality rule): a timer's moment, or an answer's time plus the resampler's
reach (0.6 ms at 48 kHz). Spero's dev predictions sit on the same grids: claim
events at (k + 1) x 40 ms + 0.6 ms, timer events at 32 ms chunk ends + 0.61 s
(stop + ``known_s`` + ``wait_s``), and the commonest gap between two ends of
turn of one speaker is 2.40 s, ``confirm_s - wait_s``.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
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
    "write_up": "https://spero.audio/blog/kuroko",
    "rules_origin": "https://github.com/P99Lab/turn-1-mini (README, section 3)",
}

# ---- pinned assets -------------------------------------------------------------

KUROKO_HF_REPO = "cloud0day3/kuroko"
KUROKO_HF_REVISION = "ee7308d6bc71227e3ac006fd576a260c5450137c"  # 2026-11-17
KUROKO_STREAM = HfFile(
    name="kuroko-stream.onnx",
    repo_id=KUROKO_HF_REPO,
    filename="onnx/kuroko-stream.onnx",
    revision=KUROKO_HF_REVISION,
    sha256="b234ddd786d9d4703b7e878b9bbe5deb17ea11bb6080c7652c63d3ae9f8ef82d",
)
# Silero VAD 6.2.3 as Spero ships it beside the model (MIT); the same bytes as
# the Silero file Smart Turn v3's adapter pins.
KUROKO_SILERO = HfFile(
    name="silero_vad.onnx",
    repo_id=KUROKO_HF_REPO,
    filename="onnx/silero_vad.onnx",
    revision=KUROKO_HF_REVISION,
    sha256="1a153a22f4509e292a94e67d6f9b85e8deb25b4988682b7e174c65279d8788e3",
)
KUROKO_POLICY = HfFile(
    name="policy.json",
    repo_id=KUROKO_HF_REPO,
    filename="policy.json",
    revision=KUROKO_HF_REVISION,
    sha256="4b072f610cd18bfce156946f4f0bfcc947f51ab995bc92cdfa510223d1af2a2f",
)
# Kuroko's events on TurnBench's 38 dev conversations: the reference the rules
# here are checked against (scripts/kuroko_parity.py).
KUROKO_DEV_PREDICTIONS = HfFile(
    name="predictions-dev.json",
    repo_id=KUROKO_HF_REPO,
    filename="predictions-dev.json",
    revision=KUROKO_HF_REVISION,
    sha256="3e53aa305820f1e2ab04112f1d987dac944ab1e131c6b92234a8c6c279512573",
)

ASSETS: list[assets.Asset] = [KUROKO_STREAM, KUROKO_SILERO, KUROKO_POLICY, KUROKO_DEV_PREDICTIONS]

# ---- the model's stream (model card, "One step at a time") ----------------------

SR = 16_000
STEP = 640  # 40 ms of 16 kHz audio per answer
HOP = 320  # the 20 ms before a step the next step hears again
ANSWER_S = STEP / SR
ANSWERS = (
    "voice", "claim", "hold",
    *(f"{who} speaks {start:g} to {end:g} s ahead"
      for who in ("own", "partner") for start, end in ((0.0, 0.2), (0.2, 0.6), (0.6, 1.2), (1.2, 2.0))),
)
CLAIM = ANSWERS.index("claim")
CONTEXT = 500  # answers remembered: 20 s
FLOOR = 1e-10  # added to each mel band's energy before the log, as in training
LAYERS = 8

# ---- the detector ---------------------------------------------------------------

VAD_CHUNK = 512  # Silero's 32 ms step at 16 kHz
VAD_CHUNK_S = VAD_CHUNK / SR
VAD_THRESHOLD = 0.5  # not published by Spero; Silero's default threshold

# ---- the rules' settings: policy.json at KUROKO_HF_REVISION, verbatim ------------

POLICY: dict[str, dict[str, float]] = {
    "eot": {
        "known_s": 0.26, "begun_s": 0.32, "wait_s": 0.35000000000000003, "partner_s": 1.5,
        "deadline_s": 2.45, "resumed_s": 0.55, "held_s": 2.9000000000000004, "confirm_s": 2.75,
        "sustained_s": 1.2, "claim_fire": 0.77, "claim_from_s": 0.16, "claim_rise": 2.0, "partner_claim": 0.5,
    },
    "int": {
        "known_s": 0.26, "begun_s": 0.32, "wait_s": 0.6, "partner_s": 0.3,
        "deadline_s": 2.5, "resumed_s": 0.5, "held_s": 1.5, "confirm_s": 2.5,
        "sustained_s": 1.3, "claim_fire": 0.9, "claim_from_s": 0.32, "claim_rise": 0.99, "partner_claim": 2.0,
    },
}

DEFAULT_CONFIG: dict[str, Any] = {
    # "channel": the other speaker's recorded channel, as Kuroko was built and scored (TurnBench).
    # "silence": a silent partner, as a voice agent hears it before it replies: in Turn Bench's
    # scripted calls the agent channel's replies follow the true turn ends, so reading it tells
    # a two-channel model what a deployed agent could not know yet.
    "partner": "channel",
    "context": CONTEXT,  # answers the stream remembers (model card: 500 = 20 s)
    "floor": FLOOR,  # mel floor for both channels; the card suggests raising it for digitally silent channels (unscored)
    "int16": True,  # quantise to 16-bit before the model, as the model was trained (card: floats move answers up to 0.02)
    "vad_threshold": VAD_THRESHOLD,
    "onnx_threads": 1,  # intra-op threads per session
    "eot": None,  # overrides of POLICY["eot"] keys, e.g. {"deadline_s": 2.0}
    "interruption": None,  # overrides of POLICY["int"] keys
    "assets_dir": None,  # default: <turn-taking-bench>/.assets/kuroko or $TURN_TAKING_BENCH_ASSETS_DIR
}

_EPS = 1e-9


# ---- streaming resampler: scipy.signal.resample_poly, sample for sample ----------


def resample_poly_filter(up: int, down: int) -> np.ndarray:
    """The FIR filter ``scipy.signal.resample_poly(x, up, down)`` builds with its
    default ``window=('kaiser', 5.0)``: ``firwin(2 * half_len + 1, 1 / max_rate)``
    (sinc lowpass, Kaiser window, unit DC gain) times ``up``."""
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
    0.6 ms, ahead at 48 kHz -> 16 kHz, the model card's "0.6 ms a resampler
    reaches ahead"); ``flush`` supplies the zeros past the end and truncates to
    ``ceil(len * up / down)`` samples, as resample_poly does.
    """

    def __init__(self, orig_freq: int, new_freq: int) -> None:
        g = math.gcd(int(orig_freq), int(new_freq))
        self.up, self.down = int(new_freq) // g, int(orig_freq) // g
        self.identity = self.up == 1 and self.down == 1
        self.h = resample_poly_filter(self.up, self.down) if not self.identity else np.ones(1)
        self.half_len = (len(self.h) - 1) // 2
        self.reset()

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
    """The model card's ``answer(k, audio)`` loop: one memory, answers about
    channel 0 of the (2, 640) audio it is given. A second instance fed the
    channels the other way round answers about the other speaker."""

    def __init__(self, onnx_path: Path, *, context: int = CONTEXT, floor: float = FLOOR, threads: int = 1) -> None:
        self.session = _stream_session(str(onnx_path), int(threads))
        self.context = int(context)
        self.floor = np.full((2, 2, 80), float(floor), np.float32)
        self.turns = (1.0 / 10_000 ** (np.arange(32) / 32)).astype(np.float64)
        self.reset()

    def reset(self) -> None:
        c = self.context
        self.k = 0
        self.last = np.zeros((2, HOP), np.float32)
        self.heard = np.zeros((2, 4, 80), np.float32)
        self.mask = np.full(c, -1e30, np.float32)
        self.keys = [np.zeros((6, 64, c), np.float32) for _ in range(LAYERS)]
        self.values = [np.zeros((6, c, 64), np.float32) for _ in range(LAYERS)]

    def step(self, audio: np.ndarray) -> np.ndarray:
        k = self.k
        feeds = {
            "audio": np.concatenate([self.last, audio], axis=1),
            "floor": self.floor,
            "heard": self.heard,
            "mask": self.mask,
            "cos": np.cos(k * self.turns).astype(np.float32),
            "sin": np.sin(k * self.turns).astype(np.float32),
        }
        for layer in range(LAYERS):
            feeds[f"key{layer}"] = self.keys[layer]
            feeds[f"value{layer}"] = self.values[layer]
        answers, self.heard, made_keys, made_values = self.session.run(None, feeds)
        place = k % self.context
        for layer in range(LAYERS):
            self.keys[layer][:, :, place] = made_keys[layer]
            self.values[layer][:, place] = made_values[layer]
        self.mask[place] = 0.0
        self.last = audio[:, -HOP:]
        self.k += 1
        return answers


# ---- the detector's units and the rules -----------------------------------------------


@dataclass
class Unit:
    """A stretch of sound: from the start of its first speech chunk to the end of
    its last, silences shorter than the detector's ``known_s`` included."""

    onset: float
    last_end: float
    ended: bool = False
    fired: bool = False  # an interruption was committed for this unit
    claim_at: float | None = None  # first claim >= eot.partner_claim read from onset + eot.claim_from_s

    def lasted(self, seconds: float, now: float, known_s: float) -> bool:
        """The unit has lasted ``seconds`` without a break, as known at ``now``."""
        return self.last_end - self.onset >= seconds - _EPS and now >= self.onset + seconds + known_s - _EPS


class UnitTracker:
    """Silero speech chunks -> units. A unit ends after ``gap_chunks`` silent
    chunks in a row (``known_s`` of silence, rounded to whole 32 ms chunks)."""

    def __init__(self, known_s: float) -> None:
        self.gap_chunks = max(1, round(known_s / VAD_CHUNK_S))
        self.units: list[Unit] = []
        self.current: Unit | None = None
        self._silent = 0
        self.ended_now: list[Unit] = []

    def chunk(self, index: int, speech: bool) -> None:
        start, end = index * VAD_CHUNK / SR, (index + 1) * VAD_CHUNK / SR
        if speech:
            if self.current is None:
                self.current = Unit(onset=start, last_end=end)
                self.units.append(self.current)
            else:
                self.current.last_end = end
            self._silent = 0
        elif self.current is not None:
            self._silent += 1
            if self._silent >= self.gap_chunks:
                self._close()

    def _close(self) -> None:
        assert self.current is not None
        self.current.ended = True
        self.ended_now.append(self.current)
        self.current = None
        self._silent = 0

    def finish(self, t_end: float) -> None:
        """End of audio: an open unit followed by any silence has stopped."""
        if self.current is not None and self.current.last_end < t_end - _EPS:
            self._close()

    def take_ended(self) -> list[Unit]:
        ended, self.ended_now = self.ended_now, []
        return ended


@dataclass
class Candidate:
    """A candidate end of turn, opened when the speaker's unit ``unit`` stops."""

    unit: Unit
    stop: float
    first_at: float | None = None
    reason: str | None = None
    held: bool = False
    closed: bool = False  # dropped, confirmed or committed at the end of the audio


@dataclass
class Rules:
    """turn-1-mini's rules with Kuroko's settings, for the streamed (own) speaker.

    End of turn (write-up, "The rules"): every stop of the own speaker opens a
    candidate, committed no sooner than ``wait_s`` after the stop, at the first of
    (a) the partner heard for ``partner_s`` without a break, (b) the model's
    answer for the partner's sound reaching ``partner_claim``, read from
    ``claim_from_s`` after that sound began, (c) ``deadline_s`` since the stop.
    It is dropped if the own speaker is heard again for ``resumed_s`` first. If
    the partner had been talking for ``held_s`` at the stop and still is
    ``wait_s`` later, it is committed then, whatever the speaker does. A
    candidate still open ``confirm_s`` after the stop is committed again, and
    one open at the end of the audio is committed at its last sample.

    Interruption: once per own unit, when the own claim answer reaches
    ``claim_fire`` read from ``claim_from_s`` after the unit began, else when the
    unit has lasted ``sustained_s``; and whenever the answer rises through
    ``claim_rise`` inside a unit.

    Choices where the prose is open: detector times are known ``known_s`` late
    (see the module docstring), so a stop at ``s`` is acted on from
    ``s + known_s`` and the timers count in detector time; (a) counts partner
    sound from the later of the stop and the partner unit's start, so a partner
    already talking at the stop goes through the ``held_s`` rule; (b) reads a
    partner unit that is sounding at or after the stop, latched from its first
    answer at or over ``partner_claim``; a resumption that drops a candidate is
    a new own unit after the stop; a dropped candidate gets no confirmation.
    """

    eot: dict[str, float]
    intr: dict[str, float]
    reach_s: float = 0.0  # how far the resampler reads ahead: an answer at a is known at a + reach_s
    own: UnitTracker = field(init=False)
    partner: UnitTracker = field(init=False)
    candidates: list[Candidate] = field(default_factory=list)
    _prev_claim: float = 0.0
    _pending: list[tuple[str, str, float]] = field(default_factory=list)
    counts: dict[str, int] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.own = UnitTracker(self.eot["known_s"])
        self.partner = UnitTracker(self.eot["known_s"])

    def _count(self, key: str) -> None:
        self.counts[key] = self.counts.get(key, 0) + 1

    # -- inputs, in time order

    def vad(self, side: str, index: int, speech: bool) -> None:
        (self.own if side == "own" else self.partner).chunk(index, speech)
        for unit in self.own.take_ended():
            self.candidates.append(Candidate(unit=unit, stop=unit.last_end))

    def answer(self, side: str, step: int, claim: float) -> None:
        at = (step + 1) * ANSWER_S
        known = at + self.reach_s
        if side == "partner":
            unit = self.partner.current
            if (unit is not None and unit.claim_at is None and at >= unit.onset + self.eot["claim_from_s"] - _EPS
                    and claim >= self.eot["partner_claim"]):
                unit.claim_at = known
            return
        unit = self.own.current
        if unit is not None and at >= unit.onset + self.intr["begun_s"] - _EPS:
            rose = claim >= self.intr["claim_rise"] and self._prev_claim < self.intr["claim_rise"]
            if not unit.fired and at >= unit.onset + self.intr["claim_from_s"] - _EPS and claim >= self.intr["claim_fire"]:
                unit.fired = True
                self._pending.append(("interruption", "claim", known))
            elif rose:
                unit.fired = True
                self._pending.append(("interruption", "claim_rise", known))
        self._prev_claim = claim

    # -- decisions at the end of each pushed frame

    def evaluate(self, now: float) -> list[tuple[str, str, float]]:
        """Decisions known by ``now``, each with the moment it became known
        (at or before ``now``), in time order."""
        out, self._pending = self._pending, []
        k = self.intr["known_s"]
        for unit in self._recent(self.own.units):
            if not unit.fired and unit.lasted(self.intr["sustained_s"], now, k):
                unit.fired = True
                out.append(("interruption", "length", unit.onset + self.intr["sustained_s"] + k))
        for cand in self.candidates:
            if not cand.closed:
                out.extend(self._step_candidate(cand, now))
        for kind, reason, _ in out:
            self._count(f"{kind}:{reason}")
        return sorted(out, key=lambda event: event[2])

    def finish(self, now: float) -> list[tuple[str, str, float]]:
        self.own.finish(now)
        self.partner.finish(now)
        for unit in self.own.take_ended():
            self.candidates.append(Candidate(unit=unit, stop=unit.last_end))
        out = self.evaluate(now)
        for cand in self.candidates:
            if not cand.closed:
                cand.closed = True
                out.append(("eot", "end_of_stream", now))
                self._count("eot:end_of_stream")
        return out

    def _recent(self, units: list[Unit]) -> list[Unit]:
        return units[-3:]

    def _step_candidate(self, cand: Candidate, now: float) -> list[tuple[str, str, float]]:
        e = self.eot
        k, stop = e["known_s"], cand.stop
        gate = stop + k + e["wait_s"]
        drop_at = self._drop_time(cand, now)
        out: list[tuple[str, str, float]] = []
        if cand.first_at is None:
            ready = self._first_time(cand, now) if now >= gate - _EPS else None
            if ready is not None:
                when, reason = ready
                if cand.held or drop_at is None or when < drop_at:
                    cand.first_at, cand.reason = when, reason
                    out.append(("eot", reason, when))
                    self._count("candidates:committed")
            if cand.first_at is None and drop_at is not None:
                cand.closed = True
                self._count("candidates:dropped")
                return out
        if cand.first_at is not None and not cand.closed:
            confirm_at = stop + k + e["confirm_s"]
            if drop_at is not None and drop_at <= confirm_at:
                cand.closed = True
            elif now >= confirm_at - _EPS:
                cand.closed = True
                out.append(("eot", "confirm", confirm_at))
        return out

    def _first_time(self, cand: Candidate, now: float) -> tuple[float, str] | None:
        """The earliest known moment a first commit is due, with its reason."""
        e = self.eot
        k, stop = e["known_s"], cand.stop
        gate = stop + k + e["wait_s"]
        times: list[tuple[float, str]] = []
        for p in self.partner.units:
            if p.ended and p.last_end < stop:
                continue
            if p.onset > now:
                break
            # held: the partner had been talking held_s at the stop and still is wait_s later
            if p.onset <= stop - e["held_s"] + _EPS and p.last_end >= stop + e["wait_s"] - _EPS and now >= gate - _EPS:
                cand.held = True
                times.append((gate, "held"))
            # (a) the partner heard partner_s without a break, counted from the stop
            start = max(p.onset, stop)
            if p.last_end - start >= e["partner_s"] - _EPS and now >= start + e["partner_s"] + k - _EPS:
                times.append((start + e["partner_s"] + k, "partner_heard"))
            # (b) the model says the partner's sound claims the floor
            if p.claim_at is not None:
                at = max(p.claim_at, p.onset + e["begun_s"])
                if now >= at - _EPS:
                    times.append((at, "partner_claim"))
        deadline = stop + k + e["deadline_s"]
        if now >= deadline - _EPS:
            times.append((deadline, "deadline"))
        if not times:
            return None
        when, reason = min(times)
        return max(when, gate), reason

    def _drop_time(self, cand: Candidate, now: float) -> float | None:
        """When the own speaker was known to be heard again for resumed_s, if so."""
        e = self.eot
        for unit in self.own.units:
            if unit.onset <= cand.stop + _EPS or unit is cand.unit:
                continue
            if unit.lasted(e["resumed_s"], now, e["known_s"]):
                return unit.onset + e["resumed_s"] + e["known_s"]
        return None


# ---- the adapter ----------------------------------------------------------------------


class Kuroko:
    """One speaker channel of a conversation through Kuroko, the partner channel
    fed in lockstep (see the module docstring)."""

    def __init__(self, *, partner: str = "channel", context: int = CONTEXT, floor: float = FLOOR, int16: bool = True,
                 vad_threshold: float = VAD_THRESHOLD, onnx_threads: int = 1,
                 eot: dict[str, float] | None = None, interruption: dict[str, float] | None = None,
                 assets_dir: str | None = None) -> None:
        if partner not in ("channel", "silence"):
            raise ValueError(f"partner must be 'channel' or 'silence', got {partner!r}")
        self.partner_mode = partner
        unknown = (set(eot or {}) - set(POLICY["eot"])) | (set(interruption or {}) - set(POLICY["int"]))
        if unknown:
            raise KeyError(f"unknown kuroko policy keys: {sorted(unknown)}")
        self.eot = {**POLICY["eot"], **(eot or {})}
        self.intr = {**POLICY["int"], **(interruption or {})}
        self.int16 = bool(int16)
        self.vad_threshold = float(vad_threshold)
        self.directory = assets.assets_dir(MODEL_NAME, assets_dir)
        assets.require(self.directory, [KUROKO_STREAM, KUROKO_SILERO], MODEL_NAME)
        from turn_taking_bench.adapters.smart_turn_v3 import SileroVad

        self._vad_factory = lambda: SileroVad(self.directory / KUROKO_SILERO.name, reset_s=0.0)
        onnx = self.directory / KUROKO_STREAM.name
        self.streams = {side: KurokoStream(onnx, context=context, floor=floor, threads=onnx_threads)
                        for side in ("own", "partner")}
        self._conversation = None
        self._speaker: int | None = None
        self._partner_audio: tuple[np.ndarray, int] | None = None

    # -- harness hooks

    def begin_conversation(self, conversation) -> None:
        """Runner hook: the TurnBench ``Conversation`` whose channels follow."""
        self._conversation = conversation

    def begin_channel(self, conversation_id: str, speaker: int, artifacts_dir: Path | None = None) -> bool:
        self._speaker = int(speaker)
        if self._conversation is not None:
            other = 2 if self._speaker == 1 else 1
            self._partner_audio = self._conversation.audio(other)
        return True

    def set_partner(self, samples: np.ndarray, sample_rate: int) -> None:
        """The other channel, for driving the adapter without the runner."""
        self._partner_audio = (np.asarray(samples, dtype=np.float32), int(sample_rate))

    # -- TurnModel

    def reset(self, sample_rate: int) -> None:
        if self._partner_audio is None:
            raise RuntimeError("kuroko hears both channels: the runner's begin_conversation hook "
                               "(or set_partner) must supply the other channel")
        partner, partner_rate = self._partner_audio
        if int(partner_rate) != int(sample_rate):
            raise ValueError(f"channels differ in sample rate: {sample_rate} vs partner {partner_rate}")
        if self.partner_mode == "silence":
            partner = np.zeros_like(partner)
        self._sample_rate = int(sample_rate)
        self._partner = partner
        self._spf = int(FRAME_S * self._sample_rate)
        self._frames = 0
        self._resamplers = {side: PolyphaseResampler(self._sample_rate, SR) for side in ("own", "partner")}
        self._buf = {side: np.zeros(0, np.float32) for side in ("own", "partner")}  # 16 kHz not yet stepped
        self._n16 = 0  # 16 kHz samples per channel so far
        self._vad_next = 0  # next VAD chunk index
        self._step_next = 0  # next model step index
        self._vads = {side: self._vad_factory() for side in ("own", "partner")}
        for vad in self._vads.values():
            vad.reset()
        for stream in self.streams.values():
            stream.reset()
        reach = self._resamplers["own"]
        self.rules = Rules(self.eot, self.intr, reach_s=(reach.half_len // reach.up) / self._sample_rate)
        self._last = {"eot": 0.0, "interruption": 0.0}
        self._claims: list[float] = []
        self._partner_claims: list[float] = []

    def _partner_frame(self, index: int) -> np.ndarray:
        frame = self._partner[index * self._spf:(index + 1) * self._spf]
        if len(frame) < self._spf:
            frame = np.concatenate([frame, np.zeros(self._spf - len(frame), np.float32)])
        return frame

    def _prepare(self, x: np.ndarray) -> np.ndarray:
        if not self.int16:
            return x.astype(np.float32, copy=False)
        return (np.clip(np.round(x.astype(np.float64) * 32768.0), -32768, 32767) / 32768.0).astype(np.float32)

    def push(self, frame: np.ndarray, t_end_s: float) -> list[Event]:
        partner = self._partner_frame(self._frames)  # the partner's frame i, with ours
        self._frames += 1
        own16 = self._resamplers["own"].push(self._prepare(frame))
        partner16 = self._resamplers["partner"].push(self._prepare(partner))
        return self._consume(own16, partner16, t_end_s)

    def flush(self, t_end_s: float) -> list[Event]:
        events = self._consume(self._resamplers["own"].flush(), self._resamplers["partner"].flush(), t_end_s)
        events.extend(self._events(self.rules.finish(t_end_s), t_end_s))
        return events

    def diagnostics(self) -> dict[str, Any]:
        return {
            "partner": self.partner_mode,
            "answer_hz": 1.0 / ANSWER_S,
            "claim": [round(c, 4) for c in self._claims],  # own claim answer per 40 ms step
            "partner_claim": [round(c, 4) for c in self._partner_claims],
            "units": [[round(u.onset, 3), round(u.last_end, 3)] for u in self.rules.own.units],
            "partner_units": len(self.rules.partner.units),
            "rules": dict(sorted(self.rules.counts.items())),
        }

    # -- detector and model, in time order

    def _consume(self, own16: np.ndarray, partner16: np.ndarray, t_end_s: float) -> list[Event]:
        assert len(own16) == len(partner16)
        self._buf["own"] = np.concatenate([self._buf["own"], own16])
        self._buf["partner"] = np.concatenate([self._buf["partner"], partner16])
        self._n16 += len(own16)
        # 16 kHz samples kept for the VAD (from chunk self._vad_next) and the model
        # (from step self._step_next); both read the same buffers.
        work: list[tuple[int, int, str]] = []  # (end sample, order, what)
        chunk = self._vad_next
        while (chunk + 1) * VAD_CHUNK <= self._n16:
            work.append(((chunk + 1) * VAD_CHUNK, 0, f"vad:{chunk}"))
            chunk += 1
        step = self._step_next
        while (step + 1) * STEP <= self._n16:
            work.append(((step + 1) * STEP, 1, f"step:{step}"))
            step += 1
        base = self._buffer_base()
        for _end, _order, what in sorted(work):
            kind, index = what.split(":")
            i = int(index)
            if kind == "vad":
                for side in ("own", "partner"):
                    x = self._buf[side][i * VAD_CHUNK - base:(i + 1) * VAD_CHUNK - base]
                    speech = self._vads[side].prob(x, (i + 1) * VAD_CHUNK_S) > self.vad_threshold
                    self.rules.vad(side, i, speech)
                self._vad_next = i + 1
            else:
                own = self._buf["own"][i * STEP - base:(i + 1) * STEP - base]
                partner = self._buf["partner"][i * STEP - base:(i + 1) * STEP - base]
                own_claim = float(self.streams["own"].step(np.stack([own, partner]))[CLAIM])
                partner_claim = float(self.streams["partner"].step(np.stack([partner, own]))[CLAIM])
                self._claims.append(own_claim)
                self._partner_claims.append(partner_claim)
                # partner first: its claim can complete a candidate stamped at this same frame
                self.rules.answer("partner", i, partner_claim)
                self.rules.answer("own", i, own_claim)
                self._step_next = i + 1
        self._trim()
        return self._events(self.rules.evaluate(t_end_s), t_end_s)

    def _events(self, decided: list[tuple[str, str, float]], t_end_s: float) -> list[Event]:
        """Each decision stamped at the moment it became known (never past the
        audio heard, never before an earlier event of its kind)."""
        events = []
        for kind, _reason, when in decided:
            when = min(max(when, self._last[kind]), t_end_s)
            self._last[kind] = when
            events.append(Event(kind, when))
        return events

    def _buffer_base(self) -> int:
        return self._n16 - len(self._buf["own"])

    def _trim(self) -> None:
        keep_from = min(self._vad_next * VAD_CHUNK, self._step_next * STEP)
        drop = keep_from - self._buffer_base()
        if drop > 0:
            for side in ("own", "partner"):
                self._buf[side] = self._buf[side][drop:]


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

    info: dict[str, Any] = {
        "assets_dir": str(directory),
        "stream_onnx": entry(KUROKO_STREAM),
        "silero_vad": entry(KUROKO_SILERO),
        "policy": entry(KUROKO_POLICY),
        "rules": "turn-1-mini rules with Kuroko's policy.json, implemented from Spero's write-up (no published code)",
        "sources": SOURCES,
        "libraries": {},
    }
    from importlib import metadata

    try:
        info["libraries"]["onnxruntime"] = metadata.version("onnxruntime")
    except metadata.PackageNotFoundError:
        info["libraries"]["onnxruntime"] = None
    return info
