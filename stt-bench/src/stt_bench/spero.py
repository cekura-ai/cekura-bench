"""Spero Odesa-1 live streaming: binary PCM in, one final transcript per turn out.

The model and language are query parameters and the key is a bearer header;
`ready` echoes the model and language, which is the identity check. While
speech streams, `partial` carries the live hypothesis of the open turn and
`final` commits a turn with a `turn_id`, either after `vad_silence_ms` of
silence (600 ms by default) or at once after a client `flush`. A flush with no
open turn is not documented to reply, so there is no finalize acknowledgment
to wait for. `stop` finalizes any open turn, then `usage` and
`session_summary` arrive before a clean close; `session_summary` is the
completion signal. An open turn holding only a filler can end at `stop` with
no final, so a partial still open at `session_summary` was never committed and
is dropped from the transcript. Failures close the socket with 4400/4401/4402/4429/4503,
which are raised with words the failure classifier reads.
"""
from urllib.parse import urlencode

from websockets.asyncio.client import connect
from websockets.exceptions import ConnectionClosed

from . import provider_protocol as shared

ENDPOINT = 'wss://api.spero.audio/v1/audio/stream'
MODELS = {'odesa-1-pro', 'odesa-1-fast', 'odesa-1-mini'}
# https://spero.audio/docs/errors (WebSocket close codes)
CLOSE_CODES = {
    4400: 'invalid parameter, unknown model or streaming disabled for the model',
    4401: 'unauthorized: missing, invalid or expired credentials',
    4402: 'insufficient balance',
    4429: 'rate limit or concurrency limit reached',
    4503: 'live streaming temporarily unavailable',
}


def validate(config):
    expected = dict(language='en', sample_rate=16000, encoding='pcm_s16le', channels=1, frame_ms=20,
                    finalization='manual_at_speech_end', completion_basis='session_summary_after_stop',
                    finalize_ack_supported=False, requires_final_only_completion=True)
    for key, value in expected.items():
        if config.get(key) != value:
            raise ValueError(f'Spero requires {key}={value!r}')
    if config.get('model') not in MODELS:
        raise ValueError('Spero requires an Odesa-1 model')


def connection(config, key):
    # Never put the key in the query string: the server refuses it with 4401.
    query = {'model': config['model'], 'language': config['language']}
    return config['endpoint'] + '?' + urlencode(query), {'Authorization': f'Bearer {key}'}


class Protocol(shared.Protocol):
    def __init__(self, config):
        super().__init__(config)
        self.open_turn = 1  # partials carry no turn id: they belong to the turn after the last final
        self.dropped_partials = []

    def finalize(self):
        return {'type': 'flush'}

    def finish(self, frames):
        return {'type': 'stop'}

    def feed(self, m):
        super().feed(m)
        kind = m.get('type')
        if kind == 'ready':
            self.model_mismatch |= (m.get('model') != self.config['model']
                                    or m.get('language') != self.config['language'])
            self.ready = True
        elif kind == 'partial':
            if not isinstance(m.get('text'), str):
                raise shared.ProviderError('Spero partial lacks text')
            self.put(self.open_turn, m['text'], False)
        elif kind == 'final':
            turn, text = m.get('turn_id'), m.get('text')
            if type(turn) is not int or not isinstance(text, str):
                raise shared.ProviderError('Spero final lacks turn_id or text')
            if turn < self.open_turn - 1 or any(k > turn for k in self.finals):
                self.unsupported = True  # turns must arrive in order
            # A partial held for the open turn is replaced by this final.
            self.partials.pop(self.open_turn, None)
            self.put(turn, text, True)
            self.open_turn = max(self.open_turn, turn + 1)
        elif kind == 'session_summary' and self.closing:
            # stop finalizes every turn the server keeps. An open turn holding
            # only a filler ("Mm.") can end with no final at all, even though
            # session_summary counts it; that partial was never committed, so it
            # is not transcript text. It stays in the raw evidence.
            self.dropped_partials = [self.partials[k] for k in sorted(self.partials)]
            self.partials.clear()
            self.terminal = True

    def snapshot(self):
        keys = sorted({*self.finals, *self.partials})
        join = lambda texts: ' '.join(' '.join(texts[k] for k in keys if k in texts).split())
        final, partial = join(self.finals), join(self.partials)
        status = 'unsupported_order_or_overlap' if self.unsupported else 'supported'
        return dict(text=join({**self.partials, **self.finals}), final_text=final, partial_text=partial,
                    provisional=bool(partial), reconstruction_status=status)


async def exchange(ws, pcm, speech_frames, config, log, secret=''):
    await shared.exchange(ws, pcm, speech_frames, config, log, secret, protocol_factory=Protocol)


def closed_error(exc):
    frame = exc.rcvd
    code = frame.code if frame is not None else None
    if code in CLOSE_CODES:
        reason = (frame.reason or '')[:200]
        return shared.ProviderError(f'Spero closed the stream with {code}: {CLOSE_CODES[code]}'
                                    + (f' ({reason})' if reason else ''))
    return None


async def transcribe(pcm, speech_frames, config, key, log):
    url, headers = connection(config, key)
    log.emit('connection_requested', url=url)  # the query holds only model and language
    async with connect(url, additional_headers=headers, open_timeout=15, close_timeout=5,
                       max_size=8 * 1024 * 1024) as ws:
        log.emit('connection_open')
        try:
            await exchange(ws, pcm, speech_frames, config, log, secret=key)
        except ConnectionClosed as exc:
            error = closed_error(exc)
            if error is None:
                raise
            raise error from exc


def replay(events, config, cutoff=float('inf')):
    snap, result = shared.replay(events, config, cutoff, protocol_factory=Protocol)
    result['model_verification_basis'] = 'server_reported_model_in_ready; model_version_not_exposed'
    return snap, result
