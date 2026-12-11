"""Gnani Prisma realtime STT: settings in upgrade headers, binary PCM, one final per VAD segment.

Gnani sends no partials and no session-end message. Each speech_start opens an
utterance and its transcript closes it. The benchmark sends commit at speech end
and again after the silence tail; the stream is complete once every utterance the
provider opened has its transcript.
"""
import asyncio
import contextlib
import json

from websockets.asyncio.client import connect

from . import provider_protocol as shared
from .credentials import redact
from .streaming import stream_audio, transmitted_silence_frames

ENDPOINT = 'wss://api.vachana.ai/stt/v3/stream'
MODELS = {'prisma-v3.0'}


def validate(config):
    expected = dict(endpoint=ENDPOINT, language='en-IN', format='transcribe', sample_rate=16000,
                    encoding='pcm_s16le', channels=1, frame_ms=20,
                    finalization='manual_at_speech_end',
                    completion_basis='open_utterances_transcribed_after_commit',
                    finalize_ack_supported=False, requires_final_only_completion=True)
    for key, value in expected.items():
        if config.get(key) != value:
            raise ValueError(f'Gnani requires {key}={value!r}')
    if config.get('model') not in MODELS:
        raise ValueError('Unknown Gnani model')
    if not isinstance(config.get('idle_timeout_seconds'), int) or not 5 <= config['idle_timeout_seconds'] <= 900:
        raise ValueError('Gnani idle timeout must be 5-900 seconds')
    return config


def headers(config, key):
    return {'x-api-key-id': key, 'model': config['model'], 'language_code': config['language'],
            'format': config['format'], 'x-sample-rate': str(config['sample_rate']),
            'x-idle-timeout-sec': str(config['idle_timeout_seconds'])}


class Protocol(shared.Protocol):
    def __init__(self, config):
        self.open = set()
        super().__init__(config)
        self.accepted = False

    @property
    def terminal(self):
        return self.closing and not self.open

    @terminal.setter
    def terminal(self, value):
        pass

    def finalize(self):
        return {'type': 'commit'}

    def feed(self, message):
        super().feed(message)
        kind = message.get('type')
        if kind == 'connected':
            active = message.get('config') or {}
            if (self.ready or active.get('language_code') != self.config['language']
                    or active.get('format') != self.config['format']
                    or active.get('sample_rate') != self.config['sample_rate']):
                raise shared.ProviderError('Gnani session settings differ from the request')
            self.ready = True
        elif kind == 'speech_start':
            utterance = message.get('utterance_id')
            if not isinstance(utterance, str):
                raise shared.ProviderError('Invalid Gnani speech_start event')
            self.open.add(utterance)
        elif kind == 'transcript':
            index, text = message.get('segment_index'), message.get('text')
            if type(index) is not int or index < 1 or not isinstance(text, str) or message.get('is_final') is not True:
                raise shared.ProviderError('Invalid Gnani transcript event')
            # Prisma v2.5, the silent fallback for an unknown model, returns output.literal.
            self.model_mismatch |= 'output' in message
            self.accepted = True
            self.open.discard(message.get('utterance_id'))
            self.put(index, text.strip(), True)
        elif kind not in ('processing', 'settings_updated'):
            raise shared.ProviderError('Unexpected Gnani provider event')

    def snapshot(self):
        keys = sorted(self.finals)
        final = ' '.join(self.finals[k] for k in keys if self.finals[k]).strip()
        return dict(text=final, final_text=final, partial_text='', provisional=False,
                    reconstruction_status='unsupported_order_or_overlap' if self.unsupported else 'supported')


async def exchange(ws, pcm, speech_frames, config, log, secret=''):
    protocol = Protocol(config)
    ready, terminal = asyncio.Event(), asyncio.Event()
    receiver = sender = None

    async def send(value):
        await ws.send(json.dumps(value) if isinstance(value, dict) else value)

    async def receive():
        accepted = False
        async for raw in ws:
            if not isinstance(raw, str):
                raise shared.ProviderError('Gnani sent a non-text provider event')
            at = log.now()
            try:
                message = json.loads(raw)
            except json.JSONDecodeError as exc:
                raise shared.ProviderError('Gnani sent invalid JSON') from exc
            log.emit('provider_message', at=at, message=redact(message, secret))
            protocol.feed(message)
            if protocol.model_mismatch:
                raise shared.ProviderError('Provider selected a different model')
            if protocol.accepted and not accepted:
                log.emit('model_accepted', model=config['model'], verification='requested_alias_session_accepted')
                accepted = True
            if protocol.ready:
                ready.set()
            if protocol.terminal:
                terminal.set()
        if not protocol.terminal:
            raise shared.ProviderError('Gnani closed before every utterance was transcribed')

    async def wait_for(signal, timeout, purpose):
        waiter = asyncio.create_task(signal.wait())
        try:
            done, _ = await asyncio.wait({waiter, receiver}, timeout=timeout,
                                         return_when=asyncio.FIRST_COMPLETED)
            if receiver in done and not signal.is_set():
                await receiver
                raise shared.ProviderError(f'Gnani closed before {purpose}')
            if not signal.is_set():
                raise TimeoutError(f'Gnani {purpose} timed out')
        finally:
            waiter.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await waiter

    try:
        receiver = asyncio.create_task(receive())
        await wait_for(ready, config['ready_timeout_seconds'], 'session start')

        async def finalize(t0):
            protocol.requested = True
            command = protocol.finalize()
            log.emit('finalize_requested', t0_seconds=t0, message=command)
            await send(command)
            log.emit('finalize_sent', t0_seconds=t0, message=command)

        sender = asyncio.create_task(stream_audio(pcm, speech_frames, send, finalize, log,
                                                  sample_rate=config['sample_rate'],
                                                  transmitted_silence_frames=transmitted_silence_frames(config)))
        done, _ = await asyncio.wait({sender, receiver}, return_when=asyncio.FIRST_COMPLETED)
        if receiver in done:
            await receiver
            raise shared.ProviderError('Gnani closed before all audio was sent')
        await sender
        log.emit('close_stream_requested')
        protocol.closing = True
        await send(protocol.finalize())
        if protocol.terminal:
            terminal.set()
        try:
            await wait_for(terminal, config['close_timeout_seconds'], 'transcribing every utterance')
        except TimeoutError:
            log.emit('close_stream_timeout')
            raise
        log.emit('provider_terminal', basis=config['completion_basis'])
    finally:
        for task in (sender, receiver):
            if task is not None and not task.done():
                task.cancel()
        for task in (sender, receiver):
            if task is not None:
                with contextlib.suppress(asyncio.CancelledError, Exception):
                    await task


async def transcribe(pcm, speech_frames, config, key, log):
    log.emit('connection_requested', url=config['endpoint'])
    try:
        async with connect(config['endpoint'], additional_headers=headers(config, key), open_timeout=15,
                           close_timeout=5, max_size=8 * 1024 * 1024) as ws:
            log.emit('connection_open')
            await exchange(ws, pcm, speech_frames, config, log, secret=key)
    except Exception as exc:
        response = getattr(exc, 'response', None)
        body = getattr(response, 'body', b'')
        if isinstance(body, bytes):
            body = body.decode('utf-8', errors='replace')
        log.emit('connection_diagnostic', error_type=type(exc).__name__,
                 http_status=getattr(response, 'status_code', None),
                 detail=redact(str(exc), key), response_body=redact(body, key))
        raise


def replay(events, config, cutoff=float('inf')):
    snap, result = shared.replay(events, config, cutoff, protocol_factory=Protocol)
    result['model_verification_basis'] = 'requested_alias_session_accepted; v2.5 fallback rejected; model_version_not_exposed'
    return snap, result
