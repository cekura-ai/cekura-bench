"""Azure AI Speech realtime STT (LLM Speech) over the Speech SDK.

Settings follow Microsoft's benchmark sample sent to Cekura in December 2026: the
`/stt/speech/universal/v2` endpoint with `PostProcessingOption=PostRefinement`
selects the LLM Speech streaming model, and no model name is set.

- Clips and recordings: the service's own turn detection at its default
  settings. The stream is closed after the common silence tail.
- Turn set: `setfeature=forcecommit` with a 5,000 ms silence timeout, and
  `commit()` as the last speech frame is sent. The final result carrying that
  commit token is the acknowledgment.

The SDK owns the WebSocket, so `Session` presents it to the shared exchange as a
socket: audio and commands go in, its callbacks come out as logged events.
`session_stopped` after the stream is closed is the completion signal.
"""
import asyncio
import json

from . import provider_protocol as shared

REGION = 'eastus'
ENDPOINT = f'wss://{REGION}.stt.speech.microsoft.com/stt/speech/universal/v2'
COMMIT = 'commit'
END_OF_STREAM = 'end_of_stream'


def validate(config):
    expected = dict(model='llm-speech-universal-v2', endpoint=ENDPOINT, language='en-US', sample_rate=16000,
                    encoding='pcm_s16le', channels=1, frame_ms=20, post_processing='PostRefinement',
                    completion_basis='session_stopped_after_stream_close', requires_final_only_completion=True)
    if config.get('forced_commit'):
        expected.update(finalization='manual_at_speech_end', finalize_ack_supported=True,
                        segmentation_silence_timeout_ms=5000)
    else:
        expected.update(finalization='stream_end_after_tail', segmentation_silence_timeout_ms=None)
    for key, value in expected.items():
        if config.get(key) != value:
            raise ValueError(f'Azure LLM Speech requires {key}={value!r}')
    return config


class Protocol(shared.Protocol):
    def __init__(self, config):
        super().__init__(config)
        self.ready = True  # The connection is opened before the exchange starts.
        self.segment = 0

    def finalize(self):
        return {'type': COMMIT} if self.config.get('forced_commit') else None

    def finish(self, frames):
        return {'type': END_OF_STREAM}

    def feed(self, m):
        super().feed(m)  # Rejects error events.
        kind = m.get('type')
        if kind == 'recognizing':
            self.put(self.segment, m.get('text', ''), False)
        elif kind == 'recognized':
            if m.get('text'):
                self.put(self.segment, m['text'], True)
                self.segment += 1
            else:
                self.partials.pop(self.segment, None)
            if self.requested and m.get('commit_token'):
                self.ack = True
        elif kind == 'session_stopped' and self.closing:
            self.terminal = True


class Session:
    """One SDK recognizer behind the socket interface the shared exchange uses."""

    def __init__(self, config, key, sdk=None):
        if sdk is None:
            import azure.cognitiveservices.speech as sdk
        self.sdk = sdk
        self.loop = asyncio.get_running_loop()
        self.events = asyncio.Queue()
        self.connected = asyncio.Event()
        speech = sdk.SpeechConfig(subscription=key, endpoint=config['endpoint'])
        speech.speech_recognition_language = config['language']
        speech.output_format = sdk.OutputFormat.Detailed
        speech.set_profanity(sdk.ProfanityOption.Raw)
        speech.set_property(sdk.PropertyId.SpeechServiceResponse_PostProcessingOption, config['post_processing'])
        if config['segmentation_silence_timeout_ms'] is not None:
            speech.set_property(sdk.PropertyId.Speech_SegmentationSilenceTimeoutMs,
                                str(config['segmentation_silence_timeout_ms']))
        if config.get('forced_commit'):
            speech.set_service_property('setfeature', 'forcecommit', sdk.ServicePropertyChannel.UriQueryParameter)
        self.stream = sdk.audio.PushAudioInputStream(sdk.audio.AudioStreamFormat(
            samples_per_second=config['sample_rate'], bits_per_sample=16, channels=1))
        self.recognizer = sdk.SpeechRecognizer(speech_config=speech,
                                               audio_config=sdk.audio.AudioConfig(stream=self.stream))
        self.connection = sdk.Connection.from_recognizer(self.recognizer)
        self.connection.connected.connect(lambda _: self.loop.call_soon_threadsafe(self.connected.set))
        self.recognizer.recognizing.connect(lambda e: self._put(self._result('recognizing', e)))
        self.recognizer.recognized.connect(lambda e: self._put(self._result('recognized', e)))
        self.recognizer.canceled.connect(self._canceled)
        self.recognizer.session_stopped.connect(lambda e: self._put({'type': 'session_stopped'}))
        self.closed = False

    def _put(self, event):
        self.loop.call_soon_threadsafe(self.events.put_nowait, event)

    def _result(self, kind, event):
        result = event.result
        return {'type': kind, 'text': result.text, 'offset': result.offset, 'duration': result.duration,
                'result_id': result.result_id, 'reason': result.reason.name,
                'commit_token': int(getattr(result, 'commit_token', 0) or 0)}

    def _canceled(self, event):
        details = event.cancellation_details
        # Closing the stream also raises `canceled`, with reason EndOfStream; only errors fail the clip.
        if details.reason == self.sdk.CancellationReason.Error:
            self._put({'type': 'error', 'code': str(details.code), 'details': details.error_details})

    async def open(self, timeout):
        self.connection.open(True)
        # A refused key or endpoint never connects; it surfaces as `canceled` once recognition starts.
        await asyncio.to_thread(self.recognizer.start_continuous_recognition_async().get)
        await asyncio.wait_for(self.connected.wait(), timeout)

    async def send(self, value):
        if isinstance(value, (bytes, bytearray)):
            self.stream.write(bytes(value))
            return
        kind = json.loads(value)['type']
        if kind == COMMIT:
            if not int(self.stream.commit()):
                raise shared.ProviderError('Azure commit() returned token zero')
        elif kind == END_OF_STREAM:
            self.stream.close()
            self.closed = True
        else:
            raise ValueError('Unknown Azure command')

    async def __aiter__(self):
        while True:
            event = await self.events.get()
            yield json.dumps(event)
            if event['type'] == 'session_stopped':
                return

    async def close(self):
        if not self.closed:
            self.stream.close()
            self.closed = True
        await asyncio.to_thread(self.recognizer.stop_continuous_recognition_async().get)


async def exchange(session, pcm, speech_frames, config, log, secret=''):
    await shared.exchange(session, pcm, speech_frames, config, log, secret, protocol_factory=Protocol)


async def transcribe(pcm, speech_frames, config, key, log):
    log.emit('connection_requested', url=config['endpoint'])
    session = Session(config, key)
    try:
        await session.open(config['ready_timeout_seconds'])
        log.emit('connection_open')
        await exchange(session, pcm, speech_frames, config, log, secret=key)
    finally:
        await session.close()


def replay(events, config, cutoff=float('inf')):
    snap, result = shared.replay(events, config, cutoff, protocol_factory=Protocol)
    result['model_verification_basis'] = 'universal_v2_endpoint_with_PostRefinement; model_not_echoed'
    return snap, result
