"""Explicit dataset and model names, independent of artifact directory names."""
import json
from pathlib import Path

DATASETS = {'pipecat-stt-benchmark': Path('config/datasets/pipecat-stt-benchmark.json')}
MODELS = {name: Path('config/models') / (name + '.json') for name in (
    'assemblyai-universal-3-5-pro',
    'assemblyai-universal-3-5-pro-min-latency',
    'assemblyai-universal-3-6-pro-min-latency',
    'assemblyai-stt-3-7-realtime-agent-min-latency',
    'reson8-realtime',
    'gradium-default',
    'deepgram-nova-3',
    'deepgram-nova-2',
    'deepgram-flux-en',
    'deepgram-flux-multilingual',
    'openai-gpt-realtime-whisper',
    'openai-gpt-4o-transcribe',
    'openai-gpt-4o-mini-transcribe',
    'gemini-3.5-transcribe-live',
    'gemini-transcribe-live-1',
    'gemini-3.8-live',
    'gemini-3.8-live-extended-thinking',
    'elevenlabs-scribe-v2-realtime',
    'elevenlabs-scribe-v3-live',
    'speechmatics-standard',
    'speechmatics-enhanced',
    'speechmatics-linden-1',
    'cartesia-ink-2',
    'google-chirp-2',
    'google-chirp-3',
    'soniox-stt-rt-v5',
    'smallest-pulse',
    'sarvam-saaras-v3-realtime',
    'sarvam-saaras-v4-fast',
    'inworld-stt-1',
    'zoom-scribe-live',
    'zoom-scribe-pro-live',
    'zoom-scribe-pro-v2-1-live',
    'murf-finch-global',
    'mistral-voxtral-realtime-3',
    'rime-stt',
    'amazon-transcribe-turbo',
    'aircaps-live-1',
    'fish-transcribe-stream-2',
    'polyai-dialog-owl-1-0',
)}
BLOCKED_MODELS = {}


def dataset_definition(name):
    if name not in DATASETS:
        raise ValueError(f'Unknown dataset {name!r}; available: {", ".join(DATASETS)}')
    definition = json.loads(DATASETS[name].read_text())
    if definition['id'] != name:
        raise ValueError('Dataset definition ID does not match selector')
    return definition


def model_config(name):
    if name not in MODELS:
        raise ValueError(f'Unknown model {name!r}; available: {", ".join(MODELS)}')
    return MODELS[name]


def compute_region(configs):
    """The Vercel region that runs these models: next to the provider's servers, iad1 unless a config says otherwise."""
    regions = {c.get('compute_region', 'iad1') for c in configs.values()}
    if len(regions) != 1:
        raise ValueError('Models measured from different regions need separate plans')
    return regions.pop()


def dataset_root(definition):
    return Path('datasets') / definition['id'] / definition['revision']


def dataset_identity(manifest):
    return {key: manifest.get(key) for key in
            ('dataset_id', 'dataset', 'source_revision', 'split', 'subset', 'language')}
