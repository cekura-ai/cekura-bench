"""Resolve existing credential names without changing files or logging values."""
import os
from pathlib import Path
from dotenv import dotenv_values

NAMES = {
    'assemblyai': ('ASSEMBLYAI_API_KEY', 'ASSEMBLY_API_KEY'),
    'reson8': ('RESON_API_KEY',),
    'rime': ('RIME_API_KEY',),
    'fish': ('FISH_API_KEY',),
    'zoom': ('ZOOM_API_KEY',),
    'aircaps': ('AIRCAPS_API_KEY',),
    'gradium': ('GRADIUM_API_KEY',),
    'soniox': ('SONIOX_API_KEY',),
    'smallest': ('SMALLEST_API_KEY',),
    'sarvam': ('SARVAM_API_KEY',),
    'inworld': ('INWORLD_API_KEY',),
    'deepgram': ('DEEPGRAM_API_KEY',),
    'openai': ('OPENAI_API_KEY', 'OpenAI'),
    'polyai': ('POLY_AI_OWL_STT_API_KEY',),
    'gemini': ('GEMINI_API_KEY', 'GOOGLE_API_KEY', 'Google'),
    'google': ('GOOGLE_SERVICE_ACCOUNT_JSON', 'VERTEX_CREDS', 'GOOGLE_APPLICATION_CREDENTIALS', 'GCP'),
    'elevenlabs': ('ELEVENLABS_API_KEY', 'ElevenLabs'),
    'speechmatics': ('SPEECHMATICS_API_KEY', 'Speechmatics'),
    'cartesia': ('CARTESIA_API_KEY', 'Cartesia'),
    'murf': ('MURF_API_KEY',),
    'mistral': ('MISTRAL_API_KEY', 'MISTRAL'),
    'amazon': ('AWS_ACCESS_KEY_ID', 'AWS_SECRET_ACCESS_KEY', 'AWS_SESSION_TOKEN'),
}


def credential(provider, environ=None, env_file='.env'):
    """Process environment wins over the dotenv file; canonical name wins in each."""
    env = os.environ if environ is None else environ
    file = dotenv_values(env_file, interpolate=False) if env_file else {}
    if provider == 'amazon':
        return amazon_credential(env, file)
    for source in (env, file):
        for name in NAMES[provider]:
            if source.get(name) and source[name].strip():
                value = source[name].strip()
                if provider == 'google' and not value.startswith('{') and len(value) < 1024:
                    path = Path(value).expanduser()
                    if path.is_file():
                        value = path.read_text().strip()
                return value, name
    return '', None


def amazon_credential(*sources):
    """AWS signs with a key pair: both halves (and any session token) come from the same source."""
    import json
    key_id, secret, token = NAMES['amazon']
    for source in sources:
        if (source.get(key_id) or '').strip() and (source.get(secret) or '').strip():
            value = {'access_key_id': source[key_id].strip(), 'secret_access_key': source[secret].strip()}
            if (source.get(token) or '').strip():
                value['session_token'] = source[token].strip()
            return json.dumps(value), key_id
    return '', None


def command_environment(provider, **kwargs):
    key, _ = credential(provider, **kwargs)
    if not key:
        raise ValueError(f'Missing {NAMES[provider][0]} (configured aliases are accepted)')
    if provider == 'google':
        from .chirp import credentials_from_json
        credentials_from_json(key)
    if provider == 'amazon':
        import json
        value = json.loads(key)
        names = dict(zip(('access_key_id', 'secret_access_key', 'session_token'), NAMES['amazon']))
        return {names[k]: v for k, v in value.items()}
    return {NAMES[provider][0]: key}


def redact(value, secret):
    if isinstance(value, str):
        return value.replace(secret, '[REDACTED]') if secret else value
    if isinstance(value, list):
        return [redact(v, secret) for v in value]
    if isinstance(value, dict):
        return {k: '[REDACTED]' if k.lower() in {'key', 'api_key', 'authorization', 'token', 'audio_base_64'}
                else redact(v, secret) for k, v in value.items()}
    return value
