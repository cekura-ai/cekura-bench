"""Microsoft MAI-Transcribe: whole-file transcription over Azure AI Speech Fast Transcription.

The model has no streaming interface, so each frozen input (speech plus its
one-second tail) is uploaded as one file, the same way as the NVIDIA Nemotron
batch row: only eventual accuracy and the request's round trip are measured.
Rows are labelled ``interface: batch`` and have no deadline or latency columns.
``--config`` also runs Azure LLM Speech through the same API (``task: transcribe``, no prompt).
"""
import argparse
import asyncio
import json
import os
import time
import urllib.error
import urllib.request
import uuid
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

from .data import sha256, write_json
from .score import aggregate_wer, word_errors
from .turn_runner import smoke_selection

MODEL = 'microsoft-mai-transcribe-2-5'
PUBLIC = Path('datasets/pipecat-stt-benchmark/3fe50170d520c951957b86996ef082a6ab87b394/full')
PRIVATE = Path('reports/assemblyai-private-20260914/dataset')
PRIVATE_MANIFEST = Path('workspaces/private-longform-recovery-v2/dataset/manifest.json')
TURNS = Path('datasets/private-turns-v1/automatic-v1')


def now():
    return datetime.now(timezone.utc).isoformat()


def load_config(path=Path(f'config/batch/{MODEL}.json')):
    config = json.loads(Path(path).read_text())
    if config.get('interface') != 'batch' or config.get('provider') != 'azure':
        raise ValueError('Expected the Azure MAI batch configuration')
    return config


def credential(config, environ=None):
    key = (environ or os.environ).get(config['key_env'], '').strip()
    if not key:
        raise ValueError(f"Missing {config['key_env']}")
    return key


def items(scope, limit=None, turns=TURNS):
    """Frozen public clips, private recordings and/or private turns, each bound to its audio hash."""
    out = []
    if scope in ('public', 'all', 'smoke'):
        manifest = PUBLIC.parent / 'smoke' if scope == 'smoke' else PUBLIC
        for clip in json.loads((manifest / 'manifest.json').read_text())['clips']:
            out.append(dict(clip_id=clip['clip_id'], cohort='public', reference=clip['reference'],
                            audio=str(manifest / clip['audio']), audio_sha256=clip['audio_sha256'],
                            seconds=clip['submitted_seconds']))
    if scope in ('private', 'all'):
        for clip in json.loads(PRIVATE_MANIFEST.read_text())['clips']:
            audio = clip['audio']['16000']
            out.append(dict(clip_id=clip['clip_id'], cohort='private', reference=clip['reference'],
                            audio=str(PRIVATE / audio['path']), audio_sha256=audio['sha256'],
                            seconds=clip['submitted_seconds']))
    if scope in ('turns', 'all', 'smoke'):
        # Each turn is its own request, as each is its own session for the streaming models.
        clips = json.loads((turns / 'manifest.json').read_text())
        ids = set(smoke_selection(clips)) if scope == 'smoke' else None
        for clip in (c for c in clips['clips'] if ids is None or c['clip_id'] in ids):
            out.append(dict(clip_id=clip['clip_id'], cohort='turns', reference=clip['reference'],
                            audio=str(turns / clip['audio']), audio_sha256=clip['audio_sha256'],
                            seconds=clip['submitted_seconds']))
    return out[:limit] if limit else out


def request_body(config, wav_bytes):
    """Multipart form with the audio file and the JSON definition."""
    boundary = uuid.uuid4().hex
    part = lambda name, kind, extra, data: (
        f'--{boundary}\r\nContent-Disposition: form-data; name="{name}"{extra}\r\n'
        f'Content-Type: {kind}\r\n\r\n').encode() + data + b'\r\n'
    body = (part('audio', 'audio/wav', '; filename="audio.wav"', wav_bytes)
            + part('definition', 'application/json', '', json.dumps(config['definition']).encode())
            + f'--{boundary}--\r\n'.encode())
    return boundary, body


def failure_class(status, body):
    if status in (401, 403):
        return 'authentication'
    if status == 429:
        return 'rate_limit'
    if status and status >= 500:
        return 'server'
    return 'request' if status else 'transport'


# Azure S0 allows 600 fast-transcription requests a minute per resource (Speech quotas page); stay well under it.
START_INTERVAL = 0.15
THROTTLED = ('rate_limit', 'server', 'transport')


def post(url, key, boundary, body, timeout):
    request = urllib.request.Request(url, data=body, method='POST', headers={
        'Content-Type': f'multipart/form-data; boundary={boundary}', 'Ocp-Apim-Subscription-Key': key})
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            return response.status, response.read().decode()
    except urllib.error.HTTPError as exc:
        return exc.code, exc.read().decode(errors='replace')


def transcript(payload):
    phrases = payload.get('combinedPhrases')
    if not isinstance(phrases, list) or any(not isinstance(p.get('text'), str) for p in phrases):
        raise ValueError('Response lacks combinedPhrases text')
    return ' '.join(p['text'] for p in phrases).strip()


async def transcribe_one(config, key, item, attempt):
    wav = Path(item['audio']).read_bytes()
    if sha256(Path(item['audio'])) != item['audio_sha256']:
        raise ValueError(f"Frozen audio changed: {item['clip_id']}")
    boundary, body = request_body(config, wav)
    record = dict(clip_id=item['clip_id'], cohort=item['cohort'], attempt=attempt, started_at=now(),
                  request_bytes=len(body))
    t0 = time.perf_counter()
    try:
        status, text = await asyncio.to_thread(post, config['endpoint'], key, boundary, body,
                                               config['request_timeout_seconds'])
        record.update(round_trip_ms=(time.perf_counter() - t0) * 1000, http_status=status)
        if status != 200:
            return {**record, 'valid': False, 'failure_class': failure_class(status, text),
                    'error': text.replace(key, '[REDACTED]')[:500]}
        payload = json.loads(text)
        hypothesis = transcript(payload)
    except Exception as exc:  # noqa: BLE001 -- the reason is part of the record
        return {**record, 'round_trip_ms': (time.perf_counter() - t0) * 1000, 'valid': False,
                'failure_class': 'transport', 'error': repr(exc).replace(key, '[REDACTED]')[:500]}
    record.update(response=payload, hypothesis=hypothesis)
    return {**record, 'valid': True, 'word_errors': word_errors(item['reference'], hypothesis)}


async def run(scope, out, config, key, workers, max_attempts=2, limit=None, turns=TURNS):
    out.mkdir(parents=True, exist_ok=True)
    journal = out / 'attempts.jsonl'
    done = {}
    if journal.exists():
        for line in journal.read_text().splitlines():
            row = json.loads(line)
            done.setdefault(row['clip_id'], []).append(row)
    plan = items(scope, limit, turns)
    write_json(out / 'plan.json', dict(model=config['model_id'], scope=scope, turn_set=turns.name,
                                      manifest_sha256=sha256(turns / 'manifest.json') if scope != 'public' else None,
                                      created_at=now(), config=config,
                                      items=[{k: v for k, v in i.items() if k != 'reference'} for i in plan]))
    queue = asyncio.Queue()
    for item in plan:
        rows = done.get(item['clip_id'], [])
        if not any(r['valid'] for r in rows):
            queue.put_nowait(item)
    gate = asyncio.Lock()
    async def worker():
        while not queue.empty():
            item = queue.get_nowait()
            rows = done.setdefault(item['clip_id'], [])
            throttled = 0
            # Throttling and outages say nothing about the model, so they do not use up its attempts.
            while (not any(r['valid'] for r in rows)
                   and sum(r.get('failure_class') not in THROTTLED for r in rows) < max_attempts and throttled < 8):
                async with gate:
                    await asyncio.sleep(START_INTERVAL)
                row = await transcribe_one(config, key, item, len(rows) + 1)
                rows.append(row)
                with journal.open('a') as handle:
                    handle.write(json.dumps(row, ensure_ascii=False) + '\n')
                print(f"{item['clip_id']} attempt {row['attempt']} {'ok' if row['valid'] else row['failure_class']} "
                      f"{row['round_trip_ms']:.0f} ms", flush=True)
                if row.get('failure_class') == 'authentication':
                    raise RuntimeError('Endpoint refused the request; stopping')
                if row.get('failure_class') in THROTTLED:
                    throttled += 1
                    await asyncio.sleep(min(60, 2 ** throttled))
    await asyncio.gather(*(worker() for _ in range(workers)))
    return summarize(out, plan, done)


def summarize(out, plan, done):
    """Eventual WER per cohort from the first valid attempt; every attempt stays in the journal."""
    cohorts = {}
    for cohort in sorted({i['cohort'] for i in plan}):
        planned = [i for i in plan if i['cohort'] == cohort]
        valid = [next(r for r in done.get(i['clip_id'], []) if r['valid'])
                 for i in planned if any(r['valid'] for r in done.get(i['clip_id'], []))]
        failures = Counter(r['failure_class'] for i in planned for r in done.get(i['clip_id'], []) if not r['valid'])
        trips = sorted(r['round_trip_ms'] for r in valid)
        cohorts[cohort] = dict(planned=len(planned), usable=len(valid),
                               first_attempt_valid=sum(1 for i in planned if done.get(i['clip_id']) and done[i['clip_id']][0]['valid']),
                               failures=dict(failures), errors=aggregate_wer([r['word_errors'] for r in valid]),
                               round_trip_ms_p50=trips[len(trips) // 2] if trips else None)
    model = json.loads((out / 'plan.json').read_text())['model']
    summary = dict(model=model, interface='batch', generated_at=now(), cohorts=cohorts,
                   note='Whole-file transcription: eventual accuracy only; no deadline or streaming latency')
    write_json(out / 'summary.json', summary)
    return summary


def export(out):
    """Per-clip results in the shapes the bench's ELO and site scripts read, from each clip's first valid attempt.

    Public clips go to ``results-public.json`` as the unified full-run shape ``{"models": {model: {"items": []}}}``;
    turns and private recordings go to ``results-turns.json`` and ``results-private.json`` as ``{"clips": []}``.
    """
    saved = json.loads((out / 'plan.json').read_text())
    turns = TURNS.parent / saved['turn_set']
    planned = {i['clip_id'] for i in saved['items']}
    plan = [i for i in items(saved['scope'], None, turns) if i['clip_id'] in planned]
    if len(plan) != len(planned):
        raise ValueError('The plan no longer matches the frozen manifests')
    done = {}
    for line in (out / 'attempts.jsonl').read_text().splitlines():
        row = json.loads(line)
        done.setdefault(row['clip_id'], []).append(row)
    meta = {}
    if (turns / 'manifest.json').exists():
        meta = {c['clip_id']: c for c in json.loads((turns / 'manifest.json').read_text())['clips']}
    model = saved['model']
    head = dict(model=model, interface='batch', scope=saved['scope'], turn_set=saved['turn_set'],
                manifest_sha256=saved['manifest_sha256'], generated_at=now(), run_id=out.name,
                plan_sha256=sha256(out / 'plan.json'))
    written = []
    for cohort in sorted({i['cohort'] for i in plan}):
        entries = []
        for item in (i for i in plan if i['cohort'] == cohort):
            rows = done.get(item['clip_id'], [])
            chosen = next((r for r in rows if r['valid']), None)
            last = chosen or (rows[-1] if rows else {})
            if cohort == 'public':
                attempts = [{**{k: v for k, v in r.items() if k not in ('hypothesis', 'response')},
                             'transcript': r.get('hypothesis')} for r in rows]
                entries.append(dict(clip_id=item['clip_id'], cohort=cohort, status='valid' if chosen else 'failed',
                                    selected_attempt=chosen['attempt'] if chosen else None, attempts=attempts))
                continue
            extra = {k: meta[item['clip_id']][k] for k in ('conversation_id', 'dependency_group', 'speaker_id',
                     'source_id') if k in meta.get(item['clip_id'], {})}
            entries.append(dict(clip_id=item['clip_id'], cohort=cohort, reference=item['reference'], **extra,
                                attempted=bool(rows), attempts=len(rows), valid=bool(chosen),
                                transcript=chosen['hypothesis'] if chosen else None,
                                word_errors=last.get('word_errors'), failure_class=last.get('failure_class')))
        body = {'models': {model: {'items': entries}}} if cohort == 'public' else {'clips': entries}
        write_json(out / f'results-{cohort}.json', {**head, **body})
        written.append(f'results-{cohort}.json')
    return written


def main(argv=None):
    parser = argparse.ArgumentParser(description='MAI-Transcribe whole-file transcription on frozen inputs')
    parser.add_argument('--scope', choices=('smoke', 'public', 'private', 'turns', 'all'))
    parser.add_argument('--export', action='store_true', help='Write per-clip results from a finished run; no calls')
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--workers', type=int)
    parser.add_argument('--limit', type=int)
    parser.add_argument('--turn-set', default=TURNS.name, help='Frozen turn set, e.g. noise-phone-g711')
    parser.add_argument('--config', type=Path, default=Path(f'config/batch/{MODEL}.json'))
    args = parser.parse_args(argv)
    if args.export:
        print('\n'.join(export(args.out)))
        return
    if not args.scope:
        parser.error('--scope is required to run')
    config = load_config(args.config)
    summary = asyncio.run(run(args.scope, args.out, config, credential(config),
                              args.workers or config['workers'], limit=args.limit, turns=TURNS.parent / args.turn_set))
    print(json.dumps(summary['cohorts'], indent=2))


if __name__ == '__main__':
    main()
