"""Deepgram Nova-3 pre-recorded (batch) transcription of the frozen bench inputs.

Every clip, recording and turn is sent whole in one request (no VAD, no chunking), so only eventual accuracy and
the request's round trip are measured. Results are labelled ``interface: batch`` and are not comparable with the
streaming rows' deadline or latency columns. The config pins the exact model version and UUID that
``version=latest`` resolved to; every response is checked against them and a mismatch invalidates the attempt.

Usage, from ``stt-bench/``::

    python -m stt_bench.deepgram_batch plan --scope smoke|public|private|turns [--turn-set SET] [--limit N] --out DIR
    python -m stt_bench.deepgram_batch run --out DIR [--workers N]
    python -m stt_bench.deepgram_batch export --out DIR
"""
import argparse
import asyncio
import json
import os
import time
import urllib.error
import urllib.parse
import urllib.request
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

from .data import sha256, write_json
from .score import SCORING_VERSION, aggregate_wer, word_errors

MODEL = 'deepgram-nova-3-latest-batch'
PUBLIC = Path('datasets/pipecat-stt-benchmark/3fe50170d520c951957b86996ef082a6ab87b394/full')
PRIVATE = Path('reports/assemblyai-private-20260914/dataset')
PRIVATE_MANIFEST = Path('workspaces/private-longform-recovery-v2/dataset/manifest.json')
TURNS_ROOT = Path('datasets/private-turns-v1')
TURN_SETS = ('automatic-v1', 'noise-phone-g711', 'noise-callcenter', 'noise-babble-5db', 'noise-tv-5db',
             'noise-reverb')
USER_AGENT = 'cekura-stt-bench/1'


def now():
    return datetime.now(timezone.utc).isoformat()


def load_config(path=Path(f'config/batch/{MODEL}.json')):
    config = json.loads(Path(path).read_text())
    if config.get('interface') != 'batch' or config.get('provider') != 'deepgram':
        raise ValueError('Expected the Deepgram batch configuration')
    if config.get('version') in (None, '', 'latest', 'beta') or not config.get('expected_model_uuid'):
        raise ValueError('An exact model version and UUID are required')
    return config


def credentials(config, environ=None, env_file='.env'):
    if environ is None:
        from dotenv import dotenv_values
        environ = {**(dotenv_values(env_file, interpolate=False) if env_file and Path(env_file).exists() else {}),
                   **os.environ}
    token = (environ.get(config['token_env']) or '').strip()
    if not token:
        raise ValueError(f"Missing {config['token_env']}")
    return token


def items(scope, limit=None, turn_set='automatic-v1'):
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
    if scope in ('turns', 'all'):
        if turn_set not in TURN_SETS:
            raise ValueError(f'Unknown turn set {turn_set}')
        root = TURNS_ROOT / turn_set
        for clip in json.loads((root / 'manifest.json').read_text())['clips']:
            out.append(dict(clip_id=clip['clip_id'], cohort='turns', reference=clip['reference'],
                            audio=str(root / clip['audio']), audio_sha256=clip['audio_sha256'],
                            seconds=clip['submitted_seconds'],
                            **{k: clip.get(k) for k in ('conversation_id', 'dependency_group', 'speaker_id',
                                                        'source_id')}))
    return out[:limit] if limit else out


def failure_class(status):
    if status in (401, 403):
        return 'authentication'
    if status == 429:
        return 'rate_limit'
    if status and status >= 500:
        return 'server'
    return 'request' if status else 'transport'


def post(config, token, wav, timeout):
    query = {'model': config['model'], 'version': config['version'], 'language': config['language'],
             **{k: str(v).lower() for k, v in config['query'].items()}}
    request = urllib.request.Request(config['endpoint'] + '?' + urllib.parse.urlencode(query), data=wav, method='POST',
                                     headers={'Content-Type': 'audio/wav', 'User-Agent': USER_AGENT,
                                              'Authorization': f'Token {token}'})
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            return response.status, response.read().decode()
    except urllib.error.HTTPError as exc:
        return exc.code, exc.read().decode(errors='replace')


async def transcribe_one(token, config, item, attempt):
    if sha256(Path(item['audio'])) != item['audio_sha256']:
        raise ValueError(f"Frozen audio changed: {item['clip_id']}")
    record = dict(clip_id=item['clip_id'], cohort=item['cohort'], attempt=attempt, started_at=now())
    wav = Path(item['audio']).read_bytes()
    t0 = time.perf_counter()
    try:
        status, text = await asyncio.to_thread(post, config, token, wav, config['request_timeout_seconds'])
    except Exception as exc:  # noqa: BLE001 -- the reason is part of the record
        return {**record, 'round_trip_ms': (time.perf_counter() - t0) * 1000, 'valid': False,
                'failure_class': 'transport', 'error': repr(exc)[:200]}
    record.update(http_status=status, round_trip_ms=(time.perf_counter() - t0) * 1000)
    if status != 200:
        return {**record, 'valid': False, 'failure_class': failure_class(status), 'error': text[:300]}
    payload = json.loads(text)
    info = (payload.get('metadata') or {}).get('model_info') or {}
    served = {uuid: v.get('version') for uuid, v in info.items()}
    record.update(request_id=(payload.get('metadata') or {}).get('request_id'), served_models=served)
    if served != {config['expected_model_uuid']: config['version']}:
        return {**record, 'valid': False, 'failure_class': 'model_identity'}
    channels = (payload.get('results') or {}).get('channels') or []
    if len(channels) != 1 or not channels[0].get('alternatives'):
        return {**record, 'valid': False, 'failure_class': 'malformed'}
    hypothesis = channels[0]['alternatives'][0].get('transcript') or ''
    return {**record, 'valid': True, 'hypothesis': hypothesis, 'served_model': MODEL,
            'word_errors': word_errors(item['reference'], hypothesis)}


def write_plan(scope, out, config, turn_set='automatic-v1', limit=None):
    out.mkdir(parents=True, exist_ok=True)
    plan = items(scope, limit, turn_set)
    manifest = (TURNS_ROOT / turn_set / 'manifest.json') if scope == 'turns' else None
    write_json(out / 'plan.json', dict(model=MODEL, scope=scope, turn_set=turn_set if scope == 'turns' else None,
                                      manifest_sha256=sha256(manifest) if manifest else None, created_at=now(),
                                      config=config, items=[{k: v for k, v in i.items() if k != 'reference'}
                                                            for i in plan]))
    return plan


def load_plan(out, config):
    saved = json.loads((out / 'plan.json').read_text())
    if saved['config'] != config:
        raise ValueError('The model config changed since the plan was written')
    plan = items(saved['scope'], len(saved['items']), saved.get('turn_set') or 'automatic-v1')
    if [i['clip_id'] for i in plan] != [i['clip_id'] for i in saved['items']]:
        raise ValueError('The plan no longer matches the frozen manifests')
    return saved, plan


def journal_rows(out):
    done = {}
    journal = out / 'attempts.jsonl'
    if journal.exists():
        for line in journal.read_text().splitlines():
            row = json.loads(line)
            done.setdefault(row['clip_id'], []).append(row)
    return done


async def run(out, config, token, workers, max_attempts=3):
    saved, plan = load_plan(out, config)
    journal = out / 'attempts.jsonl'
    done = journal_rows(out)
    queue = asyncio.Queue()
    for item in plan:
        rows = done.get(item['clip_id'], [])
        if not any(r['valid'] for r in rows) and len(rows) < max_attempts:
            queue.put_nowait(item)
    stop = asyncio.Event()

    async def worker():
        while not queue.empty() and not stop.is_set():
            item = queue.get_nowait()
            rows = done.setdefault(item['clip_id'], [])
            while len(rows) < max_attempts and not any(r['valid'] for r in rows) and not stop.is_set():
                row = await transcribe_one(token, config, item, len(rows) + 1)
                rows.append(row)
                with journal.open('a') as handle:
                    handle.write(json.dumps(row, ensure_ascii=False) + '\n')
                print(f"{item['clip_id']} attempt {row['attempt']} {'ok' if row['valid'] else row['failure_class']} "
                      f"{row['round_trip_ms']:.0f} ms", flush=True)
                if row.get('failure_class') in ('authentication', 'model_identity'):
                    stop.set()  # not retryable: stop instead of burning requests
                    break
                if not row['valid'] and row.get('failure_class') in ('server', 'transport', 'rate_limit'):
                    await asyncio.sleep(config['retry_wait_seconds'])
    await asyncio.gather(*(worker() for _ in range(workers)))
    if stop.is_set():
        raise RuntimeError('Stopped on an authentication or model-identity failure; see attempts.jsonl')
    return summarize(out, plan, done)


def first_valid(rows):
    return next((r for r in rows if r['valid']), None)


def summarize(out, plan, done):
    cohorts = {}
    for cohort in sorted({i['cohort'] for i in plan}):
        planned = [i for i in plan if i['cohort'] == cohort]
        valid = [first_valid(done[i['clip_id']]) for i in planned if first_valid(done.get(i['clip_id'], []))]
        failures = Counter(r['failure_class'] for i in planned for r in done.get(i['clip_id'], []) if not r['valid'])
        trips = sorted(r['round_trip_ms'] for r in valid)
        cohorts[cohort] = dict(planned=len(planned), usable=len(valid),
                               first_attempt_valid=sum(1 for i in planned if done.get(i['clip_id']) and done[i['clip_id']][0]['valid']),
                               failures=dict(failures), errors=aggregate_wer([r['word_errors'] for r in valid]),
                               requests=sum(len(done.get(i['clip_id'], [])) for i in planned),
                               round_trip_ms_p50=trips[len(trips) // 2] if trips else None)
    summary = dict(model=MODEL, interface='batch', scorer=SCORING_VERSION, generated_at=now(), cohorts=cohorts,
                   note='Whole-file transcription: eventual accuracy only; no deadline or streaming latency')
    write_json(out / 'summary.json', summary)
    return summary


def export(out, config):
    """``results.json`` in the shapes the bench's other rows use (clips for turns/private, unified models for public)."""
    saved, plan = load_plan(out, config)
    done = journal_rows(out)
    head = dict(model=MODEL, interface='batch', scope=saved['scope'], turn_set=saved.get('turn_set'),
                manifest_sha256=saved.get('manifest_sha256'), scorer=SCORING_VERSION, generated_at=now(),
                run_id=out.name, plan_sha256=sha256(out / 'plan.json'), model_version=config['version'],
                model_uuid=config['expected_model_uuid'])
    if saved['scope'] in ('public', 'smoke'):
        entries = []
        for item in plan:
            rows = done.get(item['clip_id'], [])
            chosen = first_valid(rows)
            attempts = [{**{k: v for k, v in r.items() if k != 'hypothesis'}, 'transcript': r.get('hypothesis')}
                        for r in rows]
            entries.append(dict(clip_id=item['clip_id'], cohort='public', status='valid' if chosen else 'failed',
                                selected_attempt=chosen['attempt'] if chosen else None, attempts=attempts))
        result = {**head, 'models': {MODEL: {'items': entries}}}
    else:
        clips = []
        for item in plan:
            rows = done.get(item['clip_id'], [])
            chosen = first_valid(rows) or (rows[-1] if rows else {})
            clips.append(dict(clip_id=item['clip_id'], cohort=item['cohort'], reference=item['reference'],
                              **{k: item.get(k) for k in ('conversation_id', 'dependency_group', 'speaker_id',
                                                          'source_id') if item.get(k) is not None},
                              attempted=bool(rows), attempts=len(rows), valid=bool(chosen.get('valid')),
                              transcript=chosen.get('hypothesis') if chosen.get('valid') else None,
                              word_errors=chosen.get('word_errors'), failure_class=chosen.get('failure_class')))
        result = {**head, 'clips': clips}
    result['summary'] = summarize(out, plan, done)['cohorts']
    write_json(out / 'results.json', result)
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description='Deepgram Nova-3 batch transcription on frozen inputs')
    sub = parser.add_subparsers(dest='command', required=True)
    plan = sub.add_parser('plan')
    plan.add_argument('--scope', choices=('smoke', 'public', 'private', 'turns'), required=True)
    plan.add_argument('--turn-set', choices=TURN_SETS, default='automatic-v1')
    plan.add_argument('--limit', type=int)
    plan.add_argument('--out', type=Path, required=True)
    run_parser = sub.add_parser('run')
    run_parser.add_argument('--out', type=Path, required=True)
    run_parser.add_argument('--workers', type=int)
    exp = sub.add_parser('export')
    exp.add_argument('--out', type=Path, required=True)
    args = parser.parse_args(argv)
    config = load_config()
    if args.command == 'plan':
        print(f'{len(write_plan(args.scope, args.out, config, args.turn_set, args.limit))} items planned in {args.out}')
    elif args.command == 'run':
        summary = asyncio.run(run(args.out, config, credentials(config), args.workers or config['workers']))
        print(json.dumps(summary['cohorts'], indent=2))
    else:
        print(json.dumps(export(args.out, config)['summary'], indent=2))


if __name__ == '__main__':
    main()
