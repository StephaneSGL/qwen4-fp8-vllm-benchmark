"""Validate complete FP8 pilot observations preserved from HF Job logs."""
import base64
from collections import defaultdict
import hashlib
import json

QUALITY_IDS = {"T-sql", "T-python-timer", "T-tests", "T-agent", "T-raison", "T-contexte", "T-outils"}
TARGET_REPO = "miaomiao1233/Qwen4-35B-A3B-Uncensored-Q8-GGUF"
TARGET_REVISION = "47573dd0a42e3e771d6e204a77ec04cb1ccdbb63"

PROFILES = ('reference', 'mtp', 'prefix')


def require(ok, message):
    if not ok:
        raise RuntimeError('Incomplete or inconsistent FP8 observations: ' + message)


def one(rows, event):
    matches = [r for r in rows if r.get('event') == event]
    require(len(matches) == 1, event)
    return matches[0]


def trace_key(row):
    return row['id'], row['repeat'], row['turn']


def quality(rows, profile):
    entries = [r for r in rows if r['event'] == 'quality_record']
    results = [r['record'] for r in entries if r['stream'] == 'results']
    traces = [r['record'] for r in entries if r['stream'] == 'traces']
    require(len(results) == 9, profile + ' quality records')
    meta, *tasks, end = results
    require(meta['record'] == 'meta' and meta['profile'] == profile and meta['split'] == 'tuning'
            and meta['seed'] == 1701 and meta['max_tokens'] == 512 and meta['repeats'] == 1
            and meta['target'] == TARGET_REPO and meta['revision'] == TARGET_REVISION, profile + ' quality metadata')
    target = {(case, 0) for case in QUALITY_IDS}
    require(len(meta['coverage']) == 7 and set(map(tuple, meta['coverage'])) == target, profile + ' coverage')
    require(end['record'] == 'end' and end['status'] == 'complete' and end['completed'] == end['expected'] == 7,
            profile + ' quality end')
    require({(t['id'], t['repeat']) for t in tasks} == target and all(
        t['record'] == 'task' and type(t['ok']) is bool and t['status'] in {'finished', 'token_limit', 'other_finish', 'turn_limit', 'tool_limit'}
        and type(t['model_calls']) is int and 1 <= t['model_calls'] <= 8 for t in tasks), profile + ' graded tasks')
    expected = {(t['id'], 0, turn) for t in tasks for turn in range(1, t['model_calls'] + 1)}
    require(len(traces) == len(expected) and {trace_key(t) for t in traces} == expected, profile + ' quality traces')
    chunks = defaultdict(list)
    for r in rows:
        if r['event'] == 'trace_payload_chunk':
            chunks[trace_key(r)].append(r)
    require(set(chunks) == expected, profile + ' full trace coverage')
    for key, parts in chunks.items():
        parts.sort(key=lambda r: r['index'])
        require(all(p['count'] == len(parts) and p['index'] == n and p['sha256'] == parts[0]['sha256']
                    for n, p in enumerate(parts)), profile + ' trace fragments')
        raw = b''.join(base64.b64decode(p['data'], validate=True) for p in parts)
        require(hashlib.sha256(raw).hexdigest() == parts[0]['sha256'], profile + ' trace hash')
        rec = json.loads(raw)
        require(trace_key(rec) == key and isinstance(rec['request'], dict) and isinstance(rec['response'], dict)
                and 'error' not in rec, profile + ' trace identity and contents')
    return sum(t['ok'] for t in tasks)
