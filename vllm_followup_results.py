"""Summarize partial runs and check each completed profile against the corrected workload."""
from collections import Counter
import base64
from collections import defaultdict
import hashlib
import json
import math
import statistics

import vllm_results as pilot

PROFILES = ('reference', 'mtp', 'prefix', 'mtp_prefix', 'reference_bf16', 'dflash2_bf16')
CASES = {f'C-{n}' for n in range(1, 5)}
VALIDATION = {'V-sql-dernier', 'V-sql-ecarts', 'V-agent', 'V-python-arrondi', 'V-python-recouvrement',
              'V-tests', 'V-raison-plan', 'V-raison-acquisition', 'V-raison-fraction', 'V-contexte', 'V-outils'}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def validation_arm(rows, profile, arm):
    stem = 'validation_' if arm == 'original' else 'validation_format_'
    summaries = [r for r in rows if r['event'] == stem+'quality_record']
    tasks = [r['record'] for r in summaries if r['stream']=='results' and r['record'].get('record')=='task']
    result = {'validated':False, 'observed_tasks':len(tasks), 'observed_passed':sum(t.get('ok') is True for t in tasks)}
    try:
        observations = [r['record'] for r in summaries if r['stream']=='results']
        require(len(observations)==13 and len(tasks)==11, 'validation coverage incomplete')
        meta, end = observations[0], observations[-1]
        require(meta['record']=='meta' and meta['profile']==profile and meta['split']=='validation'
                and meta['seed']==1701 and meta['max_tokens']==512 and meta['repeats']==1 and meta['target']==pilot.TARGET_REPO
                and meta['revision']==pilot.TARGET_REVISION and meta['prompt_condition']==('original' if arm=='original' else 'format_instruction'),
                'validation metadata differs')
        require(set(map(tuple, meta['coverage'])) == {(v,0) for v in VALIDATION} and len(meta['coverage'])==11
                and {(t['id'],t['repeat']) for t in tasks} == {(v,0) for v in VALIDATION}
                and end['record']=='end' and end['status']=='complete' and end['completed']==end['expected']==11,
                'validation task IDs or terminal record differ')
        require(all(type(t['ok']) is bool and t['status'] in {'finished','token_limit','other_finish','turn_limit','tool_limit'}
                    and type(t['model_calls']) is int and 1<=t['model_calls']<=8 for t in tasks), 'invalid validation task')
        trace_ids = {(t['id'], 0, turn) for t in tasks for turn in range(1,t['model_calls']+1)}
        traces = [r['record'] for r in summaries if r['stream']=='traces']
        chunks = defaultdict(list)
        for r in rows:
            if r['event']==stem+'trace_payload_chunk':
                chunks[pilot.trace_key(r)].append(r)
        require(len(traces)==len(trace_ids) and {pilot.trace_key(r) for r in traces}==set(chunks)==trace_ids, 'incomplete validation traces')
        for rec in traces:
            key=pilot.trace_key(rec)
            parts=sorted(chunks[key],key=lambda p:p['index'])
            require(all(p['count']==len(parts) and p['index']==i and p['sha256']==rec['trace_sha256'] for i,p in enumerate(parts)), 'invalid validation fragments')
            raw=b''.join(base64.b64decode(p['data'],validate=True) for p in parts)
            decoded=json.loads(raw)
            require(hashlib.sha256(raw).hexdigest()==rec['trace_sha256'] and pilot.trace_key(decoded)==key
                    and isinstance(decoded['request'],dict) and isinstance(decoded['response'],dict) and 'error' not in decoded, 'invalid validation transcript')
        result['validated']=True
    except (ValueError, KeyError, TypeError, RuntimeError, ArithmeticError, IndexError) as error:
        result['reason']=str(error)
    return result


def collect_profile(rows, profile, reference_inputs, summary):
    evidence = pilot.one(rows, 'prefix_inputs_verified')
    cases = evidence['cases']
    require(set(cases) == CASES and evidence['shared_tokens'] > 4224 and evidence['context_limit'] == 8192
            and evidence['reserved_output'] == 256, 'invalid long prefix or token context')
    require(cases == reference_inputs['cases'] and evidence['shared_tokens_sha256'] == reference_inputs['shared_tokens_sha256'],
            'rendered tokens differ from the reference')
    warm = [r for r in rows if r['event'] == 'warmup']
    require(len(warm) == 2 and {r['repeat'] for r in warm} == {1, 2} and all(
        r['shared_tokens'] < 2112 and r['usage']['completion_tokens'] == 256 for r in warm), 'invalid warmups')
    perf = [r for r in rows if r['event'] == 'performance']
    require(len(perf) == 8 and {(r['case'], r['repeat']) for r in perf} == {(c, i) for c in CASES for i in (1, 2)}, 'missing performance cases')
    for r in perf:
        spec = cases[r['case']]
        require(r['input_sha256'] == spec['request_sha256'] and r['usage']['prompt_tokens'] == spec['count']
                and r['usage']['completion_tokens'] > 0 and r['finish_reason'] in {'stop', 'length'} and r['content'].strip()
                and math.isfinite(r['elapsed_s']) and 0 <= r['first_visible_text_s'] <= r['elapsed_s']
                and math.isclose(r['end_to_end_tokens_per_s'], r['usage']['completion_tokens'] / r['elapsed_s']), 'invalid performance observation')
    summary['shared_prefix_tokens'] = evidence['shared_tokens']
    summary['median_first_visible_s'] = statistics.median(r['first_visible_text_s'] for r in perf)
    summary['aggregate_output_tokens_per_s'] = sum(r['usage']['completion_tokens'] for r in perf) / sum(r['elapsed_s'] for r in perf)
    end = pilot.one(rows, 'profile_end')
    for stem, count_key, pass_key in [('', 'quality_completed', 'quality_passed'), ('format_', 'format_quality_completed', 'format_quality_passed')]:
        qr = [{**r, 'event': r['event'][len(stem):]} for r in rows if r['event'] in (stem+'quality_record', stem+'trace_payload_chunk')]
        score = pilot.quality(qr, profile)
        require(end[count_key] == 7 and end[pass_key] == score, 'inconsistent quality score')
    require(end['performance_completed'] == 8, 'inconsistent performance coverage')
    delta = end['metrics_delta']
    if profile in {'mtp', 'mtp_prefix', 'dflash2_bf16'}:
        accepted, drafted = delta['spec_decode_num_accepted_tokens_total'], delta['spec_decode_num_draft_tokens_total']
        require(drafted > 0 and 0 <= accepted <= drafted and math.isclose(end['accepted_fraction'], accepted/drafted), 'missing speculative decoding evidence')
    if profile in {'prefix','mtp_prefix'}:
        hits, queries = delta['prefix_cache_hits_total'], delta['prefix_cache_queries_total']
        require(0 < hits <= queries and math.isclose(end['prefix_hit_fraction'],hits/queries), 'missing prefix reuse evidence')
    require(end['status'] == 'complete', 'worker reported incomplete profile')


def summary(path, record):
    events = []
    with path.open(encoding='utf-8', errors='replace') as source:
        for line in source:
            try:
                row = json.loads(line)
            except ValueError:
                continue
            if isinstance(row, dict) and row.get('schema') == 'qwen4-vllm/1' and isinstance(row.get('event'), str):
                events.append(row)
    result = {'coverage_complete': False, 'profiles': {}, 'global_errors': [], 'worker_errors': [r for r in events if r['event'] in {'campaign_error','profile_error','dflash_error'}]}
    try:
        hw = pilot.one(events, 'hardware')
        require(hw['device_count'] == 1 and 'RTX PRO 6000' in hw['name'].upper(), 'unexpected hardware')
        expected = {f['name']: [f['bytes'],f['sha256']] for f in record['shards']}
        expected.update({k:[v['bytes'],v['sha256']] for k,v in record['small_files'].items()})
        files = [r for r in events if r['event']=='verified_file']
        require(len(files)==len(expected) and {r['name']:[r['bytes'],r['sha256']] for r in files} == expected, 'missing verified target files')
        model = pilot.one(events,'model_verified')
        digest = hashlib.sha256(json.dumps(expected,sort_keys=True,separators=(',',':')).encode()).hexdigest()
        require(model['inventory_sha256'] == digest and model['repo'] == record['repo'] and model['revision'] == record['revision'], 'unexpected target inventory')
        end = pilot.one(events,'campaign_end')
        require(end['repo'] == record['repo'] and end['revision'] == record['revision'], 'unexpected terminal target')
        result['campaign_status'] = end['status']
        result['terminal_profiles'] = end['profiles']
    except (ValueError, KeyError, TypeError, RuntimeError) as error:
        result['global_errors'].append(str(error))
    ref = [r for r in events if r['event'] == 'prefix_inputs_verified' and r.get('profile') == 'reference']
    for profile in PROFILES:
        rows = [r for r in events if r.get('profile') == profile]
        ends = [r for r in rows if r['event'] == 'profile_end']
        counts = Counter(r['event'] for r in rows)
        data = {'validated':False,'observed_performance':counts['performance'],'observed_warmups':counts['warmup'],
                'worker_end':ends[0] if len(ends)==1 else None}
        data['validation'] = {arm: validation_arm(rows,profile,arm) for arm in ('original','format')}
        result['profiles'][profile] = data
        if len(ends)!=1 or len(ref)!=1:
            data['reason']='profile end or reference tokenization absent or duplicated'
            continue
        try:
            collect_profile(rows,profile,ref[0],data)
            if profile == 'dflash2_bf16':
                draft = record['draft']
                ready = pilot.one(events, 'dflash_draft_ready')
                overlay = pilot.one(events, 'dflash_overlay_verified')
                files = [r for r in events if r['event'] == 'dflash_draft_verified_file']
                require(len(files) == len(draft['files']) and all(r['repo'] == draft['repo'] and r['revision'] == draft['revision'] for r in files)
                        and {r['name']:{'bytes':r['bytes'],'sha256':r['sha256']} for r in files} == draft['files'], 'unverified draft files')
                require(ready['repo'] == draft['repo'] and ready['revision'] == draft['revision'] and ready['speculative_tokens'] == 7
                        and overlay['patch_sha256'] == draft['overlay_patch_sha256'] and overlay['vllm_version'] == draft['vllm_build'], 'unverified DFlash2 head or overlay')
            data['validated']=True
        except (ValueError, KeyError, TypeError, RuntimeError, ArithmeticError, IndexError) as error:
            data['reason']=str(error)
    result['core_complete'] = (not result['global_errors'] and result.get('campaign_status') == 'complete'
                                   and result.get('terminal_profiles') == dict.fromkeys(PROFILES, 'complete')
                                   and all(p['validated'] for p in result['profiles'].values()))
    result['validation_complete'] = all(arm['validated'] for p in result['profiles'].values() for arm in p['validation'].values())
    result['coverage_complete'] = result['core_complete'] and result['validation_complete']
    return result
