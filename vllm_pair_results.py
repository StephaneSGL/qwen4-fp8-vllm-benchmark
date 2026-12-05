"""Validate the BF16 control and DFlash2 trial, preserving partial observations."""
from collections import Counter
import hashlib
import json
import re
import vllm_results as pilot
from vllm_followup_results import collect_profile, validation_arm, require

PROFILES = ('reference_bf16', 'dflash2_bf16')


def summary(path, record):
    events = []
    active_profile = None
    engine_sizes = {name: [] for name in PROFILES}
    with path.open(encoding='utf-8', errors='replace') as source:
        for line in source:
            try:
                row = json.loads(line)
            except ValueError:
                # The engine logs this if it adjusts the requested block size to fit hybrid pages.
                match = re.search(r'Setting attention block size to (\d+) tokens', line)
                if match and active_profile in engine_sizes:
                    engine_sizes[active_profile].append(int(match.group(1)))
                continue
            if isinstance(row, dict) and row.get('schema') == 'qwen4-vllm/1' and isinstance(row.get('event'), str):
                events.append(row)
                if row['event'] == 'profile_start':
                    active_profile = row.get('profile')
                elif row['event'] == 'profile_end':
                    active_profile = None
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
    ref = [r for r in events if r['event'] == 'prefix_inputs_verified' and r.get('profile') == 'reference_bf16']
    for profile in PROFILES:
        rows = [r for r in events if r.get('profile') == profile]
        ends = [r for r in rows if r['event'] == 'profile_end']
        counts = Counter(r['event'] for r in rows)
        data = {'validated':False,'observed_performance':counts['performance'],'observed_warmups':counts['warmup'],
                'worker_end':ends[0] if len(ends)==1 else None,
                'engine_reported_attention_sizes':engine_sizes[profile]}
        data['validation'] = {arm: validation_arm(rows,profile,arm) for arm in ('original','format')}
        result['profiles'][profile] = data
        if len(ends)!=1 or len(ref)!=1:
            data['reason']='profile end or reference tokenization absent or duplicated'
            continue
        try:
            argv = pilot.one(rows, 'profile_start')['argv']
            require(argv.count('--block-size') == 1 and argv[argv.index('--block-size') + 1] == str(record['attention_block_size_tokens']),
                    'attention block size differs from the frozen pair')
            require(all(size == record['attention_block_size_tokens'] for size in engine_sizes[profile]),
                    'engine adjusted the attention block size after startup')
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
