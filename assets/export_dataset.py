#!/usr/bin/env python3
"""Create a flat public dataset from the checked numerical result exports."""
from pathlib import Path
import json

root = Path(__file__).resolve().parents[1]
output = root / 'data' / 'benchmark.jsonl'
output.parent.mkdir(parents=True, exist_ok=True)
rows = []
for filename in ('pilot-initial.json', 'long-prefix.json', 'dflash2-pair.json'):
    result = json.loads((root / 'results' / filename).read_text(encoding='utf-8'))
    for profile, data in sorted(result['profiles'].items()):
        for sample in data['requests']:
            usage = sample['usage']
            rows.append({
                'campaign': result['campaign'],
                'profile': profile,
                'case': sample['case'],
                'repeat': sample['repeat'],
                'prompt_tokens': usage['prompt_tokens'],
                'completion_tokens': usage['completion_tokens'],
                'elapsed_seconds': sample['elapsed_s'],
                'first_visible_seconds': sample['first_visible_text_s'],
                'output_tokens_per_second': sample['end_to_end_tokens_per_s'],
                'finish_reason': sample['finish_reason'],
                'prefix_exposure': sample.get('prefix_exposure'),
                'input_sha256': sample['input_sha256'],
            })
if len(rows) != 80 or len({(x['campaign'], x['profile'], x['case'], x['repeat']) for x in rows}) != 80:
    raise ValueError('Expected exactly 80 distinct measured requests')
output.write_text(''.join(json.dumps(r, ensure_ascii=False, sort_keys=True)+'\n' for r in rows), encoding='utf-8')
print(f'Wrote {len(rows)} rows to {output.relative_to(root)}')
