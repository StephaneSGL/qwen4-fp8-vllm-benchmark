#!/usr/bin/env python3
"""Render the historical paired Qwen3.8 development-set evaluation."""
from pathlib import Path
import json

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

root = Path(__file__).resolve().parents[1]
dev = json.loads((root / 'results' / 'qwen38-finetuning.json').read_text(encoding='utf-8'))['dev24']
total = dev['unique_problems']
base = dev['arms']['base']['tasks_passed']
tuned = dev['arms']['v11']['tasks_passed']
gained = dev['paired_outcomes']['passed_only_with_v11']
lost = dev['paired_outcomes']['passed_only_without_v11']
if total != 24 or tuned - base != gained - lost or any(not 0 <= n <= total for n in (base, tuned, gained, lost)):
    raise ValueError('Inconsistent paired development-set results')

plt.rcParams.update({'font.family': 'DejaVu Sans', 'savefig.facecolor': '#ffffff'})
fig = plt.figure(figsize=(14, 6), facecolor='#ffffff')
fig.text(.065, .91, 'QWEN3.8-27B  ·  FINE-TUNING', fontsize=11, color='#087f71', weight='bold')
fig.text(.065, .82, 'Development-set results', fontsize=27, color='#172235', weight='bold')
fig.text(.065, .76, 'Abliterated NVFP4 base  /  with and without V11 Python LoRA', fontsize=12, color='#4c5c71')

for x, w in ((.065, .55), (.65, .285)):
    fig.add_artist(FancyBboxPatch((x, .20), w, .46, boxstyle='round,pad=0.015,rounding_size=0.018',
                                 facecolor='#ffffff', edgecolor='#cfd7e3', linewidth=1,
                                 transform=fig.transFigure))
fig.text(.09, .605, 'PROBLEMS PASSED', fontsize=14, color='#172235', weight='bold')
fig.text(.09, .565, f'{total} coding problems', fontsize=10, color='#4c5c71')
ax = fig.add_axes([.09, .265, .47, .255], facecolor='#ffffff', zorder=2)
ax.set_xlim(0, total * 1.24)
ax.set_ylim(-.6, 1.6)
ax.axis('off')
for y, label, value, fill in ((1, 'Base', base, '#788aa1'), (0, 'Base + V11 LoRA', tuned, '#087f71')):
    ax.barh(y, total, height=.42, color='#edf1f5', zorder=1)
    ax.barh(y, value, height=.42, color=fill, zorder=2)
    ax.text(0, y+.31, label, color='#35455b', fontsize=10, ha='left', va='bottom')
    ax.text(value+.45, y, f'{value}/{total}', color='#172235', fontsize=12, weight='bold', va='center')
ax.text(0, -.55, '0', color='#4c5c71', fontsize=9, ha='left', va='center')
ax.text(total, -.55, str(total), color='#4c5c71', fontsize=9, ha='right', va='center')

fig.text(.675, .605, 'PAIRED OUTCOMES', fontsize=14, color='#172235', weight='bold')
fig.text(.675, .565, 'Compared problem by problem', fontsize=10, color='#4c5c71')
fig.text(.675, .47, f'{gained}', fontsize=25, color='#087f71', weight='bold')
fig.text(.72, .478, 'passed only with V11', fontsize=11, color='#35455b')
fig.text(.675, .36, f'{lost}', fontsize=25, color='#6843bf', weight='bold')
fig.text(.72, .368, 'passed only with base', fontsize=11, color='#35455b')
fig.text(.675, .275, f'Net change: {tuned-base:+d} / {total}', fontsize=11, color='#172235', weight='bold')

fig.text(.065, .10, 'One answer per model per problem, scored with hidden tests.', fontsize=10, color='#4c5c71')
fig.savefig(root/'assets'/'qwen38-finetuning.png', dpi=160, bbox_inches='tight', facecolor=fig.get_facecolor())
