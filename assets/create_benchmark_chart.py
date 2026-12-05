#!/usr/bin/env python3
"""Render the two measured, separately paired throughput comparisons."""
from pathlib import Path
import json

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

root = Path(__file__).resolve().parents[1]
long = json.loads((root / 'results' / 'long-prefix.json').read_text())['profiles']
pair = json.loads((root / 'results' / 'dflash2-pair.json').read_text())['profiles']
plots = [
    ('MTP + PREFIX CACHE', 'NVFP4 KV cache', long['reference']['measured']['aggregate_output_tokens_per_second'],
     long['mtp_prefix']['measured']['aggregate_output_tokens_per_second'], '#087f71'),
    ('DFLASH2', 'BF16 KV cache', pair['reference_bf16']['measured']['aggregate_output_tokens_per_second'],
     pair['dflash2_bf16']['measured']['aggregate_output_tokens_per_second'], '#6843bf'),
]
plt.rcParams.update({'font.family': 'DejaVu Sans', 'savefig.facecolor': '#ffffff'})
fig = plt.figure(figsize=(14, 6), facecolor='#ffffff')
fig.text(.065, .91, 'QWEN4  ·  ABLITERATED FP8', fontsize=11, color='#087f71', weight='bold')
fig.text(.065, .82, 'Qwen4 FP8 inference', fontsize=27, color='#172235', weight='bold')
fig.text(.065, .76, 'RTX PRO 6000 Blackwell  /  vLLM  /  output tokens per second', fontsize=12, color='#4c5c71')
for idx, (title, subtitle, baseline, optimized, color) in enumerate(plots):
    x = .065 + idx*.455
    card = FancyBboxPatch((x, .20), .425, .47, boxstyle='round,pad=0.015,rounding_size=0.018',
                          facecolor='#ffffff', edgecolor='#cfd7e3', linewidth=1, transform=fig.transFigure)
    fig.add_artist(card)
    fig.text(x+.025, .605, title, fontsize=14, color='#172235', weight='bold')
    fig.text(x+.025, .565, subtitle, fontsize=10, color='#4c5c71')
    ax = fig.add_axes([x+.025, .265, .365, .255], facecolor='#ffffff', zorder=2)
    ax.set_xlim(0, 245); ax.set_ylim(-.6, 1.6); ax.axis('off')
    for y, label, value, fill in [(1, 'Reference', baseline, '#788aa1'), (0, 'Optimized', optimized, color)]:
        ax.barh(y, value, height=.42, color=fill, zorder=2)
        ax.text(0, y+.31, label, color='#35455b', fontsize=10, ha='left', va='bottom')
        ax.text(value+4, y, f'{value:.1f}', color='#172235', fontsize=12, weight='bold', va='center')
    fig.text(x+.31, .599, f'+{(optimized/baseline-1)*100:.1f}%', fontsize=15, color=color, weight='bold')
fig.text(.065, .12, '8 requests per profile · long prompts · single GPU · generation capped at 256 tokens', fontsize=10, color='#4c5c71')
fig.text(.065, .07, 'Each result is compared to its own baseline; the two KV cache configurations differ.', fontsize=10, color='#4c5c71')
fig.savefig(root/'assets'/'benchmark.png', dpi=160, bbox_inches='tight', facecolor=fig.get_facecolor())
