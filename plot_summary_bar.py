#!/usr/bin/env python3
import json
import argparse
import os
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

parser = argparse.ArgumentParser(description='Plot multi-panel bar charts from comparison summary.json')
parser.add_argument('--summary', required=True, help='Path to summary.json produced by superppo_comp.py')
parser.add_argument('--out', required=True, help='Path to write the combined PNG')
args = parser.parse_args()

with open(args.summary, 'r', encoding='utf-8') as f:
    data = json.load(f)

# helper to safely extract mean values
def mean_of(section, metric):
    return data.get(section, {}).get(metric, {}).get('mean', float('nan'))

sft_cos = mean_of('sft_vs_ref', 'cosine')
ppo_cos = mean_of('ppo_vs_ref', 'cosine')

sft_struct = mean_of('sft_vs_ref', 'struct')
ppo_struct = mean_of('ppo_vs_ref', 'struct')

sft_jw = mean_of('sft_vs_ref', 'jaro_winkler')
ppo_jw = mean_of('ppo_vs_ref', 'jaro_winkler')

sft_hall = mean_of('sft_vs_ref', 'hallucination')
ppo_hall = mean_of('ppo_vs_ref', 'hallucination')

metrics = [
    ('TF-IDF Cosine', sft_cos, ppo_cos, '{:.4f}'),
    ('Structural (SeqMatch)', sft_struct, ppo_struct, '{:.4f}'),
    ('Jaro-Winkler', sft_jw, ppo_jw, '{:.4f}'),
    ('Hallucination (1-seq)', sft_hall, ppo_hall, '{:.4f}')
]

sns.set(style='whitegrid')
fig, axes = plt.subplots(2, 2, figsize=(12, 8))
axes = axes.flatten()
colors = ['#2b8cbe', '#f03b20']

for ax, (title, sft_val, ppo_val, fmt) in zip(axes, metrics):
    vals = [sft_val, ppo_val]
    labels = ['SFT', 'PPO']
    x = np.arange(len(labels))
    bar = ax.bar(x, vals, color=colors, width=0.6)

    # choose y-limit to make small differences visible
    # if values are very small, zoom in around max with a margin
    if np.isnan(vals).any():
        ymin, ymax = 0.0, 1.0
    else:
        vmin = min([v for v in vals if not np.isnan(v)])
        vmax = max([v for v in vals if not np.isnan(v)])
        if vmax - vmin < 0.01:
            # very small spread: zoom tightly
            margin = max(0.001, (vmax + 1e-6) * 0.2)
            ymin = max(0.0, vmin - margin)
            ymax = vmax + margin
        else:
            # normal margin
            margin = (vmax - vmin) * 0.3 if (vmax - vmin) > 0 else max(0.01, vmax * 0.1)
            ymin = max(0.0, vmin - margin)
            ymax = vmax + margin

    # but ensure sensible bounds for hallucination (usually near 0-1)
    if title.lower().startswith('hallucination'):
        ymin, ymax = 0.0, 1.0

    ax.set_ylim(ymin, ymax)
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_title(title)

    # annotate values on top of bars
    for rect, v in zip(bar, vals):
        if np.isnan(v):
            txt = 'nan'
        else:
            txt = fmt.format(v)
        height = rect.get_height()
        # place label slightly above the bar (relative to axis range)
        ax.annotate(txt, xy=(rect.get_x() + rect.get_width() / 2, height),
                    xytext=(0, 6), textcoords='offset points', ha='center', va='bottom', fontsize=9)

# overall layout
plt.suptitle('Per-metric comparison (means) — SFT vs PPO (against REF)')
plt.tight_layout(rect=[0, 0.03, 1, 0.95])

os.makedirs(os.path.dirname(args.out), exist_ok=True)
plt.savefig(args.out, dpi=200)
print('Wrote', args.out)
