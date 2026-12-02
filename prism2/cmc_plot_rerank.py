# ===== CMC curve, rank 1-20, flip + k-reciprocal re-ranking ONLY (from prism_v2_cmc_<TAG>.json, no re-evaluation) =====
import os, json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

TAG = os.environ.get('CMC_TAG', 'epoch50')
W = '/kaggle/working/prism'
res = json.load(open(os.path.join(W, f'prism_v2_cmc_{TAG}.json')))['+flip+rerank']
NR = 20
SURF, TXT1, TXT2, GRID, AXIS, COL = '#fcfcfb', '#0b0b0b', '#52514e', '#e6e5e0', '#b8b7b1', '#2a78d6'
ranks = np.arange(1, NR + 1)
fig, axes = plt.subplots(1, 2, figsize=(13, 5.0), facecolor=SURF)
for ax, mode, title in zip(axes, ['all', 'indoor'], ['All-search', 'Indoor-search']):
    c = np.array(res[mode]['cmc'])
    ax.set_facecolor(SURF)
    ax.plot(ranks, c, color=COL, lw=2, marker='o', ms=6.5, markeredgecolor=SURF, markeredgewidth=1.2, zorder=3)
    for r in (1, 5, 10, 20):                                   # selective direct labels
        ax.annotate(f'R{r} {c[r - 1]:.2f}', (r, c[r - 1]), xytext=(0, -16 if r == 1 else -15),
                    textcoords='offset points', ha='left' if r == 1 else ('right' if r == 20 else 'center'),
                    fontsize=9, color=TXT1)
    ax.set_xticks(ranks)
    ax.set_xlim(0.5, NR + 0.5)
    ax.set_ylim(80, 100.5)
    ax.set_xlabel('Rank', color=TXT2, fontsize=10)
    ax.set_ylabel('Matching rate (%)', color=TXT2, fontsize=10)
    ax.set_title(f"{title}   (mAP {res[mode]['mAP']:.2f})", color=TXT1, fontsize=12, loc='left', pad=8)
    ax.grid(True, color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    for s in ('top', 'right'):
        ax.spines[s].set_visible(False)
    for s in ('left', 'bottom'):
        ax.spines[s].set_color(AXIS)
    ax.tick_params(colors=TXT2, labelsize=9)
fig.suptitle(f'PRISM v2 ({TAG}) + flip + k-reciprocal re-ranking - CMC curve on SYSU-MM01, rank 1-20\n'
             'IR query -> RGB gallery, mean of 10 random single-shot gallery trials',
             color=TXT1, fontsize=12)
plt.tight_layout(rect=(0, 0, 1, 0.93))
out = os.path.join(W, f'prism_v2_cmc_flip_rerank_{TAG}')
fig.savefig(out + '.png', dpi=160, bbox_inches='tight', facecolor=SURF)
print('saved', out + '.png', os.path.getsize(out + '.png'))
for mode in ('all', 'indoor'):
    print(mode, ' '.join(f'{v:.2f}' for v in res[mode]['cmc']))
