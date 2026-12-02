# ===== CMC curves (rank 1-20) for the FINAL PRISM v2 encoder: plain, +flip, +flip+rerank; all & indoor =====
# Same protocol as P9: IR query -> RGB gallery, 10 random single-shot gallery trials, SYSU cam3/cam2 rule.
# Run on Kaggle:  !cd /kaggle/working/prism2 && python cmc_curve.py
import os, json
D = '/kaggle/working/prism2/'
for _n in ['p1_setup.py', 'p2_data.py', 'p3a_modules.py', 'p3b_model.py', 'p4_losses_eval.py']:
    exec(compile(open(D + _n).read(), _n, 'exec'), globals())

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

TAG = os.environ.get('CMC_TAG', 'epoch50')
_v, _vp, _t, _tp, _s = load_clip(CFG['clip_name'])
enc = PRISMv2(NUM_CLASSES, CFG, _v, _vp).to(DEVICE)
print('load_state_dict:', enc.load_state_dict(torch.load(os.path.join(CFG['work_dir'], f'{RUN}_final_encoder.pth'),
                                                         map_location=DEVICE)))
enc.eval()
del _t, _tp

feats = {flip: (extract(enc, te_ir_imgs, 'ir', flip=flip), extract(enc, te_rgb_imgs, 'rgb', flip=flip))
         for flip in (False, True)}
NR, TRIALS = 20, CFG['eval_trials_final']
SETTINGS = [('plain', False, False), ('+flip', True, False), ('+flip+rerank', True, True)]
res = {}
for name, flip, rr in SETTINGS:
    qf, gf_all = feats[flip]
    q_q = _euclid(qf, qf) if rr else None
    res[name] = {}
    for mode in ['all', 'indoor']:
        cmcs, maps = [], []
        for t in range(TRIALS):
            gi = sample_gallery(t, mode)
            gf = gf_all[gi]
            if rr:
                dist = re_ranking(_euclid(qf, gf), q_q, _euclid(gf, gf),
                                  CFG['rerank_k1'], CFG['rerank_k2'], CFG['rerank_lambda'])
            else:
                dist = -qf @ gf.T
            cmc, mAP, _ = eval_sysu(dist, te_ir_pids, te_rgb_pids[gi], te_ir_cams, te_rgb_cams[gi], max_rank=NR)
            cmcs.append(cmc); maps.append(mAP)
        c = (np.mean(cmcs, 0) * 100).tolist()
        res[name][mode] = dict(cmc=c, mAP=float(np.mean(maps) * 100))
        print(f'CMC {name:13s} {mode:6s} R1 {c[0]:.2f} R5 {c[4]:.2f} R10 {c[9]:.2f} R20 {c[19]:.2f} '
              f'mAP {np.mean(maps) * 100:.2f}', flush=True)
json.dump(res, open(os.path.join(CFG['work_dir'], f'prism_v2_cmc_{TAG}.json'), 'w'), indent=1)

# ---- plot: two panels, shared y-scale, 3 series (fixed categorical order), marker shape as secondary encoding ----
SURF, TXT1, TXT2, GRID, AXIS = '#fcfcfb', '#0b0b0b', '#52514e', '#e6e5e0', '#b8b7b1'
COL = {'plain': '#2a78d6', '+flip': '#eb6834', '+flip+rerank': '#1baf7a'}
MK = {'plain': 'o', '+flip': 's', '+flip+rerank': '^'}
LBL = {'plain': 'Plain', '+flip': '+ Flip', '+flip+rerank': '+ Flip + re-ranking'}
ranks = np.arange(1, NR + 1)
fig, axes = plt.subplots(1, 2, figsize=(13, 5.2), facecolor=SURF)
for ax, mode, title in zip(axes, ['all', 'indoor'], ['All-search', 'Indoor-search']):
    ax.set_facecolor(SURF)
    for name, _, _ in SETTINGS:
        c = res[name][mode]['cmc']
        ax.plot(ranks, c, color=COL[name], lw=2, marker=MK[name], ms=6.5, markeredgecolor=SURF,
                markeredgewidth=1.2, zorder=3,
                label=f"{LBL[name]}   R1 {c[0]:.2f} | R10 {c[9]:.2f} | R20 {c[19]:.2f} | mAP {res[name][mode]['mAP']:.2f}")
    # direct labels: the rank-1 value beside each series' first marker
    c_p, c_f, c_r = (res[n][mode]['cmc'][0] for n in ('plain', '+flip', '+flip+rerank'))
    lo, hi = (c_p, c_f) if c_p <= c_f else (c_f, c_p)
    ax.annotate(f'{c_r:.2f}', (1, c_r), xytext=(0, 9), textcoords='offset points', fontsize=9, color=TXT1, ha='center')
    ax.annotate(f'{hi:.2f}', (1, hi), xytext=(9, 4), textcoords='offset points', fontsize=9, color=TXT1)
    ax.annotate(f'{lo:.2f}', (1, lo), xytext=(9, -11), textcoords='offset points', fontsize=9, color=TXT1)
    ax.set_xticks(ranks)
    ax.set_xlim(0.5, NR + 0.5)
    ax.set_ylim(60, 100.5)
    ax.set_xlabel('Rank', color=TXT2, fontsize=10)
    ax.set_ylabel('Matching rate (%)', color=TXT2, fontsize=10)
    ax.set_title(title, color=TXT1, fontsize=12, loc='left', pad=8)
    ax.grid(True, color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    for s in ('top', 'right'):
        ax.spines[s].set_visible(False)
    for s in ('left', 'bottom'):
        ax.spines[s].set_color(AXIS)
    ax.tick_params(colors=TXT2, labelsize=9)
    leg = ax.legend(loc='lower right', frameon=False, fontsize=8.5)
    for txt in leg.get_texts():
        txt.set_color(TXT1)
fig.suptitle(f'PRISM v2 ({TAG}) - CMC curves on SYSU-MM01, rank 1-20\n'
             f'IR query -> RGB gallery, mean of {TRIALS} random single-shot gallery trials',
             color=TXT1, fontsize=12, y=1.0)
plt.tight_layout(rect=(0, 0, 1, 0.95))
out = os.path.join(CFG['work_dir'], f'prism_v2_cmc_{TAG}')
fig.savefig(out + '.png', dpi=160, bbox_inches='tight', facecolor=SURF)
fig.savefig(out + '.jpg', dpi=160, bbox_inches='tight', facecolor=SURF, pil_kwargs={'quality': 92})
print('saved', out + '.png', os.path.getsize(out + '.png'), '|', out + '.jpg', os.path.getsize(out + '.jpg'))
