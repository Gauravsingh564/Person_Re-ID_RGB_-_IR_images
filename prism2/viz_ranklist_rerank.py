# ===== Rank-list visualisation WITH flip + re-ranking (same 5 queries as viz_ranklist.py): 5 random queries (IR and RGB mixed), top-10 cross-modality results =====
# Run on Kaggle:  !cd /kaggle/working/prism2 && python viz_ranklist_rerank.py
# FINAL PRISM v2 encoder, flip-averaged features + k-reciprocal re-ranking (k1=20, k2=6, lambda=0.3) as in P9.
# Re-ranking uses ALL test images of the query modality as the probe set and ALL test images of the other
# modality as the gallery (10,578 images per direction); the 5 shown rows are read from that result.
# IR query -> RGB gallery (SYSU all-search direction); RGB query -> IR gallery (reverse direction).
# Gallery = ALL test images of the other modality (multi-shot), so several correct matches can appear.
# SYSU rule kept for IR queries: a cam3 query ignores cam2 gallery images.
import os
D = '/kaggle/working/prism2/'
for _n in ['p1_setup.py', 'p2_data.py', 'p3a_modules.py', 'p3b_model.py', 'p4_losses_eval.py']:
    exec(compile(open(D + _n).read(), _n, 'exec'), globals())

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

_v, _vp, _t, _tp, _s = load_clip(CFG['clip_name'])
enc = PRISMv2(NUM_CLASSES, CFG, _v, _vp).to(DEVICE)
sd = torch.load(os.path.join(CFG['work_dir'], f'{RUN}_final_encoder.pth'), map_location=DEVICE)
print('load_state_dict:', enc.load_state_dict(sd))
enc.eval()
del _t, _tp
f_ir = extract(enc, te_ir_imgs, 'ir', flip=True)
f_rgb = extract(enc, te_rgb_imgs, 'rgb', flip=True)
print('features: IR', f_ir.shape, '| RGB', f_rgb.shape)

SEED = int(os.environ.get('VIZ_SEED', 2026))
TAG = os.environ.get('VIZ_TAG', '')
print('VIZ seed', SEED, '| tag', TAG or '-')
rng = np.random.RandomState(SEED)
queries, used = [], set()
for mod, n in [('IR', 3), ('RGB', 2)]:
    pids = te_ir_pids if mod == 'IR' else te_rgb_pids
    while sum(q[0] == mod for q in queries) < n:
        i = int(rng.randint(len(pids)))
        if pids[i] not in used:
            used.add(pids[i]); queries.append((mod, i))
order = rng.permutation(len(queries))
queries = [queries[k] for k in order]                     # mix IR and RGB rows

def show(ax, img, color, title, lw=6):
    ax.imshow(np.asarray(img))
    ax.set_xticks([]); ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_edgecolor(color); sp.set_linewidth(lw)
    ax.set_title(title, fontsize=8.5, color='black', pad=4)

import time
RR = {}
for mod, qf_all, gf_all in [('IR', f_ir, f_rgb), ('RGB', f_rgb, f_ir)]:
    t0 = time.time()
    RR[mod] = re_ranking(_euclid(qf_all, gf_all), _euclid(qf_all, qf_all), _euclid(gf_all, gf_all),
                         CFG['rerank_k1'], CFG['rerank_k2'], CFG['rerank_lambda'])
    print(f're-ranking {mod} queries -> {RR[mod].shape} in {time.time() - t0:.0f}s', flush=True)

NR = 10
fig, axes = plt.subplots(len(queries), NR + 1, figsize=((NR + 1) * 1.3, len(queries) * 3.2))
summary = []
for r, (mod, i) in enumerate(queries):
    if mod == 'IR':
        qimg, qpid, qcam, qf = te_ir_imgs[i], te_ir_pids[i], te_ir_cams[i], f_ir[i]
        G, gp, gc, gf, gmod = te_rgb_imgs, te_rgb_pids, te_rgb_cams, f_rgb, 'RGB'
    else:
        qimg, qpid, qcam, qf = te_rgb_imgs[i], te_rgb_pids[i], te_rgb_cams[i], f_rgb[i]
        G, gp, gc, gf, gmod = te_ir_imgs, te_ir_pids, te_ir_cams, f_ir, 'IR'
    dist = RR[mod][i].copy()
    keep = np.ones(len(gp), bool)
    if mod == 'IR' and qcam == 3:
        keep &= gc != 2
    dist = np.where(keep, dist, np.inf)
    top = np.argsort(dist)[:NR]
    show(axes[r, 0], qimg, 'royalblue', f'QUERY ({mod})\nID {qpid} | cam{qcam}', lw=7)
    hits = []
    for k, g in enumerate(top):
        ok = gp[g] == qpid
        hits.append(int(ok))
        show(axes[r, k + 1], G[g], 'limegreen' if ok else 'red',
             f'Rank-{k + 1} ({gmod})\nID {gp[g]} | cam{gc[g]}\nd = {dist[g]:.3f}')
    first = hits.index(1) + 1 if 1 in hits else None
    summary.append((mod, int(qpid), int(qcam), first, sum(hits), ''.join('G' if h else 'R' for h in hits)))

fig.suptitle(f'PRISM v2 ({TAG or "final epoch"}) + flip + k-reciprocal re-ranking - top-10 cross-modality retrieval for 5 random queries\n'
             'green border = same identity as the query, red border = different identity | '
             'IR query -> RGB gallery, RGB query -> IR gallery | gallery = all test images of the other modality | '
             'd = re-ranked distance (lower = closer)', fontsize=10, y=1.0)
plt.tight_layout(rect=(0, 0, 1, 0.97))
out = os.path.join(CFG['work_dir'], 'prism_v2_rank_list_flip_rerank' + (f'_{TAG}' if TAG else ''))
fig.savefig(out + '.png', dpi=110, bbox_inches='tight')
fig.savefig(out + '.jpg', dpi=110, bbox_inches='tight', pil_kwargs={'quality': 88})
print('saved', out + '.png', os.path.getsize(out + '.png'), 'bytes |', out + '.jpg', os.path.getsize(out + '.jpg'), 'bytes')
for mod, pid, cam, first, n, s in summary:
    print(f'VIZ query {mod:3s} ID {pid:4d} cam{cam} | first correct at rank {first} | {n}/10 correct | {s}')
