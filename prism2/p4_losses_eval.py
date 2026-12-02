# ===== P4: Losses, SYSU-MM01 evaluation, k-reciprocal re-ranking =====
ce_loss = nn.CrossEntropyLoss(label_smoothing=CFG['label_smooth'])

def batch_hard_triplet(feat, labels, margin):
    d = torch.cdist(feat.float(), feat.float())
    same = (labels.view(-1, 1) == labels.view(1, -1)).float()
    ap = (d * same).max(1)[0]
    an = (d + same * 1e6).min(1)[0]
    return F.relu(ap - an + margin).mean()

def sym_kl(logit_a, logit_b):
    """BSC consistency: original view vs bridged view must predict the same identity distribution."""
    pa, pb = F.log_softmax(logit_a.float(), 1), F.log_softmax(logit_b.float(), 1)
    return 0.5 * (F.kl_div(pa, pb, log_target=True, reduction='batchmean') +
                  F.kl_div(pb, pa, log_target=True, reduction='batchmean'))

def proto_heterogeneity(model):
    """Mean off-diagonal cosine between part prototypes (PDM-style) for all prototype sets."""
    m = model.module if hasattr(model, 'module') else model
    loss = 0.
    for P in [p.protos for p in m.prse] + [m.parts.protos]:
        Pn = F.normalize(P[:-1], dim=1); G = Pn @ Pn.t(); k = G.shape[0]
        loss = loss + (G.sum() - G.diagonal().sum()) / (k * (k - 1))
    return loss

def pair_loss(logits, yv, yi):
    """Teacher supervision: BCE over all RGB x IR pairs, positives re-weighted to balance classes."""
    target = (yv.view(-1, 1) == yi.view(1, -1)).float()
    pos_w = (target.numel() - target.sum()) / target.sum().clamp(min=1)
    return F.binary_cross_entropy_with_logits(logits.float(), target, pos_weight=pos_w)

def pid_loss(teacher_logits, f_v, f_i, tau_s, tau_t):
    """Listwise relational distillation: KL(teacher ranking || student cosine ranking), both directions.
    The teacher is detached, so only the student embedding learns from this loss."""
    s = F.normalize(f_v.float(), dim=1) @ F.normalize(f_i.float(), dim=1).t() / tau_s
    t = teacher_logits.detach().float() / tau_t
    l_v2i = F.kl_div(F.log_softmax(s, 1), F.log_softmax(t, 1), log_target=True, reduction='batchmean')
    l_i2v = F.kl_div(F.log_softmax(s.t(), 1), F.log_softmax(t.t(), 1), log_target=True, reduction='batchmean')
    return 0.5 * (l_v2i + l_i2v)

def hc_triplet(f_v, f_i, yv, yi, margin):
    """Hetero-centre triplet (Liu et al., TMM'20): per identity, the RGB centre and the IR centre must be closer
    to each other than to ANY other identity's centre (either modality). Applied to the L2-normalised BNNeck
    embedding, i.e. exactly the space used for retrieval at test time."""
    ids = torch.unique(yv)
    cv = torch.stack([f_v[yv == l].mean(0) for l in ids])
    ci = torch.stack([f_i[yi == l].mean(0) for l in ids])
    C, lab = torch.cat([cv, ci]), torch.cat([ids, ids])
    d = torch.cdist(C, C)
    same = (lab.view(-1, 1) == lab.view(1, -1)).float()
    ap = (d * same).max(1)[0]
    an = (d + same * 1e6).min(1)[0]
    return F.relu(ap - an + margin).mean()

def teacher_rank_acc(t_logits, yv, yi):
    """Fraction of RGB rows whose top-scored IR column is the same identity (chance = K/B = 1/P)."""
    return (yi[t_logits.argmax(1)] == yv).float().mean()

@torch.no_grad()
def extract(model, imgs, modality, bs=256, flip=False):
    model.eval(); feats = []
    mval = 0 if modality == 'rgb' else 1
    for s in range(0, len(imgs), bs):
        x = normalize(torch.from_numpy(imgs[s:s + bs]).to(DEVICE).permute(0, 3, 1, 2).float() / 255.)
        mod = torch.full((x.shape[0],), mval, device=DEVICE, dtype=torch.long)
        with torch.autocast('cuda', enabled=CFG['amp']):
            f = model(x, mod).float()
            if flip:
                f = f + model(torch.flip(x, dims=[3]), mod).float()
        feats.append(F.normalize(f, dim=1).cpu())
    return torch.cat(feats).numpy()

def eval_sysu(distmat, q_pids, g_pids, q_camids, g_camids, max_rank=20):
    """Standard SYSU-MM01 protocol (as in AGW/CAJ): cam3 queries ignore cam2 gallery images."""
    num_q, num_g = distmat.shape
    max_rank = min(max_rank, num_g)
    indices = np.argsort(distmat, axis=1)
    pred_label = g_pids[indices]
    matches = (pred_label == q_pids[:, None]).astype(np.int32)
    all_cmc, all_AP, all_INP, num_valid = [], [], [], 0
    for q in range(num_q):
        keep = ~((q_camids[q] == 3) & (g_camids[indices[q]] == 2))
        new_cmc = pred_label[q][keep]
        _, first = np.unique(new_cmc, return_index=True)
        new_cmc = (new_cmc[np.sort(first)] == q_pids[q]).astype(np.int32).cumsum()[:max_rank]
        all_cmc.append(np.pad(new_cmc, (0, max_rank - len(new_cmc)), 'edge'))
        orig = matches[q][keep]
        if not np.any(orig):
            continue
        num_valid += 1
        cmc = orig.cumsum()
        pos_max = np.max(np.where(orig == 1)[0])
        all_INP.append(cmc[pos_max] / (pos_max + 1.0))
        all_AP.append((cmc / (np.arange(len(orig)) + 1.0) * orig).sum() / orig.sum())
    return np.asarray(all_cmc, dtype=np.float32).sum(0) / num_valid, np.mean(all_AP), np.mean(all_INP)

def sample_gallery(trial, mode):
    rng = np.random.RandomState(trial)
    cams = [1, 2, 4, 5] if mode == 'all' else [1, 2]
    idx = []
    for pid in np.unique(te_rgb_pids):
        for c in cams:
            cand = np.where((te_rgb_pids == pid) & (te_rgb_cams == c))[0]
            if len(cand):
                idx.append(rng.choice(cand))
    return np.array(idx)

def supcon(a, b, ya, yb, scale):
    """Supervised contrastive loss from anchors a to candidates b (CLIP-ReID stage 1, i2t and t2i)."""
    logits = scale * F.normalize(a.float(), dim=1) @ F.normalize(b.float(), dim=1).t()
    mask = (ya.view(-1, 1) == yb.view(1, -1)).float()
    log_prob = logits - torch.logsumexp(logits, 1, keepdim=True)
    return -((mask * log_prob).sum(1) / mask.sum(1).clamp(min=1)).mean()

def re_ranking(q_g, q_q, g_g, k1=20, k2=6, lambda_value=0.3):
    """k-reciprocal re-ranking (Zhong et al., CVPR'17), reference implementation. Inputs: Euclidean distances."""
    original_dist = np.concatenate([np.concatenate([q_q, q_g], 1), np.concatenate([q_g.T, g_g], 1)], 0)
    original_dist = np.power(original_dist, 2).astype(np.float32)
    original_dist = np.transpose(1. * original_dist / np.max(original_dist, axis=0))
    V = np.zeros_like(original_dist).astype(np.float32)
    initial_rank = np.argsort(original_dist).astype(np.int32)
    query_num, all_num = q_g.shape[0], q_g.shape[0] + q_g.shape[1]
    for i in range(all_num):
        fwd = initial_rank[i, :k1 + 1]
        bwd = initial_rank[fwd, :k1 + 1]
        k_rec = fwd[np.where(bwd == i)[0]]
        k_exp = k_rec
        for cand in k_rec:
            c_fwd = initial_rank[cand, :int(np.around(k1 / 2.)) + 1]
            c_bwd = initial_rank[c_fwd, :int(np.around(k1 / 2.)) + 1]
            c_rec = c_fwd[np.where(c_bwd == cand)[0]]
            if len(np.intersect1d(c_rec, k_rec)) > 2. / 3 * len(c_rec):
                k_exp = np.append(k_exp, c_rec)
        k_exp = np.unique(k_exp)
        weight = np.exp(-original_dist[i, k_exp])
        V[i, k_exp] = weight / np.sum(weight)
    original_dist = original_dist[:query_num]
    if k2 != 1:
        V_qe = np.zeros_like(V, dtype=np.float32)
        for i in range(all_num):
            V_qe[i] = np.mean(V[initial_rank[i, :k2]], axis=0)
        V = V_qe
    inv_index = [np.where(V[:, i] != 0)[0] for i in range(all_num)]
    jaccard = np.zeros_like(original_dist, dtype=np.float32)
    for i in range(query_num):
        tmp = np.zeros(all_num, dtype=np.float32)
        nz = np.where(V[i] != 0)[0]
        for j in nz:
            tmp[inv_index[j]] += np.minimum(V[i, j], V[inv_index[j], j])
        jaccard[i] = 1 - tmp / (2. - tmp)
    final = jaccard * (1 - lambda_value) + original_dist * lambda_value
    return final[:query_num, query_num:]

def _euclid(a, b):
    return np.sqrt(np.clip(2 - 2 * (a @ b.T), 0, None)).astype(np.float32)   # unit vectors

def evaluate(model, trials=10, flip=False, rerank=False, tag=''):
    qf = extract(model, te_ir_imgs, 'ir', flip=flip)
    gf_all = extract(model, te_rgb_imgs, 'rgb', flip=flip)
    q_q = _euclid(qf, qf) if rerank else None
    res = {}
    for mode in ['all', 'indoor']:
        cmcs, maps, minps = [], [], []
        for t in range(trials):
            gi = sample_gallery(t, mode)
            gf = gf_all[gi]
            if rerank:
                dist = re_ranking(_euclid(qf, gf), q_q, _euclid(gf, gf),
                                  CFG['rerank_k1'], CFG['rerank_k2'], CFG['rerank_lambda'])
            else:
                dist = -qf @ gf.T
            cmc, mAP, mINP = eval_sysu(dist, te_ir_pids, te_rgb_pids[gi], te_ir_cams, te_rgb_cams[gi])
            cmcs.append(cmc); maps.append(mAP); minps.append(mINP)
        cmc = np.mean(cmcs, 0)
        res[mode] = dict(R1=cmc[0] * 100, R5=cmc[4] * 100, R10=cmc[9] * 100, R20=cmc[19] * 100,
                         mAP=np.mean(maps) * 100, mINP=np.mean(minps) * 100)
        r = res[mode]
        print(f"{tag}[{mode:6s} | {trials} trial(s)] R1 {r['R1']:.2f} | R10 {r['R10']:.2f} | R20 {r['R20']:.2f} | "
              f"mAP {r['mAP']:.2f} | mINP {r['mINP']:.2f}", flush=True)
    return res
print('losses, evaluation and re-ranking defined')
