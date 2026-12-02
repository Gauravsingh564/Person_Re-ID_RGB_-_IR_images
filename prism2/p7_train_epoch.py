# ===== P7: One training epoch (stage 2) + smoke test =====
def interleave_perm(n_groups, group_size, device):
    """Batch = [RGB | IR | RGB->IR-lit | IR->RGB-lit]; interleave so every DataParallel chunk holds every view
    (otherwise GPU0 sees only RGB and BatchNorm statistics become modality-specific)."""
    return torch.arange(n_groups * group_size, device=device).view(n_groups, group_size).t().reshape(-1)

def train_one_epoch(epoch, iters, log_every=50):
    model.train(); teacher.train()
    loader = make_train_loader(iters)
    use_pid = epoch >= CFG['pid_start_epoch'] and CFG['w_pid'] > 0
    n_views = 2 if CFG['bsc_extra_view'] else 1
    meter, t0 = {}, time.time()
    for it, (xr, xi, yr, yi) in enumerate(loader):
        f = lr_factor(epoch, it, iters)
        for g in opt.param_groups: g['lr'] = g['base_lr'] * f
        for g in opt_t.param_groups: g['lr'] = CFG['lr_teacher'] * f
        xr, xi = xr.to(DEVICE, non_blocking=True), xi.to(DEVICE, non_blocking=True)
        yr, yi = yr.to(DEVICE), yi.to(DEVICE)
        Bv, Bi = xr.shape[0], xi.shape[0]
        n0 = Bv + Bi
        views = [xr, xi]
        if CFG['bsc_extra_view']:
            with torch.no_grad():
                views += list(bsc(xr, xi, epoch))
        x = random_erase(normalize(torch.cat(views)))
        mod = torch.cat([torch.zeros(Bv), torch.ones(Bi)] * n_views).long().to(DEVICE)
        y = torch.cat([yr, yi] * n_views)
        perm = interleave_perm(2 * n_views, Bv, DEVICE)
        inv = torch.argsort(perm)

        with torch.autocast('cuda', enabled=CFG['amp']):
            out = model(x[perm], mod[perm])
            out = {k: v[inv] for k, v in out.items()}
            L = {'id': ce_loss(out['logits'].float(), y),
                 'tri': batch_hard_triplet(out['feat'], y, CFG['tri_margin'])}
            if 'part_logits' in out:
                pl = out['part_logits'].float()
                L['part'] = sum(ce_loss(pl[:, k], y) for k in range(pl.shape[1])) / pl.shape[1]
            if TEXT_FEATS is not None:                     # stage 2: image -> fixed identity text anchors
                L['i2t'] = ce_loss(CLIP_SCALE * F.normalize(out['proj'].float(), dim=1) @ TEXT_FEATS.t(), y)
            d = F.normalize(out['desc'].float(), dim=1)    # the retrieval descriptor
            L['hc'] = hc_triplet(d[:Bv], d[Bv:n0], yr, yi, CFG['hc_margin'])
            if CFG['bsc_extra_view']:
                L['bsc'] = sym_kl(out['logits'][:n0], out['logits'][n0:])
            L['div'] = out['overlap'].float().mean() + proto_heterogeneity(model)
            tok = out['tokens'][:n0]
            t_logits = teacher(tok[:Bv], tok[Bv:])
            L['pair'] = pair_loss(t_logits, yr, yi)
            t_acc = teacher_rank_acc(t_logits.detach(), yr, yi).item()
            if use_pid and t_acc >= CFG['pid_min_acc']:
                L['pid'] = pid_loss(t_logits, out['bn'][:Bv], out['bn'][Bv:n0], CFG['tau_s'], CFG['tau_t'])
            total = sum(CFG['w_' + k] * v for k, v in L.items())

        opt.zero_grad(set_to_none=True); opt_t.zero_grad(set_to_none=True)
        scaler.scale(total).backward()
        scaler.step(opt); scaler.step(opt_t); scaler.update()

        for k, v in L.items():
            meter[k] = meter.get(k, 0.) + v.item()
        meter['total'] = meter.get('total', 0.) + total.item()
        meter['tacc'] = meter.get('tacc', 0.) + t_acc
        if (it + 1) % log_every == 0 or it + 1 == iters:
            msg = ' '.join(f'{k}={v / (it + 1):.3f}' for k, v in meter.items())
            print(f'ep {epoch:03d} it {it + 1:4d}/{iters} lr {f:.3f}x | {msg} | {time.time() - t0:.0f}s', flush=True)
    return {k: v / iters for k, v in meter.items()}

# --- smoke test: every loss term runs, time per iteration, then restore the initial weights ---
_init_enc, _init_t = copy.deepcopy(encoder.state_dict()), copy.deepcopy(teacher.state_dict())
train_one_epoch(epoch=CFG['pid_start_epoch'], iters=4, log_every=1)
_t0 = time.time()
train_one_epoch(epoch=CFG['pid_start_epoch'], iters=20, log_every=10)
s_it = (time.time() - _t0) / 20
_t0 = time.time()
_ = evaluate(model, trials=1, tag='smoke ')
t_eval = time.time() - _t0
encoder.load_state_dict(_init_enc); teacher.load_state_dict(_init_t)
opt.state.clear(); opt_t.state.clear()
import gc
del _init_enc, _init_t; gc.collect()
_per_epoch = s_it * CFG['iters_per_epoch'] + t_eval / CFG['eval_every']
_need = CFG['epochs'] * _per_epoch / 3600
_left = CFG['session_hours'] - (time.time() - T_START) / 3600
print(f'{s_it:.2f}s/it | eval {t_eval:.0f}s | ~{_per_epoch / 60:.1f} min/epoch -> {CFG["epochs"]} epochs need ~{_need:.1f} h '
      f'(session has ~{_left:.1f} h left) | GPU0 peak {torch.cuda.max_memory_allocated(0) / 1e9:.1f} GB')
if _need > _left - 0.5:
    print('!! Not enough session time for the whole run: it will stop at the session limit; re-run P1-P8 in a new '
          'session to resume from the checkpoint (same fixed schedule).')
print('Smoke test passed - weights and optimiser state restored.')
