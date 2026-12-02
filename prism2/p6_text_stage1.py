# ===== P6: Text stage 1 - learn one prompt per identity on FROZEN pretrained CLIP features (RGB and IR) =====
# Afterwards the 395 text anchors are fixed; stage 2 (P7/P8) pulls every RGB and IR feature to its identity's anchor.
text_path = os.path.join(CFG['work_dir'], f'{RUN}_text.pth')
TEXT_FEATS = None
if CFG['use_text'] and not os.path.exists(text_path):
    _c = sorted(glob.glob('/kaggle/input/**/' + os.path.basename(text_path), recursive=True))
    if _c:
        import shutil; shutil.copy(_c[0], text_path); print('Copied text anchors from', _c[0])

@torch.no_grad()
def clip_features(imgs, mval, bs=256):
    encoder.eval(); out = []
    for s in range(0, len(imgs), bs):
        x = normalize(torch.from_numpy(np.ascontiguousarray(imgs[s:s + bs])).to(DEVICE).permute(0, 3, 1, 2).float() / 255.)
        mod = torch.full((x.shape[0],), mval, device=DEVICE, dtype=torch.long)
        with torch.autocast('cuda', enabled=CFG['amp']):
            out.append(encoder.clip_embed(x, mod).float())
    return torch.cat(out)

if CFG['use_text'] and os.path.exists(text_path):
    TEXT_FEATS = torch.load(text_path, map_location=DEVICE)['text_feats']
    print('Loaded text anchors', tuple(TEXT_FEATS.shape), 'from', text_path)
elif CFG['use_text']:
    t0 = time.time()
    fv, fi = clip_features(tr_rgb_imgs, 0), clip_features(tr_ir_imgs, 1)
    lv = torch.as_tensor(tr_rgb_labels, device=DEVICE); li = torch.as_tensor(tr_ir_labels, device=DEVICE)
    print(f'stage 1: pretrained features RGB {tuple(fv.shape)} IR {tuple(fi.shape)} in {time.time() - t0:.0f}s')
    p_opt = torch.optim.Adam([prompt.ctx], lr=CFG['stage1_lr'], weight_decay=1e-4)
    half = CFG['stage1_bs'] // 2
    iters = (len(fv) + len(fi)) // CFG['stage1_bs']
    total = CFG['stage1_epochs'] * iters
    prompt.train()
    for step in range(total):
        e = step / iters
        lr = CFG['stage1_lr'] * (min(1.0, (e + 0.1) / 5) if e < 5 else 0.5 * (1 + math.cos(math.pi * (e - 5) / (CFG['stage1_epochs'] - 5))))
        for g in p_opt.param_groups: g['lr'] = lr
        a, b = torch.randint(0, len(fv), (half,), device=DEVICE), torch.randint(0, len(fi), (half,), device=DEVICE)
        img, y = torch.cat([fv[a], fi[b]]), torch.cat([lv[a], li[b]])
        with torch.autocast('cuda', enabled=CFG['amp']):
            txt = prompt(y)
        loss = supcon(img, txt, y, y, CLIP_SCALE) + supcon(txt, img, y, y, CLIP_SCALE)
        p_opt.zero_grad(set_to_none=True); loss.backward(); p_opt.step()
        if (step + 1) % (5 * iters) == 0 or step + 1 == total:
            print(f'  stage 1 epoch {e + 1 / iters:5.1f}/{CFG["stage1_epochs"]} loss {loss.item():.3f} lr {lr:.2e} | '
                  f'{time.time() - t0:.0f}s', flush=True)
    prompt.eval()
    with torch.no_grad(), torch.autocast('cuda', enabled=CFG['amp']):
        TEXT_FEATS = torch.cat([prompt(torch.arange(s, min(s + 128, NUM_CLASSES), device=DEVICE))
                                for s in range(0, NUM_CLASSES, 128)]).float()
    with torch.no_grad():                                            # how well the anchors classify the features
        tn = F.normalize(TEXT_FEATS, dim=1)
        acc_v = ((F.normalize(fv, dim=1) @ tn.t()).argmax(1) == lv).float().mean().item()
        acc_i = ((F.normalize(fi, dim=1) @ tn.t()).argmax(1) == li).float().mean().item()
    torch.save(dict(text_feats=TEXT_FEATS.cpu(), ctx=prompt.ctx.detach().cpu()), text_path)
    print(f'stage 1 done in {time.time() - t0:.0f}s | train top-1 via text anchors: RGB {acc_v:.3f} IR {acc_i:.3f} | saved {text_path}')
    del fv, fi
if CFG['use_text']:
    TEXT_FEATS = F.normalize(TEXT_FEATS.to(DEVICE).float(), dim=1)
    del prompt; prompt = None                                       # the text encoder is not needed any more
    import gc; gc.collect(); torch.cuda.empty_cache()
