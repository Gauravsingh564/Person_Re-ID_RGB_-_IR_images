# ===== P8: Full training (fixed 30-epoch schedule) with monitoring evals + resumable checkpoint =====
# The periodic eval is MONITORING only; the headline result is the FINAL epoch (P9). Picking the best epoch on
# the test set would be test-set tuning.
import gc, psutil, ctypes
ckpt_path = os.path.join(CFG['work_dir'], f'{RUN}_last.pth')
history, start_epoch = [], 0
if not os.path.exists(ckpt_path):
    import shutil
    _cands = sorted(glob.glob('/kaggle/input/**/' + os.path.basename(ckpt_path), recursive=True))
    if _cands:
        shutil.copy(_cands[0], ckpt_path); print('Copied checkpoint from', _cands[0])
if os.path.exists(ckpt_path):
    ck = torch.load(ckpt_path, map_location=DEVICE)
    encoder.load_state_dict(ck['encoder']); teacher.load_state_dict(ck['teacher'])
    opt.load_state_dict(ck['opt']); opt_t.load_state_dict(ck['opt_t'])
    history, start_epoch = ck['history'], ck['epoch'] + 1
    CFG['epochs'] = int(os.environ.get('PRISM_EPOCHS', ck.get('epochs', CFG['epochs'])))   # extension: total epochs
    if CFG['epochs'] != ck.get('epochs', CFG['epochs']):
        print(f"Extending schedule: {ck.get('epochs')} -> {CFG['epochs']} epochs (cosine LR now spans {CFG['epochs']} epochs)")
    del ck; gc.collect()
    print('Resumed after epoch', start_epoch - 1, '| epochs', CFG['epochs'])

RAM_STOP_GB = 29.0
finished = True
for epoch in range(start_epoch, CFG['epochs']):
    rec = dict(epoch=epoch, **train_one_epoch(epoch, CFG['iters_per_epoch']))
    if (epoch + 1) % CFG['eval_every'] == 0 or epoch + 1 == CFG['epochs']:
        res = evaluate(model, trials=CFG['eval_trials_during'], tag=f'[monitor ep {epoch}] ')
        rec.update({f'{m}_{k}': float(v) for m, r in res.items() for k, v in r.items()})
    history.append(rec)
    torch.save(dict(encoder=encoder.state_dict(), teacher=teacher.state_dict(), opt=opt.state_dict(),
                    opt_t=opt_t.state_dict(), epoch=epoch, epochs=CFG['epochs'], history=history), ckpt_path + '.tmp')
    os.replace(ckpt_path + '.tmp', ckpt_path)
    gc.collect()
    try: ctypes.CDLL('libc.so.6').malloc_trim(0)
    except Exception: pass
    vm = psutil.virtual_memory()
    print(f'  [epoch {epoch:03d} saved | host RAM {vm.used / 1e9:.1f} / {vm.total / 1e9:.1f} GB | '
          f'{(time.time() - T_START) / 3600:.2f} h into session]', flush=True)
    if vm.used / 1e9 > RAM_STOP_GB and epoch + 1 < CFG['epochs']:
        finished = False
        print(f'!! host RAM above {RAM_STOP_GB} GB - stopped after epoch {epoch}. Restart the kernel and re-run P1-P8.')
        break
assert finished, 'Stopped early for host RAM - restart kernel and re-run to resume.'
json.dump(history, open(os.path.join(CFG['work_dir'], f'{RUN}_history.json'), 'w'), indent=1)
torch.save(encoder.state_dict(), os.path.join(CFG['work_dir'], f'{RUN}_final_encoder.pth'))
print('Training finished.')
