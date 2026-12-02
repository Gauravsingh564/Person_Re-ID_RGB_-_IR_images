# ===== P9: Final evaluation of the LAST epoch (10 trials) + efficiency report =====
# Row 1 is the headline (no flip, no re-ranking). Rows 2-3 are post-processing and must be reported as such.
rows = {}
print(f'{RUN} final model, 10 trials')
rows['plain'] = evaluate(model, trials=CFG['eval_trials_final'], tag='plain        ')
rows['flip'] = evaluate(model, trials=CFG['eval_trials_final'], flip=True, tag='+flip        ')
_t0 = time.time()
rows['flip_rerank'] = evaluate(model, trials=CFG['eval_trials_final'], flip=True, rerank=True, tag='+flip+rerank ')
print(f're-ranking took {time.time() - _t0:.0f}s')
json.dump({k: {m: {kk: float(vv) for kk, vv in r.items()} for m, r in v.items()} for k, v in rows.items()},
          open(os.path.join(CFG['work_dir'], f'{RUN}_final_results.json'), 'w'), indent=2)

enc = encoder.eval()
x1 = torch.randn(1, 3, CFG['img_h'], CFG['img_w'], device=DEVICE)
m1 = torch.zeros(1, dtype=torch.long, device=DEVICE)
with torch.no_grad():
    for _ in range(10): d1 = enc(x1, m1)
    torch.cuda.synchronize(); t0 = time.time()
    for _ in range(100): enc(x1, m1)
    torch.cuda.synchronize()
print(f'Inference latency: {(time.time() - t0) * 10:.2f} ms/image (batch 1, fp32, one GPU)')
infer_params = count(enc) - count(enc.parts) - count(enc.classifier) - count(enc.s_cls) - count(enc.v_proj)
print(f'Inference params: {infer_params:.2f}M (teacher, text anchors, part tokens, classifiers, projection unused at test)')
print(f'Retrieval descriptor: {d1.shape[1]}-d, cosine distance')
