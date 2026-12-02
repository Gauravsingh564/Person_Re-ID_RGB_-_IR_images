# ===== Inference metrics for the FINAL PRISM v2 encoder (epoch 50): params, FLOPs, latency, throughput, memory,
#       model / descriptor size, and the cost of flip and k-reciprocal re-ranking. One T4 GPU.
# Run on Kaggle:  !cd /kaggle/working/prism2 && python inference_metrics.py
import os, re, json, math, time
D = '/kaggle/working/prism2/'
for _n in ['p1_setup.py', 'p2_data.py', 'p3a_modules.py', 'p3b_model.py', 'p4_losses_eval.py']:
    exec(compile(open(D + _n).read(), _n, 'exec'), globals())
from torch.utils.flop_counter import FlopCounterMode

TAG = os.environ.get('MET_TAG', 'epoch50')
ck_path = os.path.join(CFG['work_dir'], f'{RUN}_final_encoder.pth')
_v, _vp, _t, _tp, _s = load_clip(CFG['clip_name'])
enc = PRISMv2(NUM_CLASSES, CFG, _v, _vp).to(DEVICE)
print('load_state_dict:', enc.load_state_dict(torch.load(ck_path, map_location=DEVICE)))
enc.eval()
del _t, _tp
H, Wd = CFG['img_h'], CFG['img_w']
M = {'gpu': torch.cuda.get_device_name(0), 'torch': torch.__version__, 'input': f'3x{H}x{Wd}'}

# ---------- parameters ----------
cnt = lambda m: sum(p.numel() for p in m.parameters())
p_total = cnt(enc)
p_train_only = cnt(enc.parts) + cnt(enc.classifier) + cnt(enc.s_cls) + cnt(enc.v_proj)
p_inf = p_total - p_train_only
p_patch = cnt(enc.patch_v)                      # one of the two modality stems is active per image
teacher = PIDTeacher(CFG['tok_dim'], CFG['teacher_blocks'], CFG['teacher_heads'])
M.update(params_inference_M=p_inf / 1e6, params_active_per_image_M=(p_inf - p_patch) / 1e6,
         params_prse_M=cnt(enc.prse) / 1e6, params_stripe_bnneck_M=(cnt(enc.s_bn) + cnt(enc.bnneck)) / 1e6,
         params_encoder_total_M=p_total / 1e6, params_train_only_heads_M=p_train_only / 1e6,
         params_teacher_train_only_M=cnt(teacher) / 1e6,
         weights_fp32_MB=p_inf * 4 / 2 ** 20, weights_fp16_MB=p_inf * 2 / 2 ** 20,
         checkpoint_file_MB=os.path.getsize(ck_path) / 2 ** 20)
del teacher

# ---------- FLOPs (PyTorch FlopCounterMode: matmul / conv / attention; FLOPs = 2 x MACs) ----------
x1 = torch.randn(1, 3, H, Wd, device=DEVICE)
m1 = torch.zeros(1, dtype=torch.long, device=DEVICE)
with torch.no_grad(), FlopCounterMode(display=False) as fc:
    enc(x1, m1)
tot = fc.get_total_flops()
counts = {k: sum(v.values()) for k, v in fc.get_flop_counts().items()}
def group(pat):
    return sum(v for k, v in counts.items() if re.search(pat, k))
fl_blocks, fl_prse = group(r'\.blocks\.\d+$'), group(r'\.prse\.\d+$')
fl_patch = group(r'\.patch_[vi]$')
# PRSE FFTs are not counted by FlopCounterMode: analytic real-FFT cost ~2.5*N*log2(N) per channel map
Np, Cp, nb = enc.gh * enc.gw, CFG['prse_dim'], CFG['prse_bands']
fft_flops = len(enc.prse) * (2 + nb) * Cp * 2.5 * Np * math.log2(Np)
M.update(GFLOPs=tot / 1e9, GMACs=tot / 2e9, GFLOPs_transformer_blocks=fl_blocks / 1e9,
         GFLOPs_patch_embed=fl_patch / 1e9, GFLOPs_PRSE=fl_prse / 1e9, GFLOPs_PRSE_FFT_analytic=fft_flops / 1e9,
         GFLOPs_heads_other=(tot - fl_blocks - fl_prse - fl_patch) / 1e9,
         GFLOPs_with_flip=2 * tot / 1e9)
print('FLOP groups (top modules):', {k: round(v / 1e9, 3) for k, v in counts.items() if k.count('.') <= 1})

# ---------- latency / throughput / memory ----------
@torch.no_grad()
def bench(bs, amp, iters, flip=False, warm=10):
    x = torch.randn(bs, 3, H, Wd, device=DEVICE)
    m = torch.zeros(bs, dtype=torch.long, device=DEVICE)
    torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats(); torch.cuda.synchronize()
    with torch.autocast('cuda', enabled=amp):
        for _ in range(warm):
            enc(x, m)
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(iters):
            f = enc(x, m)
            if flip:
                f = f + enc(torch.flip(x, dims=[3]), m)
        torch.cuda.synchronize()
    dt = (time.perf_counter() - t0) / iters
    return dict(ms_per_batch=dt * 1e3, ms_per_image=dt * 1e3 / bs, images_per_s=bs / dt,
                peak_gpu_MB=torch.cuda.max_memory_allocated() / 2 ** 20)
B = {}
B['bs1_fp32'] = bench(1, False, 200)
B['bs1_fp16'] = bench(1, True, 200)
B['bs1_fp32_flip'] = bench(1, False, 100, flip=True)
B['bs64_fp32'] = bench(64, False, 20)
B['bs128_fp16'] = bench(128, True, 20)
B['bs128_fp16_flip'] = bench(128, True, 10, flip=True)
M['bench'] = B

# ---------- descriptor and retrieval cost on the real SYSU-MM01 test set ----------
with torch.no_grad():
    desc_dim = int(enc(x1, m1).shape[1])
M.update(descriptor_dim=desc_dim, descriptor_KB_fp32=desc_dim * 4 / 1024, descriptor_KB_fp16=desc_dim * 2 / 1024)
n_test = len(te_ir_imgs) + len(te_rgb_imgs)
for flip in (False, True):
    torch.cuda.synchronize(); t0 = time.perf_counter()
    qf, gf_all = extract(enc, te_ir_imgs, 'ir', flip=flip), extract(enc, te_rgb_imgs, 'rgb', flip=flip)
    torch.cuda.synchronize(); dt = time.perf_counter() - t0
    M[f'extract_test_set_{"flip" if flip else "plain"}_s'] = dt
    M[f'extract_images_per_s_{"flip" if flip else "plain"}'] = n_test / dt
M['test_images'] = n_test
for mode in ('all', 'indoor'):
    gi = sample_gallery(0, mode); gf = gf_all[gi]
    t0 = time.perf_counter(); dist = -qf @ gf.T; np.argsort(dist, axis=1); dt_plain = time.perf_counter() - t0
    t0 = time.perf_counter()
    rr = re_ranking(_euclid(qf, gf), _euclid(qf, qf), _euclid(gf, gf), CFG['rerank_k1'], CFG['rerank_k2'], CFG['rerank_lambda'])
    dt_rr = time.perf_counter() - t0
    M[f'{mode}_gallery_size'] = int(len(gi)); M['queries'] = int(len(qf))
    M[f'{mode}_match_plain_ms_total'] = dt_plain * 1e3
    M[f'{mode}_rerank_s_total_cpu'] = dt_rr
    M[f'{mode}_rerank_ms_per_query_cpu'] = dt_rr * 1e3 / len(qf)

json.dump(M, open(os.path.join(CFG['work_dir'], f'prism_v2_inference_metrics_{TAG}.json'), 'w'), indent=1)
print('\n===== PRISM v2 inference metrics (%s, %s, input %s) =====' % (TAG, M['gpu'], M['input']))
for k, v in M.items():
    if k == 'bench':
        for name, r in v.items():
            print(f'  {name:16s} {r["ms_per_image"]:8.3f} ms/img | {r["ms_per_batch"]:8.2f} ms/batch | '
                  f'{r["images_per_s"]:8.1f} img/s | peak {r["peak_gpu_MB"]:7.0f} MB')
    elif isinstance(v, float):
        print(f'  {k:32s} {v:.4f}')
    else:
        print(f'  {k:32s} {v}')
