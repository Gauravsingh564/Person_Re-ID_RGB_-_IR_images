# ===== P1: Setup & configuration - PRISM v2 (text-anchored, multi-granularity CLIP ViT) for SYSU-MM01 =====
# What is new compared with PRISM-ViT (59.25 R1, over-fitted after epoch ~14):
#  1. Text anchors (CLIP-ReID style, 2 stages): stage 1 learns one prompt "A photo of a X X X X person." per
#     training identity with the CLIP text encoder; stage 2 pulls BOTH RGB and IR image features to the same,
#     modality-free text anchor (i2t loss).
#  2. Multi-granularity descriptor: global CLS + 4 horizontal body stripes, each with its own BNNeck + ID head;
#     test descriptor = [global, stripes / 4] (TransReID convention), 3840-d.
#  3. Regularisation against the over-fitting seen before: layer-wise LR decay, stochastic depth 0.1,
#     weight decay 0.05, lower backbone LR (5e-6), and a FIXED 30-epoch schedule decided in advance.
#  4. Evaluation: headline = plain 10 trials; flip and k-reciprocal re-ranking reported as separate rows.
# PRISM's own parts are kept: BSC (spectral curriculum views), PRSE x2 (after blocks 4 and 8), gated PID teacher.
import ctypes, os
os.environ['MALLOC_ARENA_MAX'] = '2'
try:
    ctypes.CDLL('libc.so.6').mallopt(-8, 2)   # M_ARENA_MAX = 2 (host-RAM growth fix)
except Exception as _e:
    print('mallopt failed:', _e)
import sys, glob, time, math, random, json, copy, warnings
T_START = time.time()
import numpy as np
import torch, torch.nn as nn, torch.nn.functional as F
import torchvision
from PIL import Image
warnings.filterwarnings('ignore')

print('torch', torch.__version__, '| torchvision', torchvision.__version__)
print('CUDA:', torch.cuda.is_available(), '| GPUs:', torch.cuda.device_count())
for i in range(torch.cuda.device_count()):
    print(f'  GPU{i}:', torch.cuda.get_device_name(i))

RUN = 'prism_v2'
CFG = dict(
    seed=0,
    img_h=288, img_w=144,
    P=8, K=4,                                   # per batch: 8 identities x (4 RGB + 4 IR)
    clip_name='openai/clip-vit-base-patch16',
    prse_after=(3, 7),                          # PRSE after transformer blocks 4 and 8 (0-based 3, 7); () = off
    n_stripes=4,                                # horizontal body stripes (0 = global feature only)
    drop_path=0.1,                              # stochastic depth, linearly 0 -> 0.1 over the 12 blocks
    # schedule: FIXED in advance (no epoch picked on the test set)
    epochs=30, iters_per_epoch=400, warmup_epochs=3,
    lr_backbone=5e-6, llrd=0.8,                 # top block 5e-6, each lower block x0.8
    lr_new=1e-4, lr_head=3.5e-4, lr_teacher=3e-4,
    weight_decay=0.05,                          # not applied to norms, biases, cls/pos embeddings
    # text anchors (stage 1 = prompt learning on frozen CLIP; stage 2 = i2t loss)
    use_text=True, n_ctx=4, stage1_epochs=40, stage1_bs=64, stage1_lr=3.5e-4,
    # BSC: bidirectional spectral curriculum
    bsc_extra_view=True, bsc_warm_epochs=15, bsc_r_min=0.02, bsc_r_max=0.08,
    # PRSE
    prse_dim=64, prse_bands=4, n_parts=6,
    # PID teacher (gated by teacher accuracy)
    tok_dim=256, teacher_blocks=2, teacher_heads=4,
    pid_start_epoch=3, tau_s=0.1, tau_t=2.0, pid_min_acc=0.5,
    # loss weights
    w_id=1.0, w_part=1.0, w_tri=1.0, w_hc=1.0, w_i2t=1.0,
    w_bsc=0.5, w_div=0.1, w_pair=0.5, w_pid=0.5,
    tri_margin=0.3, hc_margin=0.3, label_smooth=0.1,
    # evaluation
    eval_every=5, eval_trials_during=1, eval_trials_final=10,
    rerank_k1=20, rerank_k2=6, rerank_lambda=0.3,   # standard values of Zhong et al. (CVPR'17), not tuned here
    session_hours=12.0,
    num_workers=4, amp=True,
    work_dir='/kaggle/working/prism',
)
os.makedirs(CFG['work_dir'], exist_ok=True)

def set_seed(s):
    random.seed(s); np.random.seed(s); torch.manual_seed(s); torch.cuda.manual_seed_all(s)

set_seed(CFG['seed'])
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
torch.backends.cudnn.benchmark = True
print(f"RUN={RUN} | epochs {CFG['epochs']} x {CFG['iters_per_epoch']} it | text anchors {CFG['use_text']} | "
      f"stripes {CFG['n_stripes']} | drop path {CFG['drop_path']} | PRSE after {CFG['prse_after']}")
