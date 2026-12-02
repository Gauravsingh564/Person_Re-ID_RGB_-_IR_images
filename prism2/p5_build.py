# ===== P5: Build encoder + prompt learner + teacher + optimisers (layer-wise LR decay, AdamW, 2 GPUs) =====
set_seed(CFG['seed'])
_vision, _vproj, _text, _tproj, CLIP_SCALE = load_clip(CFG['clip_name'])
encoder = PRISMv2(NUM_CLASSES, CFG, _vision, _vproj).to(DEVICE)
model = nn.DataParallel(encoder) if torch.cuda.device_count() > 1 else encoder
teacher = PIDTeacher(CFG['tok_dim'], CFG['teacher_blocks'], CFG['teacher_heads']).to(DEVICE)
prompt = None
if CFG['use_text']:
    prompt = IDPrompt(_text, _tproj, CLIPTokenizer.from_pretrained(CFG['clip_name']), NUM_CLASSES, CFG['n_ctx']).to(DEVICE)
del _vision, _vproj, _text, _tproj

NEW = ('prse', 'parts')
HEAD = ('bnneck', 'classifier', 's_bn', 's_cls')
n_top = len(encoder.blocks) + 1
_buckets = {}
for n, p in encoder.named_parameters():
    if not p.requires_grad:
        continue
    no_wd = p.ndim <= 1 or n.startswith(('cls_token', 'pos_embed'))
    if n.startswith(HEAD):
        lr = CFG['lr_head']
    elif n.startswith(NEW):
        lr = CFG['lr_new']
    else:                                                    # pretrained CLIP weights: layer-wise LR decay
        lr = CFG['lr_backbone'] * CFG['llrd'] ** (n_top - encoder.layer_id(n))
    key = (lr, 0.0 if no_wd else CFG['weight_decay'])
    _buckets.setdefault(key, []).append(p)
_groups = [{'params': ps, 'lr': lr, 'base_lr': lr, 'weight_decay': wd} for (lr, wd), ps in sorted(_buckets.items())]
opt = torch.optim.AdamW(_groups)
opt_t = torch.optim.AdamW(teacher.parameters(), lr=CFG['lr_teacher'], weight_decay=1e-4)
try:
    scaler = torch.amp.GradScaler('cuda', enabled=CFG['amp'])
except (AttributeError, TypeError):
    scaler = torch.cuda.amp.GradScaler(enabled=CFG['amp'])

def lr_factor(epoch, it, iters):
    """Linear warm-up (0.1 -> 1), then cosine decay to 0.01 at CFG['epochs']."""
    e = epoch + it / iters
    if e < CFG['warmup_epochs']:
        return 0.1 + 0.9 * e / CFG['warmup_epochs']
    prog = (e - CFG['warmup_epochs']) / max(1e-8, CFG['epochs'] - CFG['warmup_epochs'])
    return 0.01 + 0.99 * 0.5 * (1 + math.cos(math.pi * min(1.0, prog)))

def count(m):
    return sum(p.numel() for p in m.parameters()) / 1e6

_lrs = sorted({g['lr'] for g in _groups})
print(f'Encoder params: {count(encoder):.2f}M | PRSE: {count(encoder.prse):.3f}M | stripe heads: '
      f'{count(encoder.s_bn) + count(encoder.s_cls):.3f}M | teacher (train only): {count(teacher):.3f}M')
print(f'{len(_groups)} param groups, LR range {_lrs[0]:.2e} .. {_lrs[-1]:.2e}; CLIP logit scale {CLIP_SCALE:.1f}')
if prompt is not None:
    print(f'Identity prompts: {tuple(prompt.ctx.shape)} learnable, X positions {prompt.pos}')
