# ===== P3a: BSC spectral curriculum + PRSE + part tokens + PID teacher (unchanged PRISM modules) =====
def normalize(x):
    return (x - MEAN.to(x.device)) / STD.to(x.device)

def random_erase(x, p=0.5, sl=0.02, sh=0.4, r1=0.3):
    B, _, H, W = x.shape
    x = x.clone()
    for b in range(B):
        if random.random() > p:
            continue
        for _ in range(100):
            area, ar = random.uniform(sl, sh) * H * W, random.uniform(r1, 1 / r1)
            h, w = int(round(math.sqrt(area * ar))), int(round(math.sqrt(area / ar)))
            if h < H and w < W:
                y0, x0 = random.randint(0, H - h), random.randint(0, W - w)
                x[b, :, y0:y0 + h, x0:x0 + w] = 0.0   # 0 = dataset mean after normalisation
                break
    return x

def gauss_lowpass(H, W, r, device):
    fy = torch.fft.fftfreq(H, device=device).view(H, 1)
    fx = torch.fft.fftfreq(W, device=device).view(1, W)
    return torch.exp(-(fy ** 2 + fx ** 2) / (2 * r ** 2))          # (H,W), unshifted FFT layout

def amp_mix(src, tgt_lum, lam, r):
    """Move a fraction lam of src's LOW-frequency amplitude towards tgt's; phase (structure) is kept.
    src: (B,C,H,W) in [0,1], tgt_lum: (B,1,H,W), lam: (B,)"""
    Fs = torch.fft.fft2(src.float()); As, Ps = Fs.abs(), Fs.angle()
    At = torch.fft.fft2(tgt_lum.float()).abs()
    M = gauss_lowpass(src.shape[-2], src.shape[-1], r, src.device)
    A_new = As + lam.view(-1, 1, 1, 1) * M * (At - As)
    return torch.fft.ifft2(A_new * torch.exp(1j * Ps)).real.clamp(0, 1)

def bsc_schedule(epoch):
    """Curriculum: early epochs -> bridged view ~ original (easy); later -> full illumination of the other modality (hard)."""
    prog = min(1.0, (epoch + 1) / CFG['bsc_warm_epochs'])
    return prog, CFG['bsc_r_min'] + (CFG['bsc_r_max'] - CFG['bsc_r_min']) * prog

def bsc(x_rgb, x_ir, epoch):
    """Returns (RGB lit like IR, IR lit like RGB). Inputs/outputs in [0,1]."""
    Bv, Bi, dev = x_rgb.shape[0], x_ir.shape[0], x_rgb.device
    lam_max, r = bsc_schedule(epoch)
    lam_v, lam_i = torch.rand(Bv, device=dev) * lam_max, torch.rand(Bi, device=dev) * lam_max
    # RGB -> IR-lit, then keep one random channel to remove residual colour (as in MFEN's RFA)
    v2i = amp_mix(x_rgb, x_ir[torch.randint(0, Bi, (Bv,), device=dev), :1], lam_v, r)
    ch = torch.randint(0, 3, (Bv,), device=dev)
    v2i = v2i[torch.arange(Bv, device=dev), ch].unsqueeze(1).repeat(1, 3, 1, 1)
    # IR -> RGB-lit: borrow RGB scene luminance to soften IR over/under-exposure
    gray_v = (0.299 * x_rgb[:, 0] + 0.587 * x_rgb[:, 1] + 0.114 * x_rgb[:, 2]).unsqueeze(1)
    i2v = amp_mix(x_ir[:, :1], gray_v[torch.randint(0, Bv, (Bi,), device=dev)], lam_i, r).repeat(1, 3, 1, 1)
    return v2i, i2v

def map_overlap(S):
    """Mean off-diagonal cosine between part assignment maps -> (B,) diversity penalty."""
    Sn = F.normalize(S.float(), dim=-1)
    G = torch.bmm(Sn, Sn.transpose(1, 2))
    m = G.shape[1]
    return (G.sum((1, 2)) - G.diagonal(dim1=1, dim2=2).sum(1)) / (m * (m - 1))

class PRSE(nn.Module):
    """Band-split frequency experts whose mixing weights are chosen per BODY PART (and per sample),
    with learnable soft band edges. Residual block, initialised as identity."""
    def __init__(self, C, Cp=64, n_bands=4, n_parts=6, tau_s=0.1, edge_temp=0.02):
        super().__init__()
        self.n, self.m, self.tau_s, self.edge_temp = n_bands, n_parts, tau_s, edge_temp
        self.q = nn.Conv2d(C, Cp, 1, bias=False)
        self.k = nn.Conv2d(C, Cp, 1, bias=False)
        self.v = nn.Conv2d(C, Cp, 1, bias=False)
        self.out = nn.Sequential(nn.Conv2d(Cp, C, 1, bias=False), nn.BatchNorm2d(C))
        nn.init.zeros_(self.out[1].weight)
        self.band_bn = nn.BatchNorm2d(n_bands * Cp)
        # learnable band edges, octave initialisation (1/8, 1/4, 1/2 of the max radius for 4 bands)
        init_w = torch.tensor([2.0 ** -(n_bands - 1)] + [2.0 ** -(n_bands - b) for b in range(1, n_bands)])
        self.edge_logits = nn.Parameter(torch.log(torch.expm1(init_w * 4)))
        self.protos = nn.Parameter(torch.randn(n_parts + 1, Cp) * 0.1)   # m parts + 1 background
        self.gate = nn.Linear(2 * Cp, n_bands)
        nn.init.zeros_(self.gate.weight); nn.init.constant_(self.gate.bias, 2.0)  # start with all bands open

    def band_edges(self):
        w = F.softplus(self.edge_logits)
        return (torch.cumsum(w, 0) / w.sum())[:-1]          # ordered, in (0,1)

    def band_masks(self, H, W, device):
        fy = torch.fft.fftfreq(H, device=device).view(H, 1)
        fx = torch.fft.rfftfreq(W, device=device).view(1, -1)
        rho = torch.sqrt(fy ** 2 + fx ** 2) / math.sqrt(0.5)  # normalised radius in [0,1]
        s = torch.sigmoid((rho.unsqueeze(0) - self.band_edges().view(-1, 1, 1)) / self.edge_temp)
        ones, zeros = torch.ones_like(rho)[None], torch.zeros_like(rho)[None]
        return torch.cat([ones, s], 0) - torch.cat([s, zeros], 0)   # (n,H,W//2+1); bands sum to 1

    def forward(self, x):
        B, C, H, W = x.shape
        q, k, v = self.q(x), self.k(x), self.v(x)
        Cp = q.shape[1]
        with torch.autocast('cuda', enabled=False):
            qf, kf = torch.fft.rfft2(q.float()), torch.fft.rfft2(k.float())
            M = self.band_masks(H, W, x.device)
            A = torch.fft.irfft2((qf * kf).unsqueeze(1) * M[None, :, None], s=(H, W))   # (B,n,Cp,H,W)
        A = self.band_bn(A.reshape(B, self.n * Cp, H, W).to(x.dtype)).reshape(B, self.n, Cp, H, W)
        # part routing: soft-assign each location to a prototype, gate bands per part
        qn = F.normalize(q.flatten(2), dim=1)
        pn = F.normalize(self.protos, dim=1).to(qn.dtype)
        S = torch.softmax(torch.einsum('kc,bcu->bku', pn, qn) / self.tau_s, dim=1)               # (B,m+1,HW)
        z = torch.einsum('bku,bcu->bkc', S, q.flatten(2)) / (S.sum(-1, keepdim=True) + 1e-6)  # part descriptors
        g = torch.sigmoid(self.gate(torch.cat([self.protos.unsqueeze(0).expand(B, -1, -1).to(z.dtype), z], -1)))
        G = torch.einsum('bku,bkn->bnu', S, g).reshape(B, self.n, 1, H, W)                    # spatial band gates
        y = x + self.out((G * A).sum(1) * v)
        return y, map_overlap(S[:, :-1])

class PartTokens(nn.Module):
    """Prototype pooling on the last feature map -> [global, m parts] tokens. Training only (feeds the PID teacher)."""
    def __init__(self, C=2048, m=6, d=256, tau=0.1):
        super().__init__()
        self.protos = nn.Parameter(torch.randn(m + 1, C) * 0.02); self.tau = tau
        self.proj = nn.Sequential(nn.Linear(C, d), nn.LayerNorm(d))
    def forward(self, Fm, g):
        f = Fm.flatten(2)
        S = torch.softmax(torch.einsum('kc,bcu->bku', F.normalize(self.protos, dim=1).to(f.dtype), F.normalize(f, dim=1)) / self.tau, dim=1)
        Sp = S[:, :-1]
        t = torch.einsum('bku,bcu->bkc', Sp, f) / (Sp.sum(-1, keepdim=True) + 1e-6)
        return self.proj(torch.cat([g.unsqueeze(1).to(t.dtype), t], 1)), map_overlap(Sp)

def _find_attr(mod, *paths):
    """First attribute path that exists (dotted), so the code works across transformers versions."""
    for path in paths:
        obj, ok = mod, True
        for part in path.split('.'):
            if hasattr(obj, part): obj = getattr(obj, part)
            else: ok = False; break
        if ok: return obj
    raise AttributeError(f'none of {paths} in {type(mod).__name__}; children: {[n for n, _ in mod.named_children()]}')

class BCIBlock(nn.Module):
    def __init__(self, d, heads):
        super().__init__()
        self.ln_v1, self.ln_i1, self.ln_v2, self.ln_i2 = (nn.LayerNorm(d) for _ in range(4))
        self.att_v = nn.MultiheadAttention(d, heads, batch_first=True)
        self.att_i = nn.MultiheadAttention(d, heads, batch_first=True)
        self.mlp_v = nn.Sequential(nn.Linear(d, 2 * d), nn.GELU(), nn.Linear(2 * d, d))
        self.mlp_i = nn.Sequential(nn.Linear(d, 2 * d), nn.GELU(), nn.Linear(2 * d, d))
    def forward(self, hv, hi):
        nv, ni = self.ln_v1(hv), self.ln_i1(hi)
        hv = hv + self.att_v(nv, ni, ni, need_weights=False)[0]   # RGB tokens attend to IR tokens
        hi = hi + self.att_i(ni, nv, nv, need_weights=False)[0]   # IR tokens attend to RGB tokens
        return hv + self.mlp_v(self.ln_v2(hv)), hi + self.mlp_i(self.ln_i2(hi))

class PIDTeacher(nn.Module):
    def __init__(self, d=256, blocks=2, heads=4):
        super().__init__()
        self.blocks = nn.ModuleList([BCIBlock(d, heads) for _ in range(blocks)])
        self.head = nn.Sequential(nn.Linear(4 * d, d), nn.GELU(), nn.Linear(d, 1))
    def forward(self, tv, ti):
        """tv: (Bv,T,d) RGB tokens, ti: (Bi,T,d) IR tokens -> match logits (Bv,Bi) for ALL RGB x IR pairs."""
        Bv, Bi, T, d = tv.shape[0], ti.shape[0], tv.shape[1], tv.shape[2]
        hv = tv.unsqueeze(1).expand(Bv, Bi, T, d).reshape(Bv * Bi, T, d)
        hi = ti.unsqueeze(0).expand(Bv, Bi, T, d).reshape(Bv * Bi, T, d)
        for blk in self.blocks:
            hv, hi = blk(hv, hi)
        pv, pi = hv.mean(1), hi.mean(1)
        return self.head(torch.cat([pv, pi, pv * pi, (pv - pi).abs()], -1)).view(Bv, Bi)

print('PRISM modules defined: BSC, PRSE, PartTokens, PIDTeacher')
